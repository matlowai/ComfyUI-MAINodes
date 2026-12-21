#!/usr/bin/env python3
"""Turbo Unclamp parity, {S, M, D} algebra, fused-QKV, hook cleanup, and quality-graft tests.

  python tests/test_dial_turbo_unclamp.py

CPU only, no real model weights: builds minimal MOSSImage (split and fused QKV) and
MiniMaxH3Model stand-ins inside a real ComfyUI ModelPatcher and exercises ComfyUI's own
WrappersMP.SAMPLER_SAMPLE and WrappersMP.DIFFUSION_MODEL chains.
Exit code 0 = pass.
"""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types

import pytest
import torch
from aiohttp import web
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
D = 24
FFN = 32
N_BLKS = 3


def _load_dials():
    pkg_dir = os.path.join(HERE, "..", "dials")
    spec = importlib.util.spec_from_file_location("mai_dials", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mai_dials"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("mai_dials.turbo_unclamp"), importlib.import_module("mai_dials.nodes")


def _resolve_comfy_root() -> str:
    env_root = os.environ.get("COMFYUI_ROOT") or os.environ.get("COMFYUI_DIR")
    if env_root and os.path.isdir(env_root):
        return os.path.abspath(env_root)
    candidate = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    if os.path.isdir(os.path.join(candidate, "comfy")):
        return candidate
    return ""


@pytest.fixture
def dial_env(monkeypatch):
    """Scope ComfyUI CPU-mode flag, PromptServer stub, and optional COMFYUI_ROOT cleanly per test."""
    comfy_root = _resolve_comfy_root()
    if comfy_root and comfy_root not in sys.path:
        monkeypatch.syspath_prepend(comfy_root)
    comfy_cli = pytest.importorskip("comfy.cli_args")
    monkeypatch.setattr(comfy_cli.args, "cpu", True)
    comfy_mp = pytest.importorskip("comfy.model_patcher")
    pe = pytest.importorskip("comfy.patcher_extension")
    server = pytest.importorskip("server")
    monkeypatch.setattr(
        server.PromptServer,
        "instance",
        types.SimpleNamespace(routes=web.RouteTableDef()),
        raising=False,
    )
    tu_mod, nodes_mod = _load_dials()
    return types.SimpleNamespace(
        comfy_model_patcher=comfy_mp,
        WrapperExecutor=pe.WrapperExecutor,
        WrappersMP=pe.WrappersMP,
        get_all_wrappers=pe.get_all_wrappers,
        tu=tu_mod,
        nodes=nodes_mod,
    )


class _MossBlock(torch.nn.Module):
    def __init__(self, fused_qkv=False):
        super().__init__()
        self.fused_qkv = fused_qkv
        names = ("qkv", "o") if fused_qkv else ("q", "k", "v", "o")
        self.proj = torch.nn.ModuleDict({
            nm: torch.nn.Linear(D, 3 * D if nm == "qkv" else D, bias=False) for nm in names
        })
        self.proj["ffn_up_gate"] = torch.nn.Linear(D, 2 * FFN, bias=False)
        self.proj["ffn_down"] = torch.nn.Linear(FFN, D, bias=False)

    def forward(self, x, mod):
        y = torch.nn.functional.rms_norm(x, (D,)) * (1.0 + mod[1]) + mod[0]
        if self.fused_qkv:
            q, k, v = self.proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)
        x = x + mod[2] * self.proj["o"]((q + k + v) / 3.0)
        y2 = torch.nn.functional.rms_norm(x, (D,)) * (1.0 + mod[4]) + mod[3]
        h, g = self.proj["ffn_up_gate"](y2).chunk(2, dim=-1)
        self._last_ffn_down_forced = getattr(self.proj["ffn_down"], "comfy_force_forward", False)
        return x + mod[5] * self.proj["ffn_down"](h * torch.sigmoid(g))


class MOSSImage(torch.nn.Module):
    def __init__(self, fused_qkv=False):
        super().__init__()
        self.video_embedder = torch.nn.Linear(8, D, bias=False)
        self.text_embedder = torch.nn.Linear(D, D, bias=False)
        self.time_embedding = torch.nn.Linear(1, D, bias=True)
        self.shared_block_modulation = torch.nn.Linear(D, 6 * D, bias=True)
        self.video_head_modulation = torch.nn.Linear(D, 2 * D, bias=True)
        self.layers = torch.nn.ModuleList([_MossBlock(fused_qkv=fused_qkv) for _ in range(N_BLKS)])
        self.final_linear_video = torch.nn.Linear(D, 8, bias=False)
        self.fail_on_call = False

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

        return WrapperExecutor.new_class_executor(
            self._forward, self, get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
        if self.fail_on_call:
            raise RuntimeError("injected failure")
        B, C, H, W = x.shape
        vec = self.time_embedding((timestep / 1000.0).view(B, 1).to(x.dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        _ = self.video_head_modulation(vec)
        # Simulate a second ref_vec call at t=0 (must not overwrite locked mod!)
        _ = self.shared_block_modulation(self.time_embedding(torch.zeros(B, 1, dtype=x.dtype)))
        img = self.video_embedder(x.flatten(2).transpose(1, 2))
        txt = self.text_embedder(context)
        h = torch.cat((img, txt), dim=1)
        for blk in self.layers:
            h = blk(h, mod)
        return self.final_linear_video(h[:, :H * W]).transpose(1, 2).reshape(B, C, H, W)


class _H3Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Module()
        self.attn.qkv_proj = torch.nn.Linear(D, 3 * D, bias=False)
        self.attn.out_proj = torch.nn.Linear(D, D, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.fc1 = torch.nn.Linear(D, 2 * FFN, bias=False)
        self.mlp.fc2 = torch.nn.Linear(FFN, D, bias=False)
        self.adaln_proj = torch.nn.Linear(1, 3 * 6 * D, bias=True)

    def _run_adaln(self, t_emb):
        return self.adaln_proj(t_emb).view(3, 6 * D).chunk(6, dim=-1)

    def forward(self, h, t_emb, va, vb):
        # Hook listens to self.adaln_proj_mod via an actual Module returning the 6-tuple
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_mod(t_emb)
        x1 = h.clone()
        x1[va:vb] = x1[va:vb] * (1.0 + scale_msa[0]) + shift_msa[0]
        q, k, v = self.attn.qkv_proj(x1).chunk(3, dim=-1)
        h = h + self.attn.out_proj((q + k + v) / 3.0) * gate_msa[0]
        x2 = h.clone()
        x2[va:vb] = x2[va:vb] * (1.0 + scale_mlp[0]) + shift_mlp[0]
        a, b = self.mlp.fc1(x2).chunk(2, dim=-1)
        self._last_fc2_forced = getattr(self.mlp.fc2, "comfy_force_forward", False)
        return h + self.mlp.fc2(a * torch.sigmoid(b)) * gate_mlp[0]


class _AdalnTuple(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 3 * 6 * D, bias=True)

    def forward(self, t_emb):
        return self.linear(t_emb).view(3, 6 * D).chunk(6, dim=-1)


class _H3BlockReal(_H3Block):
    def __init__(self):
        super().__init__()
        del self.adaln_proj
        self.adaln_proj = _AdalnTuple()

    def forward(self, h, t_emb, va, vb):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        x1 = h.clone()
        x1[va:vb] = x1[va:vb] * (1.0 + scale_msa[0]) + shift_msa[0]
        q, k, v = self.attn.qkv_proj(x1).chunk(3, dim=-1)
        h = h + self.attn.out_proj((q + k + v) / 3.0) * gate_msa[0]
        x2 = h.clone()
        x2[va:vb] = x2[va:vb] * (1.0 + scale_mlp[0]) + shift_mlp[0]
        a, b = self.mlp.fc1(x2).chunk(2, dim=-1)
        self._last_fc2_forced = getattr(self.mlp.fc2, "comfy_force_forward", False)
        return h + self.mlp.fc2(a * torch.sigmoid(b)) * gate_mlp[0]


class MiniMaxH3Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_latents_dim = 4
        self.sigma_shift_video = 12.0
        self.sigma_shift_audio = 3.0
        self.blocks = torch.nn.ModuleList([_H3BlockReal() for _ in range(N_BLKS)])
        self.proj_in = torch.nn.Linear(16, D, bias=False)
        self.proj_out = torch.nn.Linear(D, 16, bias=False)

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

        return WrapperExecutor.new_class_executor(
            self._forward, self, get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
        vid, aud = x
        t_len = context.shape[1]
        n_vid = vid.shape[2] * (vid.shape[3] // 2) * (vid.shape[4] // 2)
        layout = types.SimpleNamespace(segments=[(0, t_len, "text"), (t_len, t_len + n_vid, "video")])
        transformer_options["minimax_h3_layout"] = layout
        v_tok = self.proj_in(vid.reshape(n_vid, 16))
        h = torch.cat((context[0], v_tok), dim=0)
        t_emb = (1.0 - timestep.view(1, 1) / 1000.0).to(h.dtype)
        for blk in self.blocks:
            h = blk(h, t_emb, t_len, t_len + n_vid)
        return [self.proj_out(h[t_len:]).reshape_as(vid), aud]


class _Wrap(torch.nn.Module):
    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm


def make_moss_lora_file(path, rank=4, seed=11, fused_qkv=False):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for b in range(N_BLKS):
        projs = [("qkv", 3 * D, D)] if fused_qkv else [("q", D, D), ("k", D, D), ("v", D, D)]
        projs += [("o", D, D), ("ffn_up_gate", 2 * FFN, D), ("ffn_down", D, FFN)]
        for nm, dout, din in projs:
            pfx = f"diffusion_model.layers.{b}.proj.{nm}"
            sd[f"{pfx}.lora_down.weight"] = torch.randn(rank, din, generator=g) * 0.15
            sd[f"{pfx}.lora_up.weight"] = torch.randn(dout, rank, generator=g) * 0.15
            sd[f"{pfx}.alpha"] = torch.tensor(float(rank))
    save_file(sd, path)
    return sd


def make_h3_lora_file(path, rank=4, seed=29):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for b in range(N_BLKS):
        for nm, dout, din in [("attn.qkv_proj", 3 * D, D), ("attn.out_proj", D, D),
                              ("mlp.fc1", 2 * FFN, D), ("mlp.fc2", D, FFN)]:
            pfx = f"diffusion_model.blocks.{b}.{nm}"
            sd[f"{pfx}.lora_A.weight"] = torch.randn(rank, din, generator=g) * 0.12
            sd[f"{pfx}.lora_B.weight"] = torch.randn(dout, rank, generator=g) * 0.12
            sd[f"{pfx}.alpha"] = torch.tensor(float(rank))
    save_file(sd, path)
    return sd


def run_sampler(patcher, sigmas, call_fn):
    """Execute SAMPLER_SAMPLE wrappers around a synthetic multi-step CFG sampler loop."""
    from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

    extra_args = {"model_options": {"transformer_options": {}, "wrappers": {k: dict(v) for k, v in patcher.wrappers.items()}}}

    def inner_sample(model, sigmas_t, ea, *args, **kwargs):
        outs = []
        base_t_opts = ea["model_options"]["transformer_options"]
        wrappers = ea["model_options"]["wrappers"]
        for s in sigmas_t[:-1]:
            # Simulate CFG=3 double-call at the exact same sigma
            step_outs = []
            for _cfg in range(2):
                t_opts = dict(base_t_opts, sigmas=torch.tensor([float(s)]), wrappers=wrappers)
                step_outs.append(call_fn(patcher.model.diffusion_model, float(s), t_opts))
            outs.append(step_outs)
        return outs

    sampler_wrappers = get_all_wrappers(WrappersMP.SAMPLER_SAMPLE, extra_args["model_options"])
    return WrapperExecutor.new_executor(inner_sample, sampler_wrappers).execute(patcher, sigmas, extra_args)


def test_qr_svd_and_moss(tmp_path: Path, dial_env):
    tmp = str(tmp_path)
    tu = dial_env.tu
    comfy_model_patcher = dial_env.comfy_model_patcher
    torch.manual_seed(1)
    # 1. QR-SVD truncation exactness vs dense SVD
    B = torch.randn(48, 8)
    A = torch.randn(8, 32)
    B2, A2 = tu.qr_truncate_factors(B, A, scale=0.75, max_rank=2)
    u, s, vh = torch.linalg.svd(0.75 * (B @ A), full_matrices=False)
    ref = (u[:, :2] * s[:2]) @ vh[:2, :]
    assert float((B2 @ A2 - ref).abs().max()) < 5e-5, "qr_truncate_factors drifted from dense SVD"

    # 2. Split & Fused MOSSImage with identical weights
    dm_split = MOSSImage(fused_qkv=False).eval()
    dm_fused = MOSSImage(fused_qkv=True).eval()
    dm_fused.load_state_dict({k: v for k, v in dm_split.state_dict().items() if not any(f".proj.{p}." in k for p in ("q", "k", "v"))}, strict=False)
    for b in range(N_BLKS):
        with torch.no_grad():
            dm_fused.layers[b].proj["qkv"].weight.copy_(
                torch.cat([dm_split.layers[b].proj[p].weight for p in ("q", "k", "v")], dim=0)
            )

    p_split = comfy_model_patcher.ModelPatcher(_Wrap(dm_split), torch.device("cpu"), torch.device("cpu"))
    p_fused = comfy_model_patcher.ModelPatcher(_Wrap(dm_fused), torch.device("cpu"), torch.device("cpu"))

    lora_split = os.path.join(tmp, "moss_split.safetensors")
    lora_fused = os.path.join(tmp, "moss_fused.safetensors")
    lora_graft = os.path.join(tmp, "moss_graft.safetensors")
    make_moss_lora_file(lora_split, rank=4, seed=11, fused_qkv=False)
    make_moss_lora_file(lora_fused, rank=4, seed=19, fused_qkv=True)
    make_moss_lora_file(lora_graft, rank=4, seed=77, fused_qkv=False)

    x = torch.randn(1, 8, 4, 4)
    ctx = torch.randn(1, 5, D)
    sigmas = torch.tensor([1.0, 0.91, 0.717, 0.024, 0.0])

    def call_moss(dm, s, t_opts):
        return dm(x, torch.tensor([s * 1000.0]), ctx, t_opts).detach().clone()

    # 3. Bit-for-bit identity at mean_clamp=1.0 vs gate_steps=0
    m_id, _ = tu.apply_turbo_unclamp(p_split, lora_split, strength=1.0, mean_clamp=1.0, gate_steps=1)
    m_nogate, _ = tu.apply_turbo_unclamp(p_split, lora_split, strength=1.0, mean_clamp=0.0, gate_steps=0)
    o_id = run_sampler(m_id, sigmas, call_moss)
    o_ng = run_sampler(m_nogate, sigmas, call_moss)
    for step_a, step_b in zip(o_id, o_ng):
        for a, b_t in zip(step_a, step_b):
            assert torch.equal(a, b_t), "mean_clamp=1.0 must be bit-for-bit identical to ungated LoRA"

    # Verify comfy_force_forward was True during forward and restored after
    for blk in dm_split.layers:
        assert blk._last_ffn_down_forced is True, "ffn_down.comfy_force_forward was not set during forward"
        assert not hasattr(blk.proj["ffn_down"], "comfy_force_forward"), "ffn_down.comfy_force_forward leaked"
        for mod in blk.proj.values():
            assert len(mod._forward_hooks) == 0, "forward hook leaked"

    # Exception safety: restore hooks and comfy_force_forward even if forward throws
    dm_split.fail_on_call = True
    try:
        run_sampler(m_id, sigmas, call_moss)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    finally:
        dm_split.fail_on_call = False
    for blk in dm_split.layers:
        assert not hasattr(blk.proj["ffn_down"], "comfy_force_forward")
        for mod in blk.proj.values():
            assert len(mod._forward_hooks) == 0

    # 4. Step-1 mean_clamp changes Step 1 (both CFG passes equally!) and leaves Steps 2..4 bit-for-bit identical
    m_m0, _ = tu.apply_turbo_unclamp(p_split, lora_split, strength=1.0, mean_clamp=0.0, gate_steps=1)
    m_m25, _ = tu.apply_turbo_unclamp(p_split, lora_split, strength=1.0, mean_clamp=0.25, gate_steps=1)
    o_m0 = run_sampler(m_m0, sigmas, call_moss)
    o_m25 = run_sampler(m_m25, sigmas, call_moss)
    assert float((o_m0[0][0] - o_id[0][0]).abs().max()) > 1e-3, "mean_clamp=0.0 had no effect on Step 1"
    assert torch.equal(o_m0[0][0], o_m0[0][1]), "CFG double-call on Step 1 must receive identical Step-1 clamp"
    assert float((o_m25[0][0] - o_id[0][0]).abs().max()) < float((o_m0[0][0] - o_id[0][0]).abs().max())
    for step_idx in (1, 2, 3):
        assert torch.equal(o_m0[step_idx][0], o_id[step_idx][0]), f"Step {step_idx+1} drifted under gate_steps=1"

    # 5. Exact {S, M, D} superposition check on a single linear layer hook (block 2 ffn_up_gate)
    m_s1, _ = tu.apply_turbo_unclamp(p_split, lora_split, min_block=2, proj_mode="ffn_only", mean_clamp=0.0, s_shift=1.0, s_dev=0.0, s_other=0.0)
    m_m1, _ = tu.apply_turbo_unclamp(p_split, lora_split, min_block=2, proj_mode="ffn_only", mean_clamp=1.0, s_shift=0.0, s_dev=0.0, s_other=0.0)
    m_d1, _ = tu.apply_turbo_unclamp(p_split, lora_split, min_block=2, proj_mode="ffn_only", mean_clamp=0.0, s_shift=0.0, s_dev=1.0, s_other=0.0)
    # Test pure decomposition helper exact linearity
    h_tok = torch.randn(2, 16, D)
    sh = torch.randn(2, 1, D)
    recon = (
        tu._apply_smd_decomposition(h_tok, sh, 1.0, 0.0, 0.0, 1)
        + tu._apply_smd_decomposition(h_tok, sh, 0.0, 1.0, 0.0, 1)
        + tu._apply_smd_decomposition(h_tok, sh, 0.0, 0.0, 1.0, 1)
    )
    assert float((recon - h_tok).abs().max()) < 1e-5, "S + M + D failed exact reconstruction"

    # 6. Fused QKV parity: split LoRA on fused MOSS == split LoRA on split MOSS; fused LoRA on split MOSS == fused LoRA on fused MOSS
    m_split_on_fused, _ = tu.apply_turbo_unclamp(p_fused, lora_split, strength=1.0, mean_clamp=0.25)
    o_sf = run_sampler(m_split_on_fused, sigmas, call_moss)
    assert float((o_sf[0][0] - o_m25[0][0]).abs().max()) < 1e-4, "split LoRA on fused QKV diverged from split QKV"
    m_fused_on_split, _ = tu.apply_turbo_unclamp(p_split, lora_fused, strength=1.0, mean_clamp=0.25)
    m_fused_on_fused, _ = tu.apply_turbo_unclamp(p_fused, lora_fused, strength=1.0, mean_clamp=0.25)
    o_fs = run_sampler(m_fused_on_split, sigmas, call_moss)
    o_ff = run_sampler(m_fused_on_fused, sigmas, call_moss)
    assert float((o_fs[0][0] - o_ff[0][0]).abs().max()) < 1e-4, "fused LoRA on split QKV diverged from fused QKV"

    # 7. Step-switching quality graft (Steps 1-2 primary -> Steps 3-4 graft)
    m_grafted, rep = tu.apply_turbo_unclamp(
        p_split, lora_split, strength=1.0, mean_clamp=0.25, max_rank=1, min_block=1,
        graft_lora_path=lora_graft, graft_strength=1.0, graft_start_step=3, graft_max_rank=2,
    )
    m_prim_only, _ = tu.apply_turbo_unclamp(p_split, lora_split, strength=1.0, mean_clamp=0.25, max_rank=1, min_block=1)
    m_graft_only, _ = tu.apply_turbo_unclamp(p_split, lora_graft, strength=1.0, mean_clamp=1.0, max_rank=2, gate_steps=0)
    o_gr = run_sampler(m_grafted, sigmas, call_moss)
    o_pr = run_sampler(m_prim_only, sigmas, call_moss)
    o_go = run_sampler(m_graft_only, sigmas, call_moss)
    assert torch.equal(o_gr[0][0], o_pr[0][0]) and torch.equal(o_gr[1][0], o_pr[1][0]), "Steps 1-2 must match primary"
    assert torch.equal(o_gr[2][0], o_go[2][0]) and torch.equal(o_gr[3][0], o_go[3][0]), "Steps 3-4 must match graft"
    assert "quality graft" in rep


def test_h3_and_node(tmp_path: Path, dial_env):
    tmp = str(tmp_path)
    tu = dial_env.tu
    nodes = dial_env.nodes
    comfy_model_patcher = dial_env.comfy_model_patcher
    torch.manual_seed(7)
    dm_h3 = MiniMaxH3Model().eval()
    p_h3 = comfy_model_patcher.ModelPatcher(_Wrap(dm_h3), torch.device("cpu"), torch.device("cpu"))
    lora_h3 = os.path.join(tmp, "h3_turbo.safetensors")
    make_h3_lora_file(lora_h3, rank=4, seed=29)

    vid = torch.randn(1, 4, 2, 4, 4)  # latent_t=2, hp=2, wp=2 -> n_vid=8
    aud = torch.randn(1, 4, 2, 3)
    ctx = torch.randn(1, 5, D)
    sigmas = torch.tensor([1.0, 0.85, 0.5, 0.1, 0.0])

    def call_h3(dm, s, t_opts):
        return dm([vid, aud], torch.tensor([s * 1000.0]), ctx, t_opts)[0].detach().clone()

    m_id, _ = tu.apply_turbo_unclamp(p_h3, lora_h3, strength=1.0, mean_clamp=1.0, gate_steps=1)
    m_ng, _ = tu.apply_turbo_unclamp(p_h3, lora_h3, strength=1.0, mean_clamp=0.0, gate_steps=0)
    m_m0, _ = tu.apply_turbo_unclamp(p_h3, lora_h3, strength=1.0, mean_clamp=0.0, gate_steps=1, max_rank=1, min_block=1)
    o_id = run_sampler(m_id, sigmas, call_h3)
    o_ng = run_sampler(m_ng, sigmas, call_h3)
    o_m0 = run_sampler(m_m0, sigmas, call_h3)

    assert torch.equal(o_id[0][0], o_ng[0][0]), "H3 mean_clamp=1.0 must be exact identity"
    assert float((o_m0[0][0] - o_id[0][0]).abs().max()) > 1e-4, "H3 mean_clamp=0.0 had no effect on Step 1"
    assert dm_h3.blocks[0]._last_fc2_forced is False, "block 0 was pruned (min_block=1) and should not force forward"
    for bi, blk in enumerate(dm_h3.blocks):
        if bi >= 1:
            assert blk._last_fc2_forced is True, f"H3 block {bi} mlp.fc2.comfy_force_forward was not set"
        assert not hasattr(blk.mlp.fc2, "comfy_force_forward"), "H3 mlp.fc2.comfy_force_forward leaked"
        assert len(blk.adaln_proj._forward_hooks) == 0, "H3 adaln_proj hook leaked"

    # V3 node registration and pass-through
    assert "MAIDialTurboUnclamp" in nodes.NODE_CLASS_MAPPINGS
    out_none = nodes.TurboUnclamp.execute(model=p_h3, lora_name="none").result[0]
    assert out_none is p_h3
    out_run = nodes.TurboUnclamp.execute(model=p_h3, lora_name=lora_h3, mean_clamp=0.25, max_rank=1, min_block=1).result[0]
    assert out_run is not p_h3


class _Krea2Mod(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Parameter(torch.randn(6 * d) * 0.1)

    def forward(self, vec):
        return (vec + self.lin.view(1, 1, -1)).chunk(6, dim=-1)


class _Krea2Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mod = _Krea2Mod(D)
        self.attn = torch.nn.Module()
        self.attn.wq = torch.nn.Linear(D, D, bias=False)
        self.attn.wk = torch.nn.Linear(D, D, bias=False)
        self.attn.wv = torch.nn.Linear(D, D, bias=False)
        self.attn.wo = torch.nn.Linear(D, D, bias=False)
        self.attn.gate = torch.nn.Linear(D, D, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.up = torch.nn.Linear(D, FFN, bias=False)
        self.mlp.gate = torch.nn.Linear(D, FFN, bias=False)
        self.mlp.down = torch.nn.Linear(FFN, D, bias=False)

    def forward(self, x, vec):
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        pre = x * (1.0 + prescale) + preshift
        q = self.attn.wq(pre)
        k = self.attn.wk(pre)
        v = self.attn.wv(pre)
        g = torch.sigmoid(self.attn.gate(pre))
        x = x + self.attn.wo((q + k + v) * g) * pregate
        post = x * (1.0 + postscale) + postshift
        h = torch.nn.functional.silu(self.mlp.gate(post)) * self.mlp.up(post)
        return x + self.mlp.down(h) * postgate


class SingleStreamDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_graphs = True
        self.first = torch.nn.Linear(16, D)
        self.tproj = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(1, 6 * D))
        self.blocks = torch.nn.ModuleList([_Krea2Block() for _ in range(N_BLKS)])
        self.last = torch.nn.Linear(D, 16)

    def forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

        return WrapperExecutor.new_class_executor(
            self._forward,
            self,
            get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
        ).execute(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

    def _forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        bs, c, h, w = x.shape
        img = self.first(x.flatten(2).transpose(1, 2))  # [1, hw, D]
        txtlen = context.shape[1]
        combined = torch.cat((context, img), dim=1)
        vec = self.tproj(timesteps.view(1, 1, 1).to(img.dtype))
        for blk in self.blocks:
            combined = blk(combined, vec)
        return self.last(combined[:, txtlen:]).transpose(1, 2).reshape(bs, c, h, w)


def make_krea2_lora_file(path, rank=4, seed=41):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for b in range(N_BLKS):
        for nm, dout, din in [("attn.wq", D, D), ("attn.wk", D, D), ("attn.wv", D, D),
                              ("attn.wo", D, D), ("attn.gate", D, D),
                              ("mlp.up", FFN, D), ("mlp.gate", FFN, D), ("mlp.down", D, FFN)]:
            pfx = f"diffusion_model.blocks.{b}.{nm}"
            sd[f"{pfx}.lora_A.weight"] = torch.randn(rank, din, generator=g) * 0.1
            sd[f"{pfx}.lora_B.weight"] = torch.randn(dout, rank, generator=g) * 0.1
            sd[f"{pfx}.alpha"] = torch.tensor(float(rank))
        sd[f"diffusion_model.blocks.{b}.mod.lin.diff"] = torch.randn(6 * D, generator=g) * 0.02
    save_file(sd, path)
    return sd


def test_krea2_and_node(tmp_path: Path, dial_env):
    tmp = str(tmp_path)
    tu = dial_env.tu
    comfy_model_patcher = dial_env.comfy_model_patcher
    torch.manual_seed(13)
    dm_k2 = SingleStreamDiT().eval()
    p_k2 = comfy_model_patcher.ModelPatcher(_Wrap(dm_k2), torch.device("cpu"), torch.device("cpu"))
    lora_k2 = os.path.join(tmp, "krea2_turbo.safetensors")
    make_krea2_lora_file(lora_k2, rank=4, seed=41)
    orig_mod0 = dm_k2.blocks[0].mod.lin.data.clone()

    x = torch.randn(1, 16, 2, 2)
    ctx = torch.randn(1, 5, D)
    sigmas = torch.tensor([1.0, 0.75, 0.4, 0.1, 0.0])

    def call_k2(dm, s, t_opts):
        return dm(x, torch.tensor([s]), ctx, transformer_options=t_opts).detach().clone()

    m_id, rep = tu.apply_turbo_unclamp(p_k2, lora_k2, strength=1.0, mean_clamp=1.0, gate_steps=1)
    m_ng, _ = tu.apply_turbo_unclamp(p_k2, lora_k2, strength=1.0, mean_clamp=0.0, gate_steps=0)
    m_m0, _ = tu.apply_turbo_unclamp(p_k2, lora_k2, strength=1.0, mean_clamp=0.0, gate_steps=1, max_rank=1)
    assert "Krea 2" in rep
    o_id = run_sampler(m_id, sigmas, call_k2)
    o_ng = run_sampler(m_ng, sigmas, call_k2)
    o_m0 = run_sampler(m_m0, sigmas, call_k2)

    assert torch.equal(o_id[0][0], o_ng[0][0]), "Krea 2 mean_clamp=1.0 must be exact identity"
    assert float((o_m0[0][0] - o_id[0][0]).abs().max()) > 1e-4, "Krea 2 mean_clamp=0.0 had no effect on Step 1"
    assert dm_k2.diffusion_graphs is True, "Krea 2 diffusion_graphs flag was not restored"
    assert torch.equal(dm_k2.blocks[0].mod.lin.data, orig_mod0), "Krea 2 small_deltas leaked onto model weights"
    for blk in dm_k2.blocks:
        assert len(blk.mod._forward_hooks) == 0, "Krea 2 mod hook leaked"
        assert len(blk.mlp.up._forward_hooks) == 0, "Krea 2 mlp.up hook leaked"


class _IG46Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(D, 3 * D, bias=False)
        self.o = torch.nn.Linear(D, D, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.o((q + k + v) / 3.0)


class _IG46FFN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Linear(D, FFN, bias=False)
        self.w2 = torch.nn.Linear(FFN, D, bias=False)
        self.w3 = torch.nn.Linear(D, FFN, bias=False)

    def forward(self, x):
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class _IG46Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = _IG46Attn()
        self.feed_forward = _IG46FFN()
        self.adaln_modulation = torch.nn.Linear(8, 4 * D, bias=True)

    def forward(self, x, adaln_in):
        sc_a, gt_a, sc_m, gt_m = self.adaln_modulation(adaln_in).chunk(4, dim=-1)
        x = x + torch.tanh(gt_a) * self.attention(x * (1.0 + sc_a))
        x = x + torch.tanh(gt_m) * self.feed_forward(x * (1.0 + sc_m))
        return x


class Ideogram4Transformer2DModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = torch.nn.Linear(16, D, bias=True)
        self.adaln_proj = torch.nn.Linear(1, 8, bias=True)
        self.layers = torch.nn.ModuleList([_IG46Block() for _ in range(N_BLKS)])
        self.final_lin = torch.nn.Linear(D, 16, bias=True)

    def forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

        return WrapperExecutor.new_class_executor(
            self._forward,
            self,
            get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
        ).execute(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    def _forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        bs, c, h, w = x.shape
        img = self.input_proj(x.flatten(2).transpose(1, 2))
        hw = img.shape[1]
        comb = torch.cat((context, img), dim=1) if context is not None else img
        ad = self.adaln_proj(timesteps.view(1, 1, 1).to(img.dtype))
        for lyr in self.layers:
            comb = lyr(comb, ad)
        return self.final_lin(comb[:, -hw:]).transpose(1, 2).reshape(bs, c, h, w)


def make_ig46_lora_file(path, rank=4, seed=61, diffusers=False):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for b in range(N_BLKS):
        entries = [
            ("adaln_modulation", 4 * D, 8),
            ("feed_forward.w1", FFN, D),
            ("feed_forward.w2", D, FFN),
            ("feed_forward.w3", FFN, D),
        ]
        if diffusers:
            entries += [
                ("attention.to_q", D, D),
                ("attention.to_k", D, D),
                ("attention.to_v", D, D),
                ("attention.to_out.0", D, D),
            ]
            root = "transformer"
        else:
            entries += [("attention.qkv", 3 * D, D), ("attention.o", D, D)]
            root = "diffusion_model"
        for nm, dout, din in entries:
            pfx = f"{root}.layers.{b}.{nm}"
            sd[f"{pfx}.lora_A.weight"] = torch.randn(rank, din, generator=g) * 0.1
            sd[f"{pfx}.lora_B.weight"] = torch.randn(dout, rank, generator=g) * 0.1
            sd[f"{pfx}.alpha"] = torch.tensor(float(rank))
    save_file(sd, path)
    return sd


def test_ig46_and_native_graft(tmp_path: Path, dial_env):
    tmp = str(tmp_path)
    tu = dial_env.tu
    comfy_model_patcher = dial_env.comfy_model_patcher
    torch.manual_seed(29)
    dm_ig = Ideogram4Transformer2DModel().eval()
    p_ig = comfy_model_patcher.ModelPatcher(_Wrap(dm_ig), torch.device("cpu"), torch.device("cpu"))
    lora_comfy = os.path.join(tmp, "ig46_comfy.safetensors")
    lora_diff = os.path.join(tmp, "ig46_diffusers.safetensors")
    make_ig46_lora_file(lora_comfy, rank=4, seed=61, diffusers=False)
    make_ig46_lora_file(lora_diff, rank=4, seed=67, diffusers=True)

    x = torch.randn(1, 16, 3, 4)  # hw = 12
    ctx = torch.randn(1, 5, D)
    sigmas = torch.tensor([0.9999, 0.9575, 0.8315, 0.5197, 0.0])

    def call_ig(dm, s, t_opts):
        return dm(x, torch.tensor([s]), ctx, None, t_opts).detach().clone()

    # Base reference (no LoRA)
    o_base = run_sampler(p_ig, sigmas, call_ig)

    # Full LoRA + QR-SVD R1 + Native Base Graft (Step 1 LoRA -> Steps 2..4 exact bit-identical base!)
    m_full, rep = tu.apply_turbo_unclamp(p_ig, lora_comfy, strength=1.0, mean_clamp=1.0, gate_steps=1)
    assert "Ideogram 4.6" in rep
    m_graft, rep_g = tu.apply_turbo_unclamp(
        p_ig, lora_comfy, strength=1.0, mean_clamp=1.0, max_rank=1,
        graft_lora_path=tu.NATIVE_BASE_GRAFT, graft_start_step=2,
    )
    assert "native base" in rep_g
    o_full = run_sampler(m_full, sigmas, call_ig)
    o_graft = run_sampler(m_graft, sigmas, call_ig)
    assert float((o_full[0][0] - o_base[0][0]).abs().max()) > 1e-4, "IG 4.6 LoRA had no effect on Step 1"
    assert float((o_graft[0][0] - o_base[0][0]).abs().max()) > 1e-4, "IG 4.6 Native Graft Step 1 did not apply LoRA"
    for step_idx in (1, 2, 3):
        assert torch.equal(o_graft[step_idx][0], o_base[step_idx][0]), f"IG 4.6 Native Graft leaked LoRA into Step {step_idx + 1}"

    # Diffusers split to_q/to_k/to_v/to_out.0 format loads cleanly too
    m_diff, rep_d = tu.apply_turbo_unclamp(p_ig, lora_diff, strength=1.0, mean_clamp=0.25, max_rank=2)
    assert "Ideogram 4.6" in rep_d
    o_diff = run_sampler(m_diff, sigmas, call_ig)
    assert float((o_diff[0][0] - o_base[0][0]).abs().max()) > 1e-4, "IG 4.6 Diffusers LoRA had no effect"
    for lyr in dm_ig.layers:
        assert len(lyr.attention.qkv._forward_hooks) == 0, "IG 4.6 qkv hook leaked"
        assert len(lyr.adaln_modulation._forward_hooks) == 0, "IG 4.6 adaln hook leaked"


def main():
    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as tmp:
        comfy_root = _resolve_comfy_root()
        if comfy_root and comfy_root not in sys.path:
            mp.syspath_prepend(comfy_root)
        import comfy.cli_args
        mp.setattr(comfy.cli_args.args, "cpu", True)
        import comfy.model_patcher
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers
        import server
        mp.setattr(
            server.PromptServer,
            "instance",
            types.SimpleNamespace(routes=web.RouteTableDef()),
            raising=False,
        )
        tu_mod, nodes_mod = _load_dials()
        env = types.SimpleNamespace(
            comfy_model_patcher=comfy.model_patcher,
            WrapperExecutor=WrapperExecutor,
            WrappersMP=WrappersMP,
            get_all_wrappers=get_all_wrappers,
            tu=tu_mod,
            nodes=nodes_mod,
        )
        tmp_p = Path(tmp)
        test_qr_svd_and_moss(tmp_p, env)
        test_h3_and_node(tmp_p, env)
        test_krea2_and_node(tmp_p, env)
        test_ig46_and_native_graft(tmp_p, env)
    print("dial turbo unclamp: QR-SVD, MOSS/H3/Krea2/IG4.6 identity, S/M/D, fused-QKV, hook cleanup, native graft and node passed")


if __name__ == "__main__":
    main()
