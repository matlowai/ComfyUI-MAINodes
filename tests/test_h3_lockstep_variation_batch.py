# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-GPU real-contract CPU fixtures & workflow gates for `h3_lockstep_variation_batch.py`
and Phase-2 Active-Token FFN Packing (`h3_diff_branch_alpha.py`) (< 2 s on CPU).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
for _p in (str(REPO_ROOT), str(FIXTURES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h3_alpha_v03_ops as alpha_ops
import h3_diff_branch_alpha as diff_branch
import h3_lockstep_variation_batch as lockstep
import nodes_h3_crystal_lora as crystal_nodes
from h3_real_contract_fixtures import make_nested_av_latent

ALL_NODE_MAPPINGS: Dict[str, Any] = {
    **lockstep.NODE_CLASS_MAPPINGS,
    **diff_branch.NODE_CLASS_MAPPINGS,
    **crystal_nodes.NODE_CLASS_MAPPINGS,
}

CONNECTION_TYPES = {
    "MODEL", "CONDITIONING", "LATENT", "IMAGE", "VAE", "CLIP", "CONTROL_NET",
    "NOISE", "GUIDER", "SAMPLER", "SIGMAS", "MASK", "AUDIO", "VIDEO",
    "H3_LORA_STACK", "H3_ATTENTION_COUPLERS", "KVDECK_TEXT_BRICK",
    "H3_DIFF_BRANCH_CACHE", "H3_VARIATION_STACK",
}

FORBIDDEN_SUBSTRINGS = (
    "/mnt/" + "weights",
    "/mnt/" + "work",
    "/home/" + "dylan",
)
PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


# =============================================================================
# Real-Contract CPU MiniMax-H3 Multi-Block Model Fixture
# (Matches exact comfy/ldm/minimax/model.py DiTBlock / Attention / MLP / AdalnProj / FinalLayer!)
# =============================================================================

class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weight=self.weight.to(device=x.device, dtype=x.dtype), eps=self.eps)


class _SpyLinear(nn.Linear):
    """Linear spy recording row counts seen in every call (fail-closed anti-bypass!)."""

    def __init__(self, in_f: int, out_f: int, bias: bool = False) -> None:
        super().__init__(in_f, out_f, bias=bias)
        self.seen_row_counts: List[int] = []

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.seen_row_counts.append(int(input.shape[0]))
        return super().forward(input)


class _ContractH3Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, *, use_lambda16: bool = False, seed: int = 1) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        if use_lambda16:
            self.qkv_proj: nn.Module = _make_lambda16_cpu_linear(hidden, inner * 3, seed=seed + 1)
            self.out_proj: nn.Module = _make_lambda16_cpu_linear(inner, hidden, seed=seed + 2)
        else:
            self.qkv_proj = _SpyLinear(hidden, inner * 3, bias=False)
            self.out_proj = _SpyLinear(inner, hidden, bias=False)
        self.q_norm = _RMSNorm(head_dim, eps=1e-5)
        self.k_norm = _RMSNorm(head_dim, eps=1e-5)

    def forward(self, x: torch.Tensor, rope_freqs: Any = None, transformer_options: Dict[str, Any] = {}) -> torch.Tensor:
        s = int(x.shape[0])
        inner = self.heads * self.head_dim
        q, k, v = self.qkv_proj(x).split(inner, dim=-1)
        q4, k4 = lockstep._apply_qk_norm_and_rope(self, q, k, rope_freqs)
        v4 = v.reshape(s, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(q4, k4, v4).transpose(1, 2).reshape(s, inner)
        return self.out_proj(out)


class _ContractH3MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, *, use_lambda16: bool = False, seed: int = 10) -> None:
        super().__init__()
        if use_lambda16:
            self.fc1: nn.Module = _make_lambda16_cpu_linear(hidden, ffn * 2, seed=seed + 1)
            self.fc2: nn.Module = _make_lambda16_cpu_linear(ffn, hidden, seed=seed + 2)
        else:
            self.fc1 = _SpyLinear(hidden, ffn * 2, bias=False)
            self.fc2 = _SpyLinear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        g, v = h.chunk(2, dim=-1)
        return self.fc2(F.silu(g) * v)


class _ContractAdalnProj(nn.Module):
    def __init__(self, t_dim: int, hidden: int, expand: int, modalities: int) -> None:
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.linear = nn.Linear(t_dim, expand * hidden * modalities, bias=True)
        with torch.no_grad():
            self.linear.weight.mul_(0.05)
            self.linear.bias.zero_()

    def forward(self, t_emb: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = self.linear(F.silu(t_emb))
        x = x.reshape(int(x.shape[0]) * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


class _ContractDiTBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        head_dim: int,
        ffn: int,
        t_dim: int,
        *,
        fail_on_call: Optional[int] = None,
        use_lambda16: bool = False,
        seed: int = 100,
    ) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(hidden, eps=1e-5)
        self.norm2 = _RMSNorm(hidden, eps=1e-5)
        self.attn = _ContractH3Attention(hidden, heads, head_dim, use_lambda16=use_lambda16, seed=seed)
        self.mlp = _ContractH3MLP(hidden, ffn, use_lambda16=use_lambda16, seed=seed + 20)
        self.adaln_proj = _ContractAdalnProj(t_dim, hidden, 6, 3)
        self._fail_on_call = fail_on_call
        self._calls = 0

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        self._calls += 1
        if self._fail_on_call is not None and self._calls >= self._fail_on_call:
            raise RuntimeError("injected_block_failure")
        attn_fn = self.attn if attention is None else attention
        s1, sc1, g1, s2, sc2, g2 = self.adaln_proj(t_emb)
        h = lockstep._mod_scale_shift(self.norm1(x), s1, sc1, mod_segments)
        x = lockstep._mod_gate(x, g1, attn_fn(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
        h = lockstep._mod_scale_shift(self.norm2(x), s2, sc2, mod_segments)
        return lockstep._mod_gate(x, g2, self.mlp(h), mod_segments)


class _ContractFinalLayer(nn.Module):
    def __init__(self, hidden: int, t_dim: int, video_dim: int, audio_dim: int) -> None:
        super().__init__()
        self.video_dim = video_dim
        self.pdd_steps = 1
        self.norm = _RMSNorm(hidden, eps=1e-5)
        self.adaln_proj = _ContractAdalnProj(t_dim, hidden, 2, 1)
        self.video_out = nn.Linear(hidden, video_dim, bias=True)
        self.audio_out = nn.Linear(hidden, audio_dim, bias=True)

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        shift, scale = self.adaln_proj(t_emb)
        va, vb, vr = video_seg
        hv = (self.norm(x[va:vb]) * (1.0 + scale[vr]) + shift[vr]).to(torch.float32)
        out = [self.video_out(hv)]
        if audio_seg is not None:
            aa, ab, ar = audio_seg
            ha = (self.norm(x[aa:ab]) * (1.0 + scale[ar]) + shift[ar]).to(torch.float32)
            out.append(self.audio_out(ha))
        return out


class _ContractMiniMaxH3Model(nn.Module):
    """Exact mirror of `comfy.ldm.minimax.model.MiniMaxH3Model` on lightweight CPU dimensions."""

    def __init__(
        self,
        *,
        num_layers: int = 3,
        hidden_size: int = 32,
        heads: int = 4,
        head_dim: int = 8,
        ffn_hidden_size: int = 64,
        latents_dim: int = 4,
        audio_latents_dim: int = 32,
        text_dim: int = 32,
        t_dim: int = 16,
        use_lambda16: bool = False,
        fail_block_idx: Optional[int] = None,
        seed: int = 77,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.dtype = torch.float32
        self.hidden_size = hidden_size
        self.patch_size = (1, 2, 2)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = 12.0
        self.sigma_shift_audio = 3.0

        video_patch_dim = latents_dim * 4
        self.video_patch_proj = nn.Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_patch_proj = nn.Linear(audio_latents_dim, hidden_size, bias=True)
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True)
        self.time_proj = nn.Linear(1, t_dim, bias=True)
        self.rope = nn.Module()
        # Partial rotary: 3 axes * (head_dim // 4) -> rot_dim = 6 for head_dim=8 (or 192 for head_dim=64)
        inv_len = max(1, (head_dim // 2) // 3)
        self.rope.register_buffer("inv_freq", torch.linspace(1.0, 0.01, inv_len, dtype=torch.float32))

        self.blocks = nn.ModuleList([
            _ContractDiTBlock(
                hidden_size, heads, head_dim, ffn_hidden_size, t_dim,
                use_lambda16=use_lambda16, seed=seed + 100 * (i + 1),
            )
            for i in range(num_layers)
        ])
        self.final_layer = _ContractFinalLayer(hidden_size, t_dim, video_patch_dim, audio_latents_dim)
        self._fail_block_idx = fail_block_idx
        if fail_block_idx is not None:
            orig_attn = self.blocks[fail_block_idx].attn.forward

            def _exploding_attn(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("injected_mid_block_exception")

            # Attach hook on qkv_proj so it fires EVEN inside lockstep hooked attn!
            self.blocks[fail_block_idx].attn.qkv_proj.register_forward_pre_hook(
                lambda _m, _inp: (_ for _ in ()).throw(RuntimeError("injected_mid_block_exception"))
            )
            _ = orig_attn

    def preprocess_text_embeds(self, text_states: torch.Tensor) -> torch.Tensor:
        if int(text_states.shape[-1]) == self.hidden_size:
            return text_states
        return self.condition_proj(text_states)

    def rope_freqs(self, position_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        pos = position_ids.to(device=device, dtype=torch.float32)
        inv = self.rope.inv_freq.to(device=device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)

    def _embed_and_pack(self, video_x, audio_x, context, layout, payload, transformer_options):
        b, c, t, h, w = video_x.shape
        pt, ph, pw = self.patch_size
        vr = video_x.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
        vr = torch.einsum("nctrhpwq->nthwcrpq", vr).reshape(-1, c * pt * ph * pw)
        vid_emb = self.video_patch_proj(vr.to(torch.float32)).to(context.dtype)
        aud_emb = None
        if audio_x is not None:
            ar = audio_x[0].permute(1, 2, 0).reshape(-1, audio_x.shape[1])
            aud_emb = self.audio_patch_proj(ar.to(torch.float32)).to(context.dtype)
        txt = context[0]
        out = torch.empty((layout.seq_len, self.hidden_size), device=video_x.device, dtype=context.dtype)
        voff = aoff = 0
        for a, b_end, kind in layout.segments:
            n = b_end - a
            if kind == "text":
                out[a:b_end] = txt
            elif kind == "video":
                out[a:b_end] = vid_emb[voff : voff + n]
                voff += n
            else:
                assert aud_emb is not None
                out[a:b_end] = aud_emb[aoff : aoff + n]
                aoff += n
        return out

    def _time_embedding(self, unique_t, device, dtype):
        tv = torch.tensor(unique_t, dtype=torch.float32, device=device).unsqueeze(-1)
        return self.time_proj(tv).to(dtype)

    def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        vid, aud = x[0], x[1]
        payload = minimax_payload or {}
        scale = float(payload.get("audio_scale", 1.0))
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        sigma_a = lockstep._time_shift_sigma(sigma_v, shift_v, shift_a)
        carry = (sigma_a / sigma_v).to(aud.dtype) if scale != 1.0 else None
        aud_in = (aud * carry) if carry is not None else aud

        orig_t, orig_h, orig_w = vid.shape[2], vid.shape[3], vid.shape[4]
        vid_pad = lockstep._pad_to_patch_size(vid, self.patch_size)
        lt, lh, lw = vid_pad.shape[2], vid_pad.shape[3], vid_pad.shape[4]
        at = aud_in.shape[-1]
        layout = lockstep._build_layout_for_dm(self, context.shape[1], lt, lh, lw, at, payload)
        t_v = float(1.0 - sigma_v.item())
        t_a = float(1.0 - sigma_a.item())
        seg_t = {"text": t_v, "video": t_v, "audio": t_a}
        unique_t = sorted({t_v, t_a})
        t_row = {tv: i for i, tv in enumerate(unique_t)}
        mod_segs = lockstep._build_mod_segments(layout, t_row, seg_t, None)
        h = self._embed_and_pack(vid_pad, aud_in, context, layout, payload, transformer_options)
        t_emb = self._time_embedding(unique_t, vid.device, context.dtype)
        rf = lockstep._rope_rotation_table(self.rope_freqs(layout.position_ids, vid.device), h.dtype)
        for blk in self.blocks:
            h = blk(h, t_emb, mod_segs, rf, transformer_options=transformer_options)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        v_r, a_r = self.final_layer(h, t_emb, (va, vb, t_row[t_v]), (aa, ab, t_row[t_a]), sigma_v, None, None)
        v_out = -lockstep._unpatchify_video(v_r, lt, lh // 2, lw // 2, self.latents_dim, self.patch_size)[:, :, :orig_t, :orig_h, :orig_w].to(vid.dtype)
        a_out = -lockstep._unpack_audio(a_r).to(aud.dtype)
        if scale != 1.0 and carry is not None:
            a_out = (1.0 - scale) * (aud * carry) + (1.0 + (scale - 1.0) * sigma_a).to(a_out.dtype) * a_out
        return [v_out, a_out]


class _ContractModelPatcher:
    def __init__(self, dm: _ContractMiniMaxH3Model) -> None:
        self.diffusion_model = dm
        self.model = SimpleNamespace(
            diffusion_model=dm,
            model_sampling=SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=4.0),
            latent_shapes=None,
            get_dtype_inference=lambda: dm.dtype,
            audio_scale=lambda: 4.0,
        )
        self.load_device = torch.device("cpu")
        self.model_options: Dict[str, Any] = {}

    def get_model_object(self, name: str) -> Any:
        return getattr(self.model, name)


def _make_lambda16_cpu_linear(in_f: int, out_f: int, *, seed: int = 1) -> alpha_ops.AlphaV03CrystalLinear:
    """Create a real `AlphaV03CrystalLinear` (`crystal_kind='lambda16'`, `w4a8` tier) on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_groups = in_f // 256
    bits = 36
    tbl = alpha_ops.get_bw16_subblock4x4_tables(bits)
    codes = torch.randint(0, min(tbl.total_points, 1 << 20), (out_f, n_groups * 16), generator=gen, dtype=torch.int64)
    packed = alpha_ops.pack_bw16_codes(codes, bits=bits).contiguous()
    scales_raw = torch.rand((out_f, n_groups), generator=gen, dtype=torch.float32) * 0.02 + 0.005
    alpha_w = max(float(scales_raw.amax().item()) / 128.0, 1e-6)
    w_scale = (scales_raw / alpha_w).clamp(max=448.0).to(torch.float8_e4m3fn).contiguous()

    lin = alpha_ops.AlphaV03CrystalLinear(
        in_f,
        out_f,
        bias=False,
        compute_dtype=torch.float32,
        runtime_mode="balanced_w4a8_early_sigma",
        bits=bits,
        use_triton_if_available=False,
    )
    lin.load_lambda16_tensors(packed, w_scale, alpha_w)
    return lin


def _make_cond(text_len: int, hidden: int, seed: int, scale: float = 1.0) -> List[List[Any]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randn((1, text_len, hidden), generator=gen, dtype=torch.float32) * scale
    return [[t, {}]]


# =============================================================================
# 1. Core Lockstep K=1 and K=4 Tests (Real NestedTensor AV, 0.0 BG/Audio/Bleed)
# =============================================================================

@pytest.mark.parametrize("prefer_comfy", [False, True])
@pytest.mark.parametrize("k_vars", [1, 4])
def test_lockstep_k1_and_k4_nested_av_exact_zero_bg_audio_and_anti_bypass(
    prefer_comfy: bool, k_vars: int
) -> None:
    dm = _ContractMiniMaxH3Model(num_layers=3, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, seed=101)
    mp = _ContractModelPatcher(dm)

    # Real MiniMax-H3 NestedTensor AV latent: 5D video (1, 4, 2, 12, 16) + 4D stereo audio (1, 32, 2, 16)
    nt = make_nested_av_latent(
        batch=1, vid_channels=4, lt=2, lh=12, lw=16, aud_channels=32, aud_stereo=2, aud_len=16,
        seed=55, prefer_comfy=prefer_comfy,
    )
    assert torch.is_tensor(nt) is False
    assert not hasattr(nt, "detach")

    # Distinct prompt lengths per variation (L_base=6, L_v1=8, L_v2=5, L_v3=9, L_v4=7) -> tests variable text_len!
    pos_base = _make_cond(6, 32, seed=1, scale=1.0)
    var_conds = [
        _make_cond(8, 32, seed=11, scale=2.5),
        _make_cond(5, 32, seed=22, scale=2.5),
        _make_cond(9, 32, seed=33, scale=2.5),
        _make_cond(7, 32, seed=44, scale=2.5),
    ]

    # Small spatial ROI mask (~8.3% on 6x8 patch grid -> ~33.3% with 1-hop halo, well below 0.60!)
    roi_mask = torch.zeros((96, 128), dtype=torch.float32)
    roi_mask[32:64, 48:80] = 1.0

    sigmas = torch.linspace(1.0, 0.0, steps=5, dtype=torch.float32)  # 4 steps: fork at step 1 -> 3 lockstep steps
    stack_node = lockstep.MAINodes_H3VariationPromptStack()
    stack_kwargs: Dict[str, Any] = {
        "var1_label": "Royal", "var1_strength": 1.5,
        "var2_label": "Crystal", "var2_strength": 1.5,
        "var3_label": "Explorer", "var3_strength": 1.5,
        "var4_label": "Cosmic", "var4_strength": 1.5,
    }
    for i in range(k_vars):
        stack_kwargs[f"positive_var_{i + 1}"] = var_conds[i]
    var_stack, stack_json = stack_node.build_stack(**stack_kwargs)
    assert json.loads(stack_json)["count"] == k_vars

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    b_out, v1, v2, v3, v4, tel_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=242731,
        fork_step=1,
        step_stride=1,
        halo_hops=1,
        dense_fallback_threshold=0.60,
        reuse_lambda16_w_i8=True,
        use_spark_kv_compress=False,
        lock_audio_to_base=True,
        variation_strength=1.0,
        roi_mask=roi_mask,
        variation_stack=var_stack,
        seam_mode="hard_box_legacy",
    )
    tel = json.loads(tel_s)

    # 1. Fail-closed Anti-Bypass checks!
    assert tel["num_variations"] == k_vars
    assert tel["lockstep_steps"] == 3
    assert tel["dense_fallback_triggered"] is False
    assert tel["ffn_packed_calls"] == 3 * 3 * k_vars  # 3 steps * 3 blocks * K variations
    assert tel["ffn_packed_tokens_saved"] > 0
    assert tel["sparse_roi_calls"] == 3 * 3 * k_vars
    # Verify real SpyLinear inside blocks[0].mlp.fc1 actually received strictly fewer rows than K*S_total!
    s_full_base = 6 + 32 + 2 * 6 * 8  # text(6) + audio(16*2=32) + video(96) = 134
    fc1_rows = dm.blocks[0].mlp.fc1.seen_row_counts
    assert any(r < k_vars * s_full_base and r != s_full_base for r in fc1_rows), (
        f"Expected packed active rows in mlp.fc1, observed {fc1_rows}"
    )

    # 2. 1-block transient KV cache MUST NEVER accumulate across blocks!
    assert tel["max_live_kv_blocks"] == 1
    assert tel["live_kv_blocks_after"] == 0
    assert tel["kv_blocks_freed"] == 3 * 3  # 3 lockstep steps * 3 blocks
    assert tel["blocks_restored"] is True

    # 3. Exact 0.0 outside-ROI background drift & exact 0.0 4D stereo audio drift!
    assert tel["outside_bg_max_abs_err"] == 0.0
    assert tel["audio_max_abs_err"] == 0.0

    zb_v, zb_a = b_out["samples"].unbind()
    assert tuple(zb_v.shape) == (1, 4, 2, 12, 16)
    assert tuple(zb_a.shape) == (1, 32, 2, 16)

    outs = [v1, v2, v3, v4]
    for i in range(k_vars):
        zv, za = outs[i]["samples"].unbind()
        assert float((za - zb_a).abs().max().item()) == 0.0
        assert float((zv[:, :, :, 0, 0] - zb_v[:, :, :, 0, 0]).abs().max().item()) == 0.0
        assert float((zv[:, :, :, -1, -1] - zb_v[:, :, :, -1, -1]).abs().max().item()) == 0.0
        assert tel["variation_roi_mean_abs_diff"][i] > 1e-4, "Variation must diverge inside ROI!"
    # Unused variation slots cleanly return Base latent
    for i in range(k_vars, 4):
        assert outs[i] is b_out


def test_exact_zero_cross_variation_bleed_k4() -> None:
    """Perturbing Variation 2's prompt aggressively MUST leave Variations 1, 3, 4 bit-exact 0.0 unchanged!"""
    dm = _ContractMiniMaxH3Model(num_layers=2, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, seed=202)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=2, lh=8, lw=12, aud_len=12, seed=99, prefer_comfy=False)
    sigmas = torch.linspace(1.0, 0.0, steps=4, dtype=torch.float32)
    roi_mask = torch.zeros((8, 12), dtype=torch.float32)
    roi_mask[2:6, 4:8] = 1.0

    pos_base = _make_cond(6, 32, seed=10)
    v1_c = _make_cond(7, 32, seed=11)
    v2_c_a = _make_cond(6, 32, seed=12, scale=1.0)
    v2_c_b = [[v2_c_a[0][0] * -9.0 + 7.5, {}]]  # Massive perturbation ONLY on Variation 2!
    v3_c = _make_cond(8, 32, seed=13)
    v4_c = _make_cond(5, 32, seed=14)

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    res_a = sampler.sample_batch(
        model=mp, positive_base=pos_base, latent_image={"samples": nt}, sigmas=sigmas,
        seed=7, fork_step=1, halo_hops=1, roi_mask=roi_mask,
        positive_var_1=v1_c, positive_var_2=v2_c_a, positive_var_3=v3_c, positive_var_4=v4_c,
    )
    res_b = sampler.sample_batch(
        model=mp, positive_base=pos_base, latent_image={"samples": nt}, sigmas=sigmas,
        seed=7, fork_step=1, halo_hops=1, roi_mask=roi_mask,
        positive_var_1=v1_c, positive_var_2=v2_c_b, positive_var_3=v3_c, positive_var_4=v4_c,
    )

    # Variation 2 MUST strongly change inside ROI (robust across both ComfyUI PackedLayout & pure-CPU _SimpleLayout!)
    v2a_vid = res_a[2]["samples"].unbind()[0]
    v2b_vid = res_b[2]["samples"].unbind()[0]
    assert float((v2b_vid - v2a_vid).abs().max().item()) > 1e-4

    # Base, Var 1, Var 3, Var 4 MUST have EXACT 0.0 cross-variation bleed!
    for idx in (0, 1, 3, 4):
        va_vid, va_aud = res_a[idx]["samples"].unbind()
        vb_vid, vb_aud = res_b[idx]["samples"].unbind()
        assert float((vb_vid - va_vid).abs().max().item()) == 0.0, f"Cross-variation bleed on slot {idx}!"
        assert float((vb_aud - va_aud).abs().max().item()) == 0.0


def test_lambda16_design_b_w_i8_reuse_bit_exact_and_zero_leak() -> None:
    """Real `AlphaV03CrystalLinear` (`Λ16 W4A8`) Design B 1-block `w_i8` reuse:
    `w_i8_reuses > 0`, bit-exact `0.0` vs `reuse_lambda16_w_i8=False`, and `0 B` cache retained after block exit!"""
    # Use 256 hidden dim (1 Λ16 group) so real `AlphaV03CrystalLinear` W4A8 path runs on CPU!
    dm = _ContractMiniMaxH3Model(
        num_layers=1, hidden_size=256, heads=4, head_dim=64, ffn_hidden_size=256,
        latents_dim=4, audio_latents_dim=32, text_dim=256, t_dim=16, use_lambda16=True, seed=329,
    )
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=2, lh=6, lw=8, aud_len=8, seed=329, prefer_comfy=False)
    sigmas = torch.linspace(1.0, 0.0, steps=3, dtype=torch.float32)
    roi_mask = torch.zeros((6, 8), dtype=torch.float32)
    roi_mask[2:4, 2:5] = 1.0

    pos_base = _make_cond(4, 256, seed=1)
    v1_c = _make_cond(5, 256, seed=2, scale=2.0)
    v2_c = _make_cond(4, 256, seed=3, scale=2.0)

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    res_reuse = sampler.sample_batch(
        model=mp, positive_base=pos_base, latent_image={"samples": nt}, sigmas=sigmas,
        seed=123, fork_step=0, halo_hops=0, reuse_lambda16_w_i8=True, roi_mask=roi_mask,
        positive_var_1=v1_c, positive_var_2=v2_c, seam_mode="hard_box_legacy",
    )
    res_noreuse = sampler.sample_batch(
        model=mp, positive_base=pos_base, latent_image={"samples": nt}, sigmas=sigmas,
        seed=123, fork_step=0, halo_hops=0, reuse_lambda16_w_i8=False, roi_mask=roi_mask,
        positive_var_1=v1_c, positive_var_2=v2_c, seam_mode="hard_box_legacy",
    )
    tel_r = json.loads(res_reuse[5])
    tel_nr = json.loads(res_noreuse[5])

    # 2 steps * 1 block * 4 linears (qkv, out, fc1, fc2) = 8 w_i8 reuse hits!
    assert tel_r["w_i8_reuses"] == 8
    assert tel_nr["w_i8_reuses"] == 0

    # Bit-exact 0.0 equivalence between Design B reuse and Design A re-dequant!
    for slot in (0, 1, 2):
        va, aa = res_reuse[slot]["samples"].unbind()
        vb, ab = res_noreuse[slot]["samples"].unbind()
        assert float((va - vb).abs().max().item()) == 0.0
        assert float((aa - ab).abs().max().item()) == 0.0

    # Zero dangling w_i8 cache bytes after exit!
    for blk in dm.blocks:
        for lin in (blk.attn.qkv_proj, blk.attn.out_proj, blk.mlp.fc1, blk.mlp.fc2):
            assert lin._lockstep_w_i8_enabled is False
            assert lin._lockstep_w_i8_cache is None


def test_finally_restores_all_patched_block_forwards_on_exception() -> None:
    """Injecting an exception mid-block MUST still restore every `block.attn.forward` & `block.mlp.forward`!"""
    dm = _ContractMiniMaxH3Model(num_layers=3, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, fail_block_idx=1)
    mp = _ContractModelPatcher(dm)
    orig_attn_fwds = [blk.attn.forward for blk in dm.blocks]
    orig_mlp_fwds = [blk.mlp.forward for blk in dm.blocks]
    orig_blk_fwds = [blk.forward for blk in dm.blocks]

    nt = make_nested_av_latent(lt=2, lh=6, lw=8, aud_len=8, seed=17, prefer_comfy=False)
    sigmas = torch.linspace(1.0, 0.0, steps=3, dtype=torch.float32)
    roi_mask = torch.zeros((6, 8), dtype=torch.float32)
    roi_mask[1:3, 2:4] = 1.0

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    with pytest.raises(RuntimeError, match="injected_mid_block_exception"):
        sampler.sample_batch(
            model=mp,
            positive_base=_make_cond(4, 32, seed=1),
            latent_image={"samples": nt},
            sigmas=sigmas,
            seed=1,
            fork_step=0,
            roi_mask=roi_mask,
            positive_var_1=_make_cond(4, 32, seed=2),
        )

    for bi, blk in enumerate(dm.blocks):
        assert blk.forward == orig_blk_fwds[bi], f"block[{bi}].forward was not restored!"
        assert blk.attn.forward == orig_attn_fwds[bi], f"block[{bi}].attn.forward was not restored!"
        assert blk.mlp.forward == orig_mlp_fwds[bi], f"block[{bi}].mlp.forward was not restored!"


def test_dense_fallback_step_stride_auto_mask_spark_and_cfg() -> None:
    """Verify dense fallback (> 0.60), step_stride=2, auto_mask_box, Spark-25% SDPA, and CFG > 1.0."""
    dm = _ContractMiniMaxH3Model(num_layers=2, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, seed=505)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=2, lh=8, lw=12, aud_len=8, seed=505, prefer_comfy=False)
    sigmas = torch.linspace(1.0, 0.0, steps=6, dtype=torch.float32)  # 5 steps

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    # 1) Dense fallback when full-frame mask (100% > 0.60)
    full_mask = torch.ones((8, 12), dtype=torch.float32)
    res_dense = sampler.sample_batch(
        model=mp, positive_base=_make_cond(5, 32, seed=1), latent_image={"samples": nt},
        sigmas=sigmas, seed=9, fork_step=2, step_stride=1, roi_mask=full_mask,
        positive_var_1=_make_cond(5, 32, seed=2, scale=2.0),
    )
    tel_d = json.loads(res_dense[5])
    assert tel_d["dense_fallback_triggered"] is True
    assert tel_d["dense_variation_calls"] == 3 * 2  # 3 post-fork steps * 2 blocks
    assert tel_d["sparse_roi_calls"] == 0

    # 2) Auto-mask box fallback + step_stride=2 + Spark-25% + CFG=2.0
    res_stride = sampler.sample_batch(
        model=mp, positive_base=_make_cond(5, 32, seed=1), latent_image={"samples": nt},
        sigmas=sigmas, seed=9, fork_step=1, step_stride=2, halo_hops=0,
        use_spark_kv_compress=True, auto_mask_box="0.25,0.25,0.75,0.75",
        roi_mask=None, positive_var_1=_make_cond(6, 32, seed=2, scale=2.0),
        negative=_make_cond(5, 32, seed=3), cfg=2.0, seam_mode="hard_box_legacy",
    )
    tel_s = json.loads(res_stride[5])
    assert tel_s["used_auto_mask_box"] is True
    assert tel_s["strided_skip_steps"] >= 1
    assert tel_s["sparse_roi_calls"] > 0
    assert tel_s["ffn_packed_calls"] > 0
    assert tel_s["outside_bg_max_abs_err"] == 0.0
    assert tel_s["audio_max_abs_err"] == 0.0


def test_diff_branch_phase2_packed_mlp_and_widget_order_preserved() -> None:
    """Verify `h3_diff_branch_alpha.packed_active_token_mlp` exactness & `MAINodes_H3DiffBranchCache` widget stability."""
    mlp = _ContractH3MLP(hidden=32, ffn=64)
    torch.manual_seed(246)
    h_base = torch.randn((100, 32), dtype=torch.float32)
    y_base = mlp(h_base)
    act_idx = torch.arange(10, 30, dtype=torch.long)  # 20% active
    h_var = h_base.clone()
    h_var[act_idx] += 0.5

    stats: Dict[str, Any] = {}
    y_packed, used = diff_branch.packed_active_token_mlp(mlp, h_var, act_idx, y_base=y_base, stats=stats)
    assert used is True
    assert stats["ffn_packed_calls"] == 1
    assert stats["ffn_packed_tokens_saved"] == 80
    # Outside active indices -> exact 0.0 vs y_base; inside active indices -> exact match vs dense mlp(h_var)!
    y_dense = mlp(h_var)
    inact = torch.ones(100, dtype=torch.bool)
    inact[act_idx] = False
    assert float((y_packed[inact] - y_base[inact]).abs().max().item()) == 0.0
    assert torch.allclose(y_packed[act_idx], y_dense[act_idx], atol=1e-6)

    # Dense fallback above 0.60
    big_idx = torch.arange(0, 75, dtype=torch.long)
    _, used_big = diff_branch.packed_active_token_mlp(mlp, h_var, big_idx, y_base=y_base, dense_fallback_threshold=0.60)
    assert used_big is False

    # MAINodes_H3DiffBranchCache INPUT_TYPES exact widget order unchanged!
    it = diff_branch.MAINodes_H3DiffBranchCache.INPUT_TYPES()
    assert list(it["required"].keys()) == [
        "model", "mode", "enabled", "stride", "warmup_steps", "tail_steps",
        "delta_ema", "fork_step", "offload_to_cpu", "total_steps_hint",
    ]
    assert list(it["optional"].keys()) == ["base_cache", "active_mask"]


# =============================================================================
# 2. Penguin Story Web UI + API Workflow Schema, Layout & Hygiene Gate
# =============================================================================

def test_penguin_story_workflows_pretty_layout_registration_and_hygiene() -> None:
    gui_path = REPO_ROOT / "examples" / "h3_penguin_story_fast_variations_batch.json"
    api_path = REPO_ROOT / "examples" / "h3_penguin_story_fast_variations_batch_api.json"
    assert gui_path.is_file(), f"Missing Web UI workflow {gui_path}"
    assert api_path.is_file(), f"Missing API workflow {api_path}"

    # 1. Privacy / hygiene gate: ZERO private paths or private IPs in any new code, test, or workflow JSON!
    for p in (
        gui_path,
        api_path,
        REPO_ROOT / "h3_lockstep_variation_batch.py",
        REPO_ROOT / "h3_diff_branch_alpha.py",
    ):
        txt = p.read_text(encoding="utf-8")
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in txt, f"Forbidden private path {bad!r} in {p.name}"
        assert PRIVATE_IP_RE.search(txt) is None, f"Private IP found in {p.name}"

    gui = json.loads(gui_path.read_text(encoding="utf-8"))
    api = json.loads(api_path.read_text(encoding="utf-8"))

    # 2. API workflow validation: all MAINodes_* registered, valid keys, zero dangling links
    valid_api_ids = set(api.keys())
    found_sampler_api = False
    found_stack_api = False
    for nid, node in api.items():
        ct = node["class_type"]
        inps = node.get("inputs", {})
        if ct == "MAINodes_H3LockstepVariationBatchSampler":
            found_sampler_api = True
            assert inps["fork_step"] == 6
            assert inps["reuse_lambda16_w_i8"] is True
            assert inps["lock_audio_to_base"] is True
        if ct == "MAINodes_H3VariationPromptStack":
            found_stack_api = True
        if ct.startswith("MAINodes_"):
            assert ct in ALL_NODE_MAPPINGS, f"Unregistered node {ct} in {api_path.name}"
            it = ALL_NODE_MAPPINGS[ct].INPUT_TYPES()
            allowed_keys = set((it.get("required") or {}).keys()) | set((it.get("optional") or {}).keys())
            req_keys = set((it.get("required") or {}).keys())
            assert req_keys.issubset(set(inps.keys())), f"{ct} missing required API keys: {req_keys - set(inps.keys())}"
            extra_keys = set(inps.keys()) - allowed_keys
            assert not extra_keys, f"{ct} has unknown API keys: {extra_keys}"
        for k, v in inps.items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in valid_api_ids, f"Dangling API link {nid}.{k} -> {v[0]}"
    assert found_sampler_api and found_stack_api

    # 3. Web UI workflow validation: 4 color-coded groups, >= 2 Note cards, valid links & exact widget counts
    gui_nodes = gui["nodes"]
    gui_by_id = {n["id"]: n for n in gui_nodes}
    assert len(gui["groups"]) == 4
    assert [g["title"] for g in gui["groups"]] == [
        "1. Model & VAEs",
        "2. Base Penguin Story + 3 Variation Prompts",
        "3. ROI Mask & Lockstep Variation Batch",
        "4. Decode & Save 4-Way Penguin Story",
    ]
    assert sum(1 for n in gui_nodes if n["type"] == "Note") >= 3

    for lid, sid, sslot, did, dslot, _lt in gui["links"]:
        assert sid in gui_by_id and did in gui_by_id, f"Dangling Web UI link {lid}"
        assert 0 <= sslot < len(gui_by_id[sid]["outputs"])
        assert 0 <= dslot < len(gui_by_id[did]["inputs"])
        assert lid in gui_by_id[sid]["outputs"][sslot]["links"]
        assert gui_by_id[did]["inputs"][dslot]["link"] == lid

    for n in gui_nodes:
        ct = n["type"]
        if ct.startswith("MAINodes_"):
            assert ct in ALL_NODE_MAPPINGS, f"Unregistered Web UI node {ct}"
            it = ALL_NODE_MAPPINGS[ct].INPUT_TYPES()
            expected_widgets = []
            for sec in ("required", "optional"):
                for k, spec in (it.get(sec) or {}).items():
                    cfg = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if cfg.get("forceInput"):
                        continue
                    if not (isinstance(spec[0], str) and spec[0] in CONNECTION_TYPES):
                        expected_widgets.append(k)
            assert len(n.get("widgets_values", [])) == len(expected_widgets), (
                f"{ct} widget count mismatch: {len(n.get('widgets_values', []))} != {len(expected_widgets)}"
            )

    # 4. Pretty layout gate: 0 node overlaps, >= 40px margins, 0 group overlaps, all nodes inside groups!
    min_margin = 1e9
    for i in range(len(gui_nodes)):
        a = gui_nodes[i]
        ax1, ay1 = a["pos"]
        ax2, ay2 = ax1 + a["size"][0], ay1 + a["size"][1]
        for j in range(i + 1, len(gui_nodes)):
            b = gui_nodes[j]
            bx1, by1 = b["pos"]
            bx2, by2 = bx1 + b["size"][0], by1 + b["size"][1]
            assert not (ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1), (
                f"UI node overlap: {a['id']} ({a['title']}) vs {b['id']} ({b['title']})"
            )
            dx = max(0, max(bx1 - ax2, ax1 - bx2))
            dy = max(0, max(by1 - ay2, ay1 - by2))
            min_margin = min(min_margin, max(dx, dy))
    assert min_margin >= 40, f"Minimum spacing margin too tight: {min_margin}px < 40px"

    groups = gui["groups"]
    for i in range(len(groups)):
        gx1, gy1, gw1, gh1 = groups[i]["bounding"]
        for j in range(i + 1, len(groups)):
            gx2, gy2, gw2, gh2 = groups[j]["bounding"]
            assert not (gx1 < gx2 + gw2 and gx1 + gw1 > gx2 and gy1 < gy2 + gh2 and gy1 + gh1 > gy2), (
                f"Group overlap: {groups[i]['title']} vs {groups[j]['title']}"
            )
    for n in gui_nodes:
        nx1, ny1 = n["pos"]
        nx2, ny2 = nx1 + n["size"][0], ny1 + n["size"][1]
        assert any(
            gx <= nx1 and gy + 45 <= ny1 and nx2 <= gx + gw and ny2 <= gy + gh
            for gx, gy, gw, gh in (g["bounding"] for g in groups)
        ), f"Node {n['id']} ({n['title']}) is not cleanly contained inside any group box"


# =============================================================================
# 3. Schedule-Invariant Fork Resolution & Multi-Integrator (`heun_2nd_order` / `lcm_ancestral`)
# =============================================================================

def _shifted_sigmas(n_steps: int, shift: float) -> torch.Tensor:
    t = torch.linspace(1.0, 0.0, steps=n_steps + 1, dtype=torch.float32)
    if shift == 1.0:
        return t
    out = (shift * t) / (1.0 + (shift - 1.0) * t)
    out[-1] = 0.0
    return out


def test_resolve_lockstep_fork_step_across_4_8_20_50_and_shifted_schedules() -> None:
    """`sigma_auto` must select valid `[1, N-2]` fork steps across 4-step AnyFlow, 8-step Pika
    (`shift=3.0`/`12.0`), 20-step Base H3, and 50-step cinema schedules, with safe `N <= 1` handling."""
    schedules = [
        ("anyflow_4", torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0], dtype=torch.float32)),
        ("pika_8_shift3", _shifted_sigmas(8, shift=3.0)),
        ("pika_8_shift12", _shifted_sigmas(8, shift=12.0)),
        ("base_h3_20_linear", _shifted_sigmas(20, shift=1.0)),
        ("base_h3_20_shift12", _shifted_sigmas(20, shift=12.0)),
        ("cinema_50_shift12", _shifted_sigmas(50, shift=12.0)),
    ]
    for name, sigs in schedules:
        n_steps = int(sigs.shape[0]) - 1
        eff, meta = lockstep.resolve_lockstep_fork_step(
            sigs, fork_step=6, fork_schedule_mode="sigma_auto", fork_sigma=0.88, fork_fraction=0.25
        )
        assert 1 <= eff <= max(1, n_steps - 2), f"{name}: eff={eff} out of [1, {n_steps - 2}]"
        assert meta["fork_schedule_mode"] == "sigma_auto"
        assert meta["fork_step_effective"] == eff
        assert meta["fork_step_requested"] == 6
        assert meta["fork_sigma_effective"] <= 0.88 + 1e-6 or meta["fork_step_clamped"] is True
        assert len(meta["schedule_sigmas_preview"]) >= 4
        assert meta["schedule_sigmas_preview"][-1] == 0.0

        # step_fraction also stays cleanly inside [1, N-2]
        eff_frac, meta_frac = lockstep.resolve_lockstep_fork_step(
            sigs, fork_step=6, fork_schedule_mode="step_fraction", fork_sigma=0.88, fork_fraction=0.25
        )
        assert 1 <= eff_frac <= max(1, n_steps - 2), f"{name}: frac eff={eff_frac}"
        assert meta_frac["fork_schedule_mode"] == "step_fraction"

    # 1-step and 0-step schedules must never divide-by-zero and must return 0 with clamped=True
    for short_sigs in (torch.tensor([1.0, 0.0]), torch.tensor([0.0])):
        eff_s, meta_s = lockstep.resolve_lockstep_fork_step(
            short_sigs, fork_step=6, fork_schedule_mode="sigma_auto", fork_sigma=0.88, fork_fraction=0.25
        )
        assert eff_s == 0
        assert meta_s["fork_step_clamped"] is True

    # Verify INPUT_TYPES tail-append contract (required unchanged, optional tail has ONLY the 3 clean seam dials!)
    it = lockstep.MAINodes_H3LockstepVariationBatchSampler.INPUT_TYPES()
    opt_keys = list(it["optional"].keys())
    assert opt_keys == [
        "roi_mask",
        "variation_stack",
        "positive_var_1",
        "positive_var_2",
        "positive_var_3",
        "positive_var_4",
        "negative",
        "cfg",
        "fork_schedule_mode",
        "fork_sigma",
        "fork_fraction",
        "sampler_step_mode",
        "seam_mode",
        "boundary_context_tokens",
        "feather_cells",
    ]
    for removed in (
        "roi_feather_cells",
        "elastic_auto_grow",
        "elastic_max_active_frac",
        "elastic_edge_threshold",
        "scout_sensitivity",
        "scout_margin_cells",
        "max_envelope_fraction",
        "rewind_max_count",
    ):
        assert removed not in opt_keys, f"Removed noisy knob {removed!r} must not appear in INPUT_TYPES!"
    assert it["optional"]["seam_mode"][0] == ["auto_clean", "auto_fast", "soft_feather", "strict_box"]
    assert it["optional"]["seam_mode"][1]["default"] == "auto_clean"
    assert it["optional"]["boundary_context_tokens"][1]["default"] == 1
    assert it["optional"]["feather_cells"][1]["default"] == 0.0
    assert it["required"]["dense_fallback_threshold"][1]["default"] == 0.78


@pytest.mark.parametrize("n_steps", [4, 6])
def test_step_index_auto_clamp_on_short_schedules_prevents_identical_copies(n_steps: int) -> None:
    """Leaving `fork_step=6` on a 4-step or 6-step Turbo/Pika schedule MUST auto-clamp safely
    (`fork_step_clamped=True`, `lockstep_steps >= 2`, `var0_diff > 0`) instead of returning 4 copies!"""
    dm = _ContractMiniMaxH3Model(num_layers=2, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, seed=404)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=2, lh=8, lw=12, aud_len=8, seed=404, prefer_comfy=False)
    sigmas = _shifted_sigmas(n_steps, shift=3.0)
    roi_mask = torch.zeros((8, 12), dtype=torch.float32)
    roi_mask[2:6, 4:8] = 1.0

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    b_out, v1, _v2, _v3, _v4, tel_s = sampler.sample_batch(
        model=mp,
        positive_base=_make_cond(5, 32, seed=1),
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=77,
        fork_step=6,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=_make_cond(6, 32, seed=2, scale=2.5),
        fork_schedule_mode="step_index",
    )
    tel = json.loads(tel_s)
    assert tel["fork_schedule_mode"] == "step_index"
    assert tel["fork_step_requested"] == 6
    assert tel["fork_step_effective"] == max(1, n_steps - 2)
    assert tel["fork_step_clamped"] is True
    assert tel["lockstep_steps"] >= 2
    assert tel["variation_roi_mean_abs_diff"][0] > 2e-5
    assert tel["outside_bg_max_abs_err"] == 0.0
    assert tel["audio_max_abs_err"] == 0.0
    assert tel["max_live_kv_blocks"] == 1
    assert tel["blocks_restored"] is True
    assert v1 is not b_out


@pytest.mark.parametrize("sampler_step_mode", ["heun_2nd_order", "lcm_ancestral"])
def test_heun_and_lcm_ancestral_end_to_end_nested_av_exact_locks(sampler_step_mode: str) -> None:
    """Both `heun_2nd_order` and `lcm_ancestral` must run end-to-end on real `NestedTensor` AV latents
    with `outside_bg_max_abs_err == 0.0`, `audio_max_abs_err == 0.0`, `max_live_kv_blocks == 1`,
    and `blocks_restored == True`."""
    dm = _ContractMiniMaxH3Model(num_layers=2, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, seed=606)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=2, lh=8, lw=12, aud_len=8, seed=606, prefer_comfy=False)
    sigmas = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0], dtype=torch.float32)  # 4-step AnyFlow schedule
    roi_mask = torch.zeros((8, 12), dtype=torch.float32)
    roi_mask[2:6, 4:8] = 1.0

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    b_out, v1, v2, _v3, _v4, tel_s = sampler.sample_batch(
        model=mp,
        positive_base=_make_cond(5, 32, seed=10),
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=909,
        fork_step=6,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=_make_cond(6, 32, seed=20, scale=2.5),
        positive_var_2=_make_cond(7, 32, seed=30, scale=2.5),
        fork_schedule_mode="sigma_auto",
        fork_sigma=0.88,
        sampler_step_mode=sampler_step_mode,
        roi_feather_cells=1.5,
        seam_mode="smooth_feather_only",
    )
    tel = json.loads(tel_s)

    assert tel["sampler_step_mode"] == sampler_step_mode
    assert tel["fork_schedule_mode"] == "sigma_auto"
    assert tel["fork_step_effective"] == 1
    assert tel["fork_sigma_effective"] == pytest.approx(0.75, abs=1e-5)
    assert tel["lockstep_steps"] == 3
    assert tel["outside_bg_max_abs_err"] == 0.0
    assert tel["audio_max_abs_err"] == 0.0
    assert tel["max_live_kv_blocks"] == 1
    assert tel["live_kv_blocks_after"] == 0
    assert tel["blocks_restored"] is True
    assert tel["variation_roi_mean_abs_diff"][0] > 2e-5
    assert tel["variation_roi_mean_abs_diff"][1] > 2e-5
    assert tel["schedule_sigmas_preview"] == [1.0, 0.75, 0.5, 0.25, 0.0]

    for out in (b_out, v1, v2):
        vid, aud = out["samples"].unbind()
        assert torch.isfinite(vid).all()
        assert torch.isfinite(aud).all()


def test_shift_invariant_sigma_auto_pika8_and_base20_shift12() -> None:
    """With `shift=12.0` unshifting, `fork_sigma=0.88` must pick `step 1` on Pika 8-step `shift=12.0`
    AND `step 3..4` on 20-step `shift=12.0`, emitting `schedule_shift_detected` & `fork_unshifted_t_effective`."""
    pika_8_shift12 = torch.tensor([1.0, 0.9797, 0.9480, 0.8923, 0.8000, 0.6667, 0.4800, 0.2400, 0.0], dtype=torch.float32)
    eff_p8, meta_p8 = lockstep.resolve_lockstep_fork_step(
        pika_8_shift12, fork_step=6, fork_schedule_mode="sigma_auto", fork_sigma=0.88, shift=12.0
    )
    assert eff_p8 == 1, f"Expected step 1 on Pika 8-step shift=12, got {eff_p8} ({meta_p8})"
    assert meta_p8["schedule_shift_detected"] == 12.0
    assert 0.78 <= meta_p8["fork_unshifted_t_effective"] <= 0.82

    base_20_shift12 = _shifted_sigmas(20, shift=12.0)
    eff_b20, meta_b20 = lockstep.resolve_lockstep_fork_step(
        base_20_shift12, fork_step=6, fork_schedule_mode="sigma_auto", fork_sigma=0.88, shift=12.0
    )
    assert eff_b20 in (3, 4), f"Expected step 3..4 on 20-step shift=12, got {eff_b20} ({meta_b20})"
    assert meta_b20["schedule_shift_detected"] == 12.0
    assert meta_b20["fork_unshifted_t_effective"] <= 0.88


def test_elastic_auto_grow_directional_protrusion_and_roi_feather_cells() -> None:
    """Verify:
    1) `elastic_auto_grow_step` expands ONLY hot right-edge cells while keeping left/top/bottom tight
       and strictly respecting `elastic_max_active_frac`.
    2) `roi_feather_cells=1.5` produces a smooth rim with exact `0.0` outer background lock.
    3) End-to-end `sample_batch` with `elastic_auto_grow=True` and `roi_feather_cells=1.5` preserves
       exact `0.0` outside-rim drift and audio lock and logs all telemetry fields."""
    # 1. Directional right-edge protrusion on 2x10x14 grid
    m_core = torch.zeros((1, 1, 2, 10, 14), dtype=torch.float32)
    m_core[:, :, :, 3:7, 4:8] = 1.0  # core: y=3..6, x=4..7
    dv = torch.zeros((1, 4, 2, 10, 14), dtype=torch.float32)
    dv[:, :, :, 4:6, 7] = 5.0   # hot protrusion ONLY at middle of right inner rim (y=4..5, x=7)!
    dv[:, :, :, 3:7, 4:7] = 0.2  # quiet left/top/bottom interior

    m_grown, n_added, newly_added = lockstep.elastic_auto_grow_step(
        m_core, dv, edge_threshold=0.30, max_active_frac=0.45
    )
    assert n_added > 0
    # Right edge (x=8, y=4..5) MUST expand
    assert bool(newly_added[:, 4:6, 8].all().item())
    # Left (x=3), top (y=2), and bottom (y=7) MUST stay completely tight (0 cells grown)!
    assert not bool(newly_added[:, :, 3].any().item())
    assert not bool(newly_added[:, 2, :].any().item())
    assert not bool(newly_added[:, 7, :].any().item())
    assert float((m_grown > 0.0).float().mean().item()) <= 0.45

    # 2. Feathered rim: core=1.0, immediate 1-cell rim in (0, 1), far outer corners exact 0.0
    m_feath = lockstep.compute_feathered_roi_mask_5d(m_core, feather_cells=1.5)
    assert float(m_feath[0, 0, 0, 4, 5].item()) == 1.0
    assert 0.0 < float(m_feath[0, 0, 0, 4, 8].item()) < 1.0
    assert float(m_feath[0, 0, 0, 0, 0].item()) == 0.0
    assert float(m_feath[0, 0, 0, -1, -1].item()) == 0.0

    # 3. End-to-end sample_batch backward compatibility: elastic_auto_grow=True routes cleanly to
    #    First-Principles `smart_scout_feather` with ZERO late-step mask mutations!
    dm = _ContractMiniMaxH3Model(num_layers=2, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, seed=707)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=2, lh=10, lw=14, aud_len=8, seed=707, prefer_comfy=False)
    sigmas = _shifted_sigmas(4, shift=12.0)
    roi_mask = torch.zeros((10, 14), dtype=torch.float32)
    roi_mask[3:7, 4:8] = 1.0

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()
    b_out, v1, _v2, _v3, _v4, tel_s = sampler.sample_batch(
        model=mp,
        positive_base=_make_cond(5, 32, seed=1),
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=707,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=_make_cond(6, 32, seed=2, scale=3.0),
        fork_schedule_mode="sigma_auto",
        fork_sigma=0.88,
        roi_feather_cells=1.5,
        elastic_auto_grow=True,
        elastic_max_active_frac=0.45,
        elastic_edge_threshold=0.25,
        seam_mode="hard_box_legacy",  # Legacy elastic_auto_grow=True MUST override cleanly to smart_scout_feather!
    )
    tel = json.loads(tel_s)
    assert tel["schedule_shift_detected"] == 12.0
    assert tel["seam_mode"] == "auto_fast"
    assert tel["elastic_auto_grow"] is True
    assert tel["elastic_auto_grow_routed_to_scout"] is True
    assert tel["scout_step_ran"] is True
    assert tel["late_step_mask_mutations"] == 0
    assert tel["active_support_fraction"] <= 0.45 + 1e-6
    assert tel["feather_cells"] == 1.5
    assert tel["roi_feather_cells"] == 1.5
    assert tel["outside_bg_max_abs_err"] == 0.0
    assert tel["audio_max_abs_err"] == 0.0
    assert tel["max_live_kv_blocks"] == 1
    assert tel["blocks_restored"] is True

    # Far outer corners remain bit-exact 0.0 vs Base
    zb_v, zb_a = b_out["samples"].unbind()
    zv1, za1 = v1["samples"].unbind()
    assert float((zv1[:, :, :, 0, 0] - zb_v[:, :, :, 0, 0]).abs().max().item()) == 0.0
    assert float((zv1[:, :, :, -1, -1] - zb_v[:, :, :, -1, -1]).abs().max().item()) == 0.0
    assert float((za1 - zb_a).abs().max().item()) == 0.0


# =============================================================================
# 4. First-Principles Seam-Free Lockstep Real-Contract CPU Fixtures (< 2 s)
# =============================================================================

class _SyntheticProtrusionAndBgBlobH3Model(_ContractMiniMaxH3Model):
    """Real-contract H3 DiT fixture that injects a deterministic prompt-induced velocity divergence:
    - Strong protruding wizard-hat & outstretched-flipper attached directly to the user ROI;
    - Equally strong disconnected far-field mountain/sky hallucination far from the user ROI.
    Used to verify end-to-end Pre-Divergence Velocity Scout + 3D ROI-Connected Geodesic Filtering +
    C1 Raised-Cosine EDT Velocity Blending + Zero Late-Step Mask Mutation on real NestedTensor AV latents!"""

    def __init__(
        self,
        *,
        protrusion_mask_hw: torch.Tensor,
        disconnected_blob_hw: torch.Tensor,
        var_signal_ctx_len: int = 7,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._protrusion_mask_hw = protrusion_mask_hw.to(dtype=torch.float32)
        self._disconnected_blob_hw = disconnected_blob_hw.to(dtype=torch.float32)
        self._var_signal_ctx_len = int(var_signal_ctx_len)
        self._last_ctx_len = 0

    def _embed_and_pack(self, video_x, audio_x, context, layout, payload, transformer_options):
        self._last_ctx_len = int(context.shape[1])
        h = super()._embed_and_pack(video_x, audio_x, context, layout, payload, transformer_options)
        if self._last_ctx_len == self._var_signal_ctx_len:
            va, vb, _ = next(s for s in layout.segments if s[2] == "video")
            lt = int(video_x.shape[2])
            hp = int(video_x.shape[3]) // int(self.patch_size[1])
            wp = int(video_x.shape[4]) // int(self.patch_size[2])
            # Downsample spatial regions to patch grid and inject cleanly into video embeddings
            prot_p = F.max_pool2d(self._protrusion_mask_hw.view(1, 1, *self._protrusion_mask_hw.shape), 2, 2).view(hp, wp)
            blob_p = F.max_pool2d(self._disconnected_blob_hw.view(1, 1, *self._disconnected_blob_hw.shape), 2, 2).view(hp, wp)
            inj = (prot_p + blob_p).clamp(max=1.0).unsqueeze(0).expand(lt, hp, wp).reshape(-1, 1).to(device=h.device, dtype=h.dtype)
            # Only perturb video rows inside the protrusion + disconnected blob!
            h = h.clone()
            h[va:vb] = h[va:vb] + 12.0 * inj
        return h


def test_compute_feathered_roi_mask_5d_exact_edt_equivalence_and_c1_gradient() -> None:
    """Boundary-accelerated EDT must match brute-force full-grid EDT to < 1e-6 on concave/multi-frame masks
    and produce strictly bounded C1 raised-cosine gradient (`max_alpha_grad <= pi / (2*R) + 0.05`)."""
    m = torch.zeros((1, 1, 2, 24, 32), dtype=torch.float32)
    # Concave L-shape on frame 0 + box on frame 1
    m[0, 0, 0, 8:16, 10:14] = 1.0
    m[0, 0, 0, 12:16, 10:20] = 1.0
    m[0, 0, 1, 6:14, 14:22] = 1.0

    r_f = 5.0
    fast_alpha = lockstep.compute_feathered_roi_mask_5d(m, r_f)

    # Brute-force reference EDT
    yy, xx = torch.meshgrid(torch.arange(24, dtype=torch.float32), torch.arange(32, dtype=torch.float32), indexing="ij")
    grid_xy = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)
    ref_alpha = m.clone()
    for ti in range(2):
        core_xy = torch.nonzero(m[0, 0, ti] > 0.0, as_tuple=False).to(dtype=torch.float32)
        d = torch.cdist(grid_xy, core_xy, p=2.0).min(dim=1).values.reshape(24, 32)
        rim = 0.5 * (1.0 + torch.cos(math.pi * (d / r_f).clamp(0.0, 1.0)))
        rim = torch.where(d >= r_f, torch.zeros_like(rim), rim)
        ref_alpha[0, 0, ti] = torch.maximum(m[0, 0, ti], rim)

    assert float((fast_alpha - ref_alpha).abs().max().item()) < 1e-6
    grad = lockstep.compute_alpha_max_grad(fast_alpha)
    assert 0.0 < grad <= (math.pi / (2.0 * r_f)) + 0.02
    assert float(fast_alpha[0, 0, 0, 0, 0].item()) == 0.0
    assert float(fast_alpha[0, 0, 0, -1, -1].item()) == 0.0


def test_smart_scout_captures_protruding_appendage_and_rejects_disconnected_blob() -> None:
    """Unit-level first-principles check on `build_scouted_seam_free_alpha_5d`:
    1) Connected wizard hat & outstretched flipper ARE captured in sealed core;
    2) Disconnected far-field mountain/sky blobs ARE rejected (`alpha == 0.0`, counted in telemetry);
    3) Transition band `α` has smooth C1 raised-cosine gradient (no binary 1.0 step cliff);
    4) Temporal continuity closes a 1-frame blink without bleeding into outer background."""
    t_len, h_lat, w_lat = 3, 24, 32
    user_roi = torch.zeros((1, 1, t_len, h_lat, w_lat), dtype=torch.float32)
    user_roi[:, :, :, 9:16, 12:19] = 1.0  # Penguin torso box

    dv = torch.zeros((1, 4, t_len, h_lat, w_lat), dtype=torch.float32)
    dv[:, :, :, 9:16, 12:19] = 2.0        # Inside torso
    dv[:, :, :, 5:9, 14:17] = 4.0         # Protruding wizard hat attached above head!
    dv[:, :, 0, 11:14, 19:23] = 4.0       # Flapping flipper on frame 0...
    dv[:, :, 2, 11:14, 19:23] = 4.0       # ...and frame 2 (1-frame blink on frame 1 -> temporal closing fills!)
    dv[:, :, :, 0:3, 0:3] = 6.0           # Disconnected mountain/sky blob (top-left)
    dv[:, :, :, 21:24, 29:32] = 6.0       # Disconnected cloud/background blob (bottom-right)

    core_5d, alpha_5d, info = lockstep.build_scouted_seam_free_alpha_5d(
        user_roi,
        dv,
        scout_sensitivity=0.50,
        margin_cells=1,
        feather_cells=4.0,
        max_envelope_fraction=0.60,
    )

    # 1. Protruding hat & flipper captured cleanly!
    assert bool((core_5d[0, 0, :, 5:9, 14:17] == 1.0).all().item())
    assert bool((core_5d[0, 0, 0, 11:14, 19:23] == 1.0).all().item())
    assert bool((core_5d[0, 0, 1, 11:14, 19:23] == 1.0).all().item()), "Temporal continuity must bridge 1-frame blink!"
    assert bool((core_5d[0, 0, 2, 11:14, 19:23] == 1.0).all().item())

    # 2. Disconnected far-field blobs strictly rejected -> exact 0.0!
    assert float(alpha_5d[0, 0, :, 0:3, 0:3].abs().max().item()) == 0.0
    assert float(alpha_5d[0, 0, :, 21:24, 29:32].abs().max().item()) == 0.0
    assert info["scout_rejected_disconnected_cells"] >= 3 * (9 + 9)
    assert info["scout_added_cells"] > 0

    # 3. C1 smooth feather gradient (strictly bounded, NOT binary 1.0 cliff!)
    assert 0.0 < info["max_alpha_grad"] <= (math.pi / (2.0 * 4.0)) + 0.05
    assert info["feather_fraction"] > 0.0
    assert info["active_support_fraction"] <= 0.60 + 1e-6


def test_smart_scout_enforces_max_envelope_fraction_under_global_divergence() -> None:
    """Even when a noisy prompt creates connected hot divergence across the entire frame,
    `max_envelope_fraction` MUST cap total active support (core + feather) so it NEVER silently
    degrades into full-frame dense batching!"""
    user_roi = torch.zeros((1, 1, 2, 24, 32), dtype=torch.float32)
    user_roi[:, :, :, 10:14, 14:18] = 1.0
    # Ramp of connected divergence radiating across the entire 24x32 frame
    yy, xx = torch.meshgrid(torch.arange(24, dtype=torch.float32), torch.arange(32, dtype=torch.float32), indexing="ij")
    dist = torch.sqrt((yy - 12.0) ** 2 + (xx - 16.0) ** 2)
    dv = (10.0 - 0.25 * dist).clamp(min=0.5).view(1, 1, 1, 24, 32).expand(1, 4, 2, 24, 32).clone()

    core_5d, alpha_5d, info = lockstep.build_scouted_seam_free_alpha_5d(
        user_roi,
        dv,
        scout_sensitivity=0.80,
        margin_cells=2,
        feather_cells=4.0,
        max_envelope_fraction=0.50,
    )
    assert info["active_support_fraction"] <= 0.50 + 1e-6
    assert info["core_fraction"] < info["active_support_fraction"]
    assert 0.0 < info["max_alpha_grad"] <= (math.pi / (2.0 * 4.0)) + 0.05
    assert float(alpha_5d[0, 0, :, 0, 0].max().item()) == 0.0
    assert float(alpha_5d[0, 0, :, -1, -1].max().item()) == 0.0
    # User ROI itself is NEVER shrunk
    assert bool((core_5d[0, 0, :, 10:14, 14:18] == 1.0).all().item())


def test_seam_free_end_to_end_velocity_blend_zero_late_mutation_and_modes() -> None:
    """Real-contract end-to-end CPU fixture on NestedTensor AV latents verifying ALL three `seam_mode`s:
    1) `smart_scout_feather` (DEFAULT): captures connected protruding appendage at `k = fork_step`,
       rejects disconnected far-field mountain blob (exact `0.000000` diff!), seals α before `fork_step+1`
       with ZERO late-step mask mutation (verified via telemetry AND SpyLinear row counts across steps!),
       and produces smooth C1 velocity-blended transition with exact `0.000000` outside `α == 0`;
    2) `smooth_feather_only`: zero scout expansion, smooth C1 velocity blend, exact `0.000000` outer bg;
    3) `hard_box_legacy`: exact legacy binary ROI (`max_alpha_grad == 1.0`, `feather_fraction == 0.0`)."""
    lt, lh, lw = 2, 24, 32
    roi_mask = torch.zeros((lh, lw), dtype=torch.float32)
    roi_mask[10:16, 12:18] = 1.0  # 6x6 torso box (~4.7% of 24x32)

    # Protruding wizard hat + flipper directly touching roi_mask
    protrusion_hw = torch.zeros((lh, lw), dtype=torch.float32)
    protrusion_hw[6:10, 14:18] = 1.0   # Wizard hat directly above torso
    protrusion_hw[12:16, 18:22] = 1.0  # Outstretched flipper right of torso

    # Disconnected far-field mountain blob (top-left corner, 6+ cells away from ROI!)
    blob_hw = torch.zeros((lh, lw), dtype=torch.float32)
    blob_hw[0:4, 0:4] = 1.0

    dm = _SyntheticProtrusionAndBgBlobH3Model(
        protrusion_mask_hw=protrusion_hw,
        disconnected_blob_hw=blob_hw,
        var_signal_ctx_len=7,
        num_layers=2,
        hidden_size=32,
        heads=4,
        head_dim=8,
        ffn_hidden_size=64,
        seed=901,
    )
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=lt, lh=lh, lw=lw, aud_len=8, seed=901, prefer_comfy=False)
    sigmas = _shifted_sigmas(5, shift=12.0)  # 5 steps -> fork at step 1 -> 4 lockstep steps (1 scout + 3 sealed!)
    pos_base = _make_cond(5, 32, seed=10, scale=1.0)
    pos_var = _make_cond(7, 32, seed=20, scale=2.5)  # ctx_len=7 triggers protrusion + disconnected blob!

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()

    # ------------------------------------------------------------------
    # Mode 1: `smart_scout_feather` (DEFAULT)
    # ------------------------------------------------------------------
    dm.blocks[0].mlp.fc1.seen_row_counts.clear()
    b_smart, v_smart, _v2, _v3, _v4, tel_smart_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=0,
        dense_fallback_threshold=0.60,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=3.0,
        seam_mode="smart_scout_feather",
        scout_sensitivity=0.50,
        scout_margin_cells=1,
        max_envelope_fraction=0.60,
    )
    tel_smart = json.loads(tel_smart_s)

    assert tel_smart["seam_mode"] == "auto_fast"
    assert tel_smart["scout_step_ran"] is True
    assert tel_smart["mask_sealed_at_step"] == 1
    assert tel_smart["late_step_mask_mutations"] == 0
    assert tel_smart["scout_added_cells"] > 0
    assert tel_smart["scout_rejected_disconnected_cells"] > 0
    assert tel_smart["feather_fraction"] > 0.0
    assert tel_smart["active_support_fraction"] <= 0.60 + 1e-6
    assert 0.0 < tel_smart["max_alpha_grad"] < 0.60
    assert tel_smart["outside_bg_max_abs_err"] == 0.0
    assert tel_smart["audio_max_abs_err"] == 0.0
    assert tel_smart["max_live_kv_blocks"] == 1
    assert tel_smart["blocks_restored"] is True
    # Sealed post-fork steps (k=2,3,4) MUST run sparse packed FFN with IDENTICAL active row counts (zero late mutation!)
    assert tel_smart["sparse_roi_calls"] == 3 * 2  # 3 sealed steps * 2 blocks
    assert tel_smart["ffn_packed_calls"] == 3 * 2
    s_full_base = 5 + 16 + lt * (lh // 2) * (lw // 2)  # text(5) + audio(16) + video(384) = 405
    s_full_var = 7 + 16 + lt * (lh // 2) * (lw // 2)   # 407
    packed_rows = [r for r in dm.blocks[0].mlp.fc1.seen_row_counts if r not in (s_full_base, s_full_var)]
    assert len(packed_rows) == 3, f"Expected 3 post-scout packed FFN calls, got {packed_rows}"
    assert len(set(packed_rows)) == 1, f"Active token count mutated after fork_step! Observed {packed_rows}"

    zb_v, zb_a = b_smart["samples"].unbind()
    zv_v, zv_a = v_smart["samples"].unbind()
    diff_smart = (zv_v - zb_v).abs()
    # Disconnected far-field mountain blob MUST remain bit-exact 0.000000!
    assert float(diff_smart[:, :, :, 0:4, 0:4].max().item()) == 0.0
    # Outer bottom-right background MUST remain bit-exact 0.000000!
    assert float(diff_smart[:, :, :, -2:, -2:].max().item()) == 0.0
    # Stereo audio MUST remain bit-exact 0.000000!
    assert float((zv_a - zb_a).abs().max().item()) == 0.0
    # Protruding wizard hat & outstretched flipper MUST diverge strongly from Base!
    assert float(diff_smart[:, :, :, 6:10, 14:18].mean().item()) > 1e-3
    assert float(diff_smart[:, :, :, 12:16, 18:22].mean().item()) > 1e-3

    # ------------------------------------------------------------------
    # Mode 2: `smooth_feather_only`
    # ------------------------------------------------------------------
    b_f, v_f, _, _, _, tel_f_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=0,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=4.0,
        seam_mode="smooth_feather_only",
    )
    tel_f = json.loads(tel_f_s)
    assert tel_f["seam_mode"] == "smooth_feather_only"
    assert tel_f["scout_step_ran"] is False
    assert tel_f["scout_added_cells"] == 0
    assert tel_f["feather_fraction"] > 0.0
    assert 0.0 < tel_f["max_alpha_grad"] <= (math.pi / (2.0 * 4.0)) + 0.05
    assert tel_f["outside_bg_max_abs_err"] == 0.0
    assert tel_f["audio_max_abs_err"] == 0.0
    assert tel_f["late_step_mask_mutations"] == 0
    # Smooth decay across the feather rim (x=17 is core edge, x=18..20 is feather band, x=23 is outer bg=0.0)
    diff_f = (v_f["samples"].unbind()[0] - b_f["samples"].unbind()[0]).abs().mean(dim=(0, 1, 2))
    assert float(diff_f[13, 18].item()) > 0.0
    assert float(diff_f[13, 20].item()) < float(diff_f[13, 18].item())
    assert float(diff_f[13, 23].item()) == 0.0

    # ------------------------------------------------------------------
    # Mode 3: `hard_box_legacy`
    # ------------------------------------------------------------------
    b_leg, v_leg, _, _, _, tel_leg_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=0,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=5.0,  # Ignored in hard_box_legacy!
        seam_mode="hard_box_legacy",
    )
    tel_leg = json.loads(tel_leg_s)
    assert tel_leg["seam_mode"] == "strict_box"
    assert tel_leg["roi_feather_cells"] == 0.0
    assert tel_leg["feather_fraction"] == 0.0
    assert tel_leg["max_alpha_grad"] == 1.0
    assert tel_leg["scout_added_cells"] == 0
    assert tel_leg["outside_bg_max_abs_err"] == 0.0
    assert tel_leg["audio_max_abs_err"] == 0.0
    # In legacy binary mode, wizard hat outside box is scissor-clipped to 0.0!
    diff_leg = (v_leg["samples"].unbind()[0] - b_leg["samples"].unbind()[0]).abs()
    assert float(diff_leg[:, :, :, 6:10, 14:18].max().item()) == 0.0


def test_smart_scout_morphological_opening_snaps_1cell_bridge_preserves_solid_appendage() -> None:
    """2D 3x3 morphological opening before 3D geodesic reconstruction MUST:
    1) Snap a thin 1-cell noise tendril bridging the subject ROI to a distant snow-ridge speck
       so the distant speck is NOT absorbed (`alpha == 0.0` on the distant speck);
    2) Preserve a solid 3x3+ protruding wizard hat & flipper 100% intact in `core_5d`."""
    t_len, h_lat, w_lat = 2, 24, 36
    user_roi = torch.zeros((1, 1, t_len, h_lat, w_lat), dtype=torch.float32)
    user_roi[:, :, :, 9:16, 16:23] = 1.0  # 7x7 penguin torso box

    dv = torch.zeros((1, 4, t_len, h_lat, w_lat), dtype=torch.float32)
    dv[:, :, :, 9:16, 16:23] = 2.0        # Inside torso
    # Solid 3x3+ protruding wizard hat directly above torso
    dv[:, :, :, 5:9, 18:21] = 4.5         # 4x3 solid wizard hat
    # Solid 3x3+ protruding right flipper
    dv[:, :, :, 11:14, 23:27] = 4.5       # 3x4 solid flipper
    # Thin 1-cell horizontal noise tendril on the left bridging torso (x=16) -> distant 3x3 speck (x=5..7)
    dv[:, :, :, 12, 8:16] = 5.0           # 1-cell-high hairline bridge!
    dv[:, :, :, 11:14, 5:8] = 6.0         # Distant 3x3 snow-ridge speck!

    core_5d, alpha_5d, info = lockstep.build_scouted_seam_free_alpha_5d(
        user_roi,
        dv,
        scout_sensitivity=0.45,
        margin_cells=1,
        feather_cells=4.0,
        max_envelope_fraction=0.55,
    )

    # 1. Solid 3x3+ wizard hat and right flipper MUST be 100% preserved in core!
    assert bool((core_5d[0, 0, :, 5:9, 18:21] == 1.0).all().item()), "Solid 4x3 wizard hat was clipped!"
    assert bool((core_5d[0, 0, :, 11:14, 23:27] == 1.0).all().item()), "Solid 3x4 flipper was clipped!"

    # 2. 1-cell hairline bridge snapped -> distant 3x3 snow-ridge speck MUST NOT be absorbed!
    assert float(core_5d[0, 0, :, 11:14, 5:8].max().item()) == 0.0, "Distant speck leaked through 1-cell bridge!"
    assert float(alpha_5d[0, 0, :, 11:14, 5:8].max().item()) == 0.0, "Distant speck got nonzero alpha!"
    assert info["scout_rejected_disconnected_cells"] >= t_len * 9


def test_feathered_seam_modes_no_halo_double_padding_and_78_dense_fallback() -> None:
    """Verify the 3-part sparse-speed polish end-to-end:
    1) Clean defaults on `MAINodes_H3LockstepVariationBatchSampler`:
       `dense_fallback_threshold=0.78`, `roi_feather_cells=4.0`, `scout_margin_cells=1`,
       `scout_sensitivity=0.45`, `max_envelope_fraction=0.55`.
    2) When `roi_feather_cells >= 2.0` (`smart_scout_feather` or `smooth_feather_only`) with `halo_hops=1`,
       `effective_halo_hops == 0` so `halo_active_token_frac == active_token_frac` (zero double-padding!),
       whereas `hard_box_legacy` preserves `effective_halo_hops == 1` (`halo_active_token_frac > active_token_frac`).
    3) Even with ~65-75% active tokens (above legacy 0.60, below new 0.78), `smart_scout_feather` stays in
       sparse packed FFN + sparse-Q attention (`dense_fallback_triggered == False`, `ffn_packed_calls > 0`,
       `sparse_roi_calls > 0`)!"""
    inp = lockstep.MAINodes_H3LockstepVariationBatchSampler.INPUT_TYPES()
    assert inp["required"]["dense_fallback_threshold"][1]["default"] == pytest.approx(0.78)
    assert inp["optional"]["seam_mode"][1]["default"] == "auto_clean"
    assert inp["optional"]["boundary_context_tokens"][1]["default"] == 1
    assert inp["optional"]["feather_cells"][1]["default"] == pytest.approx(0.0)

    lt, lh, lw = 2, 24, 32  # Patch grid: 2 x 12 x 16 = 384 video tokens
    # Large ROI whose feathered support lands cleanly in 0.64..0.75 of patch tokens
    # (would have tripped legacy 0.60 dense fallback AND double-padded to >0.80 with halo_hops=1!)
    roi_mask = torch.zeros((lh, lw), dtype=torch.float32)
    roi_mask[6:18, 8:24] = 1.0  # 12x16 core = 25% of cells; with feather=4.0 -> ~68-74% of patch tokens

    dm = _ContractMiniMaxH3Model(num_layers=2, hidden_size=32, heads=4, head_dim=8, ffn_hidden_size=64, seed=919)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=lt, lh=lh, lw=lw, aud_len=8, seed=919, prefer_comfy=False)
    sigmas = _shifted_sigmas(4, shift=12.0)  # fork at step 1 -> 1 scout step + 2 sealed sparse steps
    pos_base = _make_cond(5, 32, seed=11, scale=1.0)
    pos_var = _make_cond(6, 32, seed=22, scale=2.5)

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()

    # 1. `smart_scout_feather` with default `halo_hops=1`, `roi_feather_cells=4.0`, `dense_fallback_threshold=0.78`
    _b, _v1, _, _, _, tel_smart_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        seam_mode="smart_scout_feather",
        max_envelope_fraction=0.72,
    )
    tel_smart = json.loads(tel_smart_s)
    assert tel_smart["halo_hops"] == 1
    assert tel_smart["effective_halo_hops"] == 0, "Feathered smart_scout_feather must NOT double-pad halo_hops!"
    assert tel_smart["halo_active_token_frac"] == pytest.approx(tel_smart["active_token_frac"], abs=1e-6)
    assert 0.60 < tel_smart["halo_active_token_frac"] <= 0.78, (
        f"Expected active token frac in (0.60, 0.78], got {tel_smart['halo_active_token_frac']}"
    )
    assert tel_smart["dense_fallback_threshold"] == pytest.approx(0.78)
    assert tel_smart["dense_fallback_triggered"] is False
    assert tel_smart["ffn_packed_calls"] > 0
    assert tel_smart["sparse_roi_calls"] > 0
    assert tel_smart["outside_bg_max_abs_err"] == 0.0
    assert tel_smart["audio_max_abs_err"] == 0.0

    # 2. `hard_box_legacy` with `halo_hops=1` MUST preserve `effective_halo_hops == 1` (halo > core)
    _b2, _v2, _, _, _, tel_leg_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        seam_mode="hard_box_legacy",
    )
    tel_leg = json.loads(tel_leg_s)
    assert tel_leg["halo_hops"] == 1
    assert tel_leg["effective_halo_hops"] == 1
    assert tel_leg["halo_active_token_frac"] > tel_leg["active_token_frac"]


# =============================================================================
# 5. First-Principles Differential-Rewind & Zero-Ghosting Real-Contract CPU Fixtures
# =============================================================================

class _ControlledDifferentialH3Model(_ContractMiniMaxH3Model):
    """Real-contract H3 DiT fixture with deterministic per-sigma / per-region injection:
    - Keeps video background snow cleanly matched between Base and Variation (`v_var == v_base` on snow);
    - Injects strong variant divergence strictly inside `roi_core_hw` on all steps;
    - Optionally reveals a late-emerging protruding limb (`late_limb_mask_thw`) ONLY when
      `sigma < reveal_below_sigma` (invisible to the `k=1` Tier-1 scout!) so Tier-2 `k_check`
      must detect the rim leak and trigger a clean rewind to `x_fork`;
    - Optionally injects a late-frame Base moving flipper (`base_flipper_thw`) at `sigma < reveal_below_sigma`."""

    def __init__(
        self,
        *,
        roi_core_hw: torch.Tensor,
        late_limb_thw: Optional[torch.Tensor] = None,
        base_flipper_thw: Optional[torch.Tensor] = None,
        reveal_below_sigma: float = 0.90,
        var_ctx_len: int = 7,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._roi_core_hw = roi_core_hw.to(dtype=torch.float32)
        self._late_limb_thw = late_limb_thw.to(dtype=torch.float32) if late_limb_thw is not None else None
        self._base_flipper_thw = base_flipper_thw.to(dtype=torch.float32) if base_flipper_thw is not None else None
        self._reveal_below_sigma = float(reveal_below_sigma)
        self._var_ctx_len = int(var_ctx_len)
        self._cur_ctx_len = 0
        self._cur_sigma = 1.0

    def _embed_and_pack(self, video_x, audio_x, context, layout, payload, transformer_options):
        self._cur_ctx_len = int(context.shape[1])
        # Use identical text tokens for Base & Var inside attention so snow tokens stay quiet,
        # and drive localized spatial semantic divergence cleanly via `final_layer`!
        ctx_clean = torch.zeros_like(context)
        return super()._embed_and_pack(video_x, audio_x, ctx_clean, layout, payload, transformer_options)

    def _time_embedding(self, unique_t, device, dtype):
        # Recover video sigma = 1 - t_v (smallest sigma corresponds to largest t_v in unique_t)
        self._cur_sigma = max(0.0, 1.0 - float(min(unique_t)))
        return super()._time_embedding(unique_t, device, dtype)

    def forward_final_with_injection(self, orig_final, h, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        out = orig_final(h, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)
        sigma_val = float(sigma.item()) if torch.is_tensor(sigma) else float(sigma)
        v_rows = out[0].clone()
        hp = int(self._roi_core_hw.shape[0]) // int(self.patch_size[1])
        wp = int(self._roi_core_hw.shape[1]) // int(self.patch_size[2])
        lt = int(v_rows.shape[0]) // max(1, hp * wp)
        roi_p = F.max_pool2d(self._roi_core_hw.view(1, 1, *self._roi_core_hw.shape), 2, 2).view(1, hp, wp)
        # Identify variation vs base by video segment start offset (var has text_len == var_ctx_len)
        is_var = (int(video_seg[0]) >= self._var_ctx_len + 16)
        if is_var:
            inj_p = roi_p.expand(lt, hp, wp).clone()
            if self._late_limb_thw is not None and sigma_val < self._reveal_below_sigma:
                limb_p = F.max_pool2d(
                    self._late_limb_thw.unsqueeze(1), 2, 2
                ).squeeze(1)  # [T, hp, wp]
                inj_p = torch.maximum(inj_p, limb_p)
            v_rows = v_rows + 8.0 * inj_p.reshape(-1, 1).to(device=v_rows.device, dtype=v_rows.dtype)
        else:
            if self._base_flipper_thw is not None and sigma_val < self._reveal_below_sigma:
                flip_p = F.max_pool2d(
                    self._base_flipper_thw.unsqueeze(1), 2, 2
                ).squeeze(1)
                v_rows = v_rows + 12.0 * flip_p.reshape(-1, 1).to(device=v_rows.device, dtype=v_rows.dtype)
        out[0] = v_rows
        return out


def _attach_controlled_final_hook(dm: _ControlledDifferentialH3Model) -> None:
    orig_final = dm.final_layer.forward

    def _wrapped(h, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        return dm.forward_final_with_injection(orig_final, h, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)

    dm.final_layer.forward = _wrapped  # type: ignore[method-assign]


def test_extract_base_motion_silhouette_late_flipper_and_rejects_disconnected_flicker() -> None:
    """`extract_base_motion_silhouette_thw` MUST:
    1) Capture a moving dark flipper appearing ONLY at late frame `t=4` (`f=58`) connected to `user_roi`;
    2) Keep static snow frames (`t=0..3` at the flipper location) clean (`False`);
    3) Reject a disconnected far-field background flicker AND a 1-cell hairline noise bridge;
    4) Swallow the captured flipper into `α = 1.0` (core) when unioned into `build_scouted_seam_free_alpha_5d`."""
    t_len, h_lat, w_lat = 5, 24, 32
    user_roi = torch.zeros((1, 1, t_len, h_lat, w_lat), dtype=torch.float32)
    user_roi[:, :, :, 9:16, 12:19] = 1.0  # Penguin torso box

    # Static crisp white snow (+1.0) across all frames
    x0_hat_base = torch.ones((1, 4, t_len, h_lat, w_lat), dtype=torch.float32)
    # Gentle torso motion inside user_roi across frames
    x0_hat_base[:, :, 2:5, 10:15, 13:18] = 0.2
    # Late-frame dark flipper sweeping out ONLY at t=4 (f=58), touching right edge of user_roi!
    x0_hat_base[:, :, 4, 11:15, 19:24] = -3.0
    # Disconnected far-field background flicker (top-left corner) at t=4
    x0_hat_base[:, :, 4, 0:4, 0:4] = -4.0
    # 1-cell hairline noise bridge connecting torso left edge (x=12) to distant 3x3 speck (x=4..7)
    x0_hat_base[:, :, 4, 12, 7:12] = -3.0
    x0_hat_base[:, :, 4, 11:14, 4:7] = -4.0

    m_mot = lockstep.extract_base_motion_silhouette_thw(x0_hat_base, user_roi, sensitivity=0.45)
    assert tuple(m_mot.shape) == (t_len, h_lat, w_lat)
    assert m_mot.dtype == torch.bool

    # 1. Late-frame moving flipper MUST be 100% captured!
    assert bool(m_mot[4, 11:15, 19:24].all().item()), "Late-frame moving flipper missed by base motion extractor!"
    # 2. Static snow frames before the wing sweep stay clean
    assert not bool(m_mot[0:3, 11:15, 19:24].any().item()), "Static snow frames falsely flagged as moving!"
    # 3. Disconnected background flicker & 1-cell hairline-bridged distant speck MUST be rejected!
    assert not bool(m_mot[:, 0:4, 0:4].any().item()), "Disconnected background flicker leaked into M_base_motion!"
    assert not bool(m_mot[:, 11:14, 4:7].any().item()), "Distant speck leaked across 1-cell hairline bridge!"

    # 4. Unioning M_base_motion into Tier-1 scout puts the late-frame flipper strictly inside α = 1.0 (core)!
    dv_zero_flipper = torch.zeros((1, 4, t_len, h_lat, w_lat), dtype=torch.float32)
    dv_zero_flipper[:, :, :, 9:16, 12:19] = 2.0  # k=1 scout only sees torso, NOT flipper!
    core_5d, alpha_5d, _ = lockstep.build_scouted_seam_free_alpha_5d(
        user_roi,
        dv_zero_flipper,
        x0_hat_base_5d=x0_hat_base,
        base_motion_mask_thw=m_mot,
        scout_sensitivity=0.45,
        margin_cells=1,
        feather_cells=4.0,
        max_envelope_fraction=0.62,
    )
    assert bool((core_5d[0, 0, 4, 11:15, 19:24] == 1.0).all().item()), "Flipper must be inside α=1.0 core!"
    assert bool((alpha_5d[0, 0, 4, 11:15, 19:24] == 1.0).all().item())
    assert float(alpha_5d[0, 0, :, 0:4, 0:4].abs().max().item()) == 0.0


def test_differential_rewind_catches_late_emerging_limb_clean_rewind_measure_only_and_zero_feather() -> None:
    """Real-contract end-to-end CPU fixture verifying `seam_mode='differential_rewind_feather'`:
    1) A limb invisible at `k=1` that emerges at `k=2` triggers `rewind_recommended=True`,
       `rewind_triggered=True`, `rewind_count=1`, expands `α=1.0`, restores `x_fork` cleanly,
       replays from `k=fork_step`, preserves `outside_bg_max_abs_err==0.0`, `audio_max_abs_err==0.0`,
       `ffn_packed_calls > 0`, `dense_fallback_triggered=False`, and `late_step_mask_mutations==0`;
    2) With `rewind_max_count=0`, the exact same leaking shot logs `rewind_recommended=True`,
       `rewind_triggered=False`, `rewind_rim_leak_cells >= 4`, `seam_motion_diff_ratio > 0`,
       and ZERO extra steps;
    3) With `roi_feather_cells=0.0` & `halo_hops=1`, `effective_halo_hops == 1` is preserved and
       a rim leak in the 2-cell outer border STILL triggers clean rewind!"""
    lt, lh, lw = 3, 24, 32
    roi_mask = torch.zeros((lh, lw), dtype=torch.float32)
    roi_mask[9:15, 12:18] = 1.0  # 6x6 torso box

    # Protruding limb touching right side of torso (invisible at k=1, emerges at k=2 inside feather / outer border!)
    late_limb_thw = torch.zeros((lt, lh, lw), dtype=torch.float32)
    late_limb_thw[1:3, 10:14, 18:22] = 1.0  # 4x4 limb protruding into x=18..21

    # Also test a Base late-frame moving flipper on the left side at t=2 (invisible at k=1, emerges at k=2!)
    base_flipper_thw = torch.zeros((lt, lh, lw), dtype=torch.float32)
    base_flipper_thw[2, 10:14, 8:12] = 1.0  # 4x4 flipper sweeping left at t=2

    sigmas = torch.linspace(1.0, 0.0, steps=7, dtype=torch.float32)  # 6 steps: fork=1 -> k_check=3 (audit at step 2!)
    sigma_k1 = float(sigmas[1].item())  # 0.8333 -> reveal_below_sigma = 0.80 hides limb at k=1, reveals at k=2 (0.6667)!

    dm = _ControlledDifferentialH3Model(
        roi_core_hw=roi_mask,
        late_limb_thw=late_limb_thw,
        base_flipper_thw=base_flipper_thw,
        reveal_below_sigma=sigma_k1 - 0.03,
        var_ctx_len=7,
        num_layers=2,
        hidden_size=32,
        heads=4,
        head_dim=8,
        ffn_hidden_size=64,
        seed=951,
    )
    _attach_controlled_final_hook(dm)
    mp = _ContractModelPatcher(dm)
    # Use small initial latent so x0_hat_base is crisp and structured
    nt = make_nested_av_latent(lt=lt, lh=lh, lw=lw, aud_len=8, seed=951, prefer_comfy=False)
    pos_base = _make_cond(5, 32, seed=10, scale=1.0)
    pos_var = _make_cond(7, 32, seed=20, scale=1.0)

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()

    # --- Case 1: Auto-Rewind (`rewind_max_count=1`, `roi_feather_cells=3.0`) ---
    dm.blocks[0].mlp.fc1.seen_row_counts.clear()
    b_rw, v_rw, _, _, _, tel_rw_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=3.0,
        seam_mode="differential_rewind_feather",
        scout_sensitivity=0.45,
        scout_margin_cells=0,
        max_envelope_fraction=0.62,
        rewind_max_count=1,
    )
    tel_rw = json.loads(tel_rw_s)
    assert tel_rw["seam_mode"] == "auto_clean"
    assert tel_rw["rewind_check_step"] == 3
    assert tel_rw["rewind_recommended"] is True
    assert tel_rw["rewind_triggered"] is True
    assert tel_rw["rewind_count"] == 1
    assert tel_rw["rewind_rim_leak_cells"] >= 4
    assert tel_rw["seam_motion_diff_ratio"] > 0.0
    assert tel_rw["rewind_added_cells"] > 0
    assert tel_rw["rewind_replay_steps"] == 2
    assert tel_rw["lockstep_steps"] == 5 + 2  # 5 post-fork steps + 2 replayed steps
    assert tel_rw["late_step_mask_mutations"] == 0
    assert tel_rw["mask_sealed_at_step"] == 1
    assert tel_rw["effective_halo_hops"] == 0
    assert tel_rw["dense_fallback_triggered"] is False
    assert tel_rw["ffn_packed_calls"] > 0
    assert tel_rw["sparse_roi_calls"] > 0
    assert tel_rw["outside_bg_max_abs_err"] == 0.0
    assert tel_rw["audio_max_abs_err"] == 0.0
    assert tel_rw["max_live_kv_blocks"] == 1
    assert tel_rw["live_kv_blocks_after"] == 0
    assert tel_rw["blocks_restored"] is True

    # Verify SpyLinear packed row counts across all 5 final-pass steps are IDENTICAL (zero late mutation!)
    s_full_base = 5 + 16 + lt * (lh // 2) * (lw // 2)
    s_full_var = 7 + 16 + lt * (lh // 2) * (lw // 2)
    packed_rows = [r for r in dm.blocks[0].mlp.fc1.seen_row_counts if r not in (s_full_base, s_full_var)]
    # Pass 1 had 1 sparse step (k=2), Pass 2 had 5 sparse steps (k=1..5) with larger expanded mask!
    assert len(packed_rows) == 1 + 5, f"Expected 1 pre-rewind + 5 post-rewind packed calls, got {packed_rows}"
    assert packed_rows[1] > packed_rows[0], f"Rewound active token count should expand: {packed_rows}"
    assert len(set(packed_rows[1:])) == 1, f"Post-rewind active token count mutated! {packed_rows[1:]}"

    # Verify emerged limb diverged cleanly while outer background stayed bit-exact 0.000000!
    zb_v, zb_a = b_rw["samples"].unbind()
    zv_v, zv_a = v_rw["samples"].unbind()
    diff_rw = (zv_v - zb_v).abs()
    assert float(diff_rw[:, :, 1:3, 10:14, 18:22].mean().item()) > 0.1
    assert float(diff_rw[:, :, :, 0:3, 0:3].max().item()) == 0.0
    assert float(diff_rw[:, :, :, -3:, -3:].max().item()) == 0.0
    assert float((zv_a - zb_a).abs().max().item()) == 0.0

    # --- Case 2: Measure-only fast mode (`rewind_max_count=0`) ---
    _, _, _, _, _, tel_m0_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=3.0,
        seam_mode="differential_rewind_feather",
        scout_sensitivity=0.45,
        scout_margin_cells=0,
        max_envelope_fraction=0.62,
        rewind_max_count=0,
    )
    tel_m0 = json.loads(tel_m0_s)
    assert tel_m0["rewind_max_count"] == 0
    assert tel_m0["rewind_recommended"] is True
    assert tel_m0["rewind_triggered"] is False
    assert tel_m0["rewind_count"] == 0
    assert tel_m0["rewind_replay_steps"] == 0
    assert tel_m0["rewind_rim_leak_cells"] >= 4
    assert tel_m0["seam_motion_diff_ratio"] > 0.0
    assert tel_m0["lockstep_steps"] == 5

    # --- Case 3: Zero-feather A/B mode (`roi_feather_cells=0.0`, `halo_hops=1`) ---
    _, _, _, _, _, tel_zf_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=0.0,
        seam_mode="differential_rewind_feather",
        scout_sensitivity=0.45,
        scout_margin_cells=0,
        max_envelope_fraction=0.62,
        rewind_max_count=1,
    )
    tel_zf = json.loads(tel_zf_s)
    assert tel_zf["roi_feather_cells"] == 0.0
    assert tel_zf["effective_halo_hops"] == 1, "Zero-feather mode must preserve halo_hops=1!"
    assert tel_zf["rewind_recommended"] is True
    assert tel_zf["rewind_triggered"] is True
    assert tel_zf["rewind_count"] == 1
    assert tel_zf["outside_bg_max_abs_err"] == 0.0
    assert tel_zf["audio_max_abs_err"] == 0.0

    # --- Case 4: `lcm_ancestral` rewind determinism & exact locks ---
    b_lcm_a, v_lcm_a, _, _, _, tel_lcm_a_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        sampler_step_mode="lcm_ancestral",
        roi_feather_cells=3.0,
        seam_mode="differential_rewind_feather",
        scout_sensitivity=0.45,
        scout_margin_cells=0,
        max_envelope_fraction=0.62,
        rewind_max_count=1,
    )
    b_lcm_b, v_lcm_b, _, _, _, _ = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        sampler_step_mode="lcm_ancestral",
        roi_feather_cells=3.0,
        seam_mode="differential_rewind_feather",
        scout_sensitivity=0.45,
        scout_margin_cells=0,
        max_envelope_fraction=0.62,
        rewind_max_count=1,
    )
    tel_lcm = json.loads(tel_lcm_a_s)
    assert tel_lcm["rewind_triggered"] is True
    assert tel_lcm["rewind_count"] == 1
    assert tel_lcm["outside_bg_max_abs_err"] == 0.0
    assert tel_lcm["audio_max_abs_err"] == 0.0
    assert float((v_lcm_a["samples"].unbind()[0] - v_lcm_b["samples"].unbind()[0]).abs().max().item()) == 0.0
    assert float((b_lcm_a["samples"].unbind()[0] - b_lcm_b["samples"].unbind()[0]).abs().max().item()) == 0.0


def test_differential_rewind_zero_cost_no_rewind_on_clean_low_motion_shot() -> None:
    """When NO rim leak occurs at `k_check` (clean contained low-motion shot):
    `rewind_recommended == False`, `rewind_triggered == False`, `rewind_replay_steps == 0`,
    and exact forward pass count equals `smart_scout_feather` baseline (0 extra forward passes!)."""
    lt, lh, lw = 3, 24, 32
    roi_mask = torch.zeros((lh, lw), dtype=torch.float32)
    roi_mask[9:15, 12:18] = 1.0

    sigmas = torch.linspace(1.0, 0.0, steps=7, dtype=torch.float32)  # 6 steps -> fork=1, k_check=3
    dm = _ControlledDifferentialH3Model(
        roi_core_hw=roi_mask,
        late_limb_thw=None,
        base_flipper_thw=None,
        var_ctx_len=7,
        num_layers=2,
        hidden_size=32,
        heads=4,
        head_dim=8,
        ffn_hidden_size=64,
        seed=962,
    )
    _attach_controlled_final_hook(dm)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=lt, lh=lh, lw=lw, aud_len=8, seed=962, prefer_comfy=False)
    pos_base = _make_cond(5, 32, seed=10, scale=1.0)
    pos_var = _make_cond(7, 32, seed=20, scale=1.0)

    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()

    # Baseline `smart_scout_feather` call count
    dm.blocks[0].mlp.fc1.seen_row_counts.clear()
    _, _, _, _, _, tel_base_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=3.0,
        seam_mode="smart_scout_feather",
        scout_margin_cells=1,
    )
    base_fc1_calls = len(dm.blocks[0].mlp.fc1.seen_row_counts)

    # `differential_rewind_feather` on the SAME clean low-motion shot -> ZERO extra forward passes!
    dm.blocks[0].mlp.fc1.seen_row_counts.clear()
    _, _, _, _, _, tel_dr_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        fork_schedule_mode="step_index",
        roi_feather_cells=3.0,
        seam_mode="differential_rewind_feather",
        scout_margin_cells=1,
        rewind_max_count=1,
    )
    dr_fc1_calls = len(dm.blocks[0].mlp.fc1.seen_row_counts)
    tel_dr = json.loads(tel_dr_s)
    tel_base = json.loads(tel_base_s)

    assert tel_dr["rewind_check_step"] == 3
    assert tel_dr["rewind_recommended"] is False
    assert tel_dr["rewind_triggered"] is False
    assert tel_dr["rewind_count"] == 0
    assert tel_dr["rewind_rim_leak_cells"] == 0
    assert tel_dr["seam_motion_diff_ratio"] == 0.0
    assert tel_dr["rewind_replay_steps"] == 0
    assert tel_dr["lockstep_steps"] == tel_base["lockstep_steps"] == 5
    assert dr_fc1_calls == base_fc1_calls, f"Expected 0 extra forward passes: {dr_fc1_calls} != {base_fc1_calls}"
    assert tel_dr["outside_bg_max_abs_err"] == 0.0
    assert tel_dr["audio_max_abs_err"] == 0.0


def test_agreement_aware_anti_ghosting_velocity_blend() -> None:
    """Verify `_apply_variation_velocity_lock(..., anti_ghost_feather=True)`:
    1) Where `v_var` and `v_base` AGREE (static snow) at `α = 0.5`, keeps exact `C¹` cosine `α = 0.5`;
    2) Where `v_var` and `v_base` STRONGLY DISAGREE at `α = 0.5`, smoothly sharpens `α_eff` away from
       50/50 double-exposure toward `1.0` (continuous, NOT a binary 1.0 cliff!);
    3) Where `v_var` and `v_base` STRONGLY DISAGREE at `α = 0.10 < 0.15`, softly pulls `α_eff` toward `0.0`;
    4) Everywhere `α == 0.0`, preserves bit-exact `0.000000` even under massive `Δv`."""
    v_base = torch.zeros((1, 4, 2, 10, 10), dtype=torch.float32)
    v_var = torch.zeros((1, 4, 2, 10, 10), dtype=torch.float32)
    alpha = torch.zeros((1, 1, 2, 10, 10), dtype=torch.float32)

    # Core (α = 1.0): Δv norm = 4.0 (each channel = 2.0 -> ||Δv||_2 = 4.0)
    alpha[:, :, :, 3:7, 3:7] = 1.0
    v_var[:, :, :, 3:7, 3:7] = 2.0

    # Feather cell (3, 7) with α = 0.50 and AGREEING snow (||Δv||_2 = 0.4 <= 0.25 * 4.0)
    alpha[:, :, :, 3, 7] = 0.50
    v_var[:, :, :, 3, 7] = 0.2

    # Feather cell (4, 7) with α = 0.50 and STRONGLY DISAGREEING stray limb (||Δv||_2 = 4.0)
    alpha[:, :, :, 4, 7] = 0.50
    v_var[:, :, :, 4, 7] = 2.0

    # Feather cell (5, 7) with α = 0.10 (< 0.15) and STRONGLY DISAGREEING edge (||Δv||_2 = 4.0)
    alpha[:, :, :, 5, 7] = 0.10
    v_var[:, :, :, 5, 7] = 2.0

    # Outer background (0, 0) with α = 0.0 and MASSIVE Δv = 20.0
    alpha[:, :, :, 0, 0] = 0.0
    v_var[:, :, :, 0, 0] = 10.0

    v_plain, _ = lockstep._apply_variation_velocity_lock(v_base, v_var, alpha, anti_ghost_feather=False)
    v_anti, _ = lockstep._apply_variation_velocity_lock(v_base, v_var, alpha, anti_ghost_feather=True)

    # 1. Agreeing snow at α = 0.50 -> exact C1 cosine match (`v_anti == v_plain == 0.50 * 0.2 = 0.10`)
    assert float((v_anti[:, :, :, 3, 7] - v_plain[:, :, :, 3, 7]).abs().max().item()) == 0.0
    assert float(v_anti[0, 0, 0, 3, 7].item()) == pytest.approx(0.10, abs=1e-6)

    # 2. Strongly disagreeing limb at α = 0.50 -> sharpened away from 0.50 toward 1.0, smoothly (no binary 1.0 cliff!)
    eff_alpha_mid = float(v_anti[0, 0, 0, 4, 7].item()) / 2.0
    assert 0.65 < eff_alpha_mid < 0.85, f"Expected smooth sharpening away from 0.5, got α_eff={eff_alpha_mid}"

    # 3. Strongly disagreeing edge at α = 0.10 -> softly pulled toward 0.0 (no binary 0.0 cliff!)
    eff_alpha_low = float(v_anti[0, 0, 0, 5, 7].item()) / 2.0
    assert 0.005 < eff_alpha_low < 0.06, f"Expected soft pull toward 0.0, got α_eff={eff_alpha_low}"

    # 4. Core α = 1.0 stays exact 1.0, outer background α = 0.0 stays bit-exact 0.000000!
    assert float((v_anti[:, :, :, 3:7, 3:7] - v_var[:, :, :, 3:7, 3:7]).abs().max().item()) == 0.0
    assert float((v_anti[:, :, :, 0, 0] - v_base[:, :, :, 0, 0]).abs().max().item()) == 0.0


# =============================================================================
# 6. Clean 3-Dial UX, 2x2 DiT Token Snapping, and Bit-Exact RNG-Restored Rewind
# =============================================================================

def test_auto_clean_2x2_dit_token_snap_zero_partial_tokens_and_all_four_clean_modes() -> None:
    """Verify the simplified 3-dial UX (`seam_mode`, `boundary_context_tokens`, `feather_cells`):
    1) `auto_clean` (DEFAULT) snaps cleanly onto the `2x2` DiT token grid (`partial_dit_token_count == 0`,
       `active_support_fraction == active_token_frac` exact!) even on an odd-aligned ROI box AND after rewind;
    2) `auto_fast` runs the same zero-feather `2x2` DiT-snapped + Base-motion scout with ZERO rewind
       (`rewind_triggered == False`, `rewind_replay_steps == 0`), while still logging `rewind_recommended`
       & `seam_motion_diff_ratio` and `partial_dit_token_count == 0`;
    3) `soft_feather` auto-defaults `feather_cells == 0.0` -> `4.0` (or uses explicit `feather_cells`) with
       smooth `C¹` EDT velocity blending and `effective_halo_hops == 0`;
    4) `strict_box` keeps the rigid user ROI box with zero expansion, zero rewind, and exact 0.0 locks."""
    lt, lh, lw = 3, 24, 32
    # Intentionally odd-aligned ROI box (y=9..15, x=11..17) so un-snapped mask has partial 2x2 DiT tokens!
    roi_mask = torch.zeros((lh, lw), dtype=torch.float32)
    roi_mask[9:15, 11:17] = 1.0
    assert lockstep.count_partial_dit_tokens_thw(roi_mask.unsqueeze(0).expand(lt, lh, lw)) > 0

    late_limb_thw = torch.zeros((lt, lh, lw), dtype=torch.float32)
    late_limb_thw[1:3, 10:14, 19:23] = 1.0  # Emerges at k=2 outside initial 1-token boundary context!

    sigmas = torch.linspace(1.0, 0.0, steps=7, dtype=torch.float32)  # 6 steps -> fork=1, k_check=3
    sigma_k1 = float(sigmas[1].item())
    dm = _ControlledDifferentialH3Model(
        roi_core_hw=roi_mask,
        late_limb_thw=late_limb_thw,
        base_flipper_thw=None,
        reveal_below_sigma=sigma_k1 - 0.03,
        var_ctx_len=7,
        num_layers=2,
        hidden_size=32,
        heads=4,
        head_dim=8,
        ffn_hidden_size=64,
        seed=977,
    )
    _attach_controlled_final_hook(dm)
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=lt, lh=lh, lw=lw, aud_len=8, seed=977, prefer_comfy=False)
    pos_base = _make_cond(5, 32, seed=10, scale=1.0)
    pos_var = _make_cond(7, 32, seed=20, scale=1.0)
    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()

    # 1. `auto_clean` (DEFAULT): 2x2 DiT token-snapped, partial_dit_token_count == 0, exact support == token frac!
    _, _, _, _, _, tel_ac_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        seam_mode="auto_clean",
        boundary_context_tokens=1,
        feather_cells=0.0,
    )
    tel_ac = json.loads(tel_ac_s)
    assert tel_ac["seam_mode"] == "auto_clean"
    assert tel_ac["boundary_context_tokens"] == 1
    assert tel_ac["scout_margin_cells"] == 2
    assert tel_ac["feather_cells"] == 0.0
    assert tel_ac["dit_token_snapped"] is True
    assert tel_ac["partial_dit_token_count"] == 0
    assert tel_ac["active_support_fraction"] == pytest.approx(tel_ac["active_token_frac"], abs=1e-6)
    assert tel_ac["rewind_recommended"] is True
    assert tel_ac["rewind_triggered"] is True
    assert tel_ac["rewind_count"] == 1
    assert tel_ac["outside_bg_max_abs_err"] == 0.0
    assert tel_ac["audio_max_abs_err"] == 0.0

    # 2. `auto_fast`: zero-feather 2x2 DiT-snapped + Base-motion scout, ZERO rewind, still logs telemetry!
    _, _, _, _, _, tel_af_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        seam_mode="auto_fast",
        boundary_context_tokens=1,
        feather_cells=0.0,
    )
    tel_af = json.loads(tel_af_s)
    assert tel_af["seam_mode"] == "auto_fast"
    assert tel_af["dit_token_snapped"] is True
    assert tel_af["partial_dit_token_count"] == 0
    assert tel_af["active_support_fraction"] == pytest.approx(tel_af["active_token_frac"], abs=1e-6)
    assert tel_af["rewind_recommended"] is True
    assert tel_af["seam_motion_diff_ratio"] > 0.0
    assert tel_af["rewind_triggered"] is False
    assert tel_af["rewind_replay_steps"] == 0
    assert tel_af["lockstep_steps"] == 5
    assert tel_af["outside_bg_max_abs_err"] == 0.0
    assert tel_af["audio_max_abs_err"] == 0.0

    # 3. `soft_feather`: auto-defaults feather_cells==0.0 to 4.0, OR respects explicit feather_cells=2.5
    _, _, _, _, _, tel_sf_def_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        seam_mode="soft_feather",
        boundary_context_tokens=1,
        feather_cells=0.0,
    )
    tel_sf_def = json.loads(tel_sf_def_s)
    assert tel_sf_def["seam_mode"] == "soft_feather"
    assert tel_sf_def["feather_cells"] == pytest.approx(4.0)
    assert tel_sf_def["feather_fraction"] > 0.0
    assert tel_sf_def["effective_halo_hops"] == 0
    assert tel_sf_def["outside_bg_max_abs_err"] == 0.0
    assert tel_sf_def["audio_max_abs_err"] == 0.0

    _, _, _, _, _, tel_sf_exp_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        seam_mode="soft_feather",
        boundary_context_tokens=1,
        feather_cells=2.5,
    )
    tel_sf_exp = json.loads(tel_sf_exp_s)
    assert tel_sf_exp["feather_cells"] == pytest.approx(2.5)
    assert tel_sf_exp["feather_fraction"] > 0.0
    assert tel_sf_exp["outside_bg_max_abs_err"] == 0.0

    # 4. `strict_box`: rigid user ROI box, zero expansion, zero rewind, fastest raw throughput!
    _, _, _, _, _, tel_sb_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=42,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        seam_mode="strict_box",
        boundary_context_tokens=2,  # Ignored in strict_box!
        feather_cells=4.0,          # Ignored in strict_box!
    )
    tel_sb = json.loads(tel_sb_s)
    assert tel_sb["seam_mode"] == "strict_box"
    assert tel_sb["feather_cells"] == 0.0
    assert tel_sb["feather_fraction"] == 0.0
    assert tel_sb["scout_step_ran"] is False
    assert tel_sb["scout_added_cells"] == 0
    assert tel_sb["rewind_triggered"] is False
    assert tel_sb["lockstep_steps"] == 5
    assert tel_sb["effective_halo_hops"] == 1
    assert tel_sb["outside_bg_max_abs_err"] == 0.0
    assert tel_sb["audio_max_abs_err"] == 0.0


def test_lcm_ancestral_rewound_base_bit_exact_vs_unrewound_k0_base_including_rng_restore() -> None:
    """Under `lcm_ancestral`, a rewound `auto_clean` run (`rewind_triggered == True`) MUST produce
    `base_out` BIT-EXACT (`max_abs_diff == 0.0`) vs an identical un-rewound `K=0` Base run —
    even when a model forward hook consumes global CPU RNG (`torch.randn`) on every step!"""
    lt, lh, lw = 3, 24, 32
    roi_mask = torch.zeros((lh, lw), dtype=torch.float32)
    roi_mask[9:15, 11:17] = 1.0

    late_limb_thw = torch.zeros((lt, lh, lw), dtype=torch.float32)
    late_limb_thw[1:3, 10:14, 19:23] = 1.0

    sigmas = torch.linspace(1.0, 0.0, steps=7, dtype=torch.float32)  # 6 steps -> fork=1, k_check=3
    sigma_k1 = float(sigmas[1].item())

    dm = _ControlledDifferentialH3Model(
        roi_core_hw=roi_mask,
        late_limb_thw=late_limb_thw,
        base_flipper_thw=None,
        reveal_below_sigma=sigma_k1 - 0.03,
        var_ctx_len=7,
        num_layers=2,
        hidden_size=32,
        heads=4,
        head_dim=8,
        ffn_hidden_size=64,
        seed=988,
    )
    _attach_controlled_final_hook(dm)

    # Also attach a stochastic global-RNG consumer on Base's final_layer to prove fork RNG snapshot/restore!
    orig_final_with_inj = dm.final_layer.forward

    def _rng_sensitive_final(h, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        out = orig_final_with_inj(h, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)
        is_var = (int(video_seg[0]) >= dm._var_ctx_len + 16)
        if not is_var:
            # Consume global torch RNG on Base ONLY (identical between K=0 and K=1 Base pass!)
            jitter = torch.randn((1,), dtype=out[0].dtype, device=out[0].device) * 0.02
            out[0] = out[0] + jitter
        return out

    dm.final_layer.forward = _rng_sensitive_final  # type: ignore[method-assign]
    mp = _ContractModelPatcher(dm)
    nt = make_nested_av_latent(lt=lt, lh=lh, lw=lw, aud_len=8, seed=988, prefer_comfy=False)
    pos_base = _make_cond(5, 32, seed=10, scale=1.0)
    pos_var = _make_cond(7, 32, seed=20, scale=1.0)
    sampler = lockstep.MAINodes_H3LockstepVariationBatchSampler()

    # 1. Un-rewound K=0 Base run under `lcm_ancestral`
    torch.manual_seed(430003)
    b_k0, _, _, _, _, tel_k0_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=430003,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        sampler_step_mode="lcm_ancestral",
        seam_mode="auto_clean",
        boundary_context_tokens=1,
        feather_cells=0.0,
    )
    tel_k0 = json.loads(tel_k0_s)
    assert tel_k0["num_variations"] == 0
    assert tel_k0["rewind_triggered"] is False

    # 2. Rewound K=1 `auto_clean` run under `lcm_ancestral` (same initial global RNG state!)
    torch.manual_seed(430003)
    b_rw, v_rw, _, _, _, tel_rw_s = sampler.sample_batch(
        model=mp,
        positive_base=pos_base,
        latent_image={"samples": nt},
        sigmas=sigmas,
        seed=430003,
        fork_step=1,
        halo_hops=1,
        roi_mask=roi_mask,
        positive_var_1=pos_var,
        sampler_step_mode="lcm_ancestral",
        seam_mode="auto_clean",
        boundary_context_tokens=1,
        feather_cells=0.0,
    )
    tel_rw = json.loads(tel_rw_s)
    assert tel_rw["rewind_triggered"] is True
    assert tel_rw["rewind_count"] == 1
    assert tel_rw["partial_dit_token_count"] == 0
    assert tel_rw["active_support_fraction"] == pytest.approx(tel_rw["active_token_frac"], abs=1e-6)
    assert tel_rw["outside_bg_max_abs_err"] == 0.0
    assert tel_rw["audio_max_abs_err"] == 0.0

    # BIT-EXACT (max_abs_diff == 0.0) between rewound K=1 `base_out` and un-rewound K=0 `base_out`!
    zb_k0_v, zb_k0_a = b_k0["samples"].unbind()
    zb_rw_v, zb_rw_a = b_rw["samples"].unbind()
    zv_rw_v, zv_rw_a = v_rw["samples"].unbind()
    assert float((zb_rw_v - zb_k0_v).abs().max().item()) == 0.0, "Rewound Base video drifted vs un-rewound K=0 Base!"
    assert float((zb_rw_a - zb_k0_a).abs().max().item()) == 0.0, "Rewound Base audio drifted vs un-rewound K=0 Base!"
    assert float((zv_rw_a - zb_k0_a).abs().max().item()) == 0.0, "Rewound Var audio drifted vs un-rewound K=0 Base!"
    assert float((zv_rw_v[:, :, :, 0:2, 0:2] - zb_k0_v[:, :, :, 0:2, 0:2]).abs().max().item()) == 0.0
    assert float((zv_rw_v[:, :, :, -2:, -2:] - zb_k0_v[:, :, :, -2:, -2:]).abs().max().item()) == 0.0
