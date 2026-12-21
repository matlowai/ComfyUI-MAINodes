# SPDX-License-Identifier: GPL-3.0-or-later
"""P2 CPU-Only Acceptance Tests (`-W error`): Nodes, Single-Owner Seam, C09, C11, C12."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import types
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import brick_dials as bd
import brick_dials_nodes as bdn
import brick_dials_ops as bdo
import brick_dials_receipts as bdr
import brick_dials_runtime as bdrt
import kvdeck_text_bricks as ktb


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class _MiniH3Attn(nn.Module):
    def __init__(self, heads: int, head_dim: int, gen: torch.Generator) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        dim = heads * head_dim
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm, self.k_norm = _RMSNorm(head_dim), _RMSNorm(head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.qkv_proj.weight.normal_(0.0, 0.2, generator=gen)
            self.out_proj.weight.normal_(0.0, 0.2, generator=gen)

    def forward(self, x, rope_freqs=None, transformer_options=None):
        xt = x.pop() if isinstance(x, list) else x
        s_len, dim = int(xt.shape[0]), self.heads * self.head_dim
        q, k, v = self.qkv_proj(xt).split(dim, dim=-1)
        q = self.q_norm(q.view(s_len, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
        k = self.k_norm(k.view(s_len, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
        v = v.view(s_len, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        return self.out_proj(o.transpose(1, 2).reshape(s_len, dim))


class _StubModelPatcher:
    def __init__(self, *, with_h3_blocks: bool = True, heads: int = 4, head_dim: int = 16, seed: int = 20261220, blocks: Optional[List[Any]] = None) -> None:
        self.clone_count = 0
        self.model_options: Dict[str, Any] = {"transformer_options": {}}
        self.object_patches: Dict[str, Any] = {}
        self.wrappers: Dict[str, Any] = {}
        if with_h3_blocks:
            if blocks is None:
                gen = torch.Generator().manual_seed(seed)
                blocks = [types.SimpleNamespace(attn=_MiniH3Attn(heads, head_dim, gen)) for _ in range(50)]
            self.diffusion_model = types.SimpleNamespace(blocks=blocks)
        else:
            self.diffusion_model = None

    def clone(self) -> "_StubModelPatcher":
        self.clone_count += 1
        c = _StubModelPatcher(
            with_h3_blocks=self.diffusion_model is not None,
            blocks=self.diffusion_model.blocks if self.diffusion_model is not None else None,
        )
        c.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
        c.object_patches = dict(self.object_patches)
        c.wrappers = dict(self.wrappers)
        return c

    def get_model_object(self, name: str):
        return self.diffusion_model if name == "diffusion_model" else None

    def add_wrapper_with_key(self, _wtype, key, fn):
        self.wrappers[key] = fn

    def add_object_patch(self, key, fn):
        self.object_patches[key] = fn


def _make_layout(*, text_n: int = 8, audio_n: int = 12, video_n: int = 16, latent_t: int = 2, block_size: Optional[int] = 64) -> Any:
    return types.SimpleNamespace(
        segments=[(0, text_n, "text"), (text_n, text_n + audio_n, "audio"), (text_n + audio_n, text_n + audio_n + video_n, "video")],
        seq_len=text_n + audio_n + video_n, latent_t=latent_t, block_size=block_size,
    )


def _row_dict(rid: str = "r1", *, strength: float = 0.5, eq=(1.0, 1.0, 1.0), receive=("video",), source=None) -> dict:
    return {
        "id": rid, "on": True, "solo": False,
        "source": source if source is not None else {"kind": "text", "text": f"concept {rid}"},
        "strength": strength, "eq": list(eq), "receive": list(receive),
        "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }


def _beat_rule_dict(rid: str = "beat1", *, gain: float = 1.5, blocks=(15, 29), channels=("audio_l", "audio_r")) -> dict:
    return {
        "id": rid, "on": True, "kind": "beat", "gain": gain, "blocks": list(blocks),
        "channels": list(channels), "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }


# =============================================================================
# 1. Hygiene: P1 Zero-Torch Subprocess Invariant + <= 500 LOC Cap
# =============================================================================

def test_p2_hygiene_loc_cap_and_zero_torch_invariants():
    all_files = [
        *(REPO_ROOT / "brick_dials" / f for f in ("__init__.py", "schema.py", "clock.py", "mass.py", "coupling.py", "mask_geometry.py")),
        *(REPO_ROOT / f for f in ("brick_dials_receipts.py", "brick_dials_ops.py", "brick_dials_runtime.py", "brick_dials_nodes.py", "brick_dials_stems.py", "brick_dials_stem_manifold.py")),
        REPO_ROOT / "tests" / "test_brick_dials_p2_nodes.py",
    ]
    for fpath in all_files:
        assert fpath.is_file(), f"Missing module: {fpath}"
        n_lines = len(fpath.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 500, f"{fpath.name} has {n_lines} LOC (> 500 cap)"

    code = (
        "import sys; "
        "import brick_dials, brick_dials.schema, brick_dials.clock, "
        "brick_dials.mass, brick_dials.coupling, brick_dials.mask_geometry, brick_dials_receipts; "
        "bad = [m for m in ('torch', 'comfy', 'comfy_kitchen') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports loaded: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-torch subprocess check failed:\n{proc.stderr}"


# =============================================================================
# 2. Node Registration, Exact Socket Order & Backwards Compatibility
# =============================================================================

def test_p2_node_registration_sockets_and_backwards_compat():
    assert bdn.NODE_DISPLAY_NAME_MAPPINGS["MAINodes_H3BrickDial"] == "H3 Brick Dials"
    assert bdn.NODE_DISPLAY_NAME_MAPPINGS["MAINodes_H3AttentionCoupler"] == "H3 Attention Coupler"

    dial_spec = bdn.MAINodes_H3BrickDial.INPUT_TYPES()
    assert list(dial_spec["required"].keys()) == ["model", "rack"]
    assert dial_spec["required"]["model"][0] == "MODEL"
    assert dial_spec["required"]["rack"][1]["default"] == '{"v":1,"enabled":true,"rows":[]}'
    assert list(dial_spec["optional"].keys()) == [
        "clip", "base_conditioning", "base_prompt", "couplers", "retake_latent",
        "brick_1", "brick_2", "brick_3", "brick_4", "brick_5", "spatial_mask",
    ]
    assert dial_spec["hidden"] == {"unique_id": "UNIQUE_ID"}
    assert bdn.MAINodes_H3BrickDial.RETURN_TYPES == ("MODEL", "STRING")
    assert bdn.MAINodes_H3BrickDial.RETURN_NAMES == ("model", "plan")

    coup_spec = bdn.MAINodes_H3AttentionCoupler.INPUT_TYPES()
    assert list(coup_spec["required"].keys()) == ["rules"]
    assert list(coup_spec["optional"].keys()) == ["previous"]
    assert coup_spec["optional"]["previous"][0] == "H3_ATTENTION_COUPLERS"
    assert bdn.MAINodes_H3AttentionCoupler.RETURN_TYPES == ("H3_ATTENTION_COUPLERS", "STRING")
    assert bdn.MAINodes_H3AttentionCoupler.RETURN_NAMES == ("couplers", "summary")

    init_src = (REPO_ROOT / "__init__.py").read_text(encoding="utf-8")
    assert '"brick_dials_nodes"' in init_src and '"dials.nodes"' in init_src and '"kvdeck_text_bricks"' in init_src

    retake_in = ktb.MAINodes_H3SurgicalRetake.INPUT_TYPES()
    assert "rack" not in retake_in["required"] and "rack" not in retake_in["optional"]
    assert "couplers" not in retake_in["required"] and "couplers" not in retake_in["optional"]

    c_node = bdn.MAINodes_H3AttentionCoupler()
    plan1, sum1 = c_node.compose(json.dumps({"v": 1, "enabled": True, "rules": [_beat_rule_dict("b1", gain=1.4)]}))
    assert json.loads(sum1)["active_ids"] == ["b1"]
    plan2, sum2 = c_node.compose(json.dumps({"v": 1, "enabled": True, "rules": [_beat_rule_dict("b2", gain=1.0)]}), previous=plan1)
    assert json.loads(sum2)["active_ids"] == ["b1"] and json.loads(sum2)["bypassed_ids"] == ["b2"]
    with pytest.raises(ValueError, match="duplicate rule id"):
        c_node.compose(json.dumps({"v": 1, "enabled": True, "rules": [_beat_rule_dict("b1", gain=0.5)]}), previous=plan1)

    d_node = bdn.MAINodes_H3BrickDial()
    rack_brick = json.dumps({"v": 1, "enabled": True, "rows": [_row_dict("b_row", source={"kind": "brick", "socket": "brick_1"})]})
    with pytest.raises(ValueError, match="visual"):
        d_node.apply(_StubModelPatcher(), rack_brick, brick_1={"modality": "ref_img"})


# =============================================================================
# C09 · Single-Owner Pre-out_proj Seam, Duplicate Guard & Override Chain
# =============================================================================

def test_c09_single_owner_no_duplicate_hooks_and_override_chain():
    m = _StubModelPatcher()
    rack_active = json.dumps({"v": 1, "enabled": True, "rows": [_row_dict("r1", strength=0.4, eq=(0, 0, 1))]})
    d_node = bdn.MAINodes_H3BrickDial()
    m1, plan1_s = d_node.apply(m, rack_active, unique_id="node_101")
    plan1 = json.loads(plan1_s)
    assert plan1["schema"] == "mainodes.h3.brick_plan/1" and plan1["state"] == "configured"
    assert plan1["receipt_contract"]["status"] == "pending" and len(m1.object_patches) == 20

    # Duplicate Brick Dials owner fails closed
    with pytest.raises(RuntimeError, match="Duplicate Brick Dials owner"):
        d_node.apply(m1, rack_active, unique_id="node_102")

    # Opaque foreign or DynamicRoom owner on overlapping active block fails closed
    m_for = _StubModelPatcher()
    m_for.add_object_patch("diffusion_model.blocks.35.attn.forward", lambda self, x, **kw: x)
    with pytest.raises(RuntimeError, match="lacks a certified pre-out_proj LSE seam"):
        d_node.apply(m_for, rack_active)

    dyn_patcher = _StubModelPatcher()
    sal_handle = ktb.H3SalienceHandle(salience_hw=torch.ones(4, 4))
    dyn_m, _, _ = ktb.MAINodes_H3DynamicRoomBrick().patch(
        dyn_patcher, {"samples": torch.zeros(1, 24, 4, 8, 8), "clown_keyframe_slots": [0]}, salience_handle=sal_handle
    )
    with pytest.raises(RuntimeError, match="kvdeck_dynamic_room"):
        d_node.apply(dyn_m, rack_active)

    # Non-overlapping foreign block (B05) composes cleanly with B30..49 Brick Dials
    m_nonov = _StubModelPatcher()
    m_nonov.add_object_patch("diffusion_model.blocks.5.attn.forward", lambda self, x, **kw: x)
    m_nonov_out, _ = d_node.apply(m_nonov, rack_active)
    assert "diffusion_model.blocks.5.attn.forward" in m_nonov_out.object_patches

    # Override chain preservation + duplicate-slot fail-closed + exception cleanup
    m_ov = _StubModelPatcher(with_h3_blocks=False)
    prev_calls: List[int] = []
    m_ov.model_options["transformer_options"]["optimized_attention_override"] = (
        lambda func, q, k, v, heads, **kw: (prev_calls.append(1), func(q, k, v, heads, **kw))[1]
    )
    stack_beat = bd.canonicalize_stack(True, (), couplers=[bd.CouplerSpec(id="b1", kind="beat", gain=1.6, blocks=(15, 29), channels=("audio_l",))])
    m_ov2, receipt_ov, _ = bdrt.attach_brick_dials_runtime(m_ov, stack_beat, use_override_seam=True, block_size=64)
    ov_fn = m_ov2.model_options["transformer_options"]["optimized_attention_override"]
    base_func = lambda q, k, v, heads, **kw: F.scaled_dot_product_attention(q, k, v)
    layout = _make_layout(text_n=4, audio_n=8, video_n=8, latent_t=2)
    q, k, v = torch.randn(1, 2, 20, 8), torch.randn(1, 2, 20, 8), torch.randn(1, 2, 20, 8)

    # Inactive B05 delegates once to previous override
    out_b5 = ov_fn(base_func, q, k, v, 2, skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": layout, "block_index": 5})
    assert len(prev_calls) == 1 and torch.equal(out_b5, base_func(q, k, v, 2)) and receipt_ov.bypass_steps == 1

    # Active B20 runs once; duplicate on same eval/block/heads raises
    out_b20 = ov_fn(base_func, q, k, v, 2, skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": layout, "block_index": 20})
    assert len(prev_calls) == 1
    with pytest.raises(RuntimeError, match="Duplicate Brick Dials application"):
        ov_fn(base_func, q, k, v, 2, skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": layout, "block_index": 20})
    assert receipt_ov.duplicate_hits == 1

    # Wrapper exception guarantees per-eval slot cleanup
    with pytest.raises(ValueError, match="cancelled"):
        m_ov2.wrappers[bdr.BRICK_DIALS_WRAPPER_KEY](lambda *a, **kw: (_ for _ in ()).throw(ValueError("cancelled")), None, None, None, {})
    out_b20_2 = ov_fn(base_func, q, k, v, 2, skip_reshape=True, skip_output_reshape=True, transformer_options={"minimax_h3_layout": layout, "block_index": 20})
    assert torch.allclose(out_b20, out_b20_2, atol=0.0)


# =============================================================================
# C11 · Bit-Identical Neutral Bypass, Exact Union Softmax & Beat / S^2 Guard
# =============================================================================

def test_c11_neutral_bypass_union_softmax_beat_and_s2_guard():
    m = _StubModelPatcher()
    d_node, c_node = bdn.MAINodes_H3BrickDial(), bdn.MAINodes_H3AttentionCoupler()
    neutral_coup, _ = c_node.compose(json.dumps({"v": 1, "enabled": True, "rules": [_beat_rule_dict("b0", gain=1.0)]}))
    neutral_rack = json.dumps({"v": 1, "enabled": True, "rows": [_row_dict("r0", strength=0.0)]})
    m_out, plan_s = d_node.apply(m, neutral_rack, couplers=neutral_coup, unique_id="n_neutral")
    assert m_out is m and m.clone_count == 0 and not m.object_patches and not m.wrappers
    assert json.loads(plan_s)["state"] == "bypassed" and json.loads(plan_s)["receipt_contract"]["status"] == "bypassed"

    torch.manual_seed(2026)
    q = torch.randn(1, 3, 10, 16, dtype=torch.float64)
    k0, v0 = torch.randn(1, 3, 20, 16, dtype=torch.float64), torch.randn(1, 3, 20, 16, dtype=torch.float64)
    k1, v1 = torch.randn(1, 3, 5, 16, dtype=torch.float64), torch.randn(1, 3, 5, 16, dtype=torch.float64)
    k2, v2 = torch.randn(1, 3, 7, 16, dtype=torch.float64), torch.randn(1, 3, 7, 16, dtype=torch.float64)
    o0, l0 = bdo.torch_group_lse_and_output(q, k0, v0)
    o1, l1 = bdo.torch_group_lse_and_output(q, k1, v1)
    o2, l2 = bdo.torch_group_lse_and_output(q, k2, v2)

    res0 = bdo.torch_mix_lse_stems(o0, l0, [o1, o2], [l1, l2], [0.0, 0.0])
    assert res0["bypassed"] is True and res0["output"] is o0 and float((res0["output"] - o0).abs().max().item()) == 0.0

    o_union, _ = bdo.torch_group_lse_and_output(q, torch.cat([k0, k1, k2], dim=2), torch.cat([v0, v1, v2], dim=2))
    res1 = bdo.torch_mix_lse_stems(o0, l0, [o1, o2], [l1, l2], [1.0, 1.0])
    assert res1["max_conservation_err"] < 1e-12 and float((res1["output"] - o_union).abs().max().item()) < 1e-12
    assert bool((res1["w_base"] >= res1["p_natural"][0] - 1e-12).all().item())

    # Beat 2/3-group LSE exact parity vs P1 reference + coupled L_0 feeding stem partition!
    s_len = 24
    qb, kb, vb = (torch.randn(1, 2, s_len, 12, dtype=torch.float64) for _ in range(3))
    vq, al, ar = torch.zeros(s_len, dtype=torch.bool), torch.zeros(s_len, dtype=torch.bool), torch.zeros(s_len, dtype=torch.bool)
    vq[12:] = True; al[4:8] = True; ar[8:12] = True
    r_bl = bd.CouplerSpec(id="beat_l", kind="beat", gain=1.7, blocks=(15, 29), channels=("audio_l",))
    r_br = bd.CouplerSpec(id="beat_r", kind="beat", gain=0.0, blocks=(15, 29), channels=("audio_r",))
    o_beat, l_beat, app = bdo.torch_beat_coupled_base(qb, kb, vb, video_q_mask=vq, audio_l_k_mask=al, audio_r_k_mask=ar, beat_rules=[r_br, r_bl])
    assert app == ("beat_l", "beat_r")

    scale = 12.0 ** -0.5
    f_l = bd.compute_beat_eligibility(s_len, s_len, vq.numpy(), al.numpy())
    f_r = bd.compute_beat_eligibility(s_len, s_len, vq.numpy(), ar.numpy())
    for h_idx in range(2):
        sc_np = (qb[0, h_idx] @ kb[0, h_idx].T).numpy() * scale
        o_ref, l_ref = bd.coupled_attention_reference(sc_np, vb[0, h_idx].numpy(), [("beat_l", 1.7, f_l), ("beat_r", 0.0, f_r)])
        assert np.max(np.abs(o_beat[0, h_idx].numpy() - o_ref)) < 1e-12
        assert np.max(np.abs(l_beat[0, h_idx].numpy() - l_ref)) < 1e-12

    # Combined Beat + Stem in RuntimeContext (coupling BEFORE L_0!) + spatial_mask fail-closed mismatch
    st_comb = bd.canonicalize_stack(True, [bd.DialSpec(id="r1", source=bd.SourceSpec("text", "glow"), strength=0.5, eq=bd.BandEQ(0, 1, 0))], couplers=[r_bl])
    rec_comb = bdr.BrickDialReceipt(plan_id="p_comb")
    ctx_comb = bdrt.BrickDialRuntimeContext(st_comb, rec_comb, spatial_mask=torch.full((12,), 0.5))
    o_comb, byp = ctx_comb.compute_pre_out_proj_attention(
        qb, kb, vb, block_idx=20, layout=_make_layout(text_n=4, audio_n=8, video_n=12, latent_t=2),
        stem_kv_by_row={"r1": (torch.randn(1, 2, 4, 12, dtype=torch.float64), torch.randn(1, 2, 4, 12, dtype=torch.float64))},
    )
    assert byp is False and o_comb.shape == qb.shape and "beat_l" in rec_comb.coupling_applied_rules

    ctx_bad_mask = bdrt.BrickDialRuntimeContext(st_comb, bdr.BrickDialReceipt(plan_id="p_bad"), spatial_mask=torch.ones(5))
    with pytest.raises(ValueError, match="spatial_mask size"):
        ctx_bad_mask.compute_pre_out_proj_attention(
            qb, kb, vb, block_idx=20, layout=_make_layout(text_n=4, audio_n=8, video_n=12, latent_t=2),
            stem_kv_by_row={"r1": (torch.randn(1, 2, 4, 12, dtype=torch.float64), torch.randn(1, 2, 4, 12, dtype=torch.float64))},
        )

    # Pairwise S^2 bounded-memory fail-closed guard
    q_long = torch.zeros(1, 1, 16, 4)
    with pytest.raises(RuntimeError, match="unsafe O\\(S\\^2\\)"):
        bdo.torch_pairwise_coupled_base(q_long, q_long, q_long, rules=[("p1", 1.5, torch.ones(16, 16))], max_pairwise_tokens=8)


# =============================================================================
# C12 · Retake Composition, Output-Only Spark Guard, Dynamic Guard & Receipts
# =============================================================================

def test_c12_retake_composition_spark_guard_dynamic_guard_and_receipts():
    # 1. Output-only Spark (`comfy_kitchen.sol_attn`) fails closed for active Share; neutral passes!
    m_spark = _StubModelPatcher()

    def comfy_kitchen_sol_attn_override(func, q, k, v, heads, **kwargs):
        return func(q, k, v, heads, **kwargs)

    m_spark.model_options["transformer_options"]["optimized_attention_override"] = comfy_kitchen_sol_attn_override
    d_node = bdn.MAINodes_H3BrickDial()
    m_sp_n, p_sp_n = d_node.apply(m_spark, bdn.DEFAULT_RACK_JSON)
    assert m_sp_n is m_spark and json.loads(p_sp_n)["state"] == "bypassed"
    with pytest.raises(RuntimeError, match="output-only sparse backend"):
        d_node.apply(m_spark, json.dumps({"v": 1, "enabled": True, "rows": [_row_dict("r1", strength=0.6, eq=(0, 0, 1))]}))

    # 2. H3SurgicalRetake Room-KV + Brick Dials single pre-out_proj composition (no double-R!)
    m_h3 = _StubModelPatcher(heads=4, head_dim=16, seed=777)
    layout = _make_layout(text_n=8, audio_n=12, video_n=16, latent_t=4, block_size=32)
    k_clean, v_clean = torch.randn(1, 4, 16, 16), torch.randn(1, 4, 16, 16)
    kv_bank = ktb.H3RoomKVBank({32: (k_clean, v_clean)}, video_span=(20, 36))
    mask_patch = np.zeros((4, 2, 2), dtype=np.float32)
    mask_patch[2] = 0.5; mask_patch[3] = 1.0
    m_retake, _ = ktb.patch_model_with_h3_surgical_room_kv(m_h3, kv_bank, mask_patch, taper_end_frac=1.0)
    mask_lat = np.repeat(np.repeat(mask_patch, 2, axis=1), 2, axis=2)
    masked_latent = ktb._pack_h3_av_latent(
        torch.zeros(1, 24, 4, 4, 4), None, torch.from_numpy(mask_lat).unsqueeze(0).unsqueeze(0), None,
        is_nested_av=False, extra_meta={"boundary": {"snapped_frame": 22, "latent_index": 7, "is_exact_causal_chunk_boundary": True}},
    )

    stem_k, stem_v = torch.randn(1, 4, 6, 16), torch.randn(1, 4, 6, 16)
    stack_s = bd.canonicalize_stack(True, [bd.DialSpec(id="s1", source=bd.SourceSpec("text", "amber"), strength=0.6, eq=bd.BandEQ(0, 0, 1))])
    m_comp, receipt, _ = bdrt.attach_brick_dials_runtime(
        m_retake, stack_s, retake_latent=masked_latent,
        stem_provider=lambda bi, q, spans: {"s1": (stem_k, stem_v)}, node_id="dial_retake_node", block_size=32,
    )

    x_in = torch.randn(36, 64)
    topts = {"minimax_h3_layout": layout, ktb.SURGICAL_RETAKE_WRAPPER_KEY: {"gate": 1.0, "pin_cache": {}}}
    out_retake_only = m_retake.object_patches["diffusion_model.blocks.32.attn.forward"]([x_in.clone()], transformer_options=topts)
    out_composed = m_comp.object_patches["diffusion_model.blocks.32.attn.forward"]([x_in.clone()], transformer_options=topts)

    assert torch.allclose(out_composed[20:28], out_retake_only[20:28], atol=1e-6)
    assert float((out_composed[32:36] - out_retake_only[32:36]).abs().max().item()) > 1e-4

    # Exact verification: O_final = O_U + R(q)*(O_mix - O_U) with pure s_i=0.6 inside O_mix (NO double R!)
    q_chk, k_chk, v_chk = bdrt._project_qkv_for_block(m_h3.diffusion_model.blocks[32].attn, x_in, None)
    k_pin, v_pin = ktb.blend_pinned_video_kv_inplace(
        k_chk.clone(), v_chk.clone(), k_clean, v_clean, torch.from_numpy((1.0 - mask_patch).reshape(1, 1, -1, 1)), 20, 36
    )
    o_u, l_u = bdo.torch_group_lse_and_output(q_chk, k_pin, v_pin)
    o_st, l_st = bdo.torch_group_lse_and_output(q_chk, stem_k, stem_v)
    gate_full = torch.zeros(1, 1, 36); gate_full[:, :, 20:36] = 0.6
    o_mix_ref = bdo.torch_mix_lse_stems(o_u, l_u, [o_st], [l_st], [gate_full])["output"]
    r_vec = torch.ones(1, 1, 36); r_vec[:, :, 20:36] = torch.from_numpy(mask_patch.reshape(1, 1, 16))
    out_ref_2d = m_h3.diffusion_model.blocks[32].attn.out_proj(
        bdo.torch_compose_retake(o_u, o_mix_ref, r_vec).squeeze(0).transpose(0, 1).reshape(36, 64)
    )
    assert float((out_composed - out_ref_2d).abs().max().item()) < 1e-5

    # 3. Dynamic guard_end & real-only receipt telemetry
    rec_dict = receipt.finalize(expected_active=True)
    assert rec_dict["schema"] == "mainodes.h3.brick_receipt/1" and rec_dict["status"] == "finished"
    assert rec_dict["guard_end"] == 20 and rec_dict["block_size"] == 32
    assert rec_dict["sink_blocks"] == [0, 1] and rec_dict["sink_q"] == [0, 1]
    assert rec_dict["active_blocks"] == [32] and rec_dict["backend_mode"] == "dense_lse"
    assert rec_dict["retake_locked_rows"] == 8 and rec_dict["retake_editable_rows"] == 28
    assert rec_dict["max_abs_sum_error"] < 1e-6 and len(rec_dict["measured_shares"]) == 2

    # 4. Count-weighted receipt reduction (10@0.2 + 90@0.8 = 0.74, NOT 0.50) + monotonic event + no false PASS
    rec_cw = bdr.BrickDialReceipt(plan_id="plan_cw", node_id="n_cw")
    rec_cw.record_share_observation(stream="video", block_idx=30, group_id="s1", count=10, natural_sum=5.0, assigned_sum=2.0, min_assigned=0.1, max_assigned=0.3)
    rec_cw.record_share_observation(stream="video", block_idx=35, group_id="s1", count=90, natural_sum=85.0, assigned_sum=72.0, min_assigned=0.7, max_assigned=0.9)
    sh = rec_cw.measured_shares_list()[0]
    assert sh["count"] == 100 and sh["assigned_mean"] == pytest.approx(0.74, abs=1e-12) and sh["natural_mean"] == pytest.approx(0.90, abs=1e-12)

    ev1, ev2 = rec_cw.next_observation_event("observed"), rec_cw.next_observation_event("finished")
    assert ev1["event"] == "mai-h3-brick-observation" and ev1["seq"] == 1 and ev2["seq"] == 2

    fin_empty = bdr.BrickDialReceipt(plan_id="plan_empty", node_id="n_empty").finalize(expected_active=True)
    assert fin_empty["status"] == "failed" and fin_empty["reason"] == "no_eligible_callbacks"
    assert fin_empty["guard_end"] is None and fin_empty["backend_observed"] is None
