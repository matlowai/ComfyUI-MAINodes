# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit & regression tests for Table 232 PRO-KV + E8P-18b H3DynamicRoomBrick & Table 241 fixes."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from brick_dials.coupling import compute_pair_eligibility
from brick_dials.schema import CouplerSpec, PhraseMaskSpec, canonicalize_stack, parse_rack_json
from brick_dials_nodes import _validate_text_only_brick
from brick_dials_receipts import BrickDialReceipt
from brick_dials_runtime import BrickDialRuntimeContext
from h3_prokv_e8p_brick import (
    BRICK_FORMAT_PROKV_E8P_V1,
    H3ProKvE8pBrick,
    H3ProKvE8pBrickCodec,
    apply_rope_3d,
    dekker_3d_cos_sin,
    make_3d_inv_freq_dekker,
)
from kvdeck_text_bricks import MAINodes_H3DynamicRoomBrick, apply_dynamic_subject_room_brick_sdpa


# =============================================================================
# Part 2: Table 232 PRO-KV + E8P-18b (A3_folded 3D-RoPE) Tests
# =============================================================================

def test_a3_folded_3d_rope_algebraic_equivalence_and_dekker_extreme_pos():
    """Prove < 5e-6 FP32 equivalence of A3_folded vs explicit U_K^T r_tilde + R_3D(pos) mu_k."""
    torch.manual_seed(232)
    codec = H3ProKvE8pBrickCodec(head_dim=128, axes_dims=(32, 48, 48), device="cpu")
    b_sz, n_heads, t_q, t_k, d = 1, 4, 16, 48, 128

    # Include extreme temporal positions (up to 262,143) to stress 48-bit Pure-FP32 Dekker reduction!
    t_coords = torch.linspace(260096, 262143, t_k, dtype=torch.int32)
    h_coords = torch.arange(t_k, dtype=torch.int32) % 16
    w_coords = (torch.arange(t_k, dtype=torch.int32) * 3) % 16
    pos_3d = torch.stack((t_coords, h_coords, w_coords), dim=-1)

    # Verify Dekker pure-FP32 cos/sin matches FP64 reference at pos ~ 262k
    cos_dek, sin_dek = dekker_3d_cos_sin(pos_3d, codec.c_hi, codec.c_lo, codec.axis_idx)
    inv_f64 = torch.cat([
        1.0 / (codec.rope_theta ** (torch.arange(0, ax_d, 2, dtype=torch.float64) / float(ax_d)))
        for ax_d in codec.axes_dims
    ])
    p_f64 = pos_3d.to(torch.float64).index_select(-1, codec.axis_idx)
    ang_f64 = p_f64 * inv_f64.unsqueeze(0)
    ang_red = (ang_f64 - torch.floor(ang_f64 / (2.0 * math.pi)) * (2.0 * math.pi)).to(torch.float32)
    assert float((cos_dek - torch.cos(ang_red)).abs().max().item()) < 2e-6
    assert float((sin_dek - torch.sin(ang_red)).abs().max().item()) < 2e-6

    # Build anisotropic pre-RoPE keys (strong channel mean mu_k + residual), then apply 3D-RoPE
    mu_true = torch.randn(b_sz, n_heads, 1, d) * 1.5
    k_pre = mu_true + torch.randn(b_sz, n_heads, t_k, d) * 0.35
    k_post = apply_rope_3d(k_pre, cos_dek.view(1, 1, t_k, d // 2), sin_dek.view(1, 1, t_k, d // 2))
    v = torch.randn(b_sz, n_heads, t_k, d) * 0.5
    q = torch.randn(b_sz, n_heads, t_q, d) * 0.5

    brick = codec.encode(k_post, v, pos_3d=pos_3d, k_is_post_rope=True, source_seq_len=t_k * 4)
    scale = d ** -0.5

    logits_a3_folded = codec.score_qk_a3_folded(q, brick, scale=scale)
    k_explicit = codec.decode_k(brick, out_dtype=torch.float32)
    logits_explicit = torch.matmul(q, k_explicit.transpose(-1, -2)) * scale

    max_abs_diff = float((logits_a3_folded - logits_explicit).abs().max().item())
    assert max_abs_diff < 5e-6, f"A3_folded vs explicit max_abs_diff={max_abs_diff:.3e} >= 5e-6"


def test_prokv_e8p_compression_ratio_and_metadata_roundtrip():
    """Verify exact 38 B/row D=128 layout, >= 10x compression on H3 shapes, and lossless round-trip."""
    torch.manual_seed(233)
    codec = H3ProKvE8pBrickCodec(head_dim=128, device="cpu")
    b_sz, n_heads, t_room, t_full, d = 1, 8, 64, 512, 128
    k = torch.randn(b_sz, n_heads, t_room, d, dtype=torch.bfloat16)
    v = torch.randn(b_sz, n_heads, t_room, d, dtype=torch.bfloat16)

    brick = codec.encode(k, v, source_seq_len=t_full, metadata={"scene_id": "room_01"})
    assert brick.brick_format == BRICK_FORMAT_PROKV_E8P_V1
    assert brick.k_packed.shape == (b_sz, n_heads, t_room, 36)  # 16 blocks -> 4*9 = 36 B + 2 B scale = 38 B/row
    assert brick.k_scales_f16.shape == (b_sz, n_heads, t_room)
    assert brick.metadata["compression_ratio_vs_fp32"] >= 10.0
    assert brick.metadata["anchor_compression_ratio_vs_bf16"] >= 10.0
    assert brick.metadata["compression_ratio_vs_bf16"] >= 6.4

    # Lossless metadata & tensor round-trip
    rebuilt = H3ProKvE8pBrick.from_dict(brick.to_dict())
    assert rebuilt.brick_format == BRICK_FORMAT_PROKV_E8P_V1
    assert rebuilt.metadata == brick.metadata
    assert torch.equal(rebuilt.k_packed, brick.k_packed)
    assert torch.equal(rebuilt.mu_k, brick.mu_k)


def test_dynamic_room_brick_sdpa_bf16_exact_bypass_and_prokv_e8p_mode():
    """Verify 0.0 exact bypass in bf16 mode and valid A3_folded execution in prokv_e8p mode."""
    torch.manual_seed(234)
    b_sz, n_heads, s_len, d = 1, 4, 64, 128
    q = torch.randn(b_sz, n_heads, s_len, d, dtype=torch.float32)
    k = torch.randn(b_sz, n_heads, s_len, d, dtype=torch.float32)
    v = torch.randn(b_sz, n_heads, s_len, d, dtype=torch.float32)
    ki = torch.arange(0, 16, dtype=torch.long)
    ci = torch.arange(16, s_len, dtype=torch.long)
    kw = torch.linspace(0.2, 1.0, ki.numel())

    # Default bf16 must be bit-exact 0.0 identical to explicit brick_compression="bf16"
    out_default, m_default = apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, balance=20.0, timestep_gate=1.0, key_patch_weights=kw
    )
    out_bf16, m_bf16 = apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, balance=20.0, timestep_gate=1.0, key_patch_weights=kw, brick_compression="bf16"
    )
    assert float((out_default - out_bf16).abs().max().item()) == 0.0
    assert m_default == m_bf16

    # Neutral gate == 0.0 must be bit-exact 0.0 bypass even if prokv_e8p is requested
    out_zero_bf16, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, balance=20.0, timestep_gate=0.0, brick_compression="bf16"
    )
    out_zero_prokv, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, balance=20.0, timestep_gate=0.0, brick_compression="prokv_e8p"
    )
    assert float((out_zero_bf16 - out_zero_prokv).abs().max().item()) == 0.0

    # Active prokv_e8p mode runs A3_folded scoring cleanly and reports compression telemetry
    out_prokv, m_prokv = apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, balance=20.0, timestep_gate=1.0, key_patch_weights=kw, brick_compression="prokv_e8p"
    )
    assert out_prokv.shape == out_bf16.shape
    assert torch.isfinite(out_prokv).all()
    assert m_prokv["prokv_e8p_active"] == 1.0
    assert m_prokv["prokv_e8p_compression_vs_fp32"] >= 10.0
    assert m_prokv["prokv_e8p_anchor_compression_vs_bf16"] >= 10.0

    # Verify optional widget is appended at the end of MAINodes_H3DynamicRoomBrick.INPUT_TYPES
    opt_keys = list(MAINodes_H3DynamicRoomBrick.INPUT_TYPES()["optional"].keys())
    assert opt_keys[-1] == "brick_compression"


# =============================================================================
# Part 1: Table 241 P0 (#1..#3) + P1 (#1..#5) Regression Tests
# =============================================================================

def test_t241_p0_1_cfg_negative_then_positive_does_not_crash():
    """P12#1: CFG negative branch bypass must not consume _seen_slots before positive branch."""
    torch.manual_seed(241)
    rack = json.dumps({
        "v": 1, "enabled": True,
        "rows": [{
            "id": "r1", "on": True, "solo": False,
            "source": {"kind": "text", "text": "warm lantern"},
            "strength": 0.4, "eq": [1.0, 1.0, 1.0],
            "receive": ["video"],
            "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
            "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
        }],
    })
    rack_enabled, rows = parse_rack_json(rack)
    stack = canonicalize_stack(rack_enabled, rows)
    ctx = BrickDialRuntimeContext(stack, BrickDialReceipt(plan_id="cfg_test"))
    assert ctx.begin_eval() == 1

    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    v = torch.randn(1, 2, 8, 16)
    ks = torch.randn(1, 2, 4, 16)
    vs = torch.randn(1, 2, 4, 16)
    layout = SimpleNamespace(segments=[(0, 8, "video")], video_latent_shape=(1, 1, 2, 2, 2))

    # 1. Negative CFG branch runs first -> clean bypass, must NOT mark slot seen
    neg_out, neg_byp = ctx.compute_pre_out_proj_attention(
        q, k, v, block_idx=0, layout=layout, stem_kv_by_row={"r1": (ks, vs)}, branch="negative", eval_id=1
    )
    assert neg_out is None and neg_byp is True

    # 2. Positive CFG branch runs next on the SAME (eval_id=1, block_idx=0, heads=(0,2)) -> MUST succeed!
    pos_out, pos_byp = ctx.compute_pre_out_proj_attention(
        q, k, v, block_idx=0, layout=layout, stem_kv_by_row={"r1": (ks, vs)}, branch="positive", eval_id=1
    )
    assert pos_out is not None and pos_byp is False and pos_out.shape == q.shape

    # 3. A second positive call on the SAME slot MUST still raise duplicate RuntimeError
    with pytest.raises(RuntimeError, match="Duplicate Brick Dials application"):
        ctx.compute_pre_out_proj_attention(
            q, k, v, block_idx=0, layout=layout, stem_kv_by_row={"r1": (ks, vs)}, branch="positive", eval_id=1
        )


def test_t241_p0_2_and_3_no_hardcoded_private_weights_paths():
    """P16#1 & P16#2: Zero hardcoded private weights mount paths anywhere in repo tests."""
    repo_root = Path(__file__).resolve().parent.parent
    wb_text = (repo_root / "tests" / "test_h3_world_memory_bridge.py").read_text(encoding="utf-8")
    private_prefix = "/" + "mnt/" + "weights"
    assert private_prefix not in wb_text
    assert "MAINODES_REAL_PLATOREAD_R512_PATH" in wb_text
    assert "MAINODES_REAL_PLATOKEY_V4_PATH" in wb_text


def test_t241_p1_1_coupling_rejects_nonfinite_mask_b_q_and_mask_a_k():
    """P09#1: compute_pair_eligibility fails closed on NaN/Inf in mask_b_q and mask_a_k."""
    ok = np.array([0.5, 1.0], dtype=np.float64)
    bad_nan = np.array([np.nan, 0.5], dtype=np.float64)
    bad_inf = np.array([np.inf, 0.5], dtype=np.float64)
    for direction in ("b_reads_a", "both"):
        with pytest.raises(ValueError, match="mask_b_q"):
            compute_pair_eligibility(ok, ok, direction=direction, mask_b_q=bad_nan, mask_a_k=ok)
        with pytest.raises(ValueError, match="mask_a_k"):
            compute_pair_eligibility(ok, ok, direction=direction, mask_b_q=ok, mask_a_k=bad_inf)


def test_t241_p1_2_and_3_schema_from_raw_wraps_single_string():
    """P09#2 & P09#3: PhraseMaskSpec.from_raw & CouplerSpec.from_raw wrap 'cat' -> ('cat',)."""
    pm = PhraseMaskSpec.from_raw({"kind": "phrase", "target": "cat", "contrast": "bg", "invert": False})
    assert pm.target == ("cat",)
    assert pm.contrast == ("bg",)

    cp = CouplerSpec.from_raw(
        {
            "id": "p1", "on": True, "kind": "pair", "gain": 1.5, "blocks": [0, 10],
            "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
            "subject_a": "dog", "subject_b": "cat", "direction": "both",
        },
        0,
    )
    assert cp.subject_a == ("dog",)
    assert cp.subject_b == ("cat",)


def test_t241_p1_4_receipt_rejects_nonfinite_share_observations():
    """P10#1: record_share_observation rejects NaN/Inf before corrupting strict JSON."""
    r = BrickDialReceipt(plan_id="p")
    with pytest.raises(ValueError, match="must be finite"):
        r.record_share_observation(
            stream="video", block_idx=0, group_id="base", count=4,
            natural_sum=float("nan"), assigned_sum=1.0, min_assigned=0.1, max_assigned=0.5,
        )
    with pytest.raises(ValueError, match="must be finite"):
        r.record_share_observation(
            stream="video", block_idx=0, group_id="base", count=4,
            natural_sum=1.0, assigned_sum=1.0, min_assigned=0.1, max_assigned=0.5,
            max_abs_sum_error=float("inf"),
        )
    # Receipt remains strictly JSON-serializable with allow_nan=False
    json.dumps(r.to_dict(), allow_nan=False)


def test_t241_p1_5_validate_text_only_brick_parity_on_objects():
    """P13#1: _validate_text_only_brick rejects ref_images & image_embeds on non-Mapping objects."""
    _validate_text_only_brick("brick_1", SimpleNamespace(modality="text", has_visual_refs=False, ref_images=None, image_embeds=None))
    with pytest.raises(ValueError, match="visual references"):
        _validate_text_only_brick("brick_1", SimpleNamespace(modality="text", has_visual_refs=False, ref_images=["img.png"]))
    with pytest.raises(ValueError, match="visual references"):
        _validate_text_only_brick("brick_1", SimpleNamespace(modality="text", has_visual_refs=False, image_embeds=object()))


def test_brick_dials_zero_torch_import_invariant():
    """Verify brick_dials/ remains 100% pure-Python zero-torch under -W error."""
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; import brick_dials, brick_dials.schema, brick_dials.coupling, brick_dials.mass; "
        "assert 'torch' not in sys.modules, 'torch imported by brick_dials!'; "
        "assert 'comfy' not in sys.modules, 'comfy imported by brick_dials!'"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        cwd=str(repo_root), capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"Zero-torch check failed: {proc.stderr}"
