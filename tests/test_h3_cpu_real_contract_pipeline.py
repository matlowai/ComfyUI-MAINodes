# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-GPU Real-Contract CPU Pipeline & Memory-Budget Guard Tests (< 2 s on CPU).

Replays exact ComfyUI production contracts without GPU or weights:
  1. Real `NestedTensor` AV latents (`torch.is_tensor(nt) == False`, no `.detach()`)
  2. Real CFG `cond_or_uncond = [1]` / `[0]` / `[1, 0]` wrapper calls
  3. Real 32 kHz stereo ComfyUI `AUDIO` dict & pixel-space `[56, 768, 1344]` / `[73, 768, 1344]` SAM2 `MASK`
  4. Full chain: `H3AudioReactiveDialMask` -> `H3BrickDial` -> `H3DiffBranchCache` -> `H3ProKvE8pBrickCodec`
  5. Production `720p` (`H=56, D=128, S=48,032`) CPU memory-budget guards, per-device table cache identity,
     room brick caching, non-SM120 fallback, and `brick_dials/coupling.py` length validation.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import weakref

import numpy as np
import pytest
import torch

_FIXTURES_DIR = str(Path(__file__).resolve().parent / "fixtures")
if _FIXTURES_DIR not in sys.path:
    sys.path.insert(0, _FIXTURES_DIR)

from brick_dials.coupling import compute_pair_eligibility
from brick_dials_audio_reactive import MAINodes_H3AudioReactiveDialMask
from brick_dials_nodes import MAINodes_H3BrickDial
from brick_dials_ops import (
    K_TILE_BLOCK_SIZE,
    Q_TILE_BLOCK_SIZE,
    torch_group_lse_and_output,
)
from h3_diff_branch_alpha import MAINodes_H3DiffBranchCache
from h3_prokv_e8p_brick import (
    ENCODE_MISS_CHUNK_SIZE,
    H3ProKvE8pBrickCodec,
    _try_triton_sm120_a3_folded_qk,
)
from h3_real_contract_fixtures import (
    DuckNestedTensor,
    RealContractModelPatcher,
    make_comfy_audio_32khz,
    make_nested_av_latent,
    make_packed_av_latent,
    make_sam2_720p_mask,
)
from kvdeck_text_bricks import apply_dynamic_subject_room_brick_sdpa


def test_nested_tensor_av_latent_contract() -> None:
    nt = make_nested_av_latent(lt=4, lh=6, lw=8, prefer_comfy=True)
    duck = make_nested_av_latent(lt=4, lh=6, lw=8, prefer_comfy=False)
    for obj in (nt, duck):
        assert torch.is_tensor(obj) is False
        assert not hasattr(obj, "detach")
        parts = obj.unbind()
        assert len(parts) == 2
        assert parts[0].ndim == 5 and parts[1].ndim == 4
        assert tuple(parts[1].shape) == (1, 32, 2, 16)


def test_full_cpu_real_contract_pipeline() -> None:
    # 1. Real 32 kHz stereo ComfyUI AUDIO + 720p pixel-space SAM2 3D MASK (56 frames)
    audio_32k = make_comfy_audio_32khz(duration_s=2.4, sample_rate=32000, channels=2)
    sam2_mask_56 = make_sam2_720p_mask(num_frames=56, height=768, width=1344)
    assert sam2_mask_56.shape == (56, 768, 1344)

    base_rack = json.dumps({
        "v": 1,
        "enabled": True,
        "rows": [{
            "id": "r_audio_subject",
            "on": True,
            "solo": False,
            "source": {"kind": "brick", "socket": "brick_1"},
            "strength": 0.75,
            "eq": [1.0, 1.0, 1.0],
            "receive": ["video"],
            "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
            "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
        }],
    })
    audio_node = MAINodes_H3AudioReactiveDialMask()
    shaped_mask, shaped_rack, curve_json = audio_node.generate(
        band="bass",
        curve_mode="envelope",
        fps=24.0,
        num_frames=56,
        row_index=0,
        spatial_mode="base_mask_multiply",
        audio=audio_32k,
        base_mask=sam2_mask_56,
        rack=base_rack,
    )
    assert shaped_mask.shape == (56, 768, 1344)
    assert float(shaped_mask.max().item()) > 0.0
    curve_meta = json.loads(curve_json)
    assert curve_meta["num_frames"] == 56 and len(curve_meta["values"]) == 56

    # 2. Wire into H3BrickDial with text-only brick + RealContractModelPatcher + CFG neg->pos
    base_model = RealContractModelPatcher(num_blocks=2, heads=4, head_dim=128)
    dial_node = MAINodes_H3BrickDial()
    text_brick = {"modality": "text", "name": "subject_brick"}
    dial_model, plan_json = dial_node.apply(
        model=base_model,
        rack=shaped_rack,
        brick_1=text_brick,
        spatial_mask=shaped_mask,
    )
    plan = json.loads(plan_json)
    assert plan["schema"] == "mainodes.h3.brick_plan/1"
    assert dial_model is not base_model

    # 3. Chain H3DiffBranchCache (record_base -> replay_diff_branch) on NestedTensor AV latent
    diff_node = MAINodes_H3DiffBranchCache()
    rec_model, base_cache, rec_rcpt = diff_node.apply(
        model=dial_model,
        mode="record_base",
        enabled=True,
        fork_step=2,
        offload_to_cpu=True,
        total_steps_hint=6,
    )
    assert json.loads(rec_rcpt)["mode"] == "record_base"

    # Use DuckNestedTensor explicitly (strictly no .detach(), torch.is_tensor == False)
    x_av = make_nested_av_latent(lt=4, lh=6, lw=8, prefer_comfy=False)
    assert isinstance(x_av, DuckNestedTensor)

    def base_unet(x: Any, ts: torch.Tensor, **kwargs: Any) -> Any:
        scale = 0.1 * float(ts.reshape(-1)[0].item())
        return x * (1.0 + scale)

    base_outputs = []
    for step in range(6):
        sigma = 1.0 - 0.15 * step
        v_neg, v_pos = rec_model.run_cfg_step(base_unet, x_av, sigma, batched=False)
        base_outputs.append((v_neg, v_pos))

    assert base_cache is not None
    assert base_cache.x_fork is not None
    assert isinstance(base_cache.x_fork, tuple) and len(base_cache.x_fork) == 2
    assert base_cache.x_fork[0].device.type == "cpu"
    assert base_cache.step_count == 6

    # Replay branch with perturbed UNet + 3D SAM2 active_mask (outside mask must have 0.0 drift vs base!)
    # Use a clean spatial mask on the right half so left half is strictly 0.0 (locked to base)
    lock_mask = torch.zeros((16, 48, 64), dtype=torch.float32)
    lock_mask[:, :, 32:] = 1.0

    rep_model, rep_cache, rep_rcpt = diff_node.apply(
        model=dial_model,
        mode="replay_diff_branch",
        enabled=True,
        stride=2,
        warmup_steps=2,
        tail_steps=1,
        delta_ema=0.8,
        offload_to_cpu=True,
        total_steps_hint=6,
        base_cache=base_cache,
        active_mask=lock_mask,
    )
    assert json.loads(rep_rcpt)["mode"] == "replay_diff_branch"

    unet_calls = {"n": 0}

    def branch_unet(x: Any, ts: torch.Tensor, **kwargs: Any) -> Any:
        unet_calls["n"] += 1
        scale = 0.1 * float(ts.reshape(-1)[0].item())
        parts = x.unbind()
        return DuckNestedTensor([parts[0] * (1.0 + scale) + 0.5, parts[1] * (1.0 + scale) - 0.25])

    for step in range(6):
        sigma = 1.0 - 0.15 * step
        v_neg_r, v_pos_r = rep_model.run_cfg_step(branch_unet, x_av, sigma, batched=False)
        for v_r, v_b in ((v_neg_r, base_outputs[step][0]), (v_pos_r, base_outputs[step][1])):
            assert isinstance(v_r, DuckNestedTensor)
            vid_r, aud_r = v_r.unbind()
            vid_b, aud_b = v_b.unbind()
            assert vid_r.shape == vid_b.shape and aud_r.shape == aud_b.shape
            # Left half (lw 0..3) is strictly outside lock_mask -> 0.0 drift vs base (FP16 storage tol)
            outside_err = float((vid_r[..., :4] - vid_b[..., :4]).abs().max().item())
            assert outside_err <= 2e-3
            # Right half (lw 4..7) carries the branch delta
            assert float((vid_r[..., 4:] - vid_b[..., 4:]).abs().max().item()) > 0.1
            # 4D stereo audio slice (1, 32, 2, 16) MUST pass through untouched (never mistaken for 2D image!)
            assert aud_r.ndim == 4 and tuple(aud_r.shape) == (1, 32, 2, 16)
            assert torch.allclose(aud_r, aud_b - 0.25, atol=2e-3)

    assert rep_cache.stats["replay_skipped_calls"] >= 2
    assert unet_calls["n"] < 12

    # Also verify batched CFG cond_or_uncond=[1, 0] wrapper call works cleanly
    batched_out = rec_model.run_cfg_step(base_unet, x_av, 0.5, batched=True)
    assert isinstance(batched_out[0], DuckNestedTensor)

    # 4. H3ProKvE8pBrickCodec CPU fallback + room brick cache reuse
    codec = H3ProKvE8pBrickCodec(head_dim=128, device="cpu")
    q = torch.randn((1, 2, 12, 128), dtype=torch.float32)
    k = torch.randn((1, 2, 24, 128), dtype=torch.float32)
    v = torch.randn((1, 2, 24, 128), dtype=torch.float32)
    brick = codec.encode(k, v, source_seq_len=24, offload_to_cpu=True)
    out_a3 = codec.attend_a3_folded(q, brick)
    assert out_a3.shape == q.shape and bool(torch.isfinite(out_a3).all().item())
    # Non-SM120 CPU fallback returns None cleanly
    assert _try_triton_sm120_a3_folded_qk(q, k, q[..., :64], q[..., :64], k[0, 0, :, :64], k[0, 0, :, :64], 0.1) is None

    # Verify apply_dynamic_subject_room_brick_sdpa caches the encoded room brick per (block_idx, kb_id, vb_id)
    ki = torch.arange(0, 12, dtype=torch.long)
    ci = torch.arange(12, 24, dtype=torch.long)
    local_cache = {}
    o1, m1 = apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, brick_compression="prokv_e8p", block_idx=3, brick_cache=local_cache
    )
    assert len(local_cache) == 1
    cached_entry = next(iter(local_cache.values()))
    cached_brick_obj = cached_entry["brick"]
    o2, m2 = apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, brick_compression="prokv_e8p", block_idx=3, brick_cache=local_cache
    )
    assert next(iter(local_cache.values()))["brick"] is cached_brick_obj
    assert torch.allclose(o1, o2, atol=1e-6)
    assert m1["prokv_e8p_active"] == 1.0 and m2["prokv_e8p_active"] == 1.0


def test_cpu_memory_budget_guards_720p() -> None:
    """Fail-closed CPU memory-budget guards for production 720p (H=56, D=128, S=48,032)."""
    b_sz, n_heads, head_dim, seq_len = 1, 56, 128, 48032

    # 1. Tiled LSE memory guard: transient [B, H, Q_tile, K_tile] FP32 must be < 512 MiB (NOT 135 GiB!)
    assert Q_TILE_BLOCK_SIZE <= 1024
    assert K_TILE_BLOCK_SIZE <= 2048
    untiled_bytes = b_sz * n_heads * seq_len * seq_len * 4
    assert untiled_bytes > 100 * (1024 ** 3)  # Would be > 100 GiB untiled!
    tiled_bytes = b_sz * n_heads * Q_TILE_BLOCK_SIZE * K_TILE_BLOCK_SIZE * 4
    assert tiled_bytes < 512 * (1024 ** 2), f"Tiled LSE transient {tiled_bytes / (1024**2):.1f} MiB >= 512 MiB"

    # Numerical parity (< 1e-6 FP32) between tiled online LSE and full reference
    gen = torch.Generator(device="cpu").manual_seed(7)
    q = torch.randn((1, 3, 45, 32), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 3, 70, 32), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 3, 70, 32), generator=gen, dtype=torch.float32)
    vm = torch.rand((1, 1, 45, 70), generator=gen) > 0.25
    vm[..., 0] = True  # guarantee at least 1 legal key per row

    o_tiled, l_tiled = torch_group_lse_and_output(q, k, v, valid_mask=vm, q_block_size=13, k_block_size=19)
    # Full reference
    sc = torch.matmul(q, k.transpose(-2, -1)) * (32.0 ** -0.5)
    sc = sc.masked_fill(~vm, float("-inf"))
    l_ref = torch.logsumexp(sc, dim=-1)
    o_ref = torch.matmul(torch.exp(sc - l_ref.unsqueeze(-1)), v)
    assert float((o_tiled - o_ref).abs().max().item()) < 1e-6
    assert float((l_tiled - l_ref).abs().max().item()) < 1e-6

    # 2. E8P-18b miss-chunk memory guard: transient [chunk, 1024, 8] FP32 must be <= 512 MiB (NOT 6.9 GiB!)
    assert ENCODE_MISS_CHUNK_SIZE <= 32768
    miss_chunk_bytes = ENCODE_MISS_CHUNK_SIZE * 1024 * 8 * 4
    assert miss_chunk_bytes <= 512 * (1024 ** 2), f"E8P miss chunk {miss_chunk_bytes / (1024**2):.1f} MiB > 512 MiB"

    # Verify meta-device 720p tensor shapes construct cleanly without allocating memory
    q_meta = torch.empty((b_sz, n_heads, seq_len, head_dim), device="meta", dtype=torch.bfloat16)
    assert q_meta.shape == (1, 56, 48032, 128)


def test_e8p_table_cache_identity() -> None:
    """Per-device _E8P_TABLE_CACHE avoids 32 MiB abs_hash allocation churn across codec instances."""
    c1 = H3ProKvE8pBrickCodec(head_dim=128, device="cpu")
    c2 = H3ProKvE8pBrickCodec(head_dim=128, device="cpu")
    assert c1.abs_hash is c2.abs_hash
    assert c1.abs_c is c2.abs_c
    assert c1.abs_2c is c2.abs_2c


def test_coupling_pair_eligibility_validation() -> None:
    """brick_dials/coupling.py rejects mismatched length-1 broadcast in 'both' & validates curve_q in 'b_reads_a'."""
    ma_q = np.array([1.0, 0.5, 0.0, 1.0])
    mb_k = np.array([0.0, 1.0, 0.5])

    # Length-1 mismatch in direction='both' MUST raise ValueError (no silent NumPy broadcast)
    with pytest.raises(ValueError, match="mask_b_q"):
        compute_pair_eligibility(ma_q, mb_k, direction="both", mask_b_q=np.array([1.0]), mask_a_k=np.array([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="mask_a_k"):
        compute_pair_eligibility(ma_q, mb_k, direction="both", mask_b_q=np.array([0.0, 1.0, 1.0, 0.0]), mask_a_k=np.array([1.0]))

    # In direction='b_reads_a', curve_q must be validated against len(mask_b_q), NOT len(mask_a_q)!
    mb_q_5 = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    ma_k_3 = np.array([1.0, 0.5, 0.0])
    curve_5 = np.array([1.0, 0.5, 0.5, 0.25, 0.0])
    f_ba = compute_pair_eligibility(ma_q, mb_k, direction="b_reads_a", mask_b_q=mb_q_5, mask_a_k=ma_k_3, curve_q=curve_5)
    assert f_ba.shape == (5, 3)
    assert np.allclose(f_ba, (mb_q_5[:, None] * ma_k_3[None, :]) * curve_5[:, None])

    with pytest.raises(ValueError, match="curve_q"):
        compute_pair_eligibility(ma_q, mb_k, direction="b_reads_a", mask_b_q=mb_q_5, mask_a_k=ma_k_3, curve_q=np.ones(4))


def test_diff_branch_packed_3d_av_latent_with_active_mask() -> None:
    """Replay live ComfyUI MiniMax-H3 flat packed 3D `(B, 1, N_v + N_a)` + `params['c']['latent_shapes']`."""
    packed, latent_shapes = make_packed_av_latent(
        batch=1, vid_channels=4, lt=4, lh=6, lw=8, aud_channels=32, aud_stereo=2, aud_len=16
    )
    v_shape, a_shape = latent_shapes
    assert len(v_shape) == 5 and len(a_shape) == 4
    n_vid = math.prod(v_shape[1:])
    n_aud = math.prod(a_shape[1:])
    assert packed.shape == (1, 1, n_vid + n_aud)
    c_extra = {"latent_shapes": latent_shapes}

    base_model = RealContractModelPatcher(num_blocks=2, heads=4, head_dim=128)
    diff_node = MAINodes_H3DiffBranchCache()
    rec_model, base_cache, _ = diff_node.apply(
        model=base_model, mode="record_base", enabled=True, fork_step=1, offload_to_cpu=False, total_steps_hint=6,
    )

    def base_unet(x: torch.Tensor, ts: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        scale = 0.1 * float(ts.reshape(-1)[0].item())
        return x * (1.0 + scale)

    base_outputs = []
    for step in range(6):
        sigma = 1.0 - 0.15 * step
        v_neg, v_pos = rec_model.run_cfg_step(base_unet, packed, sigma, batched=False, c_extra=c_extra)
        base_outputs.append((v_neg, v_pos))

    # 3D SAM2 mask: left half strictly 0.0 (locked to base), right half 1.0 (free to change)
    lock_mask = torch.zeros((16, 48, 64), dtype=torch.float32)
    lock_mask[:, :, 32:] = 1.0

    rep_model, rep_cache, _ = diff_node.apply(
        model=base_model, mode="replay_diff_branch", enabled=True, stride=2, warmup_steps=2, tail_steps=1,
        delta_ema=1.0, offload_to_cpu=False, total_steps_hint=6, base_cache=base_cache, active_mask=lock_mask,
    )

    def branch_unet(x: torch.Tensor, ts: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        scale = 0.1 * float(ts.reshape(-1)[0].item())
        out = x * (1.0 + scale)
        out = out.clone()
        out[:, :, :n_vid] += 0.5
        out[:, :, n_vid:] -= 0.25
        return out

    for step in range(6):
        sigma = 1.0 - 0.15 * step
        v_neg_r, v_pos_r = rep_model.run_cfg_step(branch_unet, packed, sigma, batched=False, c_extra=c_extra)
        for v_r, v_b in ((v_neg_r, base_outputs[step][0]), (v_pos_r, base_outputs[step][1])):
            assert v_r.shape == (1, 1, n_vid + n_aud)
            vid_r = v_r[:, :, :n_vid].reshape(v_shape)
            vid_b = v_b[:, :, :n_vid].reshape(v_shape)
            aud_r = v_r[:, :, n_vid:]
            aud_b = v_b[:, :, n_vid:]
            # Exact 0.0 drift outside active_mask on video slice (FP32 storage)
            assert float((vid_r[..., :4] - vid_b[..., :4]).abs().max().item()) == 0.0
            # Inside active_mask carries branch delta
            assert float((vid_r[..., 4:] - vid_b[..., 4:]).abs().max().item()) > 0.1
            # Audio slice preserved intact (not overwritten by video mask lock)
            assert torch.allclose(aud_r, aud_b - 0.25, atol=1e-5)

    assert rep_cache.stats["replay_skipped_calls"] >= 2

    # Missing latent_shapes on 3D packed tensor with active_mask must still fail-closed (step 0 has v_base)
    rep_model_no_shapes, _, _ = diff_node.apply(
        model=base_model, mode="replay_diff_branch", enabled=True, stride=2, warmup_steps=2, tail_steps=1,
        delta_ema=1.0, offload_to_cpu=False, total_steps_hint=6, base_cache=base_cache, active_mask=lock_mask,
    )
    with pytest.raises(ValueError, match="active_mask requires 4D/5D latent"):
        rep_model_no_shapes.invoke_unet(branch_unet, packed, 1.0, cond_or_uncond=[0], c_extra={})


def test_room_brick_cache_weakref_no_id_aliasing() -> None:
    """Room-brick E8P cache rejects stale id()-reuse, in-place mutation, ki change, and pos_3d change."""
    gen = torch.Generator(device="cpu").manual_seed(123)
    q = torch.randn((1, 1, 6, 128), generator=gen, dtype=torch.float32)
    ki = torch.arange(0, 6, dtype=torch.long)
    ci = torch.arange(6, 12, dtype=torch.long)
    pos_a = torch.zeros((6, 3), dtype=torch.int32)
    pos_b = torch.ones((6, 3), dtype=torch.int32)

    local_cache: dict = {}
    k1 = torch.randn((1, 1, 12, 128), generator=gen, dtype=torch.float32)
    v1 = torch.randn((1, 1, 12, 128), generator=gen, dtype=torch.float32)
    o1, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k1, v1, ki, ci, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_a, brick_cache=local_cache,
    )
    stale_entry = next(iter(local_cache.values()))
    stale_brick = stale_entry["brick"]

    # Simulate exact id() collision after freeing old tensor: dead weakref at the new tensor's exact cache_key
    k2 = torch.randn((1, 1, 12, 128), generator=gen, dtype=torch.float32) + 3.0
    v2 = torch.randn((1, 1, 12, 128), generator=gen, dtype=torch.float32) - 3.0
    dead_holder = torch.empty((1,))
    dead_ref = weakref.ref(dead_holder)
    del dead_holder
    gc.collect()
    assert dead_ref() is None

    ki_sig = (int(ki.numel()), hashlib.blake2b(ki.numpy().astype("int64").tobytes(), digest_size=16).digest())
    pos_sig = (tuple(pos_a.shape), str(pos_a.dtype), hashlib.blake2b(pos_a.numpy().tobytes(), digest_size=16).digest())
    colliding_key = (5, int(id(k2)), int(id(v2)), tuple(k2.shape), tuple(v2.shape), str(k2.dtype), str(v2.dtype), ki_sig, pos_sig)
    local_cache[colliding_key] = {
        "kb_ref": dead_ref, "vb_ref": dead_ref, "kb_shape": tuple(k2.shape), "vb_shape": tuple(v2.shape),
        "kb_dtype": k2.dtype, "vb_dtype": v2.dtype, "kb_version": getattr(k2, "_version", None),
        "vb_version": getattr(v2, "_version", None), "ki_sig": ki_sig, "pos_sig": pos_sig, "brick": stale_brick,
    }

    o2, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki, ci, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_a, brick_cache=local_cache,
    )
    o2_ref, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki, ci, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_a, brick_cache={},
    )
    assert local_cache[colliding_key]["brick"] is not stale_brick
    assert torch.allclose(o2, o2_ref, atol=1e-6)
    assert not torch.allclose(o2, o1, atol=1e-3)

    # Changing ki contents (same length!) or room_positions_3d must miss cache
    ki_alt = torch.arange(1, 7, dtype=torch.long)
    ci_alt = torch.cat([torch.tensor([0], dtype=torch.long), torch.arange(7, 12, dtype=torch.long)])
    o_ki, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki_alt, ci_alt, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_a, brick_cache=local_cache,
    )
    o_ki_ref, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki_alt, ci_alt, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_a, brick_cache={},
    )
    assert torch.allclose(o_ki, o_ki_ref, atol=1e-6)

    o_pos, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki, ci, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_b, brick_cache=local_cache,
    )
    o_pos_ref, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki, ci, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_b, brick_cache={},
    )
    assert torch.allclose(o_pos, o_pos_ref, atol=1e-6)

    # In-place mutation of k2 must also invalidate cache via _version
    k2.mul_(0.5)
    o_mut, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki, ci, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_a, brick_cache=local_cache,
    )
    o_mut_ref, _ = apply_dynamic_subject_room_brick_sdpa(
        q, k2, v2, ki, ci, brick_compression="prokv_e8p", block_idx=5,
        room_positions_3d=pos_a, brick_cache={},
    )
    assert torch.allclose(o_mut, o_mut_ref, atol=1e-6)


def test_group_lse_rejects_kv_length_mismatch() -> None:
    """brick_dials_ops.torch_group_lse_and_output fails closed when v.shape[2] != k.shape[2]."""
    q = torch.randn((1, 2, 8, 16), dtype=torch.float32)
    k = torch.randn((1, 2, 10, 16), dtype=torch.float32)
    v_short = torch.randn((1, 2, 6, 16), dtype=torch.float32)
    v_long = torch.randn((1, 2, 14, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="mismatch"):
        torch_group_lse_and_output(q, k, v_short)
    with pytest.raises(ValueError, match="mismatch"):
        torch_group_lse_and_output(q, k, v_long)


def test_alpha_v03_loader_pure_w4a8_defaults() -> None:
    """MAINodes_H3AlphaV03Loader defaults to Pure W4A8 + W8A8 (early_sigma_steps=0, early_sigma_cutoff=2.0)."""
    import nodes_h3_crystal_lora as crystal_nodes

    it = crystal_nodes.MAINodes_H3AlphaV03Loader.INPUT_TYPES()
    opt = it["optional"]
    assert opt["early_sigma_steps"][1]["default"] == 0
    assert opt["early_sigma_cutoff"][1]["default"] == 2.0
    assert opt["early_sigma_cutoff"][1]["max"] >= 2.0


def test_bw16_subblock4x4_torch_decoder_parity_and_no_cpu_bounce(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vectorized decode_bw16_subblock4x4_torch matches CPU ref bit-for-bit and never calls .cpu() / .numpy()."""
    import h3_alpha_v03_ops as v03ops

    gen = torch.Generator(device="cpu").manual_seed(2026)
    for bits in (28, 32, 36):
        total_pts = int(v03ops.BW16_SPECS[bits]["total_points"])
        # Sample codes spanning all 32 RM(1,4) cosets + random ranks
        tbl = v03ops.get_bw16_subblock4x4_tables(bits)
        coset_starts = [int(tbl.coset_offsets[ci]) for ci in range(32) if int(tbl.coset_offsets[ci]) < total_pts]
        coset_ends = [int(tbl.coset_offsets[ci + 1]) - 1 for ci in range(32) if int(tbl.coset_offsets[ci + 1]) > int(tbl.coset_offsets[ci])]
        rand_codes = torch.randint(0, total_pts, (192,), generator=gen, dtype=torch.int64).tolist()
        all_codes = torch.tensor((coset_starts + coset_ends + rand_codes)[:256], dtype=torch.int64)

        # Reference CPU decode BEFORE installing .cpu()/.numpy() guard
        ref_np = v03ops.decode_bw16_subblock4x4_cpu(all_codes.numpy(), bits=bits)
        ref_t = torch.from_numpy(ref_np)

        # Warm per-device decode table cache (one-time table build uses numpy)
        v03ops._get_bw16_subblock4x4_torch_decode_tables(bits, torch.device("cpu"))

        # Pack into [16, 16] codes -> [16, B_grp] packed_codes for end-to-end unpack tests
        packed = v03ops.pack_bw16_codes(all_codes.reshape(16, 16), bits=bits)
        w_scale = torch.full((16, 1), 0.25, dtype=torch.float32)
        ratio = torch.full((16, 1), 20.0, dtype=torch.float32)
        out_u8 = torch.empty((16, 128), dtype=torch.uint8)
        out_i8 = torch.empty((16, 256), dtype=torch.int8)

        # Guard: any .cpu() or .numpy() call during decode / fallback unpack MUST fail!
        def _forbid_cpu(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            raise AssertionError("CPU_BOUNCE_BUG: unexpected Tensor.cpu() call during on-device decode!")

        def _forbid_numpy(self: torch.Tensor, *args: object, **kwargs: object) -> object:
            raise AssertionError("CPU_BOUNCE_BUG: unexpected Tensor.numpy() call during on-device decode!")

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "cpu", _forbid_cpu)
            mp.setattr(torch.Tensor, "numpy", _forbid_numpy)

            dec_t = v03ops.decode_bw16_subblock4x4_torch(all_codes, bits=bits)
            assert dec_t.device == all_codes.device
            assert torch.equal(dec_t, ref_t), f"Bit-exact parity failed for bits={bits}"

            w_rot = v03ops.unpack_lambda16_rotated_weight(
                packed, w_scale, alpha_w=1.0, bits=bits, dtype=torch.float32, use_triton=False
            )
            assert torch.allclose(w_rot, ref_t.reshape(16, 256) * 0.25, atol=1e-6)

            nib = v03ops.unpack_lambda16_nibbles_into(packed, out_u8, bits=bits, use_triton=False)
            assert nib.shape == (16, 128)

            i8 = v03ops.unpack_lambda16_int8_l2_slab_into(packed, ratio, out_i8, bits=bits, use_triton=False)
            assert torch.equal(i8, torch.round(ref_t.reshape(16, 256) * 20.0).clamp(-127.0, 127.0).to(torch.int8))


def test_h3_brick_dial_real_contract_zero_mock_stem_provider_cfg_and_logit_bias() -> None:
    """Real-contract CPU test for BUG 1 (real stem_provider), BUG 2 (cond_or_uncond CFG), BUG 3 (logit_bias).

    Uses ZERO mock stem_provider, real non-equal H3 dimensions (`text_dim=48 != hidden=64 != heads*head_dim=96`),
    real 3D causal MASK from `MAINodes_H3AudioReactiveDialMask`, real `PackedLayout.signature`,
    `txt_in` AND `condition_proj + token_refiner`, `AlphaV03CrystalLinear` qkv_proj, and executes
    `patched_model.diffusion_model.blocks[bi].attn.forward(...)` directly.
    """
    import types
    import torch.nn as nn
    import torch.nn.functional as F
    import h3_alpha_v03_ops as v03ops
    from brick_dials_receipts import BRICK_DIALS_RECEIPT_KEY
    from kvdeck_text_bricks import KVBrick

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)

    class _RealContractH3Attn(nn.Module):
        def __init__(self, hidden: int, heads: int, head_dim: int, gen: torch.Generator, *, use_crystal_qkv: bool = False) -> None:
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            inner = heads * head_dim
            if use_crystal_qkv:
                lin = v03ops.AlphaV03CrystalLinear(hidden, inner * 3, bias=False, compute_dtype=torch.float32)
                w = torch.empty((inner * 3, hidden), dtype=torch.float32)
                w.normal_(0.0, 0.25, generator=gen)
                lin.crystal_kind = "dense"
                lin.weight = nn.Parameter(w, requires_grad=False)
                self.qkv_proj = lin
            else:
                self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False)
                with torch.no_grad():
                    self.qkv_proj.weight.normal_(0.0, 0.25, generator=gen)
            self.q_norm = _RMSNorm(head_dim)
            self.k_norm = _RMSNorm(head_dim)
            self.out_proj = nn.Linear(inner, hidden, bias=False)
            with torch.no_grad():
                self.out_proj.weight.normal_(0.0, 0.25, generator=gen)

        def forward(self, x: Any, rope_freqs: Any = None, transformer_options: Any = None) -> torch.Tensor:
            xt = x.pop() if isinstance(x, list) else x
            inner = self.heads * self.head_dim
            if xt.ndim == 3:
                b, s, _ = xt.shape
                q, k, v = self.qkv_proj(xt).split(inner, dim=-1)
                q = self.q_norm(q.view(b, s, self.heads, self.head_dim)).transpose(1, 2)
                k = self.k_norm(k.view(b, s, self.heads, self.head_dim)).transpose(1, 2)
                v = v.view(b, s, self.heads, self.head_dim).transpose(1, 2)
                o = F.scaled_dot_product_attention(q, k, v, scale=float(self.head_dim) ** -0.5)
                return self.out_proj(o.transpose(1, 2).reshape(b, s, inner))
            s = int(xt.shape[0])
            q, k, v = self.qkv_proj(xt).split(inner, dim=-1)
            q = self.q_norm(q.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
            k = self.k_norm(k.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
            v = v.view(s, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(q, k, v, scale=float(self.head_dim) ** -0.5)
            return self.out_proj(o.squeeze(0).transpose(0, 1).reshape(s, inner))

    class _RealContractH3Block(nn.Module):
        def __init__(self, hidden: int, heads: int, head_dim: int, gen: torch.Generator, *, use_crystal_qkv: bool = False) -> None:
            super().__init__()
            self.norm1 = _RMSNorm(hidden)
            self.attn = _RealContractH3Attn(hidden, heads, head_dim, gen, use_crystal_qkv=use_crystal_qkv)

    class _RealContractH3DiT(nn.Module):
        def __init__(self, *, text_dim: int = 48, hidden: int = 64, heads: int = 4, head_dim: int = 24, use_condition_proj: bool = False, use_crystal_qkv: bool = False, seed: int = 20261221) -> None:
            super().__init__()
            gen = torch.Generator(device="cpu").manual_seed(seed)
            self.hidden_size = hidden
            if use_condition_proj:
                self.condition_proj = nn.Linear(text_dim, hidden, bias=True)
                self.token_refiner = _RMSNorm(hidden)
                with torch.no_grad():
                    self.condition_proj.weight.normal_(0.0, 0.25, generator=gen)
                    self.condition_proj.bias.zero_()
            else:
                self.txt_in = nn.Linear(text_dim, hidden, bias=True)
                with torch.no_grad():
                    self.txt_in.weight.normal_(0.0, 0.25, generator=gen)
                    self.txt_in.bias.zero_()
            self.blocks = nn.ModuleList([
                _RealContractH3Block(hidden, heads, head_dim, gen, use_crystal_qkv=use_crystal_qkv)
                for _ in range(2)
            ])

    class _RealContractPatcher:
        def __init__(self, dm: nn.Module) -> None:
            self.diffusion_model = dm
            self.model_options: dict = {"transformer_options": {}}
            self.object_patches: dict = {}
            self.wrappers: dict = {}

        def clone(self) -> "_RealContractPatcher":
            c = _RealContractPatcher(self.diffusion_model)
            c.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
            c.object_patches = dict(self.object_patches)
            c.wrappers = dict(self.wrappers)
            return c

        def get_model_object(self, name: str) -> Any:
            return self.diffusion_model if name == "diffusion_model" else None

        def add_wrapper_with_key(self, _wtype: Any, key: str, fn: Any) -> None:
            self.wrappers[key] = fn

        def add_object_patch(self, key: str, fn: Any) -> None:
            self.object_patches[key] = fn

        def apply_block_patches(self) -> None:
            """Bind object_patches onto `diffusion_model.blocks[bi].attn.forward` like ComfyUI ModelPatcher.patch_model()."""
            for key, fn in self.object_patches.items():
                if key.startswith("diffusion_model.blocks.") and key.endswith(".attn.forward"):
                    bi = int(key.split(".")[2])
                    self.diffusion_model.blocks[bi].attn.forward = fn

    class _RealContractCLIP:
        def __init__(self, text_dim: int = 48) -> None:
            self.text_dim = text_dim
            self.encode_calls = 0

        def tokenize(self, text: str) -> dict:
            return {"qwen": [ord(ch) % 97 for ch in text[:12]] or [1]}

        def encode_from_tokens_scheduled(self, tokens: dict) -> list:
            self.encode_calls += 1
            ids = tokens["qwen"]
            gen = torch.Generator(device="cpu").manual_seed(sum(ids) + 99)
            # Strong distinct stem embeddings so attention separation is unmistakable
            cond = torch.randn((1, max(4, len(ids)), self.text_dim), generator=gen, dtype=torch.float32) * 1.5
            return [[cond, {"pooled_output": cond.mean(dim=1)}]]

    # 1. Real 32 kHz AUDIO + 3D causal face MASK (17 pixel frames == exact H3 5-latent (1,4,4,4,4) grid!)
    audio_32k = make_comfy_audio_32khz(duration_s=1.0, sample_rate=32000, channels=2)
    face_mask_3d = torch.zeros((17, 64, 64), dtype=torch.float32)
    # Active ONLY on pixel frames 5..12 (H3 latent frames 2 and 3!) and center 32x32 box (patch coords 1..3, 1..3)
    face_mask_3d[5:13, 16:48, 16:48] = 1.0

    ar_node = MAINodes_H3AudioReactiveDialMask()
    shaped_mask, _, _ = ar_node.generate(
        band="bass",
        curve_mode="constant_one",
        fps=24.0,
        num_frames=17,
        spatial_mode="base_mask_multiply",
        audio=audio_32k,
        base_mask=face_mask_3d,
    )
    assert shaped_mask.shape == (17, 64, 64)

    # Real ComfyUI PackedLayout contract: exposes `.signature = (text_len, lt, lat_h, lat_w, audio_t)` (pre-patchify 2x2!)
    # lt=5, patch_h=4, patch_w=4 => lat_h=8, lat_w=8, n_vid=80, text=6, audio=8 => seq_len=94
    text_n, aud_n, lt, ph, pw = 6, 8, 5, 4, 4
    vid_n = lt * ph * pw
    seq_len = text_n + aud_n + vid_n
    layout = types.SimpleNamespace(
        segments=[(0, text_n, "text"), (text_n, text_n + aud_n, "audio"), (text_n + aud_n, seq_len, "video")],
        seq_len=seq_len,
        signature=(text_n, lt, ph * 2, pw * 2, aud_n // 2),
    )

    # Identify exact inside-mask vs outside-mask token indices in packed sequence
    vid_mask_vol = torch.zeros((lt, ph, pw), dtype=torch.bool)
    vid_mask_vol[2:4, 1:3, 1:3] = True
    full_mask_1d = torch.zeros((seq_len,), dtype=torch.bool)
    full_mask_1d[text_n + aud_n :] = vid_mask_vol.reshape(-1)
    inside_idx = torch.nonzero(full_mask_1d, as_tuple=False).flatten()
    outside_idx = torch.nonzero(~full_mask_1d, as_tuple=False).flatten()
    assert int(inside_idx.numel()) == 8 and int(outside_idx.numel()) == seq_len - 8

    # Deterministic batched CFG input [2, S, 64]: index 0 = negative (c=1), index 1 = positive (c=0)
    gen_x = torch.Generator(device="cpu").manual_seed(4242)
    x_batched = torch.randn((2, seq_len, 64), generator=gen_x, dtype=torch.float32)

    # 2. Neutral strength=0.0 -> exact identity (zero clone, zero hooks, diff == 0.0)
    dit_neutral = _RealContractH3DiT(use_condition_proj=False, seed=101)
    base_neutral = _RealContractPatcher(dit_neutral)
    out_unpatched = dit_neutral.blocks[0].attn.forward(x_batched, transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [1, 0]})

    def _make_rack(strength: float, logit_bias: float = 0.0, source: dict | None = None) -> str:
        row: dict = {
            "id": "punch_impact",
            "on": True,
            "solo": False,
            "source": source if source is not None else {"kind": "text", "text": "explosive comic punch impact shockwave"},
            "strength": strength,
            "eq": [1.0, 0.0, 0.0],
            "receive": ["video"],
            "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
            "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
        }
        if logit_bias != 0.0:
            row["logit_bias"] = logit_bias
        return json.dumps({"v": 1, "enabled": True, "rows": [row]})

    dial_node = MAINodes_H3BrickDial()
    clip = _RealContractCLIP(text_dim=48)
    m_zero, plan_zero = dial_node.apply(
        model=base_neutral, rack=_make_rack(0.0), clip=clip, spatial_mask=shaped_mask,
    )
    assert m_zero is base_neutral
    assert clip.encode_calls == 0  # Neutral fast-path NEVER touches clip!
    assert json.loads(plan_zero)["state"] == "bypassed"
    out_zero = m_zero.diffusion_model.blocks[0].attn.forward(x_batched, transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [1, 0]})
    assert float((out_zero - out_unpatched).abs().max().item()) == 0.0

    # 3. Active inline text dial across logit_bias = 0.0, 2.0, 6.0 WITH ZERO MOCK stem_provider!
    inside_diffs = []
    for bias in (0.0, 2.0, 6.0):
        dit = _RealContractH3DiT(use_condition_proj=False, seed=101)
        patcher = _RealContractPatcher(dit)
        patched, plan_s = dial_node.apply(
            model=patcher,
            rack=_make_rack(1.0, logit_bias=bias),
            clip=clip,
            spatial_mask=shaped_mask,
        )
        assert json.loads(plan_s)["state"] == "configured"
        receipt = patched.model_options["transformer_options"][BRICK_DIALS_RECEIPT_KEY]
        patched.apply_block_patches()

        # Execute REAL patched_model.diffusion_model.blocks[0].attn.forward(...) under batched CFG [1, 0]
        out_cfg = patched.diffusion_model.blocks[0].attn.forward(
            x_batched,
            transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [1, 0]},
        )
        assert bool(torch.isfinite(out_cfg).all().item())
        assert receipt.active_calls > 0

        # Negative batch item (idx 0, c=1) MUST be exact 0.0 diff!
        neg_diff = float((out_cfg[0] - out_unpatched[0]).abs().max().item())
        assert neg_diff == 0.0, f"Negative CFG item drifted at logit_bias={bias}: {neg_diff}"

        # Positive batch item (idx 1, c=0) outside mask MUST be exact 0.0 diff!
        out_mask_diff = float((out_cfg[1, outside_idx] - out_unpatched[1, outside_idx]).abs().max().item())
        assert out_mask_diff == 0.0, f"Outside-mask positive tokens drifted at logit_bias={bias}: {out_mask_diff}"

        # Positive batch item inside mask MUST respond (> 0.0) and grow monotonically with logit_bias!
        in_mask_diff = float((out_cfg[1, inside_idx] - out_unpatched[1, inside_idx]).abs().mean().item())
        assert in_mask_diff > 0.0, f"Inside-mask positive tokens did not respond at logit_bias={bias}"
        inside_diffs.append(in_mask_diff)

        # Also test 2D pure negative [1] (exact 0.0 bypass) & 2D pure positive [0] (new eval_id via dm_wrapper!)
        out_2d_neg_ref = _RealContractH3DiT(use_condition_proj=False, seed=101).blocks[0].attn.forward(
            x_batched[0], transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [1]}
        )
        out_2d_neg = patched.diffusion_model.blocks[0].attn.forward(
            x_batched[0], transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [1]}
        )
        assert float((out_2d_neg - out_2d_neg_ref).abs().max().item()) == 0.0

    assert inside_diffs[0] < inside_diffs[1] < inside_diffs[2], (
        f"Expected monotonic inside-mask overdrive with logit_bias, got {inside_diffs}"
    )

    # 4. Inline text row with clip=None fails closed with an actionable RuntimeError when executed!
    dit_noclip = _RealContractH3DiT(use_condition_proj=False, seed=101)
    patcher_noclip = _RealContractPatcher(dit_noclip)
    patched_noclip, plan_noclip = dial_node.apply(
        model=patcher_noclip, rack=_make_rack(1.0), clip=None, spatial_mask=shaped_mask,
    )
    assert any("clip" in w for w in json.loads(plan_noclip)["warnings"])
    patched_noclip.apply_block_patches()
    with pytest.raises(RuntimeError, match="connected 'clip' socket"):
        patched_noclip.diffusion_model.blocks[0].attn.forward(
            x_batched[1], transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [0]}
        )

    # 5. Wired KVBrick + MiniMax-H3 condition_proj + token_refiner + AlphaV03CrystalLinear qkv_proj!
    dit_h3 = _RealContractH3DiT(use_condition_proj=True, use_crystal_qkv=True, seed=202)
    out_h3_base = dit_h3.blocks[0].attn.forward(
        x_batched, transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [1, 0]}
    )
    gen_b = torch.Generator(device="cpu").manual_seed(777)
    kv_brick = KVBrick(
        name="punch_brick",
        token_ids=[1, 2, 3, 4, 5],
        keys=[],
        values=[],
        hidden_out=torch.randn((1, 5, 48), generator=gen_b, dtype=torch.float32) * 1.5,
        layer0_hidden=None,
        mrope_pos_rel=torch.zeros((3, 5), dtype=torch.long),
        mrope_advance=5,
    )
    patcher_h3 = _RealContractPatcher(dit_h3)
    patched_h3, _ = dial_node.apply(
        model=patcher_h3,
        rack=_make_rack(1.0, logit_bias=4.0, source={"kind": "brick", "socket": "brick_1"}),
        brick_1=kv_brick,
        spatial_mask=shaped_mask,
    )
    receipt_h3 = patched_h3.model_options["transformer_options"][BRICK_DIALS_RECEIPT_KEY]
    patched_h3.apply_block_patches()
    out_h3 = patched_h3.diffusion_model.blocks[0].attn.forward(
        x_batched, transformer_options={"minimax_h3_layout": layout, "cond_or_uncond": [1, 0]}
    )
    assert bool(torch.isfinite(out_h3).all().item())
    assert receipt_h3.active_calls > 0
    assert float((out_h3[0] - out_h3_base[0]).abs().max().item()) == 0.0
    assert float((out_h3[1, outside_idx] - out_h3_base[1, outside_idx]).abs().max().item()) == 0.0
    assert float((out_h3[1, inside_idx] - out_h3_base[1, inside_idx]).abs().mean().item()) > 0.0

    # Verify dm_wrapper invokes a second eval cleanly and reuses WeakKeyDictionary stem KV cache!
    wrap_fn = patched_h3.wrappers["mainodes_h3_brick_dials"]
    out_h3_step2 = wrap_fn(
        lambda x, ts, ctx, topts: patched_h3.diffusion_model.blocks[0].attn.forward(x, transformer_options=topts),
        x_batched,
        torch.tensor([0.5]),
        None,
        {"minimax_h3_layout": layout, "cond_or_uncond": [1, 0]},
    )
    assert torch.equal(out_h3, out_h3_step2)
    assert receipt_h3.active_calls == 2


def test_logit_bias_schema_bounds_roundtrip_and_plan_id() -> None:
    """Optional per-row logit_bias stays 100% v1-compatible at 0.0, preserves >0.0 across audio-reactive injection, and rejects out-of-range."""
    from brick_dials.schema import MAX_LOGIT_BIAS, canonicalize_stack, parse_rack_json
    from brick_dials_receipts import compute_plan_id

    base_row = {
        "id": "impact",
        "on": True,
        "solo": False,
        "source": {"kind": "text", "text": "cartoon punch starburst"},
        "strength": 1.0,
        "eq": [1.0, 1.0, 1.0],
        "receive": ["video"],
        "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }
    # Omitted logit_bias defaults to 0.0 and omits key on canonical serialization
    en0, rows0 = parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": [base_row]}))
    assert rows0[0].logit_bias == 0.0
    assert "logit_bias" not in rows0[0].to_dict()

    # Non-zero logit_bias=4.0 round-trips losslessly and survives H3AudioReactiveDialMask rack injection
    row_b = dict(base_row, logit_bias=4.0)
    rack_b = json.dumps({"v": 1, "enabled": True, "rows": [row_b]})
    en_b, rows_b = parse_rack_json(rack_b)
    assert rows_b[0].logit_bias == 4.0
    assert rows_b[0].to_dict()["logit_bias"] == 4.0

    _, injected_rack, _ = MAINodes_H3AudioReactiveDialMask().generate(
        curve_mode="constant_one", num_frames=17, rack=rack_b, row_index=0,
    )
    _, rows_inj = parse_rack_json(injected_rack)
    assert rows_inj[0].logit_bias == 4.0

    # Changing logit_bias changes plan_id fingerprint
    p0 = compute_plan_id(canonicalize_stack(en0, rows0))
    pb = compute_plan_id(canonicalize_stack(en_b, rows_b))
    assert p0 != pb

    # Out-of-range / negative / NaN logit_bias rejected
    for bad in (-0.1, MAX_LOGIT_BIAS + 0.1, float("inf")):
        with pytest.raises(ValueError, match="logit_bias|Non-finite"):
            parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": [dict(base_row, logit_bias=bad)]}))


def test_h3_brick_dial_look_block_lse_deficit_v_rms_and_adaln_contract() -> None:
    """Real-contract CPU test proving fix for the -11.3 nat Look-block (B30..49) LSE/AdaLN deficit & 5x V_stem RMS mismatch.

    Verifies BOTH:
      - `text_branch_share` lifts from ~0.08% -> 50%..95% (logit_bias=0..+3) inside face mask via `lse_text` anchoring, AND
      - `video_self_attn_preserved` stays intact on video-to-video geometry heads (not starved like full `lse_base` anchoring!),
      - 5x too-quiet and 5x too-loud `V_stem` both RMS-match to live block `V_text`,
      - Per-block Text AdaLN (`SEG_TAG['text'] == 1`) runs via `dm_wrapper`,
      - Outside face mask (`mask == 0`) diff is exact `0.0`, and `strength == 0.0` diff is exact `0.0`.
    """
    import types
    import torch.nn as nn
    import torch.nn.functional as F
    from brick_dials.schema import canonicalize_stack, parse_rack_json
    from brick_dials_ops import match_stem_v_rms, torch_group_lse_and_output
    from brick_dials_receipts import (
        BRICK_DIALS_RECEIPT_KEY,
        BRICK_DIALS_WRAPPER_KEY,
        BrickDialReceipt,
        compute_plan_id,
    )
    from brick_dials_runtime import BrickDialRuntimeContext

    # 1. Realistic Look-block B35 with mixed heads:
    #    - Heads 0..3: text-reading appearance heads (~20% base text cross-attn, ~80% video self-attn)
    #    - Heads 4..7: structural video-geometry heads (~1% base text cross-attn, ~99% video self-attn)
    #    - Raw K_stem suffers an exact ~ -11.3 nat LSE deficit vs L_base!
    torch.manual_seed(20261221)
    heads, head_dim = 8, 32
    text_n, aud_n, lt, ph, pw = 6, 8, 5, 4, 4
    vid_n = lt * ph * pw  # 80 video tokens
    seq_len = text_n + aud_n + vid_n  # 94 packed tokens
    layout = types.SimpleNamespace(
        segments=[(0, text_n, "text"), (text_n, text_n + aud_n, "audio"), (text_n + aud_n, seq_len, "video")],
        seq_len=seq_len,
        signature=(text_n, lt, ph * 2, pw * 2, aud_n // 2),
    )

    face_mask_vol = torch.zeros((lt, ph, pw), dtype=torch.float32)
    face_mask_vol[2:4, 1:3, 1:3] = 1.0
    face_mask_1d = torch.zeros((seq_len,), dtype=torch.bool)
    face_mask_1d[text_n + aud_n :] = face_mask_vol.reshape(-1) > 0.0
    inside_idx = torch.nonzero(face_mask_1d, as_tuple=False).flatten()
    outside_idx = torch.nonzero(~face_mask_1d, as_tuple=False).flatten()

    q = F.normalize(torch.randn((1, heads, seq_len, head_dim)), dim=-1) * 8.0
    # Give face ROI tokens a coherent face query cluster (realistic adjacent face patches!)
    face_proto = F.normalize(torch.randn((1, heads, 1, head_dim)), dim=-1)
    q[:, :, inside_idx, :] = F.normalize(face_proto + 0.15 * torch.randn((1, heads, len(inside_idx), head_dim)), dim=-1) * 8.0
    k_base = q.clone()
    # Set text keys so heads 0..3 read ~20% text (~80% video) and heads 4..7 read ~1% text (~99% video)
    k_txt = k_base[:, :, :text_n, :].clone()
    k_txt[:, :4, :, :] = face_proto[:, :4, :, :] * 7.2  # strong text alignment on Look appearance heads
    k_txt[:, 4:, :, :] = face_proto[:, 4:, :, :] * 4.5  # weak text alignment on structural video geometry heads
    k_base[:, :, :text_n, :] = k_txt
    v_base = torch.randn((1, heads, seq_len, head_dim)) * 1.0
    v_text = v_base[:, :, :text_n, :]

    # Raw K_stem sits ~ -11.3 nats below L_base (reproducing exact live GPU 0 B30..49 deficit!)
    k_stem_raw = torch.randn((1, heads, 5, head_dim)) * 0.25
    v_stem_base = torch.randn((1, heads, 5, head_dim)) * 1.0

    q_in = q.index_select(2, inside_idx)
    _, l_base_in = torch_group_lse_and_output(q_in, k_base, v_base)
    _, l_text_in = torch_group_lse_and_output(q_in, k_base[:, :, :text_n, :], v_text)
    _, l_vid_in = torch_group_lse_and_output(q_in, k_base[:, :, text_n:, :], v_base[:, :, text_n:, :])
    _, l_stem_in = torch_group_lse_and_output(q_in, k_stem_raw, v_stem_base)
    raw_deficit_nats = float((l_stem_in - l_base_in).mean().item())
    assert -14.0 <= raw_deficit_nats <= -9.5, f"Expected ~ -11.3 nat synthetic deficit, got {raw_deficit_nats:.2f}"

    p_text_base = torch.exp(l_text_in - l_base_in)  # [1, H, Q_in]
    p_vid_base = torch.exp(l_vid_in - l_base_in)    # [1, H, Q_in]
    assert float(p_text_base[:, :4, :].mean().item()) > 0.10
    assert float(p_vid_base[:, 4:, :].mean().item()) > 0.90

    def _look_stack(strength: float, logit_bias: float, lse_anchor: str = "auto") -> Any:
        row: dict = {
            "id": "face_glow",
            "on": True,
            "solo": False,
            "source": {"kind": "text", "text": "blazing neon molten gold plasma glow"},
            "strength": strength,
            "eq": [0.0, 0.0, 1.0],
            "receive": ["video"],
            "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
            "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
            "logit_bias": logit_bias,
        }
        if lse_anchor != "auto":
            row["lse_anchor"] = lse_anchor
        en, rows = parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": [row]}))
        return canonicalize_stack(en, rows)

    # Reference unpatched attention (exact same F.scaled_dot_product_attention used for outside-mask passthrough!)
    eff_scale = float(head_dim) ** -0.5
    o_base_sdpa = F.scaled_dot_product_attention(q, k_base, v_base, scale=eff_scale)

    # 1a. BEFORE (unanchored lse_anchor='none', logit_bias=+5.0): total & text-branch shares collapse!
    rec_before = BrickDialReceipt(plan_id="look_before")
    ctx_before = BrickDialRuntimeContext(
        _look_stack(1.0, 5.0, lse_anchor="none"),
        rec_before,
        spatial_mask=face_mask_vol.reshape(-1),
        lse_anchor_mode="none",
        match_v_rms=False,
    )
    o_before, _ = ctx_before.compute_pre_out_proj_attention(
        q, k_base, v_base, block_idx=35, layout=layout, stem_kv_by_row={"face_glow": (k_stem_raw, v_stem_base * 0.2)},
    )
    assert o_before is not None
    share_before = [s for s in rec_before.measured_shares_list() if s["group_id"] == "face_glow"][0]
    assert share_before["assigned_mean"] < 0.01, f"Expected <1% unanchored share, got {share_before['assigned_mean']:.4f}"

    # 1b. AFTER (`lse_text`-anchored + `V_text` RMS matching):
    #     - text_branch_share = w_stem / (w_base * p_text_base + w_stem) == sigmoid(logit_bias) EXACTLY!
    #       (-2.0 -> 11.9%, 0.0 -> 50.0%, +1.0 -> 73.1%, +2.0 -> 88.1%, +3.0 -> 95.3%)
    #     - video_self_attn_preserved on structural video heads (4..7) stays >= 90% even at logit_bias=+2.0!
    #     - 5x too-quiet (0.2x) AND 5x too-loud (5.0x) V_stem produce identical outputs!
    #     - Outside face mask diff == exact 0.0!
    in_deltas = []
    for bias in (-2.0, 0.0, 1.0, 2.0, 3.0):
        exp_text_share = 1.0 / (1.0 + math.exp(-bias))
        rec_txt = BrickDialReceipt(plan_id=f"look_text_{bias}")
        ctx_txt = BrickDialRuntimeContext(
            _look_stack(1.0, bias, lse_anchor="text"),
            rec_txt,
            spatial_mask=face_mask_vol.reshape(-1),
        )
        o_quiet, byp = ctx_txt.compute_pre_out_proj_attention(
            q, k_base, v_base, block_idx=35, layout=layout,
            stem_kv_by_row={"face_glow": (k_stem_raw, v_stem_base * 0.2)},  # 5x too quiet!
        )
        assert byp is False and o_quiet is not None
        assert rec_txt.max_abs_sum_error is not None and rec_txt.max_abs_sum_error < 1e-5
        # Outside face mask MUST be exact 0.0 bit-for-bit!
        assert float((o_quiet[:, :, outside_idx, :] - o_base_sdpa[:, :, outside_idx, :]).abs().max().item()) == 0.0
        in_delta = float((o_quiet[:, :, inside_idx, :] - o_base_sdpa[:, :, inside_idx, :]).abs().mean().item())
        assert in_delta > (0.04 if bias >= 1.0 else 0.003)
        in_deltas.append(in_delta)

        # Exact analytical text-branch share & video-self-attention preservation check:
        # With L_stem_eff = L_text + bias:
        #   w_stem = exp(L_text + bias) / (exp(L_base) + exp(L_text + bias))
        #   w_base = 1 - w_stem
        #   text_branch_share = w_stem / (w_base * p_text_base + w_stem) == sigmoid(bias)
        #   video_self_attn_preserved = w_base * p_vid_base
        l_stem_eff = l_text_in + bias
        l_tot = torch.logaddexp(l_base_in, l_stem_eff)
        w_stem = torch.exp(l_stem_eff - l_tot)
        w_base = 1.0 - w_stem
        text_branch_share = w_stem / (w_base * p_text_base + w_stem)
        video_self_attn_preserved_geom = float((w_base[:, 4:, :] * p_vid_base[:, 4:, :]).mean().item())

        assert float(text_branch_share.mean().item()) == pytest.approx(exp_text_share, abs=1e-4)
        sh = [s for s in rec_txt.measured_shares_list() if s["group_id"] == "face_glow"][0]
        assert sh["assigned_mean"] == pytest.approx(float(w_stem.mean().item()), abs=1e-4)
        if bias <= 2.0:
            # Structural video geometry heads MUST stay >= 85% video self-attention (never starved!)
            assert video_self_attn_preserved_geom >= 0.85, (
                f"Structural video self-attn starved at bias={bias}: {video_self_attn_preserved_geom:.4f}"
            )

        # 5x too-loud V_stem must RMS-match to the EXACT same V_text scale and yield identical output!
        ctx_loud = BrickDialRuntimeContext(
            _look_stack(1.0, bias, lse_anchor="text"),
            BrickDialReceipt(plan_id=f"look_loud_{bias}"),
            spatial_mask=face_mask_vol.reshape(-1),
        )
        o_loud, _ = ctx_loud.compute_pre_out_proj_attention(
            q, k_base, v_base, block_idx=35, layout=layout,
            stem_kv_by_row={"face_glow": (k_stem_raw, v_stem_base * 5.0)},  # 5x too loud!
        )
        assert o_loud is not None
        assert float((o_quiet - o_loud).abs().max().item()) < 5e-5

    assert in_deltas[0] < in_deltas[1] < in_deltas[2] < in_deltas[3] < in_deltas[4]

    # Direct contrast vs `lse_anchor='base'` at bias=+2.0:
    # `lse_anchor='base'` gives 88.1% of TOTAL mass (leaving only ~11.9% video self-attn on geometry heads),
    # whereas `lse_anchor='text'` gives 88.1% of TEXT cross-attn while preserving >90% video self-attn on geometry heads!
    rec_base_anc = BrickDialReceipt(plan_id="look_base_anc")
    ctx_base_anc = BrickDialRuntimeContext(
        _look_stack(1.0, 2.0, lse_anchor="base"),
        rec_base_anc,
        spatial_mask=face_mask_vol.reshape(-1),
    )
    o_base_anc, _ = ctx_base_anc.compute_pre_out_proj_attention(
        q, k_base, v_base, block_idx=35, layout=layout, stem_kv_by_row={"face_glow": (k_stem_raw, v_stem_base)},
    )
    assert o_base_anc is not None
    sh_base_anc = [s for s in rec_base_anc.measured_shares_list() if s["group_id"] == "face_glow"][0]
    assert sh_base_anc["assigned_mean"] == pytest.approx(1.0 / (1.0 + math.exp(-2.0)), abs=1e-4)

    # Verify match_stem_v_rms restores exact per-head V_text RMS from 5x mismatch
    v_matched = match_stem_v_rms(v_stem_base * 0.2, v_text)
    rms_text = torch.sqrt(v_text.pow(2).mean(dim=(-2, -1)))
    rms_matched = torch.sqrt(v_matched.pow(2).mean(dim=(-2, -1)))
    assert torch.allclose(rms_matched, rms_text, rtol=1e-4, atol=1e-4)

    # 2. Full MAINodes_H3BrickDial end-to-end with real H3BrickDialStemProvider + per-block Text AdaLN (SEG_TAG['text']=1)
    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)

    class _AdalnProj(nn.Module):
        def __init__(self, t_dim: int, hidden: int) -> None:
            super().__init__()
            self.expand, self.modalities, self.hidden = 6, 3, hidden
            self.linear = nn.Linear(t_dim, 6 * hidden * 3, bias=True)
            with torch.no_grad():
                self.linear.weight.zero_()
                self.linear.bias.zero_()
                # Populate ONLY modality row 1 (text, SEG_TAG['text']==1) with distinct non-zero shift & scale!
                base_off = 1 * (6 * hidden)
                self.linear.bias[base_off : base_off + hidden] = 0.75
                self.linear.bias[base_off + hidden : base_off + 2 * hidden] = 1.5

        def forward(self, t_emb: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            x = self.linear(t_emb).view(t_emb.shape[0] * self.modalities, self.expand * self.hidden)
            return x.chunk(self.expand, dim=-1)

    class _LookAttn(nn.Module):
        def __init__(self, hidden: int, n_heads: int, h_dim: int, gen: torch.Generator) -> None:
            super().__init__()
            self.heads, self.head_dim = n_heads, h_dim
            inner = n_heads * h_dim
            self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False)
            self.q_norm, self.k_norm = _RMSNorm(h_dim), _RMSNorm(h_dim)
            self.out_proj = nn.Linear(inner, hidden, bias=False)
            with torch.no_grad():
                self.qkv_proj.weight.normal_(0.0, 0.2, generator=gen)
                self.out_proj.weight.normal_(0.0, 0.2, generator=gen)

        def forward(self, x: Any, rope_freqs: Any = None, transformer_options: Any = None) -> torch.Tensor:
            xt = x.pop() if isinstance(x, list) else x
            s, inner = int(xt.shape[0]), self.heads * self.head_dim
            qb, kb, vb = self.qkv_proj(xt).split(inner, dim=-1)
            qb = self.q_norm(qb.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
            kb = self.k_norm(kb.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
            vb = vb.view(s, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
            ob = F.scaled_dot_product_attention(qb, kb, vb, scale=float(self.head_dim) ** -0.5)
            return self.out_proj(ob.squeeze(0).transpose(0, 1).reshape(s, inner))

    class _LookBlock(nn.Module):
        def __init__(self, hidden: int, t_dim: int, n_heads: int, h_dim: int, gen: torch.Generator) -> None:
            super().__init__()
            self.norm1 = _RMSNorm(hidden)
            self.adaln_proj = _AdalnProj(t_dim, hidden)
            self.attn = _LookAttn(hidden, n_heads, h_dim, gen)

    class _LookDiT(nn.Module):
        def __init__(self, hidden: int = 64, text_dim: int = 32, t_dim: int = 16, n_heads: int = 4, h_dim: int = 16) -> None:
            super().__init__()
            gen = torch.Generator(device="cpu").manual_seed(909)
            self.hidden_size = hidden
            self.condition_proj = nn.Linear(text_dim, hidden, bias=False)
            self.token_refiner = _RMSNorm(hidden)
            with torch.no_grad():
                self.condition_proj.weight.normal_(0.0, 0.2, generator=gen)
            self.blocks = nn.ModuleList([_LookBlock(hidden, t_dim, n_heads, h_dim, gen) for _ in range(50)])
            self.time_emb_calls = 0

        def _time_embedding(self, unique_t: list[float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            self.time_emb_calls += 1
            return torch.full((len(unique_t), 16), float(unique_t[0]), device=device, dtype=dtype)

    class _Patcher:
        def __init__(self, dm: nn.Module) -> None:
            self.diffusion_model = dm
            self.model_options: dict = {"transformer_options": {}}
            self.object_patches: dict = {}
            self.wrappers: dict = {}

        def clone(self) -> "_Patcher":
            c = _Patcher(self.diffusion_model)
            c.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
            c.object_patches = dict(self.object_patches)
            c.wrappers = dict(self.wrappers)
            return c

        def get_model_object(self, name: str) -> Any:
            return self.diffusion_model if name == "diffusion_model" else None

        def add_wrapper_with_key(self, _wtype: Any, key: str, fn: Any) -> None:
            self.wrappers[key] = fn

        def add_object_patch(self, key: str, fn: Any) -> None:
            self.object_patches[key] = fn

    class _Clip:
        def tokenize(self, text: str) -> dict:
            return {"q": [ord(c) % 64 for c in text[:8]]}

        def encode_from_tokens_scheduled(self, tokens: dict) -> list:
            g = torch.Generator(device="cpu").manual_seed(sum(tokens["q"]) + 7)
            return [[torch.randn((1, 6, 32), generator=g), {}]]

    dm = _LookDiT()
    patcher = _Patcher(dm)
    x_2d = torch.randn((seq_len, 64))
    out_base_b35 = dm.blocks[35].attn.forward(x_2d.clone(), transformer_options={"minimax_h3_layout": layout})

    # Neutral strength == 0.0 -> exact identity bypass (diff == 0.0, zero clone)
    dial_node = MAINodes_H3BrickDial()
    rack_zero = json.dumps({"v": 1, "enabled": True, "rows": [{
        "id": "face_glow", "on": True, "solo": False,
        "source": {"kind": "text", "text": "molten gold"}, "strength": 0.0,
        "eq": [0.0, 0.0, 1.0], "receive": ["video"],
        "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }]})
    m_zero, _ = dial_node.apply(model=patcher, rack=rack_zero, clip=_Clip(), spatial_mask=face_mask_vol)
    assert m_zero is patcher

    # Active default rack (NO explicit lse_anchor key!) -> H3BrickDialStemProvider auto-activates `lse_text` anchoring + V_text RMS + Text AdaLN!
    rack_active = json.dumps({"v": 1, "enabled": True, "rows": [{
        "id": "face_glow", "on": True, "solo": False,
        "source": {"kind": "text", "text": "molten gold"}, "strength": 1.0, "logit_bias": 2.0,
        "eq": [0.0, 0.0, 1.0], "receive": ["video"],
        "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }]})
    patched, _ = dial_node.apply(model=patcher, rack=rack_active, clip=_Clip(), spatial_mask=face_mask_vol)
    rcpt = patched.model_options["transformer_options"][BRICK_DIALS_RECEIPT_KEY]
    b35_fwd = patched.object_patches["diffusion_model.blocks.35.attn.forward"]
    wrap_fn = patched.wrappers[BRICK_DIALS_WRAPPER_KEY]
    out_b35 = wrap_fn(
        lambda x, ts, ctx, topts: b35_fwd(x, transformer_options=topts),
        x_2d.clone(), torch.tensor([500.0]), None, {"minimax_h3_layout": layout, "cond_or_uncond": [0]},
    )
    assert dm.time_emb_calls == 1  # Per-block text AdaLN ran cleanly using dm._time_embedding!
    sh_b35 = [s for s in rcpt.measured_shares_list() if s["group_id"] == "face_glow" and s["band"] == 2][0]
    assert 0.10 <= sh_b35["assigned_mean"] <= 0.85  # Strong text-anchored share while preserving video self-attn!
    # Outside face mask diff is exact 0.0!
    assert float((out_b35[outside_idx] - out_base_b35[outside_idx]).abs().max().item()) == 0.0
    assert float((out_b35[inside_idx] - out_base_b35[inside_idx]).abs().mean().item()) > 0.005

    # 3. lse_anchor schema roundtrip, H3AudioReactiveDialMask preservation, plan_id & invalid value guard
    row_anc = {
        "id": "anc_row", "on": True, "solo": False,
        "source": {"kind": "text", "text": "cyber neon"}, "strength": 1.0, "logit_bias": -2.0, "lse_anchor": "text",
        "eq": [0.0, 0.0, 1.0], "receive": ["video"],
        "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }
    rack_anc = json.dumps({"v": 1, "enabled": True, "rows": [row_anc]})
    en_a, rows_a = parse_rack_json(rack_anc)
    assert rows_a[0].lse_anchor == "text" and rows_a[0].logit_bias == -2.0
    _, inj_rack, _ = MAINodes_H3AudioReactiveDialMask().generate(curve_mode="constant_one", num_frames=17, rack=rack_anc, row_index=0)
    _, rows_inj = parse_rack_json(inj_rack)
    assert rows_inj[0].lse_anchor == "text" and rows_inj[0].logit_bias == -2.0
    assert compute_plan_id(canonicalize_stack(en_a, rows_a)) != compute_plan_id(
        canonicalize_stack(*parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": [dict(row_anc, lse_anchor="base")]})))
    )
    with pytest.raises(ValueError, match="lse_anchor"):
        parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": [dict(row_anc, lse_anchor="bogus")]}))


def test_brick_dials_stem_manifold_propagation_multi_block_contract() -> None:
    """Real-contract CPU test: `H3BrickDialStemProvider` propagates stem text through `blocks[0..b-1]`."""
    import json
    import types
    import torch.nn as nn
    import torch.nn.functional as F

    from brick_dials_nodes import MAINodes_H3BrickDial
    from brick_dials_receipts import BRICK_DIALS_WRAPPER_KEY
    from brick_dials_stem_manifold import (
        _project_block_stem_kv,
        apply_split_half_partial_rope,
        build_text_rope_cos_sin,
        propagate_stem_text_blocks,
    )

    hidden, text_dim, t_dim, n_heads, h_dim, ffn_dim = 64, 32, 16, 4, 16, 96
    n_blocks = 36

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)

    class _SwiGLUMLP(nn.Module):
        def __init__(self, d_in: int, d_ffn: int, gen: torch.Generator) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d_in, d_ffn * 2, bias=False)
            self.fc2 = nn.Linear(d_ffn, d_in, bias=False)
            self.fc1._audio_token_slice = (2, 4)  # Verify stem propagation masks & restores audio slice!
            with torch.no_grad():
                self.fc1.weight.normal_(0.0, 0.15, generator=gen)
                self.fc2.weight.normal_(0.0, 0.15, generator=gen)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert self.fc1._audio_token_slice is None, "audio_token_slice must be masked during stem propagation!"
            a, b = self.fc1(x).chunk(2, dim=-1)
            return self.fc2(F.silu(a) * b)

    class _FullAdalnProj(nn.Module):
        def __init__(self, td: int, d: int, gen: torch.Generator) -> None:
            super().__init__()
            self.expand, self.modalities, self.hidden = 6, 3, d
            self.linear = nn.Linear(td, 6 * d * 3, bias=True)
            with torch.no_grad():
                self.linear.weight.normal_(0.0, 0.08, generator=gen)
                self.linear.bias.zero_()
                # Populate modality row 1 (SEG_TAG['text'] == 1) with non-zero shift/scale/gate for MSA & MLP
                off = 1 * (6 * d)
                self.linear.bias[off + 0 * d : off + 1 * d] = 0.08   # shift_msa
                self.linear.bias[off + 1 * d : off + 2 * d] = 0.12   # scale_msa
                self.linear.bias[off + 2 * d : off + 3 * d] = 0.35   # gate_msa
                self.linear.bias[off + 3 * d : off + 4 * d] = -0.05  # shift_mlp
                self.linear.bias[off + 4 * d : off + 5 * d] = 0.10   # scale_mlp
                self.linear.bias[off + 5 * d : off + 6 * d] = 0.30   # gate_mlp

        def forward(self, t_emb: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            x = self.linear(F.silu(t_emb)).view(t_emb.shape[0] * self.modalities, self.expand * self.hidden)
            return x.chunk(self.expand, dim=-1)

    class _FullAttn(nn.Module):
        def __init__(self, d: int, heads: int, hd: int, gen: torch.Generator) -> None:
            super().__init__()
            self.heads, self.head_dim = heads, hd
            inner = heads * hd
            self.qkv_proj = nn.Linear(d, inner * 3, bias=False)
            self.q_norm, self.k_norm = _RMSNorm(hd), _RMSNorm(hd)
            self.out_proj = nn.Linear(inner, d, bias=False)
            self.qkv_proj._audio_token_slice = (1, 3)
            with torch.no_grad():
                self.qkv_proj.weight.normal_(0.0, 0.15, generator=gen)
                self.out_proj.weight.normal_(0.0, 0.15, generator=gen)

        def forward(self, x: Any, rope_freqs: Any = None, transformer_options: Any = None) -> torch.Tensor:
            xt = x.pop() if isinstance(x, list) else x
            s, inner = int(xt.shape[0]), self.heads * self.head_dim
            qb, kb, vb = self.qkv_proj(xt).split(inner, dim=-1)
            qb = self.q_norm(qb.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
            kb = self.k_norm(kb.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
            vb = vb.view(s, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
            ob = F.scaled_dot_product_attention(qb, kb, vb, scale=float(self.head_dim) ** -0.5)
            return self.out_proj(ob.squeeze(0).transpose(0, 1).reshape(s, inner))

    class _FullDiTBlock(nn.Module):
        def __init__(self, gen: torch.Generator) -> None:
            super().__init__()
            self.norm1 = _RMSNorm(hidden)
            self.norm2 = _RMSNorm(hidden)
            self.attn = _FullAttn(hidden, n_heads, h_dim, gen)
            self.mlp = _SwiGLUMLP(hidden, ffn_dim, gen)
            self.adaln_proj = _FullAdalnProj(t_dim, hidden, gen)

    class _FullDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            gen = torch.Generator(device="cpu").manual_seed(20261221)
            self.hidden_size = hidden
            self.condition_proj = nn.Linear(text_dim, hidden, bias=False)
            self.token_refiner = _RMSNorm(hidden)
            self.rope = nn.Module()
            self.rope.register_buffer("inv_freq", torch.tensor([1.0, 0.25], dtype=torch.float32))  # 3*2*2 = 12 <= 16
            with torch.no_grad():
                self.condition_proj.weight.normal_(0.0, 0.2, generator=gen)
            self.blocks = nn.ModuleList([_FullDiTBlock(gen) for _ in range(n_blocks)])
            self.time_emb_calls = 0

        def _time_embedding(self, unique_t: list[float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            self.time_emb_calls += 1
            t0 = float(unique_t[0])
            return torch.linspace(0.2 + t0, 1.0 + t0, t_dim, device=device, dtype=dtype).unsqueeze(0)

    class _Patcher:
        def __init__(self, dm_obj: nn.Module) -> None:
            self.diffusion_model = dm_obj
            self.model_options: dict = {"transformer_options": {}}
            self.object_patches: dict = {}
            self.wrappers: dict = {}

        def clone(self) -> "_Patcher":
            c = _Patcher(self.diffusion_model)
            c.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
            c.object_patches = dict(self.object_patches)
            c.wrappers = dict(self.wrappers)
            return c

        def get_model_object(self, name: str) -> Any:
            return self.diffusion_model if name == "diffusion_model" else None

        def add_wrapper_with_key(self, _wtype: Any, key: str, fn: Any) -> None:
            self.wrappers[key] = fn

        def add_object_patch(self, key: str, fn: Any) -> None:
            self.object_patches[key] = fn

    class _Clip:
        def tokenize(self, text: str) -> dict:
            return {"q": [ord(c) % 64 for c in text[:10]]}

        def encode_from_tokens_scheduled(self, tokens: dict) -> list:
            g = torch.Generator(device="cpu").manual_seed(sum(tokens["q"]) + 31)
            return [[torch.randn((1, 8, text_dim), generator=g), {}]]

    dm = _FullDiT()
    patcher = _Patcher(dm)
    clip = _Clip()
    rack_look = json.dumps({"v": 1, "enabled": True, "rows": [{
        "id": "molten_gold", "on": True, "solo": False,
        "source": {"kind": "text", "text": "molten gold solar fire"}, "strength": 1.0, "logit_bias": 3.0,
        "lse_anchor": "text", "eq": [0.0, 0.0, 1.0], "receive": ["video"],
        "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }]})

    # 1. Exact independent reference forward through blocks[0..35] for text tokens
    raw_emb = clip.encode_from_tokens_scheduled(clip.tokenize("molten gold solar fire"))[0][0][0]
    h_0 = dm.token_refiner(dm.condition_proj(raw_emb))
    t_v = 0.65
    t_emb_ref = torch.linspace(0.2 + t_v, 1.0 + t_v, t_dim).unsqueeze(0)
    rope_ref = build_text_rope_cos_sin(dm, int(h_0.shape[0]), torch.device("cpu"))
    assert rope_ref is not None

    h_ref = h_0.clone()
    h_ref_at_35 = None
    k_ref_35 = v_ref_35 = None
    for bi in range(n_blocks):
        blk = dm.blocks[bi]
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = [m[1] for m in blk.adaln_proj(t_emb_ref)]
        if bi == 35:
            h_ref_at_35 = h_ref.clone()
        hi = blk.norm1(h_ref) * (1.0 + sc_msa) + s_msa
        q_f, k_f, v_f = blk.attn.qkv_proj(hi).split(hidden, dim=-1)
        q3 = apply_split_half_partial_rope(blk.attn.q_norm(q_f.view(8, n_heads, h_dim)), rope_ref)
        k3 = apply_split_half_partial_rope(blk.attn.k_norm(k_f.view(8, n_heads, h_dim)), rope_ref)
        v3 = v_f.view(8, n_heads, h_dim)
        qb = q3.transpose(0, 1).unsqueeze(0)
        kb = k3.transpose(0, 1).unsqueeze(0)
        vb = v3.transpose(0, 1).unsqueeze(0)
        if bi == 35:
            k_ref_35, v_ref_35 = kb.clone(), vb.clone()
            break
        ao = F.scaled_dot_product_attention(qb, kb, vb, scale=float(h_dim) ** -0.5)
        h_ref = h_ref + g_msa * blk.attn.out_proj(ao.squeeze(0).transpose(0, 1).reshape(8, hidden))
        hm = blk.norm2(h_ref) * (1.0 + sc_mlp) + s_mlp
        a_m, b_m = blk.mlp.fc1(hm).chunk(2, dim=-1)
        h_ref = h_ref + g_mlp * blk.mlp.fc2(F.silu(a_m) * b_m)

    # 2. Direct `propagate_stem_text_blocks` parity vs exact reference & contrast vs raw Block-0 `h_0`
    kv_prop, h_prop = propagate_stem_text_blocks(
        dm, h_0, [30, 35], text_t=t_v, device=torch.device("cpu"), dtype=torch.float32, return_hidden=True
    )
    assert float((h_prop[35] - h_ref_at_35).abs().max().item()) < 1e-4
    assert float((kv_prop[35][0] - k_ref_35).abs().max().item()) < 1e-4
    assert float((kv_prop[35][1] - v_ref_35).abs().max().item()) < 1e-4

    # Must differ substantially from raw Block-0 `h_0` fed directly into Block 35!
    s35, sc35 = [m[1] for m in dm.blocks[35].adaln_proj(t_emb_ref)[:2]]
    k_raw_b0, v_raw_b0 = _project_block_stem_kv(
        dm.blocks[35], h_0, torch.device("cpu"), torch.float32, text_adaln=(s35, sc35), rope_cos_sin=rope_ref
    )
    assert float((h_prop[35] - h_0).abs().max().item()) > 0.1
    assert float((kv_prop[35][1] - v_raw_b0).abs().max().item()) > 0.05
    # Verify `_audio_token_slice` restored cleanly across all blocks!
    assert dm.blocks[0].attn.qkv_proj._audio_token_slice == (1, 3)
    assert dm.blocks[0].mlp.fc1._audio_token_slice == (2, 4)

    # 3. End-to-end `MAINodes_H3BrickDial` + `dm_wrapper` single-slot cache reuse & `finally:` cleanup!
    dm.time_emb_calls = 0
    patched, _ = MAINodes_H3BrickDial().apply(model=patcher, rack=rack_look, clip=clip)
    wrap_fn = patched.wrappers[BRICK_DIALS_WRAPPER_KEY]
    layout = types.SimpleNamespace(
        segments=[(0, 6, "text"), (6, 10, "audio"), (10, 26, "video")],
        seq_len=26, latent_t=2, latent_h=2, latent_w=4,
    )
    x_2d = torch.randn((26, hidden))
    captured_provider: list[Any] = []

    def _run_look_blocks(x, ts, ctx_arg, topts):
        captured_provider.append(topts[BRICK_DIALS_WRAPPER_KEY]["ctx"].stem_provider)
        out_30 = patched.object_patches["diffusion_model.blocks.30.attn.forward"](x.clone(), transformer_options=topts)
        out_35 = patched.object_patches["diffusion_model.blocks.35.attn.forward"](x.clone(), transformer_options=topts)
        # Single-slot cache populated during the step (all active blocks 30..35 cached on first call!)
        assert len(captured_provider[0]._step_kv_cache) == 6
        return out_30, out_35

    out_30, out_35 = wrap_fn(
        _run_look_blocks, x_2d, torch.tensor([350.0]), None, {"minimax_h3_layout": layout, "cond_or_uncond": [0]}
    )
    provider = captured_provider[0]
    assert dm.time_emb_calls == 1  # Computed ONCE for the entire step (blocks 30..35 reused cache)!
    assert len(provider._step_kv_cache) == 0 and provider._step_cache_key is None  # 0 retained tensors after finally!
    assert torch.isfinite(out_30).all() and torch.isfinite(out_35).all()

    # Exception inside forward MUST still clear per-step cache (0 retained tensors)!
    def _fail_after_b30(x, ts, ctx_arg, topts):
        patched.object_patches["diffusion_model.blocks.30.attn.forward"](x.clone(), transformer_options=topts)
        assert len(provider._step_kv_cache) == 6
        raise RuntimeError("simulated cancel")

    with pytest.raises(RuntimeError, match="simulated cancel"):
        wrap_fn(_fail_after_b30, x_2d, torch.tensor([200.0]), None, {"minimax_h3_layout": layout, "cond_or_uncond": [0]})
    assert dm.time_emb_calls == 2
    assert len(provider._step_kv_cache) == 0 and provider._step_cache_key is None




