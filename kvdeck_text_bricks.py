"""KVDeck Text Bricks for MiniMax-H3 (`Qwen3-VL-32B`) in ComfyUI-MAINodes.

Zero edits to ComfyUI core. Self-contained runtime engine + 10 ergonomic nodes:
  1. MAINodes_H3TextBrickCompile  — compile reusable [World]/[Cast]/[Location]/[Camera]
                                    prompt blocks (+ optional ref image) into cached
                                    KVDECK_TEXT_BRICK objects (FP8/BF16, RAM LRU,
                                    T0 sink-primer stripping, pre-RoPE k_raw).
  2. MAINodes_H3SceneBankStore    — 3-Lane Storyboard Memory Bus (T0 pinned Cast/World,
                                    T1 named Location slots yoinked to CPU RAM and
                                    reloaded on return, storing both KVDECK_TEXT_BRICK
                                    and optional keyframe LATENT for Geiru interop).
  3. MAINodes_H3TextBrickAssemble — assemble T0 + selected T1 + optional bricks + live
                                    T2 [Shot Action] suffix into valid ComfyUI
                                    CONDITIONING preserving minimax_token_tags,
                                    minimax_refs, and kvdeck_brick_spans.
  4. MAINodes_H3TextBrickSaveLoad — zero-pickle .kvb.safetensors + .kvb.json disk I/O.
  5. MAINodes_H3DiTBrickKeystone  — orthogonal DiT text-segment Dual-Keystone weight
                                    patcher defaulting to Top-8 strided blocks
                                    (16,20,24,28,32,36,40,44) with chain-safe additive
                                    composition on top of geiru_context_suite's
                                    GeiruKeystoneAttention.
  6. MAINodes_H3PromptCardPatcher — Part 2 local OpenAI-compatible / kvdeckd
                                    incremental single-card prompt-writer patcher
                                    with canonical hashing and B10 dependency tombstones.
  7. MAINodes_H3RetconShear       — RetconShear (B10) world-state entity excision
                                    (true entity omission, anti-pink-elephant,
                                    bidirectional ADD -> DELETE lifecycle, verbatim S1
                                    doorway-framing preservation), post-mutation exit
                                    anchor selector (lat_post), eye-safe connected-
                                    component zero-residual verification, SHA-256
                                    receipt generation, and ContextNoise x KA safety
                                    diagnostics.
  8. MAINodes_H3XAttnSalienceTap  — read-only, bit-exact internal Q_video x K_text
                                    cross-attention subject salience tap on MiniMax-H3
                                    Top-8 blocks during Source Clip 1 generation (zero
                                    SAM/DINO/manual masks, <150 MB transient VRAM,
                                    ~75 KB CPU H3_SALIENCE_HANDLE).
  9. MAINodes_H3DynamicRoomBrick  — Step-0 static room lock + internal Q_video x K_text
                                    subject auto-shear (`log(0.01) = -4.605` additive
                                    softmax logit bias across all DiT blocks + KA(20)
                                    on Top-8), 100% --lowvram / block-streaming /
                                    Kijai list-handoff safe.
 10. MAINodes_H3SurgicalRetake    — zero-SAM, zero-retraining intra-clip surgical video
                                    re-take with connected-component satellite pruning,
                                    exact causal-VAE boundary lock, 3 stiffness presets
                                    (`micro_tweak`, `surgical_retake`, `bold_reperformance`),
                                    feathered quantized per-token AdaLN mask `M_soft`,
                                    and 1-pass self-pinned clean-clip Room KV (+0 extra
                                    sequence tokens, --lowvram Kijai block-streaming safe).
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import types
import urllib.error
import urllib.request
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .h3_surgical_retake_math import (
        DEFAULT_H3_AUDIO_T,
        DEFAULT_H3_EDIT_START_FRAME,
        DEFAULT_H3_FLOW_SHIFT,
        DEFAULT_H3_LAT_T,
        DEFAULT_H3_TOTAL_FRAMES,
        DEFAULT_H3_TOTAL_STEPS,
        DEFAULT_MIN_COMPONENT_RATIO,
        DEFAULT_ROOM_KV_TAPER_END_FRAC,
        DEFAULT_SURGICAL_DILATE_SPATIAL,
        DEFAULT_SURGICAL_DILATE_TEMPORAL,
        DEFAULT_SURGICAL_FEATHER_SIGMA,
        DEFAULT_SURGICAL_FEATHER_TEMPORAL,
        DEFAULT_SURGICAL_QUANT_LEVELS,
        DEFAULT_SURGICAL_TAU,
        SURGICAL_RETAKE_PRESET_NAMES,
        SURGICAL_RETAKE_PRESETS,
        SURGICAL_RETAKE_SCHEMA_VERSION,
        build_audio_temporal_mask_np,
        build_surgical_retake_mask_np,
        compute_h3_flow_sigmas_np,
        compute_masked_const_velocity_jacobian_step,
        compute_room_kv_step_gate,
        h3_causal_chunk_boundaries,
        pixel_frame_to_h3_latent_index,
        prune_connected_components_2d,
        resolve_surgical_retake_preset,
        slice_flow_sigmas_for_t_edit,
        snap_pixel_frame_to_h3_latent_boundary,
    )
except ImportError:
    from h3_surgical_retake_math import (  # type: ignore[no-redef]
        DEFAULT_H3_AUDIO_T,
        DEFAULT_H3_EDIT_START_FRAME,
        DEFAULT_H3_FLOW_SHIFT,
        DEFAULT_H3_LAT_T,
        DEFAULT_H3_TOTAL_FRAMES,
        DEFAULT_H3_TOTAL_STEPS,
        DEFAULT_MIN_COMPONENT_RATIO,
        DEFAULT_ROOM_KV_TAPER_END_FRAC,
        DEFAULT_SURGICAL_DILATE_SPATIAL,
        DEFAULT_SURGICAL_DILATE_TEMPORAL,
        DEFAULT_SURGICAL_FEATHER_SIGMA,
        DEFAULT_SURGICAL_FEATHER_TEMPORAL,
        DEFAULT_SURGICAL_QUANT_LEVELS,
        DEFAULT_SURGICAL_TAU,
        SURGICAL_RETAKE_PRESET_NAMES,
        SURGICAL_RETAKE_PRESETS,
        SURGICAL_RETAKE_SCHEMA_VERSION,
        build_audio_temporal_mask_np,
        build_surgical_retake_mask_np,
        compute_h3_flow_sigmas_np,
        compute_masked_const_velocity_jacobian_step,
        compute_room_kv_step_gate,
        h3_causal_chunk_boundaries,
        pixel_frame_to_h3_latent_index,
        prune_connected_components_2d,
        resolve_surgical_retake_preset,
        slice_flow_sigmas_for_t_edit,
        snap_pixel_frame_to_h3_latent_boundary,
    )

log = logging.getLogger("MAINodes.kvdeck_text_bricks")

# =============================================================================
# Constants & Schema
# =============================================================================

QWEN3VL_32B_NUM_LAYERS = 50
QWEN3VL_32B_HIDDEN_SIZE = 5120
QWEN3VL_32B_INTERMEDIATE_SIZE = 25600
QWEN3VL_32B_NUM_HEADS = 64
QWEN3VL_32B_NUM_KV_HEADS = 8
QWEN3VL_32B_HEAD_DIM = 128
QWEN3VL_32B_ROPE_THETA = 5_000_000.0
QWEN3VL_32B_ROPE_DIMS = (24, 20, 20)

KVB_SCHEMA_VERSION = "kvdeck.h3.text_brick.v1"
KVCORE_MANIFEST_VERSION = "kvcore.prompt_cards.b10.v1"
RETCONSHEAR_SCHEMA_VERSION = "kvdeck.retconshear.b10.v1"
DYN_ROOM_BRICK_SCHEMA_VERSION = "kvdeck.dynamic_room_brick.v3"

DEFAULT_T0_PRIMER_TEXT = "Scene description and visual continuity notes:\n"
DIT_KEYSTONE_WRAPPER_KEY = "mainodes_kvdeck_dit_brick_keystone"
DYN_ROOM_BRICK_WRAPPER_KEY = "mainodes_kvdeck_dynamic_room_brick"
SALIENCE_TAP_WRAPPER_KEY = "mainodes_kvdeck_xattn_salience_tap"
SURGICAL_RETAKE_WRAPPER_KEY = "mainodes_kvdeck_h3_surgical_retake_kv"

DIT_KEYSTONE_BLOCK_MODES = ("top8_strided", "top16_strided", "all_50", "custom")
DIT_KEYSTONE_TOP8_STRIDED_BLOCKS = (16, 20, 24, 28, 32, 36, 40, 44)
DIT_KEYSTONE_TOP16_STRIDED_BLOCKS = (14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44)
DIT_KEYSTONE_DEFAULT_BLOCKS_STR = "16,20,24,28,32,36,40,44"

DEFAULT_SALIENCE_ENTITY_KEYWORDS = (
    "<Subject 1>, <Subject 2>, penguin, clown, flask, bottle, potion, apple"
)
DEFAULT_SALIENCE_CAPTURE_START_FRAC = 0.20
DEFAULT_SALIENCE_CAPTURE_END_FRAC = 0.80
DEFAULT_SALIENCE_QUERY_CHUNK_SIZE = 1024
DEFAULT_SALIENCE_HEAD_CHUNK_SIZE = 4

DEFAULT_DYN_ROOM_BALANCE = 20.0
DEFAULT_DYN_ROOM_GATE_START_FRAC = 0.0
DEFAULT_DYN_ROOM_GATE_END_FRAC = 0.85
DEFAULT_DYN_ROOM_RAMP_IN_FRAC = 0.0
DEFAULT_DYN_ROOM_TAPER_OUT_FRAC = 0.05
DEFAULT_DYN_ROOM_AUTOSHEAR_ALPHA = 0.99
DEFAULT_DYN_ROOM_AUTOSHEAR_TAU = 0.42
DEFAULT_DYN_ROOM_AUTOSHEAR_TEMP = 0.05

DYN_ROOM_BRICK_PRESET_NAMES = (
    "wide_lock_free_subject",
    "cinematic_reframe",
    "loose_story_beat",
    "static_tripod_lock",
    "custom",
)

DYN_ROOM_BRICK_PRESETS: Dict[str, Dict[str, Any]] = {
    "wide_lock_free_subject": {
        "gate_start_frac": 0.0,
        "gate_end_frac": 0.85,
        "ramp_in_frac": 0.0,
        "taper_out_frac": 0.05,
        "autoshear_alpha": 0.99,
        "autoshear_tau": 0.42,
        "autoshear_temp": 0.05,
        "balance": 20.0,
        "shear_all_blocks": True,
    },
    "cinematic_reframe": {
        "gate_start_frac": 0.10,
        "gate_end_frac": 0.85,
        "ramp_in_frac": 0.0,
        "taper_out_frac": 0.05,
        "autoshear_alpha": 0.99,
        "autoshear_tau": 0.42,
        "autoshear_temp": 0.05,
        "balance": 20.0,
        "shear_all_blocks": True,
    },
    "loose_story_beat": {
        "gate_start_frac": 0.25,
        "gate_end_frac": 0.85,
        "ramp_in_frac": 0.05,
        "taper_out_frac": 0.05,
        "autoshear_alpha": 0.85,
        "autoshear_tau": 0.50,
        "autoshear_temp": 0.06,
        "balance": 20.0,
        "shear_all_blocks": True,
    },
    "static_tripod_lock": {
        "gate_start_frac": 0.0,
        "gate_end_frac": 1.0,
        "ramp_in_frac": 0.0,
        "taper_out_frac": 0.0,
        "autoshear_alpha": 0.0,
        "autoshear_tau": 0.42,
        "autoshear_temp": 0.05,
        "balance": 20.0,
        "shear_all_blocks": False,
    },
}

CONTEXT_NOISE_KA_MASK_CUTOFF = 0.50
CONTEXT_NOISE_HIGH_MASK_WARN = 0.60
CONTEXT_NOISE_SAFE_MAX = 0.45

BRICK_ROLES = ("world", "cast", "location", "camera", "custom")
KV_DTYPES = ("fp8_e4m3fn", "bf16", "fp32")
ASSEMBLE_MODES = (
    "mode2a_prefix_lock",
    "mode1b_mid_swap_0pct",
    "mode2b_cacheblend_10pct",
)
SCENE_BANK_ACTIONS = (
    "store_location_t1",
    "pin_t0",
    "select_location",
    "yoink_location_to_ram",
    "clear_locations",
)


def _resolve_kv_dtype(name: str) -> torch.dtype:
    key = str(name or "bf16").strip().lower()
    if key in ("fp8", "fp8_e4m3fn", "float8_e4m3fn"):
        if hasattr(torch, "float8_e4m3fn"):
            return torch.float8_e4m3fn
        return torch.bfloat16
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported kv_dtype: {name!r} (expected one of {KV_DTYPES})")


def _dtype_to_name(dtype: Optional[torch.dtype]) -> str:
    if dtype is None:
        return "fp32"
    if hasattr(torch, "float8_e4m3fn") and dtype == torch.float8_e4m3fn:
        return "fp8_e4m3fn"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    return "fp32"


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# =============================================================================
# 1. Exact Rectangular & Sparse Causal Masks (Runtime Fix for llama.py:1102)
# =============================================================================

def build_rectangular_causal_mask(
    seq_len: int,
    past_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Exact rectangular causal mask of shape [seq_len, past_len + seq_len].

    Query row `r` (absolute pos `past_len + r`) attends to keys `0 .. past_len + r`
    (`0.0`) and masks keys `>= past_len + r + 1` (`finfo(dtype).min / 4`).
    Fixes multi-token suffix prefill over cached KV without touching ComfyUI core.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if past_len < 0:
        raise ValueError(f"past_len must be >= 0, got {past_len}")
    neg_inf = torch.finfo(dtype).min / 4.0
    total_len = past_len + seq_len
    return torch.full(
        (seq_len, total_len),
        neg_inf,
        dtype=dtype,
        device=device,
    ).triu_(diagonal=past_len + 1)


def build_sparse_causal_mask(
    query_positions: Sequence[int] | torch.Tensor,
    key_positions: Sequence[int] | torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Exact causal mask [Q, K] where query at `p_q` attends iff `p_k <= p_q`."""
    q_pos = (
        query_positions.to(device=device, dtype=torch.long)
        if torch.is_tensor(query_positions)
        else torch.tensor(list(query_positions), device=device, dtype=torch.long)
    )
    k_pos = (
        key_positions.to(device=device, dtype=torch.long)
        if torch.is_tensor(key_positions)
        else torch.tensor(list(key_positions), device=device, dtype=torch.long)
    )
    neg_inf = torch.finfo(dtype).min / 4.0
    disallowed = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
    mask = torch.zeros((q_pos.shape[0], k_pos.shape[0]), dtype=dtype, device=device)
    mask.masked_fill_(disallowed, neg_inf)
    return mask


# =============================================================================
# 2. Exact Interleaved MRoPE & Uniform-Scalar-Delta K-Rotation
# =============================================================================

def compute_interleaved_mrope_freqs(
    head_dim: int,
    position_ids: torch.Tensor,
    theta: float = QWEN3VL_32B_ROPE_THETA,
    rope_dims: Optional[Sequence[int]] = QWEN3VL_32B_ROPE_DIMS,
    interleaved_mrope: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact replica of Qwen3-VL interleaved MRoPE `precompute_freqs_cis`.

    Accepts `position_ids` of shape `[1, L]` (1D text) or `[3, L]` (3D T/H/W MRoPE).
    Returns `(cos, sin_half, neg_sin_half)` compatible with ComfyUI `apply_rope`
    and pure-PyTorch `apply_split_half_rope`.
    """
    dev = device if device is not None else position_ids.device
    position_ids = position_ids.to(dev)
    theta_num = torch.arange(0, head_dim, 2, device=dev, dtype=torch.float64)
    inv_freq = 1.0 / (float(theta) ** (theta_num / float(head_dim)))

    inv_freq_exp = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
    pos_exp = position_ids[:, None, :].double()
    freqs = (inv_freq_exp @ pos_exp).transpose(1, 2)  # [axes, L, half] float64

    if rope_dims is not None and position_ids.shape[0] > 1 and interleaved_mrope:
        freqs_inter = freqs[0].clone()
        for axis_idx, offset in ((1, 1), (2, 2)):
            length = int(rope_dims[axis_idx]) * 3
            idx = slice(offset, length, 3)
            freqs_inter[..., idx] = freqs[axis_idx, ..., idx]
        emb = torch.cat((freqs_inter, freqs_inter), dim=-1)
        cos = emb.cos().float().unsqueeze(0)
        sin = emb.sin().float().unsqueeze(0)
    else:
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().float()
        sin = emb.sin().float()
        if rope_dims is not None and position_ids.shape[0] > 1:
            mrope_section = list(rope_dims) * 2
            cos = torch.cat(
                [m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))],
                dim=-1,
            ).unsqueeze(0)
            sin = torch.cat(
                [m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))],
                dim=-1,
            ).unsqueeze(0)
        else:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)

    half = sin.shape[-1] // 2
    return (cos, sin[..., :half], -sin[..., half:])


def apply_split_half_rope(
    x: torch.Tensor,
    freqs_cis: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Apply split-half RoPE to `x` [B, H, L, D] in float32, casting back to `x.dtype`."""
    cos, sin_half, _neg_sin = freqs_cis
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
    if sin_half.ndim == 3:
        sin_half = sin_half.unsqueeze(1)

    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    c1 = cos[..., :half].to(device=xf.device, dtype=torch.float32)
    c2 = cos[..., half:].to(device=xf.device, dtype=torch.float32)
    s = sin_half.to(device=xf.device, dtype=torch.float32)
    out1 = x1 * c1 - x2 * s
    out2 = x1 * s + x2 * c2
    return torch.cat((out1, out2), dim=-1).to(orig_dtype)


def rotate_keys_uniform_delta(
    k_rot: torch.Tensor,
    delta: int | float,
    head_dim: int = QWEN3VL_32B_HEAD_DIM,
    theta: float = QWEN3VL_32B_ROPE_THETA,
) -> torch.Tensor:
    """Exact uniform-scalar-Delta rotation for already-RoPE'd keys [B, H_kv, L, D].

    Mathematically exact for BOTH 1D text AND 3D interleaved MRoPE vision grids:
    shifting all three axes (T, H, W) by identical scalar `delta` shifts every
    frequency slot `d` by `delta * inv_freq[d]`, and 2D rotations commute.
    """
    if float(delta) == 0.0:
        return k_rot
    orig_dtype = k_rot.dtype
    dev = k_rot.device
    theta_num = torch.arange(0, head_dim, 2, device=dev, dtype=torch.float64)
    inv_freq = 1.0 / (float(theta) ** (theta_num / float(head_dim)))
    angles = float(delta) * inv_freq
    cos_d = angles.cos().view(1, 1, 1, -1)
    sin_d = angles.sin().view(1, 1, 1, -1)

    kf = k_rot.double()
    half = head_dim // 2
    k1 = kf[..., :half]
    k2 = kf[..., half:]
    out1 = k1 * cos_d - k2 * sin_d
    out2 = k1 * sin_d + k2 * cos_d
    return torch.cat((out1, out2), dim=-1).to(orig_dtype)


def _apply_mrope_fp64(
    k: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    theta: float,
    rope_dims: Optional[Sequence[int]],
    interleaved_mrope: bool,
) -> torch.Tensor:
    """Exact float64 interleaved MRoPE rotation for pre-RoPE unrotate/re-apply."""
    orig_dtype = k.dtype
    dev = k.device
    pos = position_ids.to(dev)
    theta_num = torch.arange(0, head_dim, 2, device=dev, dtype=torch.float64)
    inv_freq = 1.0 / (float(theta) ** (theta_num / float(head_dim)))
    freqs = (
        inv_freq[None, :, None].expand(pos.shape[0], -1, 1)
        @ pos[:, None, :].double()
    ).transpose(1, 2)
    if rope_dims is not None and pos.shape[0] > 1 and interleaved_mrope:
        freqs_inter = freqs[0].clone()
        for axis_idx, offset in ((1, 1), (2, 2)):
            idx = slice(offset, int(rope_dims[axis_idx]) * 3, 3)
            freqs_inter[..., idx] = freqs[axis_idx, ..., idx]
        ang = freqs_inter
    elif rope_dims is not None and pos.shape[0] > 1:
        ang = torch.cat(
            [m[i % 3] for i, m in enumerate(freqs.split(list(rope_dims), dim=-1))],
            dim=-1,
        )
    else:
        ang = freqs[0]
    cos_a = ang.cos().unsqueeze(0).unsqueeze(0)
    sin_a = ang.sin().unsqueeze(0).unsqueeze(0)
    kd = k.double()
    half = head_dim // 2
    k1, k2 = kd[..., :half], kd[..., half:]
    out = torch.cat((k1 * cos_a - k2 * sin_a, k1 * sin_a + k2 * cos_a), dim=-1)
    return out.to(orig_dtype)


def unrotate_keys_to_raw(
    k_rot: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int = QWEN3VL_32B_HEAD_DIM,
    theta: float = QWEN3VL_32B_ROPE_THETA,
    rope_dims: Optional[Sequence[int]] = QWEN3VL_32B_ROPE_DIMS,
    interleaved_mrope: bool = True,
) -> torch.Tensor:
    """Inverse interleaved MRoPE: recover exact post-`k_norm`, pre-RoPE `k_raw`."""
    return _apply_mrope_fp64(
        k_rot,
        -position_ids,
        head_dim=head_dim,
        theta=theta,
        rope_dims=rope_dims,
        interleaved_mrope=interleaved_mrope,
    )


def apply_mrope_from_raw(
    k_raw: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int = QWEN3VL_32B_HEAD_DIM,
    theta: float = QWEN3VL_32B_ROPE_THETA,
    rope_dims: Optional[Sequence[int]] = QWEN3VL_32B_ROPE_DIMS,
    interleaved_mrope: bool = True,
) -> torch.Tensor:
    """Apply exact interleaved MRoPE to cached pre-RoPE `k_raw` at `position_ids`."""
    return _apply_mrope_fp64(
        k_raw,
        position_ids,
        head_dim=head_dim,
        theta=theta,
        rope_dims=rope_dims,
        interleaved_mrope=interleaved_mrope,
    )


# =============================================================================
# 3. KVBrick Dataclass & Thread-Safe RAM LRU Cache
# =============================================================================

@dataclasses.dataclass
class KVBrick:
    """Reusable compiled MiniMax-H3 text/vision KV brick."""

    name: str
    token_ids: List[int]
    keys: List[torch.Tensor]                   # per-layer [1, H_kv, L_b, D]
    values: List[torch.Tensor]                 # per-layer [1, H_kv, L_b, D]
    hidden_out: torch.Tensor                   # [1, L_b, hidden_size] (Layer-L unnormed)
    layer0_hidden: Optional[torch.Tensor]      # [1, L_b, hidden_size] (CacheBlend probe)
    mrope_pos_rel: torch.Tensor                # [3, L_b] brick-relative MRoPE coords
    mrope_advance: int                         # MRoPE cursor advance (L_b for pure text)
    base_cursor: int = 0                       # cursor where keys were RoPE'd if not pre-RoPE
    is_pre_rope: bool = False                  # True => `keys` stores pre-RoPE `k_raw`
    has_primer_stripped: bool = False
    primer_len: int = 0
    token_tags: Optional[torch.Tensor] = None  # [L_b] long (1=text, 0=vision)
    minimax_refs: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    role: str = "custom"
    text: str = ""
    weight: float = 1.0
    kv_dtype_name: str = "bf16"
    encoder_sig: str = ""
    content_hash: str = ""
    compile_wall_ms: float = 0.0

    @property
    def seq_len(self) -> int:
        return int(self.hidden_out.shape[1])

    @property
    def num_layers(self) -> int:
        return len(self.keys)

    def kv_bytes(self) -> int:
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size()
            for k, v in zip(self.keys, self.values)
        )

    def hidden_bytes(self) -> int:
        return int(self.hidden_out.numel() * self.hidden_out.element_size())

    def total_bytes(self) -> int:
        extra = 0
        if self.layer0_hidden is not None:
            extra += self.layer0_hidden.numel() * self.layer0_hidden.element_size()
        return self.kv_bytes() + self.hidden_bytes() + extra

    def to(self, device: torch.device | str) -> "KVBrick":
        dev = torch.device(device)
        refs_moved: List[Dict[str, Any]] = []
        for ref in self.minimax_refs:
            rc = dict(ref)
            if torch.is_tensor(rc.get("latent")):
                rc["latent"] = rc["latent"].to(dev)
            if torch.is_tensor(rc.get("audio_latent")):
                rc["audio_latent"] = rc["audio_latent"].to(dev)
            refs_moved.append(rc)
        return KVBrick(
            name=self.name,
            token_ids=list(self.token_ids),
            keys=[k.to(dev) for k in self.keys],
            values=[v.to(dev) for v in self.values],
            hidden_out=self.hidden_out.to(dev),
            layer0_hidden=self.layer0_hidden.to(dev) if self.layer0_hidden is not None else None,
            mrope_pos_rel=self.mrope_pos_rel.to(dev),
            mrope_advance=self.mrope_advance,
            base_cursor=self.base_cursor,
            is_pre_rope=self.is_pre_rope,
            has_primer_stripped=self.has_primer_stripped,
            primer_len=self.primer_len,
            token_tags=self.token_tags.to(dev) if self.token_tags is not None else None,
            minimax_refs=refs_moved,
            role=self.role,
            text=self.text,
            weight=self.weight,
            kv_dtype_name=self.kv_dtype_name,
            encoder_sig=self.encoder_sig,
            content_hash=self.content_hash,
            compile_wall_ms=self.compile_wall_ms,
        )

    def materialize_kv_at_cursor(
        self,
        target_cursor: int,
        *,
        head_dim: int,
        theta: float,
        rope_dims: Optional[Sequence[int]],
        interleaved_mrope: bool = True,
        apply_rope_shift: bool = True,
        device: Optional[torch.device] = None,
        target_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Materialize per-layer `(K, V)` shifted cleanly to `target_cursor`.

        Supports FP8 (`float8_e4m3fn`) stored bricks by upcasting to `target_dtype`
        (or `hidden_out.dtype`) before applying exact FP64 MRoPE rotation.
        """
        dev = device if device is not None else self.hidden_out.device
        out_dtype = target_dtype if target_dtype is not None else self.hidden_out.dtype
        out_k: List[torch.Tensor] = []
        out_v: List[torch.Tensor] = []

        if self.is_pre_rope:
            pos = self.mrope_pos_rel.to(dev) + (int(target_cursor) if apply_rope_shift else 0)
            for k_raw, v in zip(self.keys, self.values):
                kd = k_raw.to(device=dev, dtype=out_dtype)
                out_k.append(
                    apply_mrope_from_raw(
                        kd,
                        pos,
                        head_dim=head_dim,
                        theta=theta,
                        rope_dims=rope_dims,
                        interleaved_mrope=interleaved_mrope,
                    )
                )
                out_v.append(v.to(device=dev, dtype=out_dtype))
        else:
            delta = (int(target_cursor) - int(self.base_cursor)) if apply_rope_shift else 0
            for k_rot, v in zip(self.keys, self.values):
                kd = k_rot.to(device=dev, dtype=out_dtype)
                if delta != 0:
                    kd = rotate_keys_uniform_delta(kd, delta=delta, head_dim=head_dim, theta=theta)
                out_k.append(kd)
                out_v.append(v.to(device=dev, dtype=out_dtype))
        return out_k, out_v


class BrickLRUCache:
    """Thread-safe RAM LRU cache for compiled `KVBrick` objects."""

    def __init__(self, max_entries: int = 128, max_bytes: int = 8 * 1024 * 1024 * 1024) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self._lock = threading.Lock()
        self._store: "collections.OrderedDict[str, KVBrick]" = collections.OrderedDict()
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[KVBrick]:
        with self._lock:
            brick = self._store.get(key)
            if brick is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return brick

    def put(self, key: str, brick: KVBrick) -> None:
        cpu_brick = brick.to("cpu")
        b_size = cpu_brick.total_bytes()
        with self._lock:
            if key in self._store:
                old = self._store.pop(key)
                self._total_bytes -= old.total_bytes()
            self._store[key] = cpu_brick
            self._total_bytes += b_size
            while len(self._store) > self.max_entries or (
                self._total_bytes > self.max_bytes and len(self._store) > 1
            ):
                _, evicted = self._store.popitem(last=False)
                self._total_bytes -= evicted.total_bytes()

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._total_bytes = 0
            self.hits = 0
            self.misses = 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._store),
                "total_bytes": self._total_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }


GLOBAL_BRICK_LRU = BrickLRUCache()


# =============================================================================
# 4. Non-Invasive H3TextBrickEngine (Works on Real ComfyUI Llama2_ & CPU Models)
# =============================================================================

def _default_sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    mask: Optional[torch.Tensor] = None,
    skip_reshape: bool = True,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch SDPA matching ComfyUI `attention_pytorch` signature."""
    b, _, _, dim_head = q.shape
    attn_mask = mask
    if attn_mask is not None:
        if attn_mask.ndim == 2:
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(1)
        elif attn_mask.ndim == 3:
            attn_mask = attn_mask.unsqueeze(1)
    gqa_kw = {"enable_gqa": True} if (enable_gqa and q.shape[1] != k.shape[1]) else {}
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, **gqa_kw
    )
    return out.transpose(1, 2).reshape(b, -1, heads * dim_head)


class H3TextBrickEngine:
    """Non-invasive runtime KV-Brick compiler & stitcher for MiniMax-H3 `Llama2_`.

    Zero edits to ComfyUI core. Runs on both real ComfyUI `Qwen3-VL-32B` (CUDA)
    and lightweight causal GQA/MRoPE test models (CPU).
    """

    def __init__(
        self,
        llama_model: nn.Module,
        *,
        device: Optional[torch.device] = None,
        compute_dtype: torch.dtype = torch.float32,
        kv_dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.model = llama_model
        self.config = llama_model.config
        self.compute_dtype = compute_dtype
        self.kv_dtype = kv_dtype
        if device is not None:
            self.device = torch.device(device)
        else:
            first_param = next(llama_model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        self.num_layers = int(self.config.num_hidden_layers)
        self.head_dim = int(self.config.head_dim)
        self.num_heads = int(self.config.num_attention_heads)
        self.num_kv_heads = int(self.config.num_key_value_heads)
        self.rope_theta = float(self.config.rope_theta)
        self.rope_dims = getattr(self.config, "rope_dims", None)
        self.interleaved_mrope = bool(getattr(self.config, "interleaved_mrope", False))
        self.encoder_sig = (
            f"L{self.num_layers}_H{self.num_heads}_KV{self.num_kv_heads}"
            f"_D{self.head_dim}_T{int(self.rope_theta)}"
        )

        self._comfy_prefetch = None
        self._comfy_opt_attn_factory = None
        self._comfy_apply_rope = None
        if self.device.type == "cuda":
            try:
                import comfy.model_prefetch as _mp
                from comfy.ldm.modules.attention import optimized_attention_for_device as _oa
                from comfy.text_encoders.llama import apply_rope as _ar

                self._comfy_prefetch = _mp
                self._comfy_opt_attn_factory = _oa
                self._comfy_apply_rope = _ar
            except Exception:
                pass

    def _get_attention_fn(self, has_mask: bool) -> Callable[..., torch.Tensor]:
        if self._comfy_opt_attn_factory is not None and self.device.type == "cuda":
            return self._comfy_opt_attn_factory(self.device, mask=has_mask, small_input=True)
        return _default_sdpa_attention

    def _embed_ids(self, token_ids: Sequence[int]) -> torch.Tensor:
        ids_t = torch.tensor([list(token_ids)], device=self.device, dtype=torch.long)
        try:
            x = self.model.embed_tokens(ids_t, out_dtype=self.compute_dtype)
        except TypeError:
            x = self.model.embed_tokens(ids_t).to(self.compute_dtype)
        return x

    def _compute_freqs(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_interleaved_mrope_freqs(
            head_dim=self.head_dim,
            position_ids=position_ids,
            theta=self.rope_theta,
            rope_dims=self.rope_dims,
            interleaved_mrope=self.interleaved_mrope,
            device=self.device,
        )

    def _apply_rope_qk(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        freqs_cis: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._comfy_apply_rope is not None and self.device.type == "cuda":
            return self._comfy_apply_rope(xq, xk, freqs_cis)
        return apply_split_half_rope(xq, freqs_cis), apply_split_half_rope(xk, freqs_cis)

    def _make_prefetch_queue(self, has_past: bool, layers: Optional[Sequence[nn.Module]] = None) -> Any:
        if self._comfy_prefetch is not None and self.device.type == "cuda":
            p_dyn = bool(getattr(self.model, "prefetch_dynamic_vbars", False)) and has_past
            mods = list(layers) if layers is not None else list(self.model.layers)
            return self._comfy_prefetch.make_prefetch_queue(
                mods,
                self.device,
                {"prefetch_dynamic_vbars": p_dyn},
            )
        return None

    def _pop_prefetch(
        self,
        queue: Any,
        layer: Optional[nn.Module],
        dtype: torch.dtype,
        core: Optional[Callable[[], None]],
    ) -> None:
        if queue is not None and self._comfy_prefetch is not None:
            if layer is None:
                self._comfy_prefetch.prefetch_queue_pop(queue, self.device, None, malloc_scope="block")
            else:
                self._comfy_prefetch.prefetch_queue_pop(
                    queue, self.device, layer, dtype, core=core, enable_graph=False, malloc_scope="block"
                )
        elif core is not None:
            core()

    def _run_block_sparse_scatter(
        self,
        layer: nn.Module,
        x_active: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        sel_positions: Sequence[int],
        sparse_mask: torch.Tensor,
        freqs_cis: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        opt_attn: Callable[..., torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one TransformerBlock on active = [selected_middle..., suffix...] tokens."""
        attn = layer.self_attn
        n_sel = len(sel_positions)
        batch_size, active_len, _ = x_active.shape

        residual = x_active
        h = layer.input_layernorm(x_active)

        if getattr(attn, "merged_qkv", False):
            xq, xk, xv = attn.qkv_proj(h).split((attn.inner_size, attn.kv_size, attn.kv_size), dim=-1)
        else:
            combined_qkv = getattr(attn, "combined_qkv", None)
            qkv = combined_qkv.forward(h) if combined_qkv is not None else NotImplemented
            if qkv is NotImplemented:
                xq = attn.q_proj(h)
                xk = attn.k_proj(h)
                xv = attn.v_proj(h)
            else:
                xq, xk, xv = qkv.split((attn.inner_size, attn.kv_size, attn.kv_size), dim=-1)

        xq = xq.view(batch_size, active_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        xk = xk.view(batch_size, active_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        xv = xv.view(batch_size, active_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)

        if attn.q_norm is not None:
            xq = attn.q_norm(xq)
        if attn.k_norm is not None:
            xk = attn.k_norm(xk)

        xq, xk = self._apply_rope_qk(xq, xk, freqs_cis)

        k_suf = xk[:, :, n_sel:]
        v_suf = xv[:, :, n_sel:]
        if k_suf.shape[2] > 0:
            k_full = torch.cat((past_k.to(xk.dtype), k_suf), dim=2)
            v_full = torch.cat((past_v.to(xv.dtype), v_suf), dim=2)
        else:
            k_full = past_k.to(xk.dtype).clone()
            v_full = past_v.to(xv.dtype).clone()

        if n_sel > 0:
            sel_idx = torch.tensor(list(sel_positions), device=xk.device, dtype=torch.long)
            k_full[:, :, sel_idx] = xk[:, :, :n_sel]
            v_full[:, :, sel_idx] = xv[:, :, :n_sel]

        gqa_kwargs = {"enable_gqa": True} if attn.num_heads != attn.num_kv_heads else {}
        attn_out = opt_attn(xq, k_full, v_full, attn.num_heads, mask=sparse_mask, skip_reshape=True, **gqa_kwargs)
        x_next = residual + attn.o_proj(attn_out)

        residual2 = x_next
        h2 = layer.post_attention_layernorm(x_next)
        x_out = residual2 + layer.mlp(h2)
        return x_out, k_full, v_full

    @torch.no_grad()
    def encode_full(
        self,
        token_ids: Sequence[int],
        *,
        position_ids: Optional[torch.Tensor] = None,
        capture_kv: bool = False,
        store_pre_rope: bool = False,
        brick_name: str = "full",
        role: str = "custom",
        text: str = "",
        weight: float = 1.0,
        token_tags: Optional[torch.Tensor] = None,
        minimax_refs: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[torch.Tensor, Optional[KVBrick], float]:
        """Fresh single-pass causal encode over the entire sequence."""
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()

        x = self._embed_ids(token_ids)
        seq_len = x.shape[1]
        if position_ids is None:
            pos_3d = torch.arange(0, seq_len, device=self.device, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()
            pos_arg = pos_3d if self.interleaved_mrope else pos_3d[0:1]
        else:
            pos_3d = position_ids.to(self.device)
            pos_arg = pos_3d

        freqs_cis = self._compute_freqs(pos_arg)
        mask = build_rectangular_causal_mask(seq_len, 0, x.dtype, self.device) if seq_len > 1 else None
        opt_attn = self._get_attention_fn(has_mask=mask is not None)

        captured_k: List[torch.Tensor] = []
        captured_v: List[torch.Tensor] = []
        layer0_hidden: Optional[torch.Tensor] = None

        prefetch_q = self._make_prefetch_queue(has_past=False)
        for i, layer in enumerate(self.model.layers):
            def core() -> None:
                nonlocal x, layer0_hidden
                past_kv: Any = [] if capture_kv else None
                out_x, cur_kv = layer(
                    x=x,
                    attention_mask=mask,
                    freqs_cis=freqs_cis,
                    optimized_attention=opt_attn,
                    past_key_value=past_kv,
                )
                x = out_x
                if i == 0 and capture_kv:
                    layer0_hidden = x.detach().clone()
                if capture_kv and cur_kv is not None:
                    k_i, v_i, _ = cur_kv
                    k_store = k_i.detach()
                    v_store = v_i.detach()
                    if store_pre_rope:
                        k_store = unrotate_keys_to_raw(
                            k_store,
                            pos_3d,
                            head_dim=self.head_dim,
                            theta=self.rope_theta,
                            rope_dims=self.rope_dims,
                            interleaved_mrope=self.interleaved_mrope,
                        )
                    if self.kv_dtype is not None:
                        k_store = k_store.to(self.kv_dtype)
                        v_store = v_store.to(self.kv_dtype)
                    captured_k.append(k_store)
                    captured_v.append(v_store)

            self._pop_prefetch(prefetch_q, layer, x.dtype, core)
        self._pop_prefetch(prefetch_q, None, x.dtype, None)

        if getattr(self.model, "norm", None) is not None:
            x = self.model.norm(x)

        _sync_if_cuda(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        brick: Optional[KVBrick] = None
        if capture_kv:
            tags = (
                token_tags.to(device=self.device, dtype=torch.long).clone()
                if token_tags is not None
                else torch.ones(seq_len, dtype=torch.long, device=self.device)
            )
            brick = KVBrick(
                name=brick_name,
                token_ids=list(token_ids),
                keys=captured_k,
                values=captured_v,
                hidden_out=x.detach().clone(),
                layer0_hidden=layer0_hidden,
                mrope_pos_rel=pos_3d - pos_3d[:, :1],
                mrope_advance=seq_len,
                base_cursor=int(pos_3d[0, 0].item()),
                is_pre_rope=store_pre_rope,
                has_primer_stripped=False,
                primer_len=0,
                token_tags=tags,
                minimax_refs=list(minimax_refs) if minimax_refs else [],
                role=role,
                text=text,
                weight=float(weight),
                kv_dtype_name=_dtype_to_name(self.kv_dtype or x.dtype),
                encoder_sig=self.encoder_sig,
                compile_wall_ms=wall_ms,
            )
        return x, brick, wall_ms

    @torch.no_grad()
    def compile_brick(
        self,
        token_ids: Sequence[int],
        *,
        name: str,
        primer_token_ids: Optional[Sequence[int]] = None,
        parent_bricks: Optional[Sequence[KVBrick]] = None,
        store_pre_rope: bool = False,
        role: str = "custom",
        text: str = "",
        weight: float = 1.0,
        token_tags: Optional[torch.Tensor] = None,
        minimax_refs: Optional[List[Dict[str, Any]]] = None,
    ) -> KVBrick:
        """Compile a reusable `.kvb` brick in one of 3 modes:
          1. Standalone raw (`primer_token_ids=None, parent_bricks=None`)
          2. Standalone with `T0` sink-primer stripping (`primer_token_ids=[...]`)
          3. Sequential prefix-tree child (`parent_bricks=[S0, ...]`) — bit-exact Mode 2A
        """
        if primer_token_ids is not None and parent_bricks:
            raise ValueError("Specify either primer_token_ids OR parent_bricks, not both.")

        token_list = list(token_ids)
        L_b = len(token_list)
        if L_b == 0:
            raise ValueError(f"Brick {name!r} cannot be empty.")

        tags = (
            token_tags.to(device=self.device, dtype=torch.long).clone()
            if token_tags is not None
            else torch.ones(L_b, dtype=torch.long, device=self.device)
        )
        if tags.numel() != L_b:
            raise ValueError(f"token_tags length {tags.numel()} != brick token length {L_b}")
        refs_list = list(minimax_refs) if minimax_refs else []

        if parent_bricks:
            _sync_if_cuda(self.device)
            t0 = time.perf_counter()
            past_k, past_v, _, past_cursor, past_len = self._mount_bricks(parent_bricks, apply_rope_shift=True)
            x = self._embed_ids(token_list)
            pos_3d = torch.arange(
                past_cursor, past_cursor + L_b, device=self.device, dtype=torch.long
            ).unsqueeze(0).expand(3, -1).clone()
            pos_arg = pos_3d if self.interleaved_mrope else pos_3d[0:1]
            freqs_cis = self._compute_freqs(pos_arg)
            mask = build_rectangular_causal_mask(L_b, past_len, x.dtype, self.device)
            opt_attn = self._get_attention_fn(has_mask=True)

            child_k: List[torch.Tensor] = []
            child_v: List[torch.Tensor] = []
            layer0_hidden: Optional[torch.Tensor] = None

            prefetch_q = self._make_prefetch_queue(has_past=True)
            for i, layer in enumerate(self.model.layers):
                def core() -> None:
                    nonlocal x, layer0_hidden
                    pk = past_k[i].to(x.dtype)
                    pv = past_v[i].to(x.dtype)
                    out_x, cur_kv = layer(
                        x=x,
                        attention_mask=mask,
                        freqs_cis=freqs_cis,
                        optimized_attention=opt_attn,
                        past_key_value=(pk, pv, past_len),
                    )
                    x = out_x
                    if i == 0:
                        layer0_hidden = x.detach().clone()
                    k_full, v_full, _ = cur_kv
                    k_slice = k_full[:, :, past_len:].detach()
                    v_slice = v_full[:, :, past_len:].detach()
                    if store_pre_rope:
                        k_slice = unrotate_keys_to_raw(
                            k_slice,
                            pos_3d,
                            head_dim=self.head_dim,
                            theta=self.rope_theta,
                            rope_dims=self.rope_dims,
                            interleaved_mrope=self.interleaved_mrope,
                        )
                    if self.kv_dtype is not None:
                        k_slice = k_slice.to(self.kv_dtype)
                        v_slice = v_slice.to(self.kv_dtype)
                    child_k.append(k_slice)
                    child_v.append(v_slice)

                self._pop_prefetch(prefetch_q, layer, x.dtype, core)
            self._pop_prefetch(prefetch_q, None, x.dtype, None)

            if getattr(self.model, "norm", None) is not None:
                x = self.model.norm(x)

            _sync_if_cuda(self.device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            rel_pos = torch.arange(0, L_b, device=self.device, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()
            return KVBrick(
                name=name,
                token_ids=token_list,
                keys=child_k,
                values=child_v,
                hidden_out=x.detach().clone(),
                layer0_hidden=layer0_hidden,
                mrope_pos_rel=rel_pos,
                mrope_advance=L_b,
                base_cursor=past_cursor,
                is_pre_rope=store_pre_rope,
                has_primer_stripped=False,
                primer_len=0,
                token_tags=tags,
                minimax_refs=refs_list,
                role=role,
                text=text,
                weight=float(weight),
                kv_dtype_name=_dtype_to_name(self.kv_dtype or x.dtype),
                encoder_sig=self.encoder_sig,
                compile_wall_ms=wall_ms,
            )

        primer_list = list(primer_token_ids) if primer_token_ids else []
        p_len = len(primer_list)
        full_ids = primer_list + token_list
        full_tags = (
            torch.cat((torch.ones(p_len, dtype=torch.long, device=self.device), tags), dim=0)
            if p_len > 0
            else tags
        )
        _, full_brick, wall_ms = self.encode_full(
            full_ids,
            capture_kv=True,
            store_pre_rope=store_pre_rope,
            brick_name=name,
            role=role,
            text=text,
            weight=weight,
            token_tags=full_tags,
            minimax_refs=refs_list,
        )
        assert full_brick is not None
        if p_len == 0:
            return full_brick

        rel_pos = torch.arange(0, L_b, device=self.device, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()
        return KVBrick(
            name=name,
            token_ids=token_list,
            keys=[k[:, :, p_len:].contiguous() for k in full_brick.keys],
            values=[v[:, :, p_len:].contiguous() for v in full_brick.values],
            hidden_out=full_brick.hidden_out[:, p_len:].contiguous(),
            layer0_hidden=(
                full_brick.layer0_hidden[:, p_len:].contiguous()
                if full_brick.layer0_hidden is not None
                else None
            ),
            mrope_pos_rel=rel_pos,
            mrope_advance=L_b,
            base_cursor=p_len,
            is_pre_rope=store_pre_rope,
            has_primer_stripped=True,
            primer_len=p_len,
            token_tags=tags,
            minimax_refs=refs_list,
            role=role,
            text=text,
            weight=float(weight),
            kv_dtype_name=full_brick.kv_dtype_name,
            encoder_sig=self.encoder_sig,
            compile_wall_ms=wall_ms,
        )

    def _mount_bricks(
        self,
        bricks: Sequence[KVBrick],
        *,
        apply_rope_shift: bool = True,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, int, int]:
        """Concatenate mounted bricks with exact uniform-Delta MRoPE K-shift."""
        if not bricks:
            raise ValueError("At least one mounted brick is required.")
        per_layer_k: List[List[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        per_layer_v: List[List[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        h_parts: List[torch.Tensor] = []

        cursor = 0
        total_len = 0
        for b in bricks:
            if b.num_layers != self.num_layers:
                raise ValueError(
                    f"Brick {b.name!r} has {b.num_layers} layers but encoder expects {self.num_layers}"
                )
            bk, bv = b.materialize_kv_at_cursor(
                cursor,
                head_dim=self.head_dim,
                theta=self.rope_theta,
                rope_dims=self.rope_dims,
                interleaved_mrope=self.interleaved_mrope,
                apply_rope_shift=apply_rope_shift,
                device=self.device,
                target_dtype=self.compute_dtype,
            )
            for li in range(self.num_layers):
                per_layer_k[li].append(bk[li])
                per_layer_v[li].append(bv[li])
            h_parts.append(b.hidden_out.to(device=self.device, dtype=self.compute_dtype))
            cursor += int(b.mrope_advance)
            total_len += b.seq_len

        past_k = [torch.cat(ks, dim=2) for ks in per_layer_k]
        past_v = [torch.cat(vs, dim=2) for vs in per_layer_v]
        h_cached = torch.cat(h_parts, dim=1)
        return past_k, past_v, h_cached, cursor, total_len

    @torch.no_grad()
    def encode_stitched(
        self,
        mounted_bricks: Sequence[KVBrick],
        suffix_token_ids: Sequence[int],
        *,
        apply_rope_shift: bool = True,
        recompute_ratio: float = 0.0,
        recompute_brick_indices: Optional[Sequence[int]] = None,
        suffix_token_tags: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Stitch `mounted_bricks` + live `suffix_token_ids` under any KVDeck mode.

        Preserves exact concatenated `minimax_token_tags`, `minimax_refs`, and
        `brick_spans` for downstream MiniMax-H3 DiT & Dual-Keystone consumption.
        """
        _sync_if_cuda(self.device)
        t_total = time.perf_counter()

        t_mount = time.perf_counter()
        past_k, past_v, h_cached, past_cursor, past_len = self._mount_bricks(
            mounted_bricks, apply_rope_shift=apply_rope_shift
        )
        _sync_if_cuda(self.device)
        mount_shift_ms = (time.perf_counter() - t_mount) * 1000.0

        brick_spans: List[Dict[str, Any]] = []
        raw_spans: List[Tuple[int, int]] = []
        all_prefix_ids: List[int] = []
        cached_l0_parts: List[Optional[torch.Tensor]] = []
        tag_parts: List[torch.Tensor] = []
        merged_refs: List[Dict[str, Any]] = []
        off = 0
        for b in mounted_bricks:
            span = (off, off + b.seq_len)
            raw_spans.append(span)
            brick_spans.append(
                {
                    "name": b.name,
                    "role": b.role,
                    "start": span[0],
                    "end": span[1],
                    "weight": float(b.weight),
                }
            )
            all_prefix_ids.extend(b.token_ids)
            cached_l0_parts.append(
                b.layer0_hidden.to(device=self.device, dtype=self.compute_dtype)
                if b.layer0_hidden is not None
                else None
            )
            b_tags = (
                b.token_tags.to(device=self.device, dtype=torch.long)
                if b.token_tags is not None
                else torch.ones(b.seq_len, dtype=torch.long, device=self.device)
            )
            tag_parts.append(b_tags)
            for ref in b.minimax_refs:
                merged_refs.append(dict(ref))
            off += b.seq_len

        suffix_list = list(suffix_token_ids)
        L_suf = len(suffix_list)
        total_len = past_len + L_suf
        if L_suf > 0:
            s_tags = (
                suffix_token_tags.to(device=self.device, dtype=torch.long)
                if suffix_token_tags is not None
                else torch.ones(L_suf, dtype=torch.long, device=self.device)
            )
            tag_parts.append(s_tags)
            brick_spans.append(
                {
                    "name": "shot_action_t2",
                    "role": "shot_action",
                    "start": past_len,
                    "end": total_len,
                    "weight": 1.0,
                }
            )
        token_tags_all = torch.cat(tag_parts, dim=0)

        probe_ms = 0.0
        sel_positions: List[int] = []
        candidate_count = 0
        probe_tokens_run = 0

        if recompute_ratio > 0.0:
            t_probe = time.perf_counter()
            if recompute_brick_indices is None:
                target_b_idxs = list(range(1, len(mounted_bricks)))
            else:
                target_b_idxs = [int(i) for i in recompute_brick_indices]

            cand_pos: List[int] = []
            boundary_anchors: List[int] = []
            for bi in target_b_idxs:
                if 0 <= bi < len(raw_spans):
                    s0, s1 = raw_spans[bi]
                    if s1 > s0:
                        boundary_anchors.append(s0)
                        cand_pos.extend(range(s0, s1))
            candidate_count = len(cand_pos)

            if candidate_count > 0:
                if recompute_ratio >= 1.0:
                    sel_positions = list(cand_pos)
                else:
                    budget = max(len(boundary_anchors), int(round(float(recompute_ratio) * candidate_count)))
                    budget = min(budget, candidate_count)
                    cand_ids = [all_prefix_ids[p] for p in cand_pos]
                    probe_tokens_run = len(cand_ids)
                    x_cand = self._embed_ids(cand_ids)
                    pos_cand_3d = torch.tensor(cand_pos, device=self.device, dtype=torch.long).unsqueeze(0).expand(3, -1)
                    pos_cand_arg = pos_cand_3d if self.interleaved_mrope else pos_cand_3d[0:1]
                    freqs_cand = self._compute_freqs(pos_cand_arg)
                    mask_cand = build_sparse_causal_mask(
                        cand_pos, list(range(past_len)), x_cand.dtype, self.device
                    )
                    opt_attn_probe = self._get_attention_fn(has_mask=True)

                    layer0 = self.model.layers[0]
                    prefetch_p = self._make_prefetch_queue(has_past=True, layers=[layer0])
                    h0_fresh_holder: List[torch.Tensor] = []

                    def probe_core() -> None:
                        h0_f, _, _ = self._run_block_sparse_scatter(
                            layer=layer0,
                            x_active=x_cand,
                            past_k=past_k[0],
                            past_v=past_v[0],
                            sel_positions=cand_pos,
                            sparse_mask=mask_cand,
                            freqs_cis=freqs_cand,
                            opt_attn=opt_attn_probe,
                        )
                        h0_fresh_holder.append(h0_f)

                    if prefetch_p is not None and self._comfy_prefetch is not None:
                        self._comfy_prefetch.prefetch_queue_pop(
                            prefetch_p, self.device, layer0, x_cand.dtype, core=probe_core,
                            enable_graph=False, malloc_scope="block",
                        )
                        self._comfy_prefetch.prefetch_queue_pop(prefetch_p, self.device, None, malloc_scope="block")
                    else:
                        probe_core()
                    h0_fresh = h0_fresh_holder[0]

                    valid_b_idxs = [bi for bi in target_b_idxs if 0 <= bi < len(cached_l0_parts)]
                    if valid_b_idxs and all(cached_l0_parts[bi] is not None for bi in valid_b_idxs):
                        h0_cached = torch.cat(
                            [cached_l0_parts[bi] for bi in valid_b_idxs if cached_l0_parts[bi] is not None],
                            dim=1,
                        ).to(h0_fresh.dtype)
                        diff_l2 = torch.linalg.vector_norm((h0_fresh - h0_cached).float(), dim=-1).squeeze(0)
                        base_l2 = torch.linalg.vector_norm(h0_cached.float(), dim=-1).squeeze(0).clamp_min(1e-6)
                        scores = (diff_l2 / base_l2).detach().cpu().tolist()
                    else:
                        scores = [1.0 / (idx + 1) for idx in range(candidate_count)]

                    chosen = set(boundary_anchors[:budget])
                    ranked = sorted(range(candidate_count), key=lambda idx: scores[idx], reverse=True)
                    for idx in ranked:
                        if len(chosen) >= budget:
                            break
                        chosen.add(cand_pos[idx])
                    sel_positions = sorted(chosen)

            _sync_if_cuda(self.device)
            probe_ms = (time.perf_counter() - t_probe) * 1000.0

        t_lm = time.perf_counter()
        n_sel = len(sel_positions)
        active_positions = list(sel_positions) + list(range(past_len, past_len + L_suf))
        active_ids = [all_prefix_ids[p] for p in sel_positions] + suffix_list
        active_len = len(active_ids)

        if active_len == 0:
            h_out = h_cached
            lm_forward_ms = 0.0
        elif n_sel == 0:
            x = self._embed_ids(suffix_list)
            pos_3d = torch.arange(
                past_cursor, past_cursor + L_suf, device=self.device, dtype=torch.long
            ).unsqueeze(0).expand(3, -1).clone()
            pos_arg = pos_3d if self.interleaved_mrope else pos_3d[0:1]
            freqs_cis = self._compute_freqs(pos_arg)
            mask = build_rectangular_causal_mask(L_suf, past_len, x.dtype, self.device)
            opt_attn = self._get_attention_fn(has_mask=True)

            prefetch_q = self._make_prefetch_queue(has_past=True)
            for i, layer in enumerate(self.model.layers):
                def core_suf() -> None:
                    nonlocal x
                    pk = past_k[i].to(x.dtype)
                    pv = past_v[i].to(x.dtype)
                    out_x, _ = layer(
                        x=x,
                        attention_mask=mask,
                        freqs_cis=freqs_cis,
                        optimized_attention=opt_attn,
                        past_key_value=(pk, pv, past_len),
                    )
                    x = out_x

                self._pop_prefetch(prefetch_q, layer, x.dtype, core_suf)
            self._pop_prefetch(prefetch_q, None, x.dtype, None)

            if getattr(self.model, "norm", None) is not None:
                x = self.model.norm(x)

            h_out = torch.cat((h_cached.to(x.dtype), x), dim=1)
            _sync_if_cuda(self.device)
            lm_forward_ms = (time.perf_counter() - t_lm) * 1000.0
        else:
            x_active = self._embed_ids(active_ids)
            pos_3d = torch.tensor(active_positions, device=self.device, dtype=torch.long).unsqueeze(0).expand(3, -1)
            pos_arg = pos_3d if self.interleaved_mrope else pos_3d[0:1]
            freqs_cis = self._compute_freqs(pos_arg)
            sparse_mask = build_sparse_causal_mask(
                active_positions, list(range(total_len)), x_active.dtype, self.device
            )
            opt_attn = self._get_attention_fn(has_mask=True)

            prefetch_q = self._make_prefetch_queue(has_past=True)
            for i, layer in enumerate(self.model.layers):
                def core_sparse() -> None:
                    nonlocal x_active
                    x_active, _, _ = self._run_block_sparse_scatter(
                        layer=layer,
                        x_active=x_active,
                        past_k=past_k[i],
                        past_v=past_v[i],
                        sel_positions=sel_positions,
                        sparse_mask=sparse_mask,
                        freqs_cis=freqs_cis,
                        opt_attn=opt_attn,
                    )

                self._pop_prefetch(prefetch_q, layer, x_active.dtype, core_sparse)
            self._pop_prefetch(prefetch_q, None, x_active.dtype, None)

            if getattr(self.model, "norm", None) is not None:
                x_active = self.model.norm(x_active)

            h_prefix_upd = h_cached.to(x_active.dtype).clone()
            sel_idx_t = torch.tensor(sel_positions, device=self.device, dtype=torch.long)
            h_prefix_upd[:, sel_idx_t] = x_active[:, :n_sel]
            h_out = torch.cat((h_prefix_upd, x_active[:, n_sel:]), dim=1)
            _sync_if_cuda(self.device)
            lm_forward_ms = (time.perf_counter() - t_lm) * 1000.0

        _sync_if_cuda(self.device)
        total_ms = (time.perf_counter() - t_total) * 1000.0

        return {
            "hidden_out": h_out,
            "minimax_token_tags": token_tags_all,
            "minimax_refs": merged_refs,
            "kvdeck_brick_spans": brick_spans,
            "selected_positions": sel_positions,
            "selected_count": n_sel,
            "candidate_count": candidate_count,
            "recompute_fraction": (n_sel / candidate_count) if candidate_count > 0 else 0.0,
            "tokens_computed_full_depth": active_len,
            "tokens_probed_layer0": probe_tokens_run,
            "total_tokens": total_len,
            "timings_ms": {
                "mount_shift_ms": round(mount_shift_ms, 4),
                "probe_ms": round(probe_ms, 4),
                "lm_forward_ms": round(lm_forward_ms, 4),
                "total_ms": round(total_ms, 4),
            },
        }


# =============================================================================
# 5. ComfyUI CLIP Extraction & Tokenization Helpers (Zero Core Edits)
# =============================================================================

def _extract_llama_and_tokenizer(clip: Any) -> Tuple[nn.Module, Callable[[str], List[int]], torch.dtype, torch.device]:
    """Extract `(llama_model, tokenize_fn, compute_dtype, device)` from a ComfyUI CLIP or test stub."""
    # Direct duck-typed test/stub CLIP support
    if hasattr(clip, "llama_model") and hasattr(clip, "tokenize_text"):
        model = clip.llama_model
        first_p = next(model.parameters(), None)
        dev = getattr(clip, "device", first_p.device if first_p is not None else torch.device("cpu"))
        dtype = getattr(clip, "compute_dtype", first_p.dtype if first_p is not None else torch.float32)
        return model, clip.tokenize_text, dtype, torch.device(dev)

    if hasattr(clip, "load_model"):
        clip.load_model()

    cond_stage = getattr(clip, "cond_stage_model", None)
    if cond_stage is None:
        raise TypeError("Unsupported CLIP object: expected ComfyUI CLIP or stub with llama_model + tokenize_text.")

    clip_sub = getattr(cond_stage, "qwen3vl_32b", None)
    if clip_sub is None:
        clip_name = getattr(cond_stage, "clip", None)
        if clip_name:
            clip_sub = getattr(cond_stage, clip_name, None)
    if clip_sub is None:
        raise TypeError("Could not locate MiniMax-H3 Qwen3-VL encoder inside CLIP.cond_stage_model.")

    transformer = getattr(clip_sub, "transformer", None)
    llama_model = getattr(transformer, "model", transformer)
    if llama_model is None or not hasattr(llama_model, "layers"):
        raise TypeError("Located encoder does not expose a causal Llama2_-compatible `.layers` stack.")

    first_p = next(llama_model.parameters(), None)
    dev = first_p.device if first_p is not None else torch.device("cpu")
    dtype = getattr(clip_sub, "dtype", None) or (first_p.dtype if first_p is not None else torch.bfloat16)
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    tokenizer = getattr(clip, "tokenizer", None)
    if tokenizer is None:
        raise TypeError("CLIP object has no tokenizer.")

    def tokenize_fn(text: str) -> List[int]:
        if not text:
            return []
        tw = tokenizer.tokenize_with_weights(text, return_word_ids=False)
        key = next(iter(tw.keys()))
        entries = tw[key][0]
        return [int(tok) for tok, _w in entries if isinstance(tok, int)]

    return llama_model, tokenize_fn, dtype, dev


# =============================================================================
# 6. 3-Lane Storyboard Memory Bus (T0 Pinned + T1 Named Locations + T2 Live)
# =============================================================================

@dataclasses.dataclass
class SceneLocationSlot:
    """One named T1 Location slot inside `KVDeckSceneBank`."""

    location_id: str
    text_brick: KVBrick
    visual_latent: Optional[Dict[str, Any]] = None
    ref_metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)
    resident_device: str = "cpu"
    yoink_count: int = 0
    mount_count: int = 0

    def clone(self) -> "SceneLocationSlot":
        lat_copy = None
        if isinstance(self.visual_latent, dict):
            lat_copy = dict(self.visual_latent)
        return SceneLocationSlot(
            location_id=self.location_id,
            text_brick=self.text_brick,
            visual_latent=lat_copy,
            ref_metadata=dict(self.ref_metadata),
            resident_device=self.resident_device,
            yoink_count=self.yoink_count,
            mount_count=self.mount_count,
        )


@dataclasses.dataclass
class KVDeckSceneBank:
    """3-Lane Storyboard Memory Bus (`T0` Pinned + `T1` Swappable Locations).

    - Lane T0 (`pinned_t0`): Cast / World / Camera bricks pinned across every shot.
    - Lane T1 (`locations_t1`): Named Location slots (e.g., `"room_a"`, `"hallway_b"`).
      When the character walks from `"room_a"` -> `"hallway_b"` -> `"room_a"`,
      `"room_a"`'s KV brick + optional keyframe latent are yoinked cleanly to CPU RAM
      and reloaded intact upon return — zero re-encoding, zero background drift!
    """

    pinned_t0: List[KVBrick] = dataclasses.field(default_factory=list)
    locations_t1: Dict[str, SceneLocationSlot] = dataclasses.field(default_factory=dict)
    active_location_id: Optional[str] = None

    def clone(self) -> "KVDeckSceneBank":
        return KVDeckSceneBank(
            pinned_t0=list(self.pinned_t0),
            locations_t1={k: v.clone() for k, v in self.locations_t1.items()},
            active_location_id=self.active_location_id,
        )

    def pin_t0(self, brick: KVBrick) -> None:
        """Pin or replace a T0 brick (matched by `(role, name)`)."""
        cpu_brick = brick.to("cpu")
        for idx, existing in enumerate(self.pinned_t0):
            if existing.name == cpu_brick.name and existing.role == cpu_brick.role:
                self.pinned_t0[idx] = cpu_brick
                return
        self.pinned_t0.append(cpu_brick)

    def store_location(
        self,
        location_id: str,
        text_brick: KVBrick,
        *,
        visual_latent: Optional[Dict[str, Any]] = None,
        ref_metadata: Optional[Dict[str, Any]] = None,
        yoink_others_to_ram: bool = True,
    ) -> SceneLocationSlot:
        loc_key = location_id.strip()
        if not loc_key:
            raise ValueError("location_id cannot be empty.")
        if yoink_others_to_ram:
            for other_id in list(self.locations_t1.keys()):
                if other_id != loc_key:
                    self.yoink_to_ram(other_id)
        lat_stored = None
        if isinstance(visual_latent, dict):
            lat_stored = {}
            for k, v in visual_latent.items():
                lat_stored[k] = v.detach().to("cpu") if torch.is_tensor(v) else v
        slot = SceneLocationSlot(
            location_id=loc_key,
            text_brick=text_brick.to("cpu"),
            visual_latent=lat_stored,
            ref_metadata=dict(ref_metadata or {}),
            resident_device="cpu",
            yoink_count=0,
            mount_count=1,
        )
        self.locations_t1[loc_key] = slot
        self.active_location_id = loc_key
        return slot

    def yoink_to_ram(self, location_id: str) -> Optional[SceneLocationSlot]:
        slot = self.locations_t1.get(location_id)
        if slot is None:
            return None
        slot.text_brick = slot.text_brick.to("cpu")
        if isinstance(slot.visual_latent, dict):
            slot.visual_latent = {
                k: (v.detach().to("cpu") if torch.is_tensor(v) else v)
                for k, v in slot.visual_latent.items()
            }
        slot.resident_device = "cpu"
        slot.yoink_count += 1
        return slot

    def select_location(
        self,
        location_id: str,
        *,
        yoink_others_to_ram: bool = True,
    ) -> SceneLocationSlot:
        loc_key = location_id.strip()
        if loc_key not in self.locations_t1:
            raise KeyError(
                f"Location {loc_key!r} not in SceneBank (available: {sorted(self.locations_t1.keys())})"
            )
        if yoink_others_to_ram:
            for other_id in list(self.locations_t1.keys()):
                if other_id != loc_key:
                    self.yoink_to_ram(other_id)
        slot = self.locations_t1[loc_key]
        slot.mount_count += 1
        self.active_location_id = loc_key
        return slot

    def get_active_slot(self, location_override: str = "") -> Optional[SceneLocationSlot]:
        loc_key = location_override.strip() if location_override else (self.active_location_id or "")
        if not loc_key:
            return None
        return self.locations_t1.get(loc_key)

    def summary(self) -> str:
        t0_names = [f"{b.role}:{b.name}({b.seq_len}t)" for b in self.pinned_t0]
        t1_desc = []
        for k, s in sorted(self.locations_t1.items()):
            mark = "*" if k == self.active_location_id else ""
            has_lat = "+latent" if s.visual_latent is not None else ""
            retcon_tag = ""
            receipt = s.ref_metadata.get("retconshear_receipt") if isinstance(s.ref_metadata, dict) else None
            if isinstance(receipt, dict) and receipt.get("sha256"):
                retcon_tag = f",retcon={str(receipt['sha256'])[:8]}"
            t1_desc.append(
                f"{mark}{k}({s.text_brick.seq_len}t{has_lat},yoinks={s.yoink_count},mounts={s.mount_count}{retcon_tag})"
            )
        return f"T0=[{', '.join(t0_names)}] | T1=[{', '.join(t1_desc)}]"


# =============================================================================
# 7. Zero-Pickle Disk Persistence (.kvb.safetensors + .kvb.json)
# =============================================================================

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _default_brick_cache_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_output_directory()) / "kvdeck_bricks"
    except Exception:
        return Path.cwd() / "kvdeck_bricks"


def _resolve_safe_brick_stem(brick_filename: str, cache_dir: str = "") -> Path:
    base_dir = Path(cache_dir).expanduser().resolve() if cache_dir.strip() else _default_brick_cache_dir().resolve()
    raw_name = Path(brick_filename.strip()).name
    for suffix in (".kvb.safetensors", ".safetensors", ".kvb.json", ".json", ".kvb"):
        if raw_name.endswith(suffix):
            raw_name = raw_name[: -len(suffix)]
    safe_stem = _SAFE_STEM_RE.sub("_", raw_name).strip("._-")
    if not safe_stem:
        raise ValueError(f"Invalid brick_filename: {brick_filename!r}")
    target = (base_dir / safe_stem).resolve()
    if target.parent != base_dir:
        raise ValueError(f"Path traversal rejected for brick_filename: {brick_filename!r}")
    return target


def save_brick_safetensors(brick: KVBrick, stem_path: Path | str) -> Tuple[Path, Path]:
    """Save a `KVBrick` cleanly as `.kvb.safetensors` + `.kvb.json` (ZERO pickle)."""
    from safetensors.torch import save_file

    stem = Path(stem_path)
    if str(stem).endswith(".kvb.safetensors"):
        stem = Path(str(stem)[: -len(".kvb.safetensors")])
    elif str(stem).endswith(".safetensors"):
        stem = Path(str(stem)[: -len(".safetensors")])

    st_path = Path(f"{stem}.kvb.safetensors")
    js_path = Path(f"{stem}.kvb.json")
    st_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_b = brick.to("cpu")
    tensors: Dict[str, torch.Tensor] = {
        "hidden_out": cpu_b.hidden_out.contiguous(),
        "mrope_pos_rel": cpu_b.mrope_pos_rel.to(torch.int64).contiguous(),
    }
    if cpu_b.layer0_hidden is not None:
        tensors["layer0_hidden"] = cpu_b.layer0_hidden.contiguous()
    if cpu_b.token_tags is not None:
        tensors["token_tags"] = cpu_b.token_tags.to(torch.int64).contiguous()
    for li, (k_t, v_t) in enumerate(zip(cpu_b.keys, cpu_b.values)):
        tensors[f"k_{li}"] = k_t.contiguous()
        tensors[f"v_{li}"] = v_t.contiguous()

    ref_specs: List[Dict[str, Any]] = []
    for ri, ref in enumerate(cpu_b.minimax_refs):
        spec: Dict[str, Any] = {}
        for rk, rv in ref.items():
            if torch.is_tensor(rv):
                tkey = f"ref_{ri}_{rk}"
                tensors[tkey] = rv.detach().to("cpu").contiguous()
                spec[f"__tensor_{rk}"] = tkey
            elif isinstance(rv, (str, int, float, bool)) or rv is None:
                spec[rk] = rv
            elif isinstance(rv, (list, dict)):
                spec[rk] = rv
        ref_specs.append(spec)

    meta_doc = {
        "schema_version": KVB_SCHEMA_VERSION,
        "name": cpu_b.name,
        "role": cpu_b.role,
        "text": cpu_b.text,
        "token_ids": [int(t) for t in cpu_b.token_ids],
        "num_layers": cpu_b.num_layers,
        "seq_len": cpu_b.seq_len,
        "mrope_advance": int(cpu_b.mrope_advance),
        "base_cursor": int(cpu_b.base_cursor),
        "is_pre_rope": bool(cpu_b.is_pre_rope),
        "has_primer_stripped": bool(cpu_b.has_primer_stripped),
        "primer_len": int(cpu_b.primer_len),
        "weight": float(cpu_b.weight),
        "kv_dtype_name": cpu_b.kv_dtype_name,
        "encoder_sig": cpu_b.encoder_sig,
        "content_hash": cpu_b.content_hash,
        "compile_wall_ms": float(cpu_b.compile_wall_ms),
        "kv_bytes": cpu_b.kv_bytes(),
        "hidden_bytes": cpu_b.hidden_bytes(),
        "ref_specs": ref_specs,
    }
    st_meta = {
        "schema_version": KVB_SCHEMA_VERSION,
        "brick_name": cpu_b.name,
        "role": cpu_b.role,
        "encoder_sig": cpu_b.encoder_sig,
        "num_layers": str(cpu_b.num_layers),
        "seq_len": str(cpu_b.seq_len),
    }
    save_file(tensors, str(st_path), metadata=st_meta)
    js_path.write_text(json.dumps(meta_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return st_path, js_path


def load_brick_safetensors(stem_path: Path | str, device: str = "cpu") -> KVBrick:
    """Load a `KVBrick` from `.kvb.safetensors` + `.kvb.json` (ZERO pickle)."""
    from safetensors.torch import load_file

    stem = Path(stem_path)
    if str(stem).endswith(".kvb.safetensors"):
        stem = Path(str(stem)[: -len(".kvb.safetensors")])
    elif str(stem).endswith(".kvb.json"):
        stem = Path(str(stem)[: -len(".kvb.json")])

    st_path = Path(f"{stem}.kvb.safetensors")
    js_path = Path(f"{stem}.kvb.json")
    if not st_path.exists():
        raise FileNotFoundError(f"KVBrick safetensors not found: {st_path}")
    if not js_path.exists():
        raise FileNotFoundError(f"KVBrick JSON sidecar not found: {js_path}")

    meta = json.loads(js_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") != KVB_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported KVBrick schema {meta.get('schema_version')!r} (expected {KVB_SCHEMA_VERSION!r})"
        )

    tensors = load_file(str(st_path), device=device)
    n_layers = int(meta["num_layers"])
    keys = [tensors[f"k_{li}"] for li in range(n_layers)]
    values = [tensors[f"v_{li}"] for li in range(n_layers)]

    refs: List[Dict[str, Any]] = []
    for spec in meta.get("ref_specs", []):
        item: Dict[str, Any] = {}
        for sk, sv in spec.items():
            if sk.startswith("__tensor_") and isinstance(sv, str) and sv in tensors:
                item[sk[len("__tensor_") :]] = tensors[sv]
            else:
                item[sk] = sv
        refs.append(item)

    return KVBrick(
        name=str(meta["name"]),
        token_ids=[int(t) for t in meta["token_ids"]],
        keys=keys,
        values=values,
        hidden_out=tensors["hidden_out"],
        layer0_hidden=tensors.get("layer0_hidden"),
        mrope_pos_rel=tensors["mrope_pos_rel"].to(torch.long),
        mrope_advance=int(meta["mrope_advance"]),
        base_cursor=int(meta.get("base_cursor", 0)),
        is_pre_rope=bool(meta.get("is_pre_rope", False)),
        has_primer_stripped=bool(meta.get("has_primer_stripped", False)),
        primer_len=int(meta.get("primer_len", 0)),
        token_tags=tensors["token_tags"].to(torch.long) if "token_tags" in tensors else None,
        minimax_refs=refs,
        role=str(meta.get("role", "custom")),
        text=str(meta.get("text", "")),
        weight=float(meta.get("weight", 1.0)),
        kv_dtype_name=str(meta.get("kv_dtype_name", "bf16")),
        encoder_sig=str(meta.get("encoder_sig", "")),
        content_hash=str(meta.get("content_hash", "")),
        compile_wall_ms=float(meta.get("compile_wall_ms", 0.0)),
    )


# =============================================================================
# 8. Orthogonal DiT Text-Segment Dual-Keystone Math & Patcher
# =============================================================================

def parse_block_ranges(spec: str, max_blocks: int = 50) -> List[int]:
    """Parse block index specification like `'0-49'` or `'10-20, 30, 40-45'`."""
    chosen: set[int] = set()
    for part in str(spec or "").replace(";", ",").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            lo, hi = int(a_s.strip()), int(b_s.strip())
            if lo > hi:
                lo, hi = hi, lo
            for idx in range(max(0, lo), min(max_blocks - 1, hi) + 1):
                chosen.add(idx)
        else:
            idx = int(tok)
            if 0 <= idx < max_blocks:
                chosen.add(idx)
    return sorted(chosen)


def resolve_dit_keystone_blocks(
    block_mode: str = "top8_strided",
    blocks: str = DIT_KEYSTONE_DEFAULT_BLOCKS_STR,
    max_blocks: int = 50,
) -> List[int]:
    """Resolve DiT transformer block indices for `MAINodes_H3DiTBrickKeystone`.

    Modes:
      - `"top8_strided"` (default): `[16, 20, 24, 28, 32, 36, 40, 44]` — cuts DiT
        overhead from 2.81x (All-50) down to 1.14x-1.29x while preserving 9/13
        GeiruKeystoneAttention lighting blocks untouched and 100% room lock.
      - `"top16_strided"`: `[14, 16, 18, ..., 44]` (16 mid/late blocks, stride 2).
      - `"all_50"`: all `0..max_blocks-1`.
      - `"custom"`: explicit `blocks` string via `parse_block_ranges`.
    """
    mode = str(block_mode or "top8_strided").strip().lower()
    if mode == "top8_strided":
        return [b for b in DIT_KEYSTONE_TOP8_STRIDED_BLOCKS if 0 <= b < max_blocks]
    if mode == "top16_strided":
        return [b for b in DIT_KEYSTONE_TOP16_STRIDED_BLOCKS if 0 <= b < max_blocks]
    if mode == "all_50":
        return list(range(max(0, int(max_blocks))))
    if mode == "custom":
        return parse_block_ranges(blocks, max_blocks=max_blocks)
    raise ValueError(
        f"Unsupported block_mode: {block_mode!r} (expected one of {DIT_KEYSTONE_BLOCK_MODES})"
    )


def apply_text_brick_keystone_delta_sdpa(
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    brick_index_tensors: Sequence[torch.Tensor],
    brick_weights: Sequence[float],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute ONLY the exact pie-preserving additive text-brick attention delta.

    Returns `delta_text = sum_m (p'_m - p_m) * o_m` of shape `[B, H, T, d]`.
    Because `"text"` key indices are strictly disjoint from `"video"`, `"audio"`,
    and `"ref_img"` key indices, adding `W_o @ delta_text` on top of any upstream
    attention patch output (`y_prev = W_o(out_base + delta_upstream) + b_o`, e.g.
    `GeiruKeystoneAttention` KA(20)) produces the EXACT joint reweighted attention
    output without dropping or clobbering the upstream patch!
    """
    m_count = len(brick_index_tensors)
    if m_count == 0 or m_count != len(brick_weights):
        raise ValueError("brick_index_tensors and brick_weights must be non-empty and same length.")

    B, H, _T, d = qb.shape
    S_len = kb.shape[2]
    scale = d ** -0.5

    if all(abs(float(w) - 1.0) < 1e-12 for w in brick_weights):
        return torch.zeros_like(qb), {"pie_preserved_max_err": 0.0, "identity_shortcut": 1.0}

    ind = vb.new_zeros((S_len, m_count))
    for mi, idx_t in enumerate(brick_index_tensors):
        if idx_t.numel() > 0:
            ind[idx_t, mi] = 1.0

    # Narrow indicator value channel pass (8-aligned) avoids recomputing full D-channel V.
    # Falls back transparently to full-width pass if a specialized SDPA kernel requires Ev == d.
    pad_m = max(8, ((m_count + 7) // 8) * 8) - m_count
    v_ind_parts = [ind.view(1, 1, S_len, m_count).expand(B, H, S_len, m_count)]
    if pad_m > 0:
        v_ind_parts.append(vb.new_zeros((B, H, S_len, pad_m)))
    v_ind = torch.cat(v_ind_parts, dim=-1)

    try:
        shares_full = F.scaled_dot_product_attention(qb, kb, v_ind, scale=scale)
        p_shares = [shares_full[..., mi : mi + 1].float() for mi in range(m_count)]
        del shares_full, v_ind
    except RuntimeError:
        out_full, stats = apply_text_brick_keystone_sdpa(
            qb, kb, vb, brick_index_tensors, brick_weights
        )
        out_base = F.scaled_dot_product_attention(qb, kb, vb, scale=scale)
        return (out_full.float() - out_base.float()).to(qb.dtype), stats

    pie_s = torch.zeros_like(p_shares[0])
    denom = torch.zeros_like(p_shares[0])
    for p_m, w_m in zip(p_shares, brick_weights):
        pie_s = pie_s + p_m
        denom = denom + float(w_m) * p_m

    delta_f = torch.zeros_like(qb, dtype=torch.float32)
    new_pie_s = torch.zeros_like(pie_s)
    for idx_t, p_m, w_m in zip(brick_index_tensors, p_shares, brick_weights):
        if idx_t.numel() == 0:
            continue
        new_p_m = torch.where(
            denom > 1e-12,
            pie_s * float(w_m) * p_m / denom.clamp_min(1e-12),
            p_m,
        )
        new_pie_s = new_pie_s + new_p_m
        delta_m = new_p_m - p_m
        o_m = F.scaled_dot_product_attention(
            qb,
            kb.index_select(2, idx_t),
            vb.index_select(2, idx_t),
            scale=scale,
        ).float()
        delta_f = delta_f + delta_m * o_m

    pie_err = float((new_pie_s - pie_s).abs().max().item())
    return delta_f.to(qb.dtype), {"pie_preserved_max_err": pie_err, "identity_shortcut": 0.0}


def apply_text_brick_keystone_sdpa(
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    brick_index_tensors: Sequence[torch.Tensor],
    brick_weights: Sequence[float],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact pie-preserving multi-brick Keystone reweighting over text-brick key spans.

    Implements:
        p_m = sum_{j in B_m} alpha_{ij}
        S   = sum_m p_m
        D   = sum_m w_m * p_m
        p'_m = S * w_m * p_m / D
        out' = out + sum_m (p'_m - p_m) * o_m

    Properties:
      - At all `w_m == 1.0`, `p'_m - p_m == 0` -> exact identity (`0.0` error).
      - Total attention pie `S` across the text bricks is conserved identically,
        so non-text segments (`video`, `audio`, `ref_img`) keep `1 - S` bit-exact
        and compose with `geiru_context_suite`'s video Keystone with zero conflict.
    """
    m_count = len(brick_index_tensors)
    if m_count == 0 or m_count != len(brick_weights):
        raise ValueError("brick_index_tensors and brick_weights must be non-empty and same length.")

    B, H, T, d = qb.shape
    S_len = kb.shape[2]
    scale = d ** -0.5

    # Fast identity check
    if all(abs(float(w) - 1.0) < 1e-12 for w in brick_weights):
        out = F.scaled_dot_product_attention(qb, kb, vb, scale=scale)
        return out, {"pie_preserved_max_err": 0.0, "identity_shortcut": 1.0}

    ind = vb.new_zeros((S_len, m_count))
    for mi, idx_t in enumerate(brick_index_tensors):
        if idx_t.numel() > 0:
            ind[idx_t, mi] = 1.0
    pad = (-(d + m_count)) % 8
    v_ext_parts = [vb, ind.view(1, 1, S_len, m_count).expand(B, H, S_len, m_count)]
    if pad > 0:
        v_ext_parts.append(vb.new_zeros((B, H, S_len, pad)))
    v_ext = torch.cat(v_ext_parts, dim=-1)

    full = F.scaled_dot_product_attention(qb, kb, v_ext, scale=scale)
    out = full[..., :d]
    p_shares = [full[..., d + mi : d + mi + 1].float() for mi in range(m_count)]
    del full, v_ext

    pie_s = torch.zeros_like(p_shares[0])
    denom = torch.zeros_like(p_shares[0])
    for p_m, w_m in zip(p_shares, brick_weights):
        pie_s = pie_s + p_m
        denom = denom + float(w_m) * p_m

    out_f = out.float()
    new_pie_s = torch.zeros_like(pie_s)
    for idx_t, p_m, w_m in zip(brick_index_tensors, p_shares, brick_weights):
        if idx_t.numel() == 0:
            continue
        new_p_m = torch.where(
            denom > 1e-12,
            pie_s * float(w_m) * p_m / denom.clamp_min(1e-12),
            p_m,
        )
        new_pie_s = new_pie_s + new_p_m
        delta_m = new_p_m - p_m
        o_m = F.scaled_dot_product_attention(
            qb,
            kb.index_select(2, idx_t),
            vb.index_select(2, idx_t),
            scale=scale,
        ).float()
        out_f = out_f + delta_m * o_m

    pie_err = float((new_pie_s - pie_s).abs().max().item())
    return out_f.to(out.dtype), {"pie_preserved_max_err": pie_err, "identity_shortcut": 0.0}


def _resolve_brick_keystone_plan(
    conditioning: Any,
    strength: float,
    brick_weights_json: str = "",
) -> Tuple[List[Dict[str, Any]], int]:
    """Extract active text-brick spans & effective weights from ComfyUI `CONDITIONING`."""
    spans: List[Dict[str, Any]] = []
    text_len = 0
    if isinstance(conditioning, (list, tuple)) and conditioning:
        first = conditioning[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            if torch.is_tensor(first[0]) and first[0].ndim >= 2:
                text_len = int(first[0].shape[1])
            meta = first[1] if isinstance(first[1], dict) else {}
            spans = [dict(s) for s in meta.get("kvdeck_brick_spans", [])]

    overrides: Dict[str, float] = {}
    if brick_weights_json and brick_weights_json.strip():
        parsed = json.loads(brick_weights_json)
        if not isinstance(parsed, dict):
            raise ValueError("brick_weights_json must be a JSON object mapping brick_name -> float weight.")
        for k, v in parsed.items():
            overrides[str(k)] = float(v)

    resolved: List[Dict[str, Any]] = []
    st = float(strength)
    for sp in spans:
        name = str(sp.get("name", ""))
        role = str(sp.get("role", ""))
        raw_w = overrides.get(name, overrides.get(role, float(sp.get("weight", 1.0))))
        eff_w = max(1e-4, 1.0 + st * (float(raw_w) - 1.0))
        s0 = int(sp["start"])
        s1 = int(sp["end"])
        if s1 > s0:
            resolved.append({"name": name, "role": role, "start": s0, "end": s1, "weight": eff_w})
            text_len = max(text_len, s1)
    return resolved, text_len


# =============================================================================
# 9. Part 2 — Local Prompt-Writer Incremental Card Patcher (Phase 5.5a + B10)
# =============================================================================

_WS_COLLAPSE_RE = re.compile(r"\s+")


def canonical_card_hash(text: str) -> str:
    """Canonical SHA-256 hash resilient to cosmetic whitespace/newline edits."""
    norm = _WS_COLLAPSE_RE.sub(" ", str(text or "").strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def compute_card_diff_and_tombstones(
    cards: Sequence[Dict[str, Any]],
    previous_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute canonical card deltas and transitive `.kvcore/` B10 dependency tombstones.

    - Cosmetic whitespace tweaks keep the identical `canonical_card_hash` -> 0 tombstones!
    - Semantic edit to Card `X` tombstones `X` + ONLY cards transitively depending on `X`,
      leaving unrelated cards untouched (`0%` stale bleed).
    """
    prev_hashes: Dict[str, str] = dict((previous_manifest or {}).get("card_hashes") or {})
    card_by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    dependents_map: Dict[str, List[str]] = collections.defaultdict(list)
    edges: List[Tuple[str, str]] = []
    cur_hashes: Dict[str, str] = {}

    for raw in cards:
        cid = str(raw["id"]).strip()
        if not cid:
            raise ValueError("Every prompt card must have a non-empty 'id'.")
        if cid in card_by_id:
            raise ValueError(f"Duplicate prompt card id: {cid!r}")
        deps = [str(d).strip() for d in (raw.get("depends_on") or []) if str(d).strip()]
        muted = bool(raw.get("muted", False))
        text = str(raw.get("text", ""))
        card_by_id[cid] = {
            "id": cid,
            "text": text,
            "depends_on": deps,
            "muted": muted,
        }
        order.append(cid)
        cur_hashes[cid] = canonical_card_hash(text)
        for dep in deps:
            dependents_map[dep].append(cid)
            edges.append((dep, cid))

    # Validate DAG (detect cycles early)
    visited: Dict[str, int] = {}

    def _dfs(node: str) -> None:
        state = visited.get(node, 0)
        if state == 1:
            raise ValueError(f"Cycle detected in prompt card dependency graph at {node!r}")
        if state == 2:
            return
        visited[node] = 1
        for nxt in dependents_map.get(node, []):
            _dfs(nxt)
        visited[node] = 2

    for cid in order:
        _dfs(cid)

    directly_changed: List[str] = []
    for cid in order:
        if card_by_id[cid]["muted"]:
            continue
        if prev_hashes.get(cid) != cur_hashes[cid]:
            directly_changed.append(cid)

    # Transitive BFS over dependents for B10 tombstones
    tombstoned_set: set[str] = set()
    downstream_rewrite: List[str] = []
    queue = collections.deque(directly_changed)
    while queue:
        src = queue.popleft()
        for child in dependents_map.get(src, []):
            if child in card_by_id and not card_by_id[child]["muted"] and child not in tombstoned_set:
                tombstoned_set.add(child)
                downstream_rewrite.append(child)
                queue.append(child)

    # Sort downstream_rewrite in topological order
    downstream_set = set(downstream_rewrite)
    indeg: Dict[str, int] = {cid: 0 for cid in downstream_rewrite}
    for dep, child in edges:
        if dep in downstream_set and child in downstream_set:
            indeg[child] += 1
    topo_q = collections.deque([cid for cid in order if cid in downstream_set and indeg[cid] == 0])
    rewrite_order: List[str] = []
    while topo_q:
        u = topo_q.popleft()
        rewrite_order.append(u)
        for v in dependents_map.get(u, []):
            if v in downstream_set:
                indeg[v] -= 1
                if indeg[v] == 0:
                    topo_q.append(v)

    tombstoned_all = [cid for cid in order if cid in set(directly_changed) or cid in downstream_set]
    unchanged = [cid for cid in order if cid not in set(tombstoned_all)]

    return {
        "schema_version": KVCORE_MANIFEST_VERSION,
        "card_hashes": cur_hashes,
        "directly_changed": directly_changed,
        "downstream_to_rewrite": rewrite_order,
        "tombstoned_cards": tombstoned_all,
        "unchanged_cards": unchanged,
        "dependency_edges": [list(e) for e in edges],
    }


def _call_local_card_rewriter(
    endpoint_url: str,
    model_name: str,
    changed_cards: Sequence[Dict[str, Any]],
    target_cards: Sequence[Dict[str, Any]],
    manifest: Dict[str, Any],
    edit_instruction: str,
    *,
    api_key: str = "",
    timeout_seconds: float = 60.0,
    max_tokens: int = 0,
) -> Dict[str, str]:
    """Call local OpenAI-compatible / kvdeckd endpoint to rewrite ONLY tombstoned downstream cards."""
    system_prompt = (
        "You are a precision storyboard prompt-card patcher. "
        "Rewrite ONLY the requested dependent cards so they reflect the updated upstream cards "
        "and edit instruction with zero stale details. Return ONLY a JSON object mapping "
        "card_id -> rewritten_text."
    )
    user_payload = {
        "edit_instruction": edit_instruction,
        "changed_upstream_cards": changed_cards,
        "cards_to_rewrite": target_cards,
        "kvcore_tombstone_manifest": {
            "schema_version": manifest["schema_version"],
            "tombstoned_cards": manifest["tombstoned_cards"],
            "unchanged_cards": manifest["unchanged_cards"],
        },
    }
    body: Dict[str, Any] = {
        "model": model_name,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    }
    if int(max_tokens) > 0:
        body["max_tokens"] = int(max_tokens)

    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout_seconds)) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    content = parsed["choices"][0]["message"]["content"]
    # Strip optional markdown code fences cleanly
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    rewrites = json.loads(cleaned)
    if not isinstance(rewrites, dict):
        raise ValueError("Prompt-writer response must be a JSON object mapping card_id -> text.")
    return {str(k): str(v) for k, v in rewrites.items()}


# =============================================================================
# 9.5 RetconShear (B10) — World-State Entity Excision & Zero-Ghost Gate
# =============================================================================

_ENTITY_SEP_RE = re.compile(r"[,;\n]+")
_ARTICLES_SET = frozenset({"a", "an", "the", "one", "two", "three", "some", "single", "this", "that"})
_NON_ADJECTIVE_BOUNDARIES = frozenset(
    {
        "a", "an", "the", "one", "two", "three", "some", "single", "this", "that",
        "with", "without", "holds", "hold", "holding", "has", "have", "having",
        "contains", "contain", "containing", "features", "feature", "featuring",
        "shows", "show", "showing", "on", "in", "at", "by", "near", "beside",
        "under", "over", "above", "below", "from", "to", "into", "onto", "of",
        "and", "or", "but", "where", "there", "is", "are", "was", "were",
        "sits", "sit", "rests", "rest", "stands", "stand", "lies", "lie",
        "hangs", "hang", "placed", "resting", "sitting", "standing", "lying",
        "desk", "table", "shelf", "shelves", "floor", "wall", "walls", "room",
        "study", "doorway", "window", "corridor", "hallway", "counter", "bench",
    }
)
_ROOM_STRUCTURAL_NOUNS = frozenset(
    {
        "room", "study", "desk", "table", "shelf", "shelves", "floor", "wall",
        "walls", "doorway", "window", "corridor", "hallway", "archway", "ceiling",
    }
)
_PINK_ELEPHANT_PREFIX_RE = (
    r"\b(?:with\s+no|without|missing|removed|absent|no\s+longer(?:\s+(?:has|have|holding|containing))?|"
    r"devoid\s+of|free\s+of|empty\s+of|lacking|no)\s+(?:a|an|the|any)?\s*"
)


def _parse_entity_list(raw: str | Sequence[str]) -> List[str]:
    """Parse comma/semicolon/newline-separated entity names, deduplicated case-insensitively."""
    if isinstance(raw, str):
        parts = _ENTITY_SEP_RE.split(raw)
    else:
        parts = [str(x) for x in raw]
    out: List[str] = []
    seen: set[str] = set()
    for p in parts:
        cleaned = _WS_COLLAPSE_RE.sub(" ", str(p or "").strip())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def _entity_regex_fragment(entity: str) -> str:
    """Whole-word case-insensitive regex fragment for an entity name (allowing simple plural)."""
    words = [re.escape(w) for w in _WS_COLLAPSE_RE.sub(" ", entity.strip()).split()]
    if not words:
        return ""
    if not words[-1].lower().endswith("s"):
        words[-1] = words[-1] + r"s?"
    return r"\b" + r"\s+".join(words) + r"\b"


def _entity_matches(candidate: str, tombstone: str) -> bool:
    """Return True if `tombstone` matches `candidate` (exact or whole-word phrase match)."""
    cand_n = _WS_COLLAPSE_RE.sub(" ", candidate.strip()).lower()
    tomb_n = _WS_COLLAPSE_RE.sub(" ", tombstone.strip()).lower()
    if not cand_n or not tomb_n:
        return False
    if cand_n == tomb_n:
        return True
    frag = _entity_regex_fragment(tomb_n)
    return bool(frag and re.search(frag, cand_n, flags=re.IGNORECASE))


def has_pink_elephant_phrasing(prompt: str, entities: Sequence[str] = ()) -> List[str]:
    """Detect forbidden negative/pink-elephant phrasing referencing tombstoned entities."""
    text = str(prompt or "")
    if not text.strip():
        return []
    hits: List[str] = []
    ent_list = _parse_entity_list(entities) if entities else []
    for ent in ent_list:
        frag = _entity_regex_fragment(ent)
        if not frag:
            continue
        pat_pre = re.compile(
            _PINK_ELEPHANT_PREFIX_RE + r"(?:[A-Za-z0-9-]+\s+){0,2}" + frag,
            flags=re.IGNORECASE,
        )
        for m in pat_pre.finditer(text):
            hits.append(m.group(0).strip())
        pat_post = re.compile(
            frag + r"\s+(?:is|are|was|were)\s+(?:gone|missing|removed|absent|no\s+longer\s+(?:there|here|present))",
            flags=re.IGNORECASE,
        )
        for m in pat_post.finditer(text):
            hits.append(m.group(0).strip())
    return hits


def _cleanup_retcon_prose(text: str) -> str:
    s = str(text or "")
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\s+([,.;!?])", r"\1", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\bwith\s*([,.;!?])", r"\1", s)
    s = re.sub(r"(?:,\s*(?:and|or)|,|\b(?:and|or))\s*([.!?;])", r"\1", s)
    s = re.sub(r"^\s*(?:,\s*|(?:and|or)\s+)+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"([.!?]\s+)(?:,\s*|(?:and|or)\s+)+", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"[ \t]{2,}", " ", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def _excise_entity_from_sentence(sentence: str, entity: str) -> str:
    """Strip tombstoned entity clauses/list-items from a sentence via pure omission."""
    frag = _entity_regex_fragment(entity)
    if not frag or not sentence.strip():
        return sentence

    s = sentence

    # 1. Strip any accidental pre-existing pink-elephant negative clauses naming this entity.
    neg_sent_pat = re.compile(
        r"^\s*(?:a|an|the|any)?\s*(?:[A-Za-z0-9-]+\s+){0,3}" + frag
        + r"\s+(?:is|are|was|were)\s+(?:gone|missing|removed|absent|no\s+longer\b)[^.!?]*[.!?]?\s*$",
        flags=re.IGNORECASE,
    )
    if neg_sent_pat.match(s):
        return ""

    neg_clause_pat = re.compile(
        r"(?:,\s*)?" + _PINK_ELEPHANT_PREFIX_RE + r"(?:[A-Za-z0-9-]+\s+){0,2}" + frag + r"(?:\s*,)?",
        flags=re.IGNORECASE,
    )
    s = neg_clause_pat.sub(" ", s)

    ent_re = re.compile(frag, flags=re.IGNORECASE)
    if not ent_re.search(s):
        return _cleanup_retcon_prose(s)

    # 2. Drop standalone prop-subject sentences (e.g., "A glowing green flask sits on the oak shelf.")
    standalone_pat = re.compile(
        r"^\s*(?P<lead>(?:(?:a|an|the|one|two|three|some|this|that)\s+)?(?:[A-Za-z0-9-]+\s+){0,3})"
        + frag
        + r"(?:\s+(?:of|with)\s+[A-Za-z0-9-]+){0,2}"
        + r"\s+(?:sits|sit|rests|rest|stands|stand|lies|lie|hangs|hang|gleams|gleam|glows|glow|"
        r"perches|perch|leans|lean|stays|stay|remains|remain|is|are|was|were)\b[^.;!?]*[.!?]?\s*$",
        flags=re.IGNORECASE,
    )
    m_standalone = standalone_pat.match(s)
    if m_standalone:
        lead_words = {w.lower() for w in re.findall(r"[A-Za-z0-9-]+", m_standalone.group("lead"))}
        if not (lead_words & _ROOM_STRUCTURAL_NOUNS):
            return ""

    # 3. Inline phrase/list-item excision without touching neighboring props or geometry.
    participial_tail_re = re.compile(
        r"^(?:\s+(?:resting|sitting|placed|lying|leaning|standing|set)\s+"
        r"(?:on|beside|near|by|upon|against|next\s+to)\s+"
        r"(?:a|an|the)\s+[A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+)?|"
        r"\s+(?:on|in|upon|inside|beside|atop)\s+(?:it|them|top)\b)",
        flags=re.IGNORECASE,
    )
    for _ in range(8):
        m = ent_re.search(s)
        if m is None:
            break
        start, end = m.start(), m.end()

        # Expand left across up to 2 pure descriptive adjectives + optional leading article.
        left_prefix = s[:start]
        tokens_l = list(re.finditer(r"[A-Za-z0-9-]+", left_prefix))
        adj_used = 0
        new_start = start
        for tok in reversed(tokens_l):
            between = s[tok.end() : new_start]
            if not re.fullmatch(r"\s+", between):
                break
            wlow = tok.group(0).lower()
            if wlow in _ARTICLES_SET:
                new_start = tok.start()
                break
            if wlow in _NON_ADJECTIVE_BOUNDARIES or adj_used >= 2:
                break
            new_start = tok.start()
            adj_used += 1
        start = new_start

        # Expand right over tight prop-only participial tail (stopping before commas/conjunctions).
        m_tail = participial_tail_re.match(s[end:])
        if m_tail:
            end += m_tail.end()

        left = s[:start]
        right = s[end:]

        # Cleanly consume joining comma / conjunction / dangling 'with'.
        m_l_comma_conj = re.search(r",\s*(?:and|or)\s+$", left, flags=re.IGNORECASE)
        m_l_comma = re.search(r",\s+$", left)
        m_r_comma_conj = re.match(r"^\s*,\s*(?:and|or)\s+", right, flags=re.IGNORECASE)
        m_r_comma = re.match(r"^\s*,\s*", right)
        m_l_conj = re.search(r"\s+(?:and|or)\s+$", left, flags=re.IGNORECASE)
        m_r_conj = re.match(r"^\s+(?:and|or)\s+", right, flags=re.IGNORECASE)
        m_l_with = re.search(r"\bwith\s+$", left, flags=re.IGNORECASE)

        if m_l_comma_conj:
            left = left[: m_l_comma_conj.start()]
        elif m_l_comma and re.match(r"^\s*(?:,|and\b|or\b|[.!?;]|$)", right, flags=re.IGNORECASE):
            left = left[: m_l_comma.start()]
            # If the remaining list now has just ", and X" after a non-comma verb clause, simplify to " and X".
            if m_r_comma_conj and "," not in left.split(",")[-1]:
                tail_clause = re.split(r"[,;]", left)[-1]
                if len(tail_clause.split()) <= 8:
                    right = re.sub(r"^\s*,\s*(and|or)\s+", r" \1 ", right, count=1, flags=re.IGNORECASE)
        elif m_r_comma_conj:
            right = right[m_r_comma_conj.end() :]
        elif m_r_comma:
            right = right[m_r_comma.end() :]
        elif m_l_conj:
            left = left[: m_l_conj.start()]
        elif m_r_conj:
            right = right[m_r_conj.end() :]
        elif m_l_with and re.match(
            r"^\s*(?:[.!?;,]|beside\b|near\b|by\b|in\b|on\b|under\b|against\b|inside\b|outside\b|$)",
            right,
            flags=re.IGNORECASE,
        ):
            left = left[: m_l_with.start()]

        s = left + (" " if left and right and not left[-1].isspace() and not right[0].isspace() else "") + right

    cleaned = _cleanup_retcon_prose(s)
    # Drop degenerate empty punctuation-only fragments.
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return ""
    return cleaned


def _format_positive_entity(entity: str) -> str:
    words = entity.strip().split()
    if not words:
        return ""
    if words[0].lower() in _ARTICLES_SET or words[0][0].isdigit():
        return entity.strip()
    art = "an" if words[0][0].lower() in "aeiou" else "a"
    return f"{art} {entity.strip()}"


def retcon_excise_entities(
    room_prompt: str,
    retconned_entities: str | Sequence[str],
    added_entities: str | Sequence[str] = "",
    doorway_geometry: str = "",
) -> Dict[str, Any]:
    """KVDeck RetconShear (B10) — True Entity Omission + Bidirectional ADD -> DELETE.

    Strips tombstoned entity clauses/phrases WITHOUT ever injecting pink-elephant
    negative phrasing (`"no apple"`, `"without flask"`), preserves Doorway-Framing
    Geometry (`S1`) verbatim, and resolves bidirectional `ADD -> DELETE` lifecycles
    (where any entity listed in `retconned_entities` overrides an earlier addition).
    """
    retconned = _parse_entity_list(retconned_entities)
    added = _parse_entity_list(added_entities)

    added_then_excised: List[str] = []
    active_added: List[str] = []
    for ent in added:
        if any(_entity_matches(ent, tomb) for tomb in retconned):
            added_then_excised.append(ent)
        else:
            active_added.append(ent)

    geo = str(doorway_geometry or "").strip()
    body = str(room_prompt or "").strip()
    geo_preserved = False
    if geo:
        geo_preserved = True
        if body.startswith(geo):
            body = body[len(geo) :].lstrip()

    # Split body into sentences, apply longest-first excision per sentence.
    sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", body) if seg.strip()] if body else []
    retconned_sorted = sorted(retconned, key=len, reverse=True)

    kept_sentences: List[str] = []
    for sent in sentences:
        cur = sent
        for ent in retconned_sorted:
            if not cur:
                break
            cur = _excise_entity_from_sentence(cur, ent)
        if cur:
            kept_sentences.append(cur)

    cleaned_body = " ".join(kept_sentences).strip()

    # Append active added entities as positive visual prose (never duplicating existing mentions).
    newly_appended: List[str] = []
    for ent in active_added:
        frag = _entity_regex_fragment(ent)
        combined_check = f"{geo} {cleaned_body}".strip()
        if frag and not re.search(frag, combined_check, flags=re.IGNORECASE):
            newly_appended.append(ent)

    if newly_appended:
        if cleaned_body and cleaned_body[-1] not in ".!?":
            cleaned_body += "."
        formatted = [_format_positive_entity(e) for e in newly_appended]
        if len(formatted) == 1:
            add_sent = f"{formatted[0][0].upper()}{formatted[0][1:]} is visible in the room."
        elif len(formatted) == 2:
            add_sent = f"{formatted[0][0].upper()}{formatted[0][1:]} and {formatted[1]} are visible in the room."
        else:
            add_sent = (
                f"{formatted[0][0].upper()}{formatted[0][1:]}, "
                + ", ".join(formatted[1:-1])
                + f", and {formatted[-1]} are visible in the room."
            )
        cleaned_body = f"{cleaned_body} {add_sent}".strip() if cleaned_body else add_sent

    if geo:
        final_prompt = f"{geo} {cleaned_body}".strip() if cleaned_body else geo
    else:
        final_prompt = cleaned_body

    # Audit: verify zero tombstoned entities remain in non-geometry body and zero pink elephants exist.
    remaining_tombstones: List[str] = []
    for ent in retconned:
        frag = _entity_regex_fragment(ent)
        if frag and re.search(frag, cleaned_body, flags=re.IGNORECASE):
            remaining_tombstones.append(ent)
    pink_hits = has_pink_elephant_phrasing(final_prompt, retconned)

    return {
        "cleaned_prompt": final_prompt,
        "doorway_geometry": geo,
        "doorway_geometry_preserved": (not geo) or final_prompt.startswith(geo),
        "excised_entities": retconned,
        "active_added_entities": active_added,
        "added_then_excised": added_then_excised,
        "newly_appended_entities": newly_appended,
        "remaining_tombstones": remaining_tombstones,
        "pink_elephant_hits": pink_hits,
        "pink_elephant_free": len(pink_hits) == 0,
        "omission_complete": len(remaining_tombstones) == 0 and len(pink_hits) == 0,
    }


def select_exit_frame(
    latent: Optional[Dict[str, Any]],
    frame_index: int = -1,
    receipt_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Select the post-mutation exit anchor frame (`lat_post`) from a video LATENT.

    Using `frame_index = -1` (the final post-pickup frame `lat_post`) instead of
    naive `lat = 0` prevents pre-mutation prop ghosts from respawning on room return.
    """
    if latent is None or not isinstance(latent, dict) or "samples" not in latent:
        return None, {
            "selected": False,
            "reason": "no_latent_input",
            "requested_frame_index": int(frame_index),
            "resolved_frame_index": None,
            "total_frames": 0,
            "is_pre_mutation_zero_risk": False,
            "frame0_to_exit_rms_delta": None,
        }

    samples = latent["samples"]
    if not torch.is_tensor(samples):
        raise TypeError("latent['samples'] must be a torch.Tensor.")

    if samples.ndim == 5:
        total_t = int(samples.shape[2])
        req = int(frame_index)
        idx = total_t + req if req < 0 else req
        idx = max(0, min(total_t - 1, idx))
        exit_samples = samples[:, :, idx : idx + 1, :, :].detach().clone()
        is_zero_risk = total_t > 1 and idx == 0
        delta_rms = (
            float((samples[:, :, idx] - samples[:, :, 0]).float().pow(2).mean().sqrt().item())
            if total_t > 1
            else 0.0
        )
    elif samples.ndim == 4:
        total_t = 1
        idx = 0
        exit_samples = samples.detach().clone()
        is_zero_risk = False
        delta_rms = 0.0
    else:
        raise ValueError(f"Expected 4D or 5D latent samples tensor, got shape {tuple(samples.shape)}")

    out_latent: Dict[str, Any] = {}
    for k, v in latent.items():
        if k in ("samples", "clown_keyframe_originals", "clown_keyframe_back"):
            continue
        if k == "noise_mask" and torch.is_tensor(v) and v.ndim == 5 and int(v.shape[2]) == total_t:
            out_latent[k] = v[:, :, idx : idx + 1, :, :].detach().clone()
        else:
            out_latent[k] = v.detach().clone() if torch.is_tensor(v) else v

    out_latent["samples"] = exit_samples
    out_latent["clown_keyframe_slots"] = [0]
    out_latent["kvdeck_retconshear_exit_frame_index"] = idx
    if receipt_meta is not None:
        out_latent["kvdeck_retconshear_receipt"] = dict(receipt_meta)

    return out_latent, {
        "selected": True,
        "requested_frame_index": int(frame_index),
        "resolved_frame_index": idx,
        "total_frames": total_t,
        "is_pre_mutation_zero_risk": is_zero_risk,
        "frame0_to_exit_rms_delta": round(delta_rms, 6),
    }


def _connected_components_2d(mask_2d: torch.Tensor) -> Tuple[int, int, int]:
    """Pure-CPU 8-connected component labeling on a 2D boolean mask `[H, W]`."""
    grid = mask_2d.detach().to("cpu", dtype=torch.bool).tolist()
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    if h == 0 or w == 0:
        return 0, 0, 0

    visited = [[False] * w for _ in range(h)]
    cluster_count = 0
    max_cluster = 0
    total_active = 0
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for r in range(h):
        row = grid[r]
        vis_r = visited[r]
        for c in range(w):
            if not row[c] or vis_r[c]:
                continue
            cluster_count += 1
            area = 0
            stack = [(r, c)]
            vis_r[c] = True
            while stack:
                cr, cc = stack.pop()
                area += 1
                for dr, dc in neighbors:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] and not visited[nr][nc]:
                        visited[nr][nc] = True
                        stack.append((nr, nc))
            total_active += area
            if area > max_cluster:
                max_cluster = area
    return cluster_count, max_cluster, total_active


def _parse_roi_box(roi_box: str, h: int, w: int) -> Tuple[int, int, int, int]:
    raw = str(roi_box or "").strip()
    if not raw:
        return 0, 0, h, w
    parts = [float(p.strip()) for p in raw.split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"roi_box must have 4 normalized floats 'x0,y0,x1,y1', got {roi_box!r}")
    x0f, y0f, x1f, y1f = parts
    x0 = max(0, min(w - 1, int(round(min(x0f, x1f) * w))))
    x1 = max(x0 + 1, min(w, int(round(max(x0f, x1f) * w))))
    y0 = max(0, min(h - 1, int(round(min(y0f, y1f) * h))))
    y1 = max(y0 + 1, min(h, int(round(max(y0f, y1f) * h))))
    return y0, x0, y1, x1


def _extract_spatial_map(obj: Any, *, take_last: bool = True) -> Tuple[torch.Tensor, str]:
    """Normalize IMAGE `[B,H,W,C]`/`[H,W,C]` or LATENT `[B,C,T,H,W]` to `[C, H, W]` float32."""
    if isinstance(obj, dict) and "samples" in obj:
        t = obj["samples"]
        if not torch.is_tensor(t):
            raise TypeError("LATENT['samples'] must be a tensor.")
        if t.ndim == 5:
            idx = -1 if take_last else 0
            return t[0, :, idx].detach().to("cpu", dtype=torch.float32), "latent_diff"
        if t.ndim == 4:
            return t[0].detach().to("cpu", dtype=torch.float32), "latent_diff"
        raise ValueError(f"Unsupported latent shape for residual check: {tuple(t.shape)}")
    if torch.is_tensor(obj):
        if obj.ndim == 4:
            # ComfyUI IMAGE [B, H, W, C]
            idx = -1 if take_last else 0
            return obj[idx, :, :, :3].permute(2, 0, 1).detach().to("cpu", dtype=torch.float32), "image_diff"
        if obj.ndim == 3:
            if obj.shape[-1] in (1, 3, 4):
                return obj[:, :, :3].permute(2, 0, 1).detach().to("cpu", dtype=torch.float32), "image_diff"
            return obj.detach().to("cpu", dtype=torch.float32), "latent_diff"
        raise ValueError(f"Unsupported tensor shape for residual check: {tuple(obj.shape)}")
    raise TypeError(f"Unsupported input type for residual check: {type(obj).__name__}")


def verify_zero_residual(
    post_frame: Any,
    reference_frame: Any = None,
    *,
    diff_threshold: float = 0.15,
    min_cluster_pixels: int = 12,
    min_cluster_fraction: float = 0.001,
    roi_box: str = "",
    eye_safe_chroma_floor: float = 0.08,
    max_grid_side: int = 128,
) -> Dict[str, Any]:
    """Eye-safe connected-component residual gate for RetconShear (B10).

    Filters isolated compression speckles (`< min_cluster_pixels`) and faint
    low-chroma shimmer (`< eye_safe_chroma_floor`) while rejecting contiguous
    ghost-prop residual clusters (`max_cluster_pixels >= effective_min_cluster`).
    """
    if post_frame is None or reference_frame is None:
        return {
            "checked": False,
            "mode": "unchecked",
            "zero_residual_verified": True,
            "max_cluster_pixels": 0,
            "effective_min_cluster_pixels": int(min_cluster_pixels),
            "max_cluster_fraction": 0.0,
            "cluster_count": 0,
            "total_residual_pixels": 0,
            "mean_residual": 0.0,
            "grid_hw": [0, 0],
        }

    post_chw, mode = _extract_spatial_map(post_frame, take_last=True)
    ref_chw, _ = _extract_spatial_map(reference_frame, take_last=True)

    if post_chw.shape != ref_chw.shape:
        ref_chw = F.interpolate(
            ref_chw.unsqueeze(0),
            size=(post_chw.shape[1], post_chw.shape[2]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    c, h, w = post_chw.shape
    y0, x0, y1, x1 = _parse_roi_box(roi_box, h, w)
    post_roi = post_chw[:, y0:y1, x0:x1]
    ref_roi = ref_chw[:, y0:y1, x0:x1]

    rh, rw = int(post_roi.shape[1]), int(post_roi.shape[2])
    if max(rh, rw) > int(max_grid_side):
        scale = float(max_grid_side) / float(max(rh, rw))
        nh = max(1, int(round(rh * scale)))
        nw = max(1, int(round(rw * scale)))
        post_roi = F.interpolate(post_roi.unsqueeze(0), size=(nh, nw), mode="area").squeeze(0)
        ref_roi = F.interpolate(ref_roi.unsqueeze(0), size=(nh, nw), mode="area").squeeze(0)
        rh, rw = nh, nw

    diff_abs = (post_roi - ref_roi).abs()
    if mode == "image_diff" and c >= 3:
        # Eye-safe chroma-aware residual: suppress pure tiny luma shimmer below eye_safe_chroma_floor.
        diff_map = diff_abs.mean(dim=0)
        chroma_post = post_roi - post_roi.mean(dim=0, keepdim=True)
        chroma_ref = ref_roi - ref_roi.mean(dim=0, keepdim=True)
        chroma_diff = (chroma_post - chroma_ref).abs().max(dim=0).values
        luma_diff = diff_abs.max(dim=0).values
        active_mask = (diff_map >= float(diff_threshold)) & (
            (chroma_diff >= float(eye_safe_chroma_floor)) | (luma_diff >= float(diff_threshold) * 1.5)
        )
    else:
        diff_map = diff_abs.mean(dim=0)
        active_mask = diff_map >= float(diff_threshold)

    cluster_count, max_cluster, total_active = _connected_components_2d(active_mask)
    eff_min = max(1, max(int(min_cluster_pixels), int(round(rh * rw * float(min_cluster_fraction)))))
    zero_ok = max_cluster < eff_min
    return {
        "checked": True,
        "mode": mode,
        "zero_residual_verified": bool(zero_ok),
        "max_cluster_pixels": int(max_cluster),
        "effective_min_cluster_pixels": int(eff_min),
        "max_cluster_fraction": round(float(max_cluster) / float(max(1, rh * rw)), 6),
        "cluster_count": int(cluster_count),
        "total_residual_pixels": int(total_active),
        "mean_residual": round(float(diff_map.mean().item()), 6),
        "grid_hw": [rh, rw],
    }


def inspect_context_noise_safety(
    video_latent: Optional[Dict[str, Any]] = None,
    context_noise_strength: float = 0.0,
    cross_room_return: bool = True,
) -> Dict[str, Any]:
    """Audit Geiru ContextNoise x KeystoneAttention donor-pool safety on cross-room returns.

    `GeiruKeystoneAttention` treats only frames with `denoise_mask < 0.5` as held donor
    frames (`_held_video_latents`). Pairing high-mask ContextNoise (`mask >= 0.6` or
    `>= 0.5`) on cross-room returns drops noisy held latents from the donor pool,
    halving the attention pool available to KeystoneAttention.
    """
    detected_max_held_mask = 0.0
    if isinstance(video_latent, dict) and torch.is_tensor(video_latent.get("noise_mask")):
        nm = video_latent["noise_mask"].detach().to("cpu", dtype=torch.float32)
        if nm.ndim == 5:
            per_t = nm.mean(dim=(0, 1, 3, 4)).tolist()
            # Held frames with ContextNoise ramp sit strictly between 0 and <0.999 (new frames are 1.0)
            partial = [float(v) for v in per_t if 0.0 < float(v) < 0.999]
            if partial:
                detected_max_held_mask = max(partial)

    eff_mask = max(float(context_noise_strength), detected_max_held_mask)
    warn = bool(cross_room_return) and eff_mask >= CONTEXT_NOISE_KA_MASK_CUTOFF
    if warn:
        severity = "high" if eff_mask >= CONTEXT_NOISE_HIGH_MASK_WARN else "moderate"
        msg = (
            f"[WARNING] ContextNoise x KeystoneAttention donor-pool hazard: "
            f"effective held-frame mask={eff_mask:.2f} >= 0.50 (high-risk >= 0.60) on a cross-room return. "
            f"GeiruKeystoneAttention excludes held latents with denoise_mask >= 0.50, halving the donor pool; "
            f"reduce ContextNoise strength to <= {CONTEXT_NOISE_SAFE_MAX:.2f} or disable it on cross-room returns."
        )
    else:
        severity = "ok"
        msg = ""

    return {
        "warning": warn,
        "severity": severity,
        "cross_room_return": bool(cross_room_return),
        "declared_context_noise_strength": round(float(context_noise_strength), 4),
        "detected_max_held_mask": round(detected_max_held_mask, 4),
        "effective_context_noise_mask": round(eff_mask, 4),
        "ka_mask_cutoff": CONTEXT_NOISE_KA_MASK_CUTOFF,
        "recommended_max_context_noise": CONTEXT_NOISE_SAFE_MAX,
        "message": msg,
    }


def build_retconshear_receipt(
    room_id: str,
    excision: Dict[str, Any],
    exit_info: Dict[str, Any],
    residual_info: Dict[str, Any],
    context_noise_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a deterministic SHA-256 `retconshear_receipt` payload for SceneBank metadata."""
    core = {
        "schema_version": RETCONSHEAR_SCHEMA_VERSION,
        "room_id": str(room_id or "").strip(),
        "cleaned_prompt": excision["cleaned_prompt"],
        "doorway_geometry": excision["doorway_geometry"],
        "doorway_geometry_preserved": bool(excision["doorway_geometry_preserved"]),
        "excised_entities": list(excision["excised_entities"]),
        "active_added_entities": list(excision["active_added_entities"]),
        "added_then_excised": list(excision["added_then_excised"]),
        "pink_elephant_free": bool(excision["pink_elephant_free"]),
        "omission_complete": bool(excision["omission_complete"]),
        "exit_frame_index": exit_info["resolved_frame_index"],
        "exit_frame_selected": bool(exit_info["selected"]),
        "is_pre_mutation_zero_risk": bool(exit_info["is_pre_mutation_zero_risk"]),
        "zero_residual_checked": bool(residual_info["checked"]),
        "zero_residual_verified": bool(residual_info["zero_residual_verified"]),
        "max_cluster_pixels": int(residual_info["max_cluster_pixels"]),
        "context_noise_warning": bool(context_noise_info["warning"]),
        "effective_context_noise_mask": float(context_noise_info["effective_context_noise_mask"]),
    }
    digest = hashlib.sha256(
        json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    receipt = dict(core)
    receipt["sha256"] = digest
    return receipt


# =============================================================================
# 9.5 Dynamic Subject Room Brick (v3 — Internal Q_video x K_text Salience Tap
#     & Step-0 Static Room Lock + All-Block log(w_eff) Auto-Shear)
# =============================================================================

_XATTN_FALLBACK_TOKEN_RE = re.compile(
    r"<(?:Subject|Picture|Audio|Video)\s+\d+>|</?d>|[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z0-9]"
)


def _project_minimax_h3_qkv(
    self_attn: Any,
    xt: torch.Tensor,
    rope_freqs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project MiniMax-H3 `Attention` `(q, k, v)` into `[1, H, S_len, d]`.

    Compatible with both live ComfyUI `MiniMaxH3Model` (CUDA/FP8/INT8/block-streamed)
    and pure-CPU synthetic test stubs. Stores zero persistent weights or caches.
    """
    s_len = int(xt.shape[0])
    device = xt.device
    q, k, v = self_attn.qkv_proj(xt).split(self_attn.heads * self_attn.head_dim, dim=-1)
    v = v.view(s_len, self_attn.heads, self_attn.head_dim)
    if rope_freqs is not None:
        try:
            import comfy.model_management as mm
            import comfy.quant_ops as qo

            q = q.view(1, s_len, self_attn.heads, self_attn.head_dim)
            k = k.view(1, s_len, self_attn.heads, self_attn.head_dim)
            qw = mm.cast_to(self_attn.q_norm.weight, device=device)
            kw = mm.cast_to(self_attn.k_norm.weight, device=device)
            rot = rope_freqs.shape[-3] * 2
            q, k = qo.ck.rms_rope_split_half(
                q, k, rope_freqs, qw, kw, epsilon=self_attn.q_norm.eps, rot_dim=rot
            )
            q, k = q[0], k[0]
        except Exception:
            qv = q.view(s_len, self_attn.heads, self_attn.head_dim)
            kv = k.view(s_len, self_attn.heads, self_attn.head_dim)
            q = self_attn.q_norm(qv) if getattr(self_attn, "q_norm", None) is not None else qv
            k = self_attn.k_norm(kv) if getattr(self_attn, "k_norm", None) is not None else kv
    else:
        qv = q.view(s_len, self_attn.heads, self_attn.head_dim)
        kv = k.view(s_len, self_attn.heads, self_attn.head_dim)
        q = self_attn.q_norm(qv) if getattr(self_attn, "q_norm", None) is not None else qv
        k = self_attn.k_norm(kv) if getattr(self_attn, "k_norm", None) is not None else kv
    return (
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
    )


def _extract_hf_tokenizer_from_clip(clip: Any) -> Any:
    """Best-effort extraction of an HF/Qwen tokenizer from ComfyUI CLIP (returns None if unavailable)."""
    if clip is None:
        return None
    tok_root = getattr(clip, "tokenizer", None)
    if tok_root is None:
        return None
    for attr in ("qwen3vl_32b", "minimax", "llama"):
        sub = getattr(tok_root, attr, None)
        if sub is not None:
            inner = getattr(sub, "tokenizer", None)
            if inner is not None:
                return inner
    inner = getattr(tok_root, "tokenizer", None)
    if inner is not None:
        return inner
    if hasattr(tok_root, "encode") and hasattr(tok_root, "decode"):
        return tok_root
    return None


@dataclasses.dataclass(frozen=True)
class TimestepGateConfig:
    """Configuration for timestep-gated `MAINodes_H3DynamicRoomBrick` control.

    Defaults match the Step-0 static-room lock recipe (`0%-85%` full gate,
    `0.05` smooth raised-cosine taper-out, `0.0` at final polish steps).
    """

    enabled: bool = True
    start_frac: float = DEFAULT_DYN_ROOM_GATE_START_FRAC      # 0.00 -> Step-0 static room lock!
    end_frac: float = DEFAULT_DYN_ROOM_GATE_END_FRAC          # 0.85 -> active over 0%-85%
    ramp_in_frac: float = DEFAULT_DYN_ROOM_RAMP_IN_FRAC       # 0.00 -> immediate full gate at start_frac
    taper_out_frac: float = DEFAULT_DYN_ROOM_TAPER_OUT_FRAC   # 0.05 -> smooth taper [0.85, 0.90) -> 0.0


def compute_timestep_gate_from_frac(
    frac: float,
    cfg: TimestepGateConfig = TimestepGateConfig(),
    *,
    step_width: float = 0.05,
) -> float:
    """Evaluate scalar timestep gate in `[0.0, 1.0]` at denoising progress `frac in [0, 1]`.

    Guarantees:
      - If `cfg.enabled is False`: returns `1.0` for all `frac`.
      - Strictly `0.0` for all `frac < cfg.start_frac`.
      - Strictly active (`> 0.0`, peaking at `1.0`) for `cfg.start_frac <= frac < cfg.end_frac`.
      - Smooth raised-cosine taper over `[cfg.end_frac, cfg.end_frac + cfg.taper_out_frac)`,
        reaching exact `0.0` for `frac >= cfg.end_frac + cfg.taper_out_frac`.
    """
    if not cfg.enabled:
        return 1.0

    f = float(frac)
    start = float(cfg.start_frac)
    end = float(cfg.end_frac)
    eps = 1e-9

    if f < start - eps:
        return 0.0

    if f < end - eps:
        ramp = float(cfg.ramp_in_frac)
        if ramp <= 0.0 or f >= start + ramp - eps:
            return 1.0
        u = min(1.0, max(0.0, (f - start + 0.5 * max(step_width, 1e-4)) / ramp))
        return float(0.5 * (1.0 - math.cos(math.pi * u)))

    taper = float(cfg.taper_out_frac)
    if taper <= 0.0 or f >= end + taper - eps:
        return 0.0
    u = min(1.0, max(0.0, (f - end + 0.5 * max(step_width, 1e-4)) / taper))
    return float(0.5 * (1.0 + math.cos(math.pi * u)))


def _resolve_sigma_from_timestep(
    timestep: Any,
    sigmas: Any,
    topts: Optional[Dict[str, Any]] = None,
) -> float:
    """Resolve current sigma onto the exact same scale as `sample_sigmas`.

    Live ComfyUI `MiniMaxH3Model` passes `timestep = sigma * 1000.0` (0..1000) while
    `sample_sigmas` lives in `[0, 1]` (and `transformer_options["sigmas"]` carries the
    unscaled current sigma). Synthetic tests may pass raw `sigma` directly in `timestep`.
    """
    if isinstance(topts, dict) and topts.get("sigmas") is not None:
        s_cur = topts["sigmas"]
        t_val = float(s_cur.flatten()[0].item()) if torch.is_tensor(s_cur) else float(s_cur)
    else:
        t_val = float(timestep.flatten()[0].item()) if torch.is_tensor(timestep) else float(timestep)

    if sigmas is not None:
        if torch.is_tensor(sigmas):
            s_max = float(sigmas.detach().float().max().item()) if sigmas.numel() > 0 else 1.0
        else:
            s_seq = [float(x) for x in sigmas]
            s_max = max(s_seq) if s_seq else 1.0
        if t_val > 1.5 and s_max <= 1.5:
            return t_val / 1000.0
    return t_val


def compute_timestep_gate_from_sigma(
    sigma_cur: float,
    sigmas: Sequence[float],
    cfg: TimestepGateConfig = TimestepGateConfig(),
) -> Tuple[float, int]:
    """Resolve `(timestep_gate, step_idx)` from `(sigma_cur, sample_sigmas)`."""
    s_list = [float(x) for x in sigmas]
    n_steps = max(1, len(s_list) - 1)
    active = s_list[:n_steps]
    cur = float(sigma_cur)
    step_idx = min(range(len(active)), key=lambda i: abs(active[i] - cur))
    gate = compute_timestep_gate_from_frac(
        step_idx / float(n_steps),
        cfg,
        step_width=1.0 / float(n_steps),
    )
    return float(gate), int(step_idx)


@dataclasses.dataclass(frozen=True)
class SoftShearConfig:
    """Parameters for smooth soft-shear `log(w_eff)` damping of dynamic subject patches.

    Defaults (`alpha=0.99, tau=0.42, temp=0.05`) keep static room geometry at
    `w_patch = 1.00` (`bias = 0.0`) while damping peak dynamic subject patches to
    `w_min = 0.01` -> exact additive softmax logit bias `log(0.01) = -4.6052`.
    """

    alpha: float = DEFAULT_DYN_ROOM_AUTOSHEAR_ALPHA
    tau: float = DEFAULT_DYN_ROOM_AUTOSHEAR_TAU
    temp: float = DEFAULT_DYN_ROOM_AUTOSHEAR_TEMP
    low_pct: float = 0.0
    high_pct: float = 100.0


def tokenize_with_char_spans(
    prompt: str,
    tokenizer: Any = None,
) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Return `(token_strings, char_spans)` using an HF/Qwen tokenizer or deterministic fallback."""
    if tokenizer is not None:
        try:
            enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            spans = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
            toks = [tokenizer.decode([tid]) for tid in ids]
            if len(toks) == len(spans) and len(toks) > 0:
                return toks, spans
        except Exception:
            pass

        try:
            ids = list(tokenizer.encode(prompt, add_special_tokens=False))
            toks_s: List[str] = []
            spans_s: List[Tuple[int, int]] = []
            cursor = 0
            for tid in ids:
                piece = tokenizer.decode([tid])
                toks_s.append(piece)
                needle = piece.strip() if piece.strip() else piece
                pos = prompt.find(needle, cursor) if needle else -1
                if pos >= 0:
                    c0 = pos
                    c1 = pos + len(needle)
                    cursor = c1
                else:
                    c0 = cursor
                    c1 = min(len(prompt), cursor + max(1, len(piece)))
                    cursor = c1
                spans_s.append((c0, c1))
            if toks_s:
                return toks_s, spans_s
        except Exception:
            pass

    toks_fb: List[str] = []
    spans_fb: List[Tuple[int, int]] = []
    for m in _XATTN_FALLBACK_TOKEN_RE.finditer(prompt):
        toks_fb.append(m.group(0))
        spans_fb.append((m.start(), m.end()))
    return toks_fb, spans_fb


def parse_salience_keywords(keywords: str | Sequence[str]) -> List[str]:
    """Parse comma/newline-separated dynamic entity keywords while preserving order."""
    if isinstance(keywords, str):
        raw = [p.strip() for p in re.split(r"[,;\n]+", keywords) if p.strip()]
    else:
        raw = [str(p).strip() for p in keywords if str(p).strip()]
    seen: set[str] = set()
    out: List[str] = []
    for item in raw:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def match_dynamic_entity_token_spans(
    prompt: str,
    keywords: str | Sequence[str] = DEFAULT_SALIENCE_ENTITY_KEYWORDS,
    *,
    tokenizer: Any = None,
    total_text_segment_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Automatically locate dynamic subject/prop token indices inside `prompt` (ZERO manual masks).

    When `total_text_segment_len` exceeds `num_prompt_tokens` (because MiniMax-H3 Ref2VA prepends
    `<Picture i> [vision tokens] <Audio j>` before the text prompt), shifts indices by
    `prompt_offset = total_text_segment_len - num_prompt_tokens` onto `"text"` segment columns.
    """
    kw_list = parse_salience_keywords(keywords)
    toks, spans = tokenize_with_char_spans(str(prompt or ""), tokenizer=tokenizer)
    num_prompt_tokens = len(toks)
    eff_total = (
        max(num_prompt_tokens, int(total_text_segment_len))
        if total_text_segment_len is not None
        else num_prompt_tokens
    )
    prompt_offset = eff_total - num_prompt_tokens

    prompt_low = str(prompt or "").lower()
    matched_by_kw: Dict[str, List[int]] = {}
    matched_prompt_set: set[int] = set()

    for kw in kw_list:
        kw_low = kw.lower()
        char_hits = [(m.start(), m.end()) for m in re.finditer(re.escape(kw_low), prompt_low)]
        if not char_hits:
            continue
        kw_tok_idxs: set[int] = set()
        for c0, c1 in char_hits:
            for ti, (t0, t1) in enumerate(spans):
                if t1 > c0 and t0 < c1:
                    kw_tok_idxs.add(ti)
                    matched_prompt_set.add(ti)
        if kw_tok_idxs:
            matched_by_kw[kw] = sorted(ti + prompt_offset for ti in kw_tok_idxs)

    prompt_indices = sorted(matched_prompt_set)
    segment_indices = [ti + prompt_offset for ti in prompt_indices]
    return {
        "num_prompt_tokens": int(num_prompt_tokens),
        "total_text_segment_len": int(eff_total),
        "prompt_offset": int(prompt_offset),
        "prompt_token_indices": prompt_indices,
        "segment_token_indices": segment_indices,
        "matched_keywords": matched_by_kw,
        "matched_token_strings": [toks[i] for i in prompt_indices],
    }


def compute_xattn_entity_salience_from_qk(
    q_video: torch.Tensor,
    k_text: torch.Tensor,
    entity_token_indices: Sequence[int],
    grid_thw: Tuple[int, int, int],
    *,
    query_chunk_size: int = DEFAULT_SALIENCE_QUERY_CHUNK_SIZE,
    head_chunk_size: int = DEFAULT_SALIENCE_HEAD_CHUNK_SIZE,
) -> torch.Tensor:
    """Compute purely internal `Q_video x K_text` cross-attention entity salience `[T_lat, H_patch, W_patch]`.

    Chunked over `(query_chunk_size=1024, head_chunk_size=4)` so peak transient VRAM stays
    `< 150 MB` even on full 141-frame HD MiniMax-H3 clips, returning a tiny `float32`
    `[T_lat, H_patch, W_patch]` tensor (~75 KB for `[42, 16, 28]`).
    """
    t_lat, h_p, w_p = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    n_expected = t_lat * h_p * w_p
    _b_sz, n_heads, n_vid, head_dim = q_video.shape
    l_text = int(k_text.shape[2])
    if n_vid != n_expected:
        raise ValueError(f"N_video={n_vid} != T*H*W={t_lat}*{h_p}*{w_p}={n_expected}")

    valid_idx = sorted({int(i) for i in entity_token_indices if 0 <= int(i) < l_text})
    if not valid_idx or l_text == 0:
        return torch.zeros((t_lat, h_p, w_p), dtype=torch.float32, device=q_video.device)

    ent_t = torch.tensor(valid_idx, dtype=torch.long, device=q_video.device)
    scale = float(head_dim) ** -0.5

    acc = torch.zeros((n_vid,), dtype=torch.float32, device=q_video.device)
    q_step = max(1, int(query_chunk_size))
    h_step = max(1, int(head_chunk_size))

    with torch.no_grad():
        for h0 in range(0, n_heads, h_step):
            h1 = min(n_heads, h0 + h_step)
            kt_chunk = k_text[:, h0:h1, :, :].float()
            kt_t = kt_chunk.transpose(-2, -1)
            for q0 in range(0, n_vid, q_step):
                q1 = min(n_vid, q0 + q_step)
                qv_chunk = q_video[:, h0:h1, q0:q1, :].float()
                logits = torch.matmul(qv_chunk, kt_t) * scale
                probs = torch.softmax(logits, dim=-1)
                ent_mass = probs.index_select(-1, ent_t).sum(dim=-1)
                acc[q0:q1] += ent_mass.mean(dim=0).sum(dim=0)
            del kt_chunk, kt_t

    acc = acc / float(max(1, n_heads))
    return acc.reshape(t_lat, h_p, w_p).contiguous()


def normalize_salience_map(
    salience_hw: torch.Tensor,
    *,
    low_pct: float = 0.0,
    high_pct: float = 100.0,
) -> torch.Tensor:
    """Normalize raw salience `[..., H_patch, W_patch]` cleanly into `[0.0, 1.0]` with zero NaN/Inf."""
    s = salience_hw.detach().float()
    s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    flat = s.reshape(-1)
    if flat.numel() == 0:
        return torch.zeros_like(s)
    if low_pct <= 0.0:
        lo = float(flat.min().item())
    else:
        lo = float(torch.quantile(flat, float(low_pct) / 100.0).item())
    if high_pct >= 100.0:
        hi = float(flat.max().item())
    else:
        hi = float(torch.quantile(flat, float(high_pct) / 100.0).item())

    denom = hi - lo
    if denom <= 1e-12:
        return torch.zeros_like(s)
    return torch.clamp((s - lo) / denom, 0.0, 1.0)


def compute_soft_shear_patch_weights(
    salience_hw: torch.Tensor,
    cfg: SoftShearConfig = SoftShearConfig(),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute smooth soft-shear patch weights `w_patch in [1 - alpha, 1.0]` from salience.

        w_patch = 1.0 - alpha * norm_sigmoid((s - tau) / temp)

    Guarantees:
      - Static room geometry (`s == 0.0`) stays at exact `w_patch == 1.0` (`log(w) == 0.0`).
      - Peak dynamic subject patches (`s == 1.0`) reach `w_min = 1.0 - alpha`
        (`0.01` at `alpha=0.99` -> exact additive logit bias `log(0.01) = -4.6052`).
      - At `alpha == 0.0`, returns exact `1.0` everywhere.
    """
    s_norm = normalize_salience_map(salience_hw, low_pct=cfg.low_pct, high_pct=cfg.high_pct)
    alpha = float(max(0.0, min(0.999, cfg.alpha)))
    if alpha <= 0.0:
        return torch.ones_like(s_norm), s_norm

    tau = float(cfg.tau)
    temp = max(1e-4, float(cfg.temp))
    sig = torch.sigmoid((s_norm - tau) / temp)
    sig_0 = 1.0 / (1.0 + math.exp(-((0.0 - tau) / temp)))
    sig_1 = 1.0 / (1.0 + math.exp(-((1.0 - tau) / temp)))
    span = max(sig_1 - sig_0, 1e-8)
    gate_s = torch.clamp((sig - sig_0) / span, 0.0, 1.0)
    w_patch = 1.0 - alpha * gate_s
    w_patch = torch.clamp(torch.nan_to_num(w_patch, nan=1.0, posinf=1.0, neginf=1.0), 1.0 - alpha, 1.0)
    return w_patch.contiguous(), s_norm.contiguous()


def render_salience_preview_image(
    salience_norm_hw: Optional[torch.Tensor],
    patch_weights_hw: Optional[torch.Tensor] = None,
    *,
    upscale: int = 16,
) -> torch.Tensor:
    """Render a ComfyUI `IMAGE` (`[1, H, W, 3]` float32 in `[0, 1]`) heatmap preview.

    Pure PyTorch (zero PIL/matplotlib dependency). Left panel renders normalized
    `Q_video x K_text` salience (navy -> orange -> bright yellow); when `patch_weights_hw`
    is supplied, right panel renders soft-shear patch weights (green=1.00 static room lock,
    red=0.01 auto-sheared subject).
    """
    if salience_norm_hw is None or salience_norm_hw.numel() == 0:
        return torch.full((1, 64, 128, 3), 0.08, dtype=torch.float32)

    s = torch.clamp(salience_norm_hw.detach().to("cpu", dtype=torch.float32), 0.0, 1.0)
    if s.ndim > 2:
        s = s.reshape(-1, s.shape[-2], s.shape[-1]).max(dim=0).values
    h, w = int(s.shape[0]), int(s.shape[1])
    scale = max(1, int(upscale))
    out_h, out_w = h * scale, w * scale

    s_up = F.interpolate(
        s.unsqueeze(0).unsqueeze(0),
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    # Thermal ramp: dark navy (0.04, 0.07, 0.16) -> crimson/orange (0.95, 0.35, 0.10) -> gold (1.0, 0.96, 0.55)
    r_sal = torch.clamp(0.04 + 1.80 * s_up, 0.0, 1.0)
    g_sal = torch.clamp(0.07 + 1.60 * torch.clamp(s_up - 0.35, min=0.0), 0.0, 1.0)
    b_sal = torch.clamp(0.16 + 0.50 * torch.sin(math.pi * s_up) * (1.0 - s_up) + 0.45 * torch.clamp(s_up - 0.72, min=0.0), 0.0, 1.0)
    left_rgb = torch.stack((r_sal, g_sal, b_sal), dim=-1)

    if patch_weights_hw is None or patch_weights_hw.numel() == 0:
        return left_rgb.unsqueeze(0).contiguous()

    wt = torch.clamp(patch_weights_hw.detach().to("cpu", dtype=torch.float32), 0.0, 1.0)
    if wt.ndim > 2:
        wt = wt.reshape(-1, wt.shape[-2], wt.shape[-1]).min(dim=0).values
    w_up = F.interpolate(
        wt.unsqueeze(0).unsqueeze(0),
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    # Weight ramp: green (0.12, 0.85, 0.45) at w=1.0 -> crimson (0.95, 0.14, 0.24) at w=0.01
    r_w = 0.95 * (1.0 - w_up) + 0.12 * w_up
    g_w = 0.14 * (1.0 - w_up) + 0.85 * w_up
    b_w = 0.24 * (1.0 - w_up) + 0.45 * w_up
    right_rgb = torch.stack((r_w, g_w, b_w), dim=-1)

    divider = torch.full((out_h, 2, 3), 0.12, dtype=torch.float32)
    combined = torch.cat((left_rgb, divider, right_rgb), dim=1)
    return torch.clamp(combined, 0.0, 1.0).unsqueeze(0).contiguous()


class H3SalienceHandle:
    """Lightweight CPU salience handle populated live by `MAINodes_H3XAttnSalienceTap`.

    Holds only CPU float32 salience tensors (~75 KB for `[42, 16, 28]`) and zero GPU state,
    making it 100% `--lowvram` and ComfyUI block-streaming safe.
    """

    def __init__(
        self,
        *,
        prompt: str = "",
        entity_keywords: Sequence[str] = (),
        entity_match: Optional[Dict[str, Any]] = None,
        blocks: Sequence[int] = DIT_KEYSTONE_TOP8_STRIDED_BLOCKS,
        capture_start_frac: float = DEFAULT_SALIENCE_CAPTURE_START_FRAC,
        capture_end_frac: float = DEFAULT_SALIENCE_CAPTURE_END_FRAC,
        query_chunk_size: int = DEFAULT_SALIENCE_QUERY_CHUNK_SIZE,
        head_chunk_size: int = DEFAULT_SALIENCE_HEAD_CHUNK_SIZE,
        salience_hw: Optional[torch.Tensor] = None,
        salience_thw: Optional[torch.Tensor] = None,
    ) -> None:
        self.prompt = str(prompt or "")
        self.entity_keywords = list(entity_keywords)
        self.entity_match: Dict[str, Any] = dict(entity_match or {})
        self.blocks = tuple(int(b) for b in blocks)
        self.capture_start_frac = float(capture_start_frac)
        self.capture_end_frac = float(capture_end_frac)
        self.query_chunk_size = max(1, int(query_chunk_size))
        self.head_chunk_size = max(1, int(head_chunk_size))
        self._lock = threading.RLock()
        self._sum_thw: Optional[torch.Tensor] = None
        self._count: int = 0
        self.grid_thw: Optional[Tuple[int, int, int]] = None
        self.captured_steps: List[int] = []
        self.captured_blocks: set[int] = set()
        if salience_thw is not None:
            st = salience_thw.detach().to("cpu", dtype=torch.float32).contiguous()
            if st.ndim != 3:
                raise ValueError(f"salience_thw must be 3D (T, H, W), got shape {tuple(st.shape)}")
            self._sum_thw = st
            self._count = 1
            self.grid_thw = (int(st.shape[0]), int(st.shape[1]), int(st.shape[2]))
        self._static_salience_hw: Optional[torch.Tensor] = (
            salience_hw.detach().to("cpu", dtype=torch.float32).contiguous()
            if salience_hw is not None
            else None
        )

    @property
    def has_data(self) -> bool:
        with self._lock:
            return self._static_salience_hw is not None or (self._sum_thw is not None and self._count > 0)

    def reset(self) -> None:
        with self._lock:
            self._sum_thw = None
            self._count = 0
            self.grid_thw = None
            self.captured_steps.clear()
            self.captured_blocks.clear()

    def memory_bytes(self) -> int:
        with self._lock:
            total = 0
            if self._sum_thw is not None:
                total += int(self._sum_thw.numel() * self._sum_thw.element_size())
            if self._static_salience_hw is not None:
                total += int(self._static_salience_hw.numel() * self._static_salience_hw.element_size())
            return total

    def resolve_entity_indices_for_text_len(self, text_seg_len: int) -> List[int]:
        """Resolve dynamic entity column indices aligned cleanly to `text_seg_len`."""
        l_text = int(text_seg_len)
        prompt_idxs = self.entity_match.get("prompt_token_indices")
        num_prompt = int(self.entity_match.get("num_prompt_tokens", 0))
        if prompt_idxs is not None and num_prompt > 0:
            offset = max(0, l_text - num_prompt)
            return sorted({int(i) + offset for i in prompt_idxs if 0 <= int(i) + offset < l_text})
        seg_idxs = self.entity_match.get("segment_token_indices") or []
        return sorted({int(i) for i in seg_idxs if 0 <= int(i) < l_text})

    def accumulate_cpu(
        self,
        sal_thw_cpu: torch.Tensor,
        grid_thw: Tuple[int, int, int],
        *,
        block_idx: int,
        step_idx: int,
    ) -> None:
        sal_cpu = sal_thw_cpu.detach().to("cpu", dtype=torch.float32).contiguous()
        with self._lock:
            if self._sum_thw is None:
                self._sum_thw = sal_cpu
                self.grid_thw = tuple(int(v) for v in grid_thw)  # type: ignore[assignment]
            elif tuple(self._sum_thw.shape) == tuple(sal_cpu.shape):
                self._sum_thw = self._sum_thw + sal_cpu
            else:
                return
            self._count += 1
            self.captured_blocks.add(int(block_idx))
            if int(step_idx) not in self.captured_steps:
                self.captured_steps.append(int(step_idx))

    def finalize_salience_volume(self) -> torch.Tensor:
        with self._lock:
            if self._sum_thw is None or self._count <= 0:
                raise RuntimeError("H3SalienceHandle has captured 0 cross-attention maps.")
            return (self._sum_thw / float(self._count)).contiguous()

    def extract_salience_volume_thw(self, target_lat_t: Optional[int] = None) -> torch.Tensor:
        """Return 3D `[T_lat, H_patch, W_patch]` salience volume (broadcasting 2D static fallback if needed)."""
        with self._lock:
            if self._sum_thw is not None and self._count > 0:
                return (self._sum_thw / float(self._count)).contiguous()
            if self._static_salience_hw is not None:
                t_rep = max(1, int(target_lat_t) if target_lat_t is not None else 1)
                return self._static_salience_hw.unsqueeze(0).expand(t_rep, -1, -1).clone().contiguous()
        raise RuntimeError("H3SalienceHandle has captured 0 cross-attention maps.")

    def extract_anchor_salience_hw(
        self,
        anchor_lat_idx: int = -1,
        *,
        temporal_radius: int = 1,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Extract `[H_patch, W_patch]` salience around `anchor_lat_idx` (supports negative indexing)."""
        with self._lock:
            if self._static_salience_hw is not None:
                return self._static_salience_hw.clone(), None
        vol = self.finalize_salience_volume()
        t_lat = int(vol.shape[0])
        req = int(anchor_lat_idx)
        c = t_lat + req if req < 0 else req
        c = max(0, min(t_lat - 1, c))
        rad = max(0, int(temporal_radius))
        t0 = max(0, c - rad)
        t1 = min(t_lat, c + rad + 1)
        hw = vol[t0:t1].max(dim=0).values.contiguous()
        return hw, vol

    def compute_patch_weights(
        self,
        cfg: SoftShearConfig = SoftShearConfig(),
        *,
        anchor_lat_idx: int = -1,
        temporal_radius: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sal_hw, _ = self.extract_anchor_salience_hw(
            anchor_lat_idx=anchor_lat_idx, temporal_radius=temporal_radius
        )
        return compute_soft_shear_patch_weights(sal_hw, cfg)

    def to_preview_image(
        self,
        cfg: SoftShearConfig = SoftShearConfig(),
        *,
        anchor_lat_idx: int = -1,
        temporal_radius: int = 1,
        upscale: int = 16,
    ) -> torch.Tensor:
        """Render a ComfyUI `IMAGE` (`[1, H, W, 3]`) heatmap preview of salience & patch weights."""
        if not self.has_data:
            return render_salience_preview_image(None, None, upscale=upscale)
        w_patch, s_norm = self.compute_patch_weights(
            cfg, anchor_lat_idx=anchor_lat_idx, temporal_radius=temporal_radius
        )
        return render_salience_preview_image(s_norm, w_patch, upscale=upscale)

    def summary(self) -> str:
        with self._lock:
            kw_hits = sorted((self.entity_match.get("matched_keywords") or {}).keys())
            kb = self.memory_bytes() / 1024.0
            return (
                f"H3SalienceHandle(count={self._count}, grid={self.grid_thw}, "
                f"blocks={sorted(self.captured_blocks)}, steps={sorted(self.captured_steps)}, "
                f"keywords={kw_hits}, cpu_mem={kb:.1f}KB)"
            )


def _held_video_latents_mask(denoise_mask: Any, latent_t: int) -> Optional[torch.Tensor]:
    """Mirror of `geiru_context_suite.keystone_attention._held_video_latents`."""
    if denoise_mask is None:
        return None
    if not torch.is_tensor(denoise_mask):
        if hasattr(denoise_mask, "unbind") and callable(denoise_mask.unbind):
            parts = denoise_mask.unbind()
            denoise_mask = parts[0] if parts else None
        elif isinstance(denoise_mask, (tuple, list)) and len(denoise_mask) > 0:
            denoise_mask = denoise_mask[0]
        else:
            return None
    if not torch.is_tensor(denoise_mask):
        return None
    m = denoise_mask[0, 0].to(torch.float32)
    if m.dim() != 3:
        return None
    if m.shape[0] == latent_t - 1:
        m = torch.cat([m, torch.zeros_like(m[:1])], dim=0)
    if m.shape[0] != latent_t:
        return None
    return m < 0.5


def apply_autoshear_logit_bias_only_sdpa(
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    ki: torch.Tensor,
    *,
    timestep_gate: float = 1.0,
    key_patch_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Fast single-SDPA additive `log(w_eff)` logit-bias kernel for non-KA DiT blocks.

    Guarantees `exp(s + log(w)) = w * exp(s)` across ALL logits (positive, zero, or negative!)
    so remaining DiT blocks never pin old dynamic subject poses while keeping `vb` 100%
    unmodified and returning bit-exact identity whenever `timestep_gate == 0.0` or `w == 1.0`.
    """
    head_dim = int(qb.shape[-1])
    s_len = int(kb.shape[2])
    scale = float(head_dim) ** -0.5
    gate = float(max(0.0, min(1.0, timestep_gate)))

    if gate <= 0.0 or key_patch_weights is None or ki.numel() == 0:
        out = F.scaled_dot_product_attention(qb, kb, vb, scale=scale)
        return out, {
            "identity_shortcut": 1.0,
            "timestep_gate": gate,
            "mean_patch_weight": 1.0,
            "min_patch_weight": 1.0,
            "max_patch_weight": 1.0,
            "min_logit_bias": 0.0,
        }

    w_raw = key_patch_weights.to(device=qb.device, dtype=torch.float32).reshape(-1)
    if w_raw.numel() != ki.numel():
        raise ValueError(f"key_patch_weights len={w_raw.numel()} != len(ki)={ki.numel()}")
    w_eff = torch.clamp(1.0 - gate * (1.0 - w_raw), 1e-3, 1.0)
    log_w = torch.log(w_eff)

    if float(log_w.abs().max().item()) < 1e-12:
        out = F.scaled_dot_product_attention(qb, kb, vb, scale=scale)
        return out, {
            "identity_shortcut": 1.0,
            "timestep_gate": gate,
            "mean_patch_weight": 1.0,
            "min_patch_weight": 1.0,
            "max_patch_weight": 1.0,
            "min_logit_bias": 0.0,
        }

    full_bias = qb.new_zeros((1, 1, 1, s_len))
    full_bias[0, 0, 0, ki] = log_w.to(dtype=qb.dtype)
    out = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=full_bias, scale=scale)
    return out, {
        "identity_shortcut": 0.0,
        "timestep_gate": gate,
        "mean_patch_weight": round(float(w_eff.mean().item()), 6),
        "min_patch_weight": round(float(w_eff.min().item()), 6),
        "max_patch_weight": round(float(w_eff.max().item()), 6),
        "min_logit_bias": round(float(log_w.min().item()), 6),
    }


_PROKV_ROOM_BRICK_CACHE: Dict[Tuple[Any, ...], Any] = {}
_PROKV_ROOM_BRICK_CACHE_MAX: int = 64


def apply_dynamic_subject_room_brick_sdpa(
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    ki: torch.Tensor,
    ci: torch.Tensor,
    *,
    balance: float = DEFAULT_DYN_ROOM_BALANCE,
    timestep_gate: float = 1.0,
    key_patch_weights: Optional[torch.Tensor] = None,
    brick_compression: str = "bf16",
    compressed_room_brick: Optional[Any] = None,
    room_positions_3d: Optional[torch.Tensor] = None,
    block_idx: int = -1,
    brick_cache: Optional[Dict[Tuple[Any, ...], Any]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Timestep-gated KA(`balance`) + exact additive `log(w_eff)` auto-shear SDPA kernel.

    Properties:
      - `timestep_gate == 0.0` (or `balance == 1.0` with `w == 1.0`) -> bit-exact identity!
      - Additive softmax logit bias `log(w_eff.clamp_min(1e-3))` guarantees
        `exp(s + log(w)) = w * exp(s)` with ZERO sign-flip even when `q . k < 0`:
          * `w = 1.00` (static room walls/archway/table/bowl) -> bias `0.0` + full KA(20) lock!
          * `w = 0.01` (dynamic subject silhouette) -> bias `-4.6052` (99% attention suppression!)
      - Keeps `vb` 100% unmodified and guarantees finite output with exact shape `[B, H, T, d]`.
    """
    b_sz, n_heads, _t_len, head_dim = qb.shape
    s_len = int(kb.shape[2])
    scale = float(head_dim) ** -0.5
    comp_mode = str(brick_compression or "bf16").strip().lower()
    if comp_mode not in ("bf16", "prokv_e8p"):
        raise ValueError(f"Unsupported brick_compression: {brick_compression!r} (expected 'bf16' or 'prokv_e8p')")
    gate = float(max(0.0, min(1.0, timestep_gate)))
    b_eff = 1.0 + gate * (float(balance) - 1.0)

    has_shear = key_patch_weights is not None and gate > 0.0
    if gate <= 0.0 or ki.numel() == 0 or (abs(b_eff - 1.0) < 1e-12 and not has_shear):
        out = F.scaled_dot_product_attention(qb, kb, vb, scale=scale)
        return out, {
            "identity_shortcut": 1.0,
            "timestep_gate": gate,
            "effective_balance": 1.0,
            "mean_patch_weight": 1.0,
            "min_patch_weight": 1.0,
            "max_patch_weight": 1.0,
            "min_logit_bias": 0.0,
            "mean_pK_before": 0.0,
            "mean_pK_after": 0.0,
        }

    full_bias: Optional[torch.Tensor] = None
    ok_bias: Optional[torch.Tensor] = None
    if key_patch_weights is not None:
        w_raw = key_patch_weights.to(device=qb.device, dtype=torch.float32).reshape(-1)
        if w_raw.numel() != ki.numel():
            raise ValueError(f"key_patch_weights len={w_raw.numel()} != len(ki)={ki.numel()}")
        w_eff = torch.clamp(1.0 - gate * (1.0 - w_raw), 1e-3, 1.0)
        log_w = torch.log(w_eff)
        if float(log_w.abs().max().item()) >= 1e-12:
            full_bias = qb.new_zeros((1, 1, 1, s_len))
            full_bias[0, 0, 0, ki] = log_w.to(dtype=qb.dtype)
            ok_bias = log_w.to(dtype=qb.dtype).view(1, 1, 1, -1)
    else:
        w_eff = torch.ones((ki.numel(),), device=qb.device, dtype=torch.float32)
        log_w = torch.zeros_like(w_eff)

    if abs(b_eff - 1.0) < 1e-12 or ci.numel() == 0:
        out = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=full_bias, scale=scale)
        return out, {
            "identity_shortcut": 1.0 if full_bias is None else 0.0,
            "timestep_gate": gate,
            "effective_balance": round(float(b_eff), 6),
            "mean_patch_weight": round(float(w_eff.mean().item()), 6),
            "min_patch_weight": round(float(w_eff.min().item()), 6),
            "max_patch_weight": round(float(w_eff.max().item()), 6),
            "min_logit_bias": round(float(log_w.min().item()), 6),
            "mean_pK_before": 0.0,
            "mean_pK_after": 0.0,
        }

    ind = vb.new_zeros((s_len, 2))
    ind[ki, 0] = 1.0
    ind[ci, 1] = 1.0
    pad = (-(head_dim + 2)) % 8
    v_parts = [vb, ind.view(1, 1, s_len, 2).expand(b_sz, n_heads, s_len, 2)]
    if pad > 0:
        v_parts.append(vb.new_zeros((b_sz, n_heads, s_len, pad)))
    v2 = torch.cat(v_parts, dim=-1)

    full = F.scaled_dot_product_attention(qb, kb, v2, attn_mask=full_bias, scale=scale)
    out = full[..., :head_dim]
    pK = full[..., head_dim : head_dim + 1].float()
    pC = full[..., head_dim + 1 : head_dim + 2].float()
    del full, v2

    prokv_metrics: Dict[str, float] = {}
    if comp_mode == "prokv_e8p":
        try:
            from .h3_prokv_e8p_brick import H3ProKvE8pBrickCodec
        except ImportError:
            from h3_prokv_e8p_brick import H3ProKvE8pBrickCodec
        codec = H3ProKvE8pBrickCodec(head_dim=head_dim, device=qb.device)
        if compressed_room_brick is None:
            cache_store = brick_cache if brick_cache is not None else _PROKV_ROOM_BRICK_CACHE
            ki_sig = (
                int(ki.numel()),
                hashlib.blake2b(
                    ki.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes(),
                    digest_size=16,
                ).digest(),
            )
            if room_positions_3d is not None:
                pos_sig: Optional[Tuple[Any, ...]] = (
                    tuple(room_positions_3d.shape),
                    str(room_positions_3d.dtype),
                    hashlib.blake2b(
                        room_positions_3d.detach().to(device="cpu").contiguous().numpy().tobytes(),
                        digest_size=16,
                    ).digest(),
                )
            else:
                pos_sig = None
            kb_ver = getattr(kb, "_version", None)
            vb_ver = getattr(vb, "_version", None)
            cache_key = (
                int(block_idx),
                int(id(kb)),
                int(id(vb)),
                tuple(kb.shape),
                tuple(vb.shape),
                str(kb.dtype),
                str(vb.dtype),
                ki_sig,
                pos_sig,
            )
            entry = cache_store.get(cache_key)
            brick = None
            if isinstance(entry, dict):
                kb_ref = entry.get("kb_ref")
                vb_ref = entry.get("vb_ref")
                if (
                    kb_ref is not None
                    and vb_ref is not None
                    and kb_ref() is kb
                    and vb_ref() is vb
                    and entry.get("kb_shape") == tuple(kb.shape)
                    and entry.get("vb_shape") == tuple(vb.shape)
                    and entry.get("kb_dtype") == kb.dtype
                    and entry.get("vb_dtype") == vb.dtype
                    and entry.get("kb_version") == kb_ver
                    and entry.get("vb_version") == vb_ver
                    and entry.get("ki_sig") == ki_sig
                    and entry.get("pos_sig") == pos_sig
                ):
                    brick = entry.get("brick")
                else:
                    cache_store.pop(cache_key, None)
            if brick is None:
                k_room = kb.index_select(2, ki)
                v_room = vb.index_select(2, ki)
                brick = codec.encode(k_room, v_room, pos_3d=room_positions_3d, source_seq_len=s_len)
                if len(cache_store) >= _PROKV_ROOM_BRICK_CACHE_MAX:
                    stale_keys = [
                        ck for ck, cv in list(cache_store.items())
                        if isinstance(cv, dict) and (cv.get("kb_ref", lambda: None)() is None or cv.get("vb_ref", lambda: None)() is None)
                    ]
                    for ck in stale_keys:
                        cache_store.pop(ck, None)
                if len(cache_store) >= _PROKV_ROOM_BRICK_CACHE_MAX:
                    cache_store.pop(next(iter(cache_store)))
                cache_store[cache_key] = {
                    "kb_ref": weakref.ref(kb),
                    "vb_ref": weakref.ref(vb),
                    "kb_shape": tuple(kb.shape),
                    "vb_shape": tuple(vb.shape),
                    "kb_dtype": kb.dtype,
                    "vb_dtype": vb.dtype,
                    "kb_version": kb_ver,
                    "vb_version": vb_ver,
                    "ki_sig": ki_sig,
                    "pos_sig": pos_sig,
                    "brick": brick,
                }
        else:
            brick = compressed_room_brick
        oK = codec.attend_a3_folded(qb, brick, attn_mask=ok_bias, scale=scale)
        prokv_metrics = {
            "prokv_e8p_active": 1.0,
            "prokv_e8p_compression_vs_bf16": float(brick.metadata.get("compression_ratio_vs_bf16", 0.0)),
            "prokv_e8p_compression_vs_fp32": float(brick.metadata.get("compression_ratio_vs_fp32", 0.0)),
            "prokv_e8p_anchor_compression_vs_bf16": float(brick.metadata.get("anchor_compression_ratio_vs_bf16", 0.0)),
        }
    else:
        oK = F.scaled_dot_product_attention(
            qb, kb.index_select(2, ki), vb.index_select(2, ki), attn_mask=ok_bias, scale=scale
        )
    oC = F.scaled_dot_product_attention(
        qb, kb.index_select(2, ci), vb.index_select(2, ci), scale=scale
    )
    sh = pK + pC
    denom = b_eff * pK + pC
    new_pK = torch.where(denom > 1e-12, sh * b_eff * pK / denom.clamp_min(1e-12), pK)
    delta = new_pK - pK
    out_final = (out.float() + delta * (oK.float() - oC.float())).to(out.dtype)

    metrics = {
        "identity_shortcut": 0.0,
        "timestep_gate": gate,
        "effective_balance": round(float(b_eff), 6),
        "mean_patch_weight": round(float(w_eff.mean().item()), 6),
        "min_patch_weight": round(float(w_eff.min().item()), 6),
        "max_patch_weight": round(float(w_eff.max().item()), 6),
        "min_logit_bias": round(float(log_w.min().item()), 6),
        "mean_pK_before": round(float(pK.mean().item()), 6),
        "mean_pK_after": round(float(new_pK.mean().item()), 6),
    }
    if prokv_metrics:
        metrics.update(prokv_metrics)
    return out_final, metrics


# =============================================================================
# 10. Nine ComfyUI Nodes (MAINodes Conventions)
# =============================================================================

class MAINodes_H3TextBrickCompile:
    """Compile a reusable prompt block into a cached KVDECK_TEXT_BRICK."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "brick_name": ("STRING", {"default": "world_bible"}),
                "role": (list(BRICK_ROLES), {"default": "world"}),
                "text": ("STRING", {"multiline": True, "default": ""}),
                "kv_dtype": (list(KV_DTYPES), {"default": "fp8_e4m3fn"}),
                "strip_t0_primer": ("BOOLEAN", {"default": True}),
                "store_pre_rope": ("BOOLEAN", {"default": True}),
                "weight": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 8.0, "step": 0.05}),
            },
            "optional": {
                "parent_brick": ("KVDECK_TEXT_BRICK",),
                "primer_text": ("STRING", {"default": DEFAULT_T0_PRIMER_TEXT}),
                "ref_image": ("IMAGE",),
                "vae": ("VAE",),
                "use_ram_cache": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("KVDECK_TEXT_BRICK", "STRING")
    RETURN_NAMES = ("brick", "info")
    FUNCTION = "compile"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Compile a reusable [World]/[Cast]/[Location]/[Camera] prompt block into a cached "
        "KVDECK_TEXT_BRICK with automatic T0 sink-primer stripping and FP8/BF16 KV storage."
    )

    def compile(
        self,
        clip,
        brick_name: str,
        role: str,
        text: str,
        kv_dtype: str = "fp8_e4m3fn",
        strip_t0_primer: bool = True,
        store_pre_rope: bool = True,
        weight: float = 1.0,
        parent_brick: Optional[KVBrick] = None,
        primer_text: str = DEFAULT_T0_PRIMER_TEXT,
        ref_image: Any = None,
        vae: Any = None,
        use_ram_cache: bool = True,
    ) -> Tuple[KVBrick, str]:
        llama_model, tokenize_fn, compute_dtype, dev = _extract_llama_and_tokenizer(clip)
        kv_torch_dtype = _resolve_kv_dtype(kv_dtype)
        engine = H3TextBrickEngine(
            llama_model,
            device=dev,
            compute_dtype=compute_dtype,
            kv_dtype=kv_torch_dtype,
        )

        token_ids = tokenize_fn(text)
        if not token_ids:
            raise ValueError(f"Brick {brick_name!r} produced 0 tokens; provide non-empty text.")

        use_primer = bool(strip_t0_primer) and parent_brick is None and bool(primer_text)
        primer_ids = tokenize_fn(primer_text) if use_primer else None

        # Optional reference image latent capture (for ref2va / Geiru interop)
        minimax_refs: List[Dict[str, Any]] = []
        ref_sig = ""
        if ref_image is not None:
            if torch.is_tensor(ref_image):
                ref_sig = hashlib.sha256(
                    ref_image.detach().to("cpu").float().numpy().tobytes()[:4096]
                ).hexdigest()[:12]
                if vae is not None and hasattr(vae, "encode"):
                    z_ref = vae.encode(ref_image[:, :, :, :3])
                    minimax_refs.append({"kind": "image", "latent": z_ref.detach().to("cpu"), "brick": brick_name})
                else:
                    minimax_refs.append({"kind": "image", "shape": list(ref_image.shape), "brick": brick_name})
            elif isinstance(ref_image, dict):
                ref_sig = hashlib.sha256(str(sorted(ref_image.keys())).encode("utf-8")).hexdigest()[:12]
                minimax_refs.append(dict(ref_image))

        cache_payload = json.dumps(
            {
                "enc": engine.encoder_sig,
                "name": brick_name,
                "role": role,
                "toks": token_ids,
                "kv_dtype": kv_dtype,
                "pre_rope": bool(store_pre_rope),
                "primer": primer_ids or [],
                "parent": parent_brick.content_hash if parent_brick is not None else "",
                "ref_sig": ref_sig,
            },
            sort_keys=True,
        )
        content_hash = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()[:16]

        if use_ram_cache:
            cached = GLOBAL_BRICK_LRU.get(content_hash)
            if cached is not None:
                cached_out = dataclasses.replace(cached, weight=float(weight))
                info = (
                    f"[CACHE HIT] {cached_out.role}:{cached_out.name} | {cached_out.seq_len} tok | "
                    f"{cached_out.kv_bytes() / (1024 ** 2):.2f} MiB ({cached_out.kv_dtype_name}) | "
                    f"primer_stripped={cached_out.has_primer_stripped}"
                )
                return (cached_out, info)

        brick = engine.compile_brick(
            token_ids,
            name=brick_name,
            primer_token_ids=primer_ids,
            parent_bricks=[parent_brick] if parent_brick is not None else None,
            store_pre_rope=bool(store_pre_rope),
            role=role,
            text=text,
            weight=float(weight),
            minimax_refs=minimax_refs,
        )
        brick.content_hash = content_hash
        brick_cpu = brick.to("cpu")

        if use_ram_cache:
            GLOBAL_BRICK_LRU.put(content_hash, brick_cpu)

        info = (
            f"[COMPILED] {brick_cpu.role}:{brick_cpu.name} | {brick_cpu.seq_len} tok | "
            f"{brick_cpu.kv_bytes() / (1024 ** 2):.2f} MiB ({brick_cpu.kv_dtype_name}) | "
            f"primer_stripped={brick_cpu.has_primer_stripped} | {brick_cpu.compile_wall_ms:.2f} ms"
        )
        return (brick_cpu, info)


class MAINodes_H3SceneBankStore:
    """Manage the 3-Lane Storyboard Memory Bus (T0 pinned Cast/World + T1 named Locations)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "action": (list(SCENE_BANK_ACTIONS), {"default": "store_location_t1"}),
                "slot_name": ("STRING", {"default": "room_a"}),
            },
            "optional": {
                "scene_bank": ("KVDECK_SCENE_BANK",),
                "text_brick": ("KVDECK_TEXT_BRICK",),
                "location_latent": ("LATENT",),
                "ref_metadata_json": ("STRING", {"multiline": True, "default": "{}"}),
                "yoink_inactive_to_ram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("KVDECK_SCENE_BANK", "KVDECK_TEXT_BRICK", "LATENT", "STRING")
    RETURN_NAMES = ("scene_bank", "active_brick", "active_latent", "summary")
    FUNCTION = "update_bank"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "3-Lane Storyboard Memory Bus: pin T0 Cast/World bricks, store/select/yoink T1 "
        "named Location bricks (e.g., room_a -> hallway_b -> room_a) + optional keyframe LATENT."
    )

    def update_bank(
        self,
        action: str,
        slot_name: str,
        scene_bank: Optional[KVDeckSceneBank] = None,
        text_brick: Optional[KVBrick] = None,
        location_latent: Optional[Dict[str, Any]] = None,
        ref_metadata_json: str = "{}",
        yoink_inactive_to_ram: bool = True,
    ) -> Tuple[KVDeckSceneBank, Optional[KVBrick], Optional[Dict[str, Any]], str]:
        bank = scene_bank.clone() if scene_bank is not None else KVDeckSceneBank()
        meta = json.loads(ref_metadata_json) if ref_metadata_json and ref_metadata_json.strip() else {}
        if not isinstance(meta, dict):
            raise ValueError("ref_metadata_json must be a JSON object.")

        if action == "pin_t0":
            if text_brick is None:
                raise ValueError("action='pin_t0' requires a text_brick input.")
            bank.pin_t0(text_brick)
        elif action == "store_location_t1":
            if text_brick is None:
                raise ValueError("action='store_location_t1' requires a text_brick input.")
            bank.store_location(
                slot_name,
                text_brick,
                visual_latent=location_latent,
                ref_metadata=meta,
                yoink_others_to_ram=bool(yoink_inactive_to_ram),
            )
        elif action == "select_location":
            bank.select_location(slot_name, yoink_others_to_ram=bool(yoink_inactive_to_ram))
        elif action == "yoink_location_to_ram":
            bank.yoink_to_ram(slot_name)
        elif action == "clear_locations":
            bank.locations_t1.clear()
            bank.active_location_id = None
        else:
            raise ValueError(f"Unknown SceneBank action: {action!r}")

        active_slot = bank.get_active_slot()
        active_brick = active_slot.text_brick if active_slot is not None else (bank.pinned_t0[-1] if bank.pinned_t0 else None)
        active_latent = active_slot.visual_latent if active_slot is not None else None
        return (bank, active_brick, active_latent, bank.summary())


class MAINodes_H3TextBrickAssemble:
    """Assemble T0 + selected T1 Location + optional bricks + live T2 Shot Action into CONDITIONING."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "shot_action_text": ("STRING", {"multiline": True, "default": ""}),
                "mode": (list(ASSEMBLE_MODES), {"default": "mode2a_prefix_lock"}),
                "recompute_ratio": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01}),
                "emit_dit_spans": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "scene_bank": ("KVDECK_SCENE_BANK",),
                "location_slot": ("STRING", {"default": ""}),
                "brick_1": ("KVDECK_TEXT_BRICK",),
                "brick_2": ("KVDECK_TEXT_BRICK",),
                "brick_3": ("KVDECK_TEXT_BRICK",),
                "brick_4": ("KVDECK_TEXT_BRICK",),
                "weight_overrides_json": ("STRING", {"default": "{}"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "telemetry")
    FUNCTION = "assemble"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Stitch cached T0 + T1 Location bricks + live T2 [Shot Action] suffix into MiniMax-H3 "
        "CONDITIONING with exact minimax_token_tags, minimax_refs, and Dual-Keystone metadata."
    )

    def assemble(
        self,
        clip,
        shot_action_text: str,
        mode: str = "mode2a_prefix_lock",
        recompute_ratio: float = 0.10,
        emit_dit_spans: bool = True,
        scene_bank: Optional[KVDeckSceneBank] = None,
        location_slot: str = "",
        brick_1: Optional[KVBrick] = None,
        brick_2: Optional[KVBrick] = None,
        brick_3: Optional[KVBrick] = None,
        brick_4: Optional[KVBrick] = None,
        weight_overrides_json: str = "{}",
    ) -> Tuple[List[List[Any]], str]:
        mounted: List[KVBrick] = []
        if scene_bank is not None:
            mounted.extend(scene_bank.pinned_t0)
            slot = scene_bank.get_active_slot(location_override=location_slot)
            if location_slot.strip() and slot is None:
                raise KeyError(
                    f"Requested location_slot {location_slot!r} not found in SceneBank "
                    f"(available: {sorted(scene_bank.locations_t1.keys())})"
                )
            if slot is not None:
                mounted.append(slot.text_brick)

        for extra in (brick_1, brick_2, brick_3, brick_4):
            if extra is not None:
                mounted.append(extra)

        if not mounted:
            raise ValueError("Provide at least one brick via scene_bank or brick_1..brick_4.")

        overrides: Dict[str, float] = {}
        if weight_overrides_json and weight_overrides_json.strip():
            parsed = json.loads(weight_overrides_json)
            if not isinstance(parsed, dict):
                raise ValueError("weight_overrides_json must be a JSON object.")
            overrides = {str(k): float(v) for k, v in parsed.items()}

        if overrides:
            mounted = [
                dataclasses.replace(
                    b,
                    weight=overrides.get(b.name, overrides.get(b.role, b.weight)),
                )
                for b in mounted
            ]

        llama_model, tokenize_fn, compute_dtype, dev = _extract_llama_and_tokenizer(clip)
        engine = H3TextBrickEngine(llama_model, device=dev, compute_dtype=compute_dtype)
        suffix_ids = tokenize_fn(shot_action_text) if shot_action_text else []

        if mode == "mode2a_prefix_lock":
            eff_ratio = 0.0
        elif mode == "mode1b_mid_swap_0pct":
            eff_ratio = 0.0
        elif mode == "mode2b_cacheblend_10pct":
            eff_ratio = max(0.0, min(1.0, float(recompute_ratio)))
        else:
            raise ValueError(f"Unsupported assemble mode: {mode!r} (expected one of {ASSEMBLE_MODES})")

        res = engine.encode_stitched(
            mounted,
            suffix_ids,
            apply_rope_shift=True,
            recompute_ratio=eff_ratio,
        )

        cond_tensor = res["hidden_out"].detach().to("cpu")
        cond_dict: Dict[str, Any] = {
            "minimax_token_tags": res["minimax_token_tags"].detach().to("cpu"),
            "kvdeck_mode": mode,
            "kvdeck_telemetry": {
                "total_tokens": res["total_tokens"],
                "tokens_computed_full_depth": res["tokens_computed_full_depth"],
                "selected_count": res["selected_count"],
                "timings_ms": res["timings_ms"],
            },
        }
        if res["minimax_refs"]:
            cond_dict["minimax_refs"] = res["minimax_refs"]
        if emit_dit_spans:
            cond_dict["kvdeck_brick_spans"] = res["kvdeck_brick_spans"]

        telemetry = (
            f"mode={mode} | bricks={[b.name for b in mounted]} | "
            f"total_tok={res['total_tokens']} | full_depth_tok={res['tokens_computed_full_depth']} | "
            f"recompute_sel={res['selected_count']} | total_ms={res['timings_ms']['total_ms']:.2f}"
        )
        return ([[cond_tensor, cond_dict]], telemetry)


class MAINodes_H3TextBrickSaveLoad:
    """Save or load `.kvb.safetensors` + `.kvb.json` bricks cleanly (ZERO pickle)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "operation": (["save", "load"], {"default": "save"}),
                "brick_filename": ("STRING", {"default": "character_brick"}),
            },
            "optional": {
                "brick": ("KVDECK_TEXT_BRICK",),
                "cache_dir": ("STRING", {"default": ""}),
                "target_device": (["cpu", "auto"], {"default": "cpu"}),
            },
        }

    RETURN_TYPES = ("KVDECK_TEXT_BRICK", "STRING", "STRING")
    RETURN_NAMES = ("brick", "filepath", "info")
    FUNCTION = "run"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Persist or reload reusable KVDECK_TEXT_BRICK files as safe .kvb.safetensors + "
        ".kvb.json sidecars (zero pickle)."
    )

    def run(
        self,
        operation: str,
        brick_filename: str,
        brick: Optional[KVBrick] = None,
        cache_dir: str = "",
        target_device: str = "cpu",
    ) -> Tuple[KVBrick, str, str]:
        stem = _resolve_safe_brick_stem(brick_filename, cache_dir=cache_dir)
        if operation == "save":
            if brick is None:
                raise ValueError("operation='save' requires a brick input.")
            st_path, js_path = save_brick_safetensors(brick, stem)
            info = (
                f"[SAVED] {brick.role}:{brick.name} ({brick.seq_len} tok, "
                f"{brick.kv_bytes() / (1024 ** 2):.2f} MiB) -> {st_path.name} + {js_path.name}"
            )
            return (brick, str(st_path), info)
        if operation == "load":
            dev = "cpu" if target_device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
            loaded = load_brick_safetensors(stem, device=dev)
            st_path = Path(f"{stem}.kvb.safetensors")
            info = (
                f"[LOADED] {loaded.role}:{loaded.name} ({loaded.seq_len} tok, "
                f"{loaded.kv_bytes() / (1024 ** 2):.2f} MiB, {loaded.kv_dtype_name})"
            )
            return (loaded, str(st_path), info)
        raise ValueError(f"Unsupported operation: {operation!r} (expected 'save' or 'load')")


class MAINodes_H3DiTBrickKeystone:
    """Orthogonal DiT text-segment Dual-Keystone weight patcher (Top-8 default, chain-safe)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "block_mode": (list(DIT_KEYSTONE_BLOCK_MODES), {"default": "top8_strided"}),
                "blocks": ("STRING", {"default": DIT_KEYSTONE_DEFAULT_BLOCKS_STR}),
            },
            "optional": {
                "brick_weights_json": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "patch"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Orthogonal DiT text-segment Dual-Keystone patcher. Defaults to top8_strided "
        "(blocks 16,20,24,28,32,36,40,44; 1.14x-1.29x overhead vs 2.81x All-50) and "
        "composes additively on top of upstream attention patches such as "
        "GeiruKeystoneAttention without clobbering video keystone balance."
    )

    def patch(
        self,
        model,
        conditioning,
        strength: float = 1.0,
        block_mode: Optional[str] = None,
        blocks: str = DIT_KEYSTONE_DEFAULT_BLOCKS_STR,
        brick_weights_json: str = "",
    ) -> Tuple[Any, str]:
        spans, expected_text_len = _resolve_brick_keystone_plan(
            conditioning, strength=strength, brick_weights_json=brick_weights_json
        )
        if not spans or all(abs(sp["weight"] - 1.0) < 1e-6 for sp in spans):
            return (model, "H3 DiT Brick Keystone: neutral weights (1.0) or no brick spans — passthrough.")

        diffusion_model = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else None
        h3_blocks = getattr(diffusion_model, "blocks", None)
        if not h3_blocks or not hasattr(h3_blocks[0], "attn") or not hasattr(h3_blocks[0].attn, "qkv_proj"):
            return (model, "H3 DiT Brick Keystone: model does not expose MiniMax-H3 blocks — passthrough.")

        if block_mode is None:
            eff_mode = "custom" if str(blocks).strip() != DIT_KEYSTONE_DEFAULT_BLOCKS_STR else "top8_strided"
        else:
            eff_mode = str(block_mode)

        chosen = resolve_dit_keystone_blocks(eff_mode, blocks=blocks, max_blocks=len(h3_blocks))
        if not chosen:
            return (model, f"H3 DiT Brick Keystone: no blocks selected for mode={eff_mode!r} — passthrough.")

        m = model.clone()

        def wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
            topts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
            topts[DIT_KEYSTONE_WRAPPER_KEY] = {
                "spans": spans,
                "expected_text_len": expected_text_len,
                "cache": {},
            }
            return executor(x, timestep, context, topts, *args, **kwargs)

        try:
            import comfy.patcher_extension as pe

            m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, DIT_KEYSTONE_WRAPPER_KEY, wrapper)
        except Exception:
            if hasattr(m, "add_wrapper_with_key"):
                m.add_wrapper_with_key("diffusion_model", DIT_KEYSTONE_WRAPPER_KEY, wrapper)

        def resolve_text_indices(topts: Dict[str, Any], seq_len: int, device: torch.device):
            state = topts.get(DIT_KEYSTONE_WRAPPER_KEY)
            layout = topts.get("minimax_h3_layout")
            if not state or layout is None or getattr(layout, "seq_len", None) != seq_len:
                return None
            ck = (id(layout), str(device))
            if ck in state["cache"]:
                return state["cache"][ck]
            res = None
            for a, z, kind in layout.segments:
                if kind == "text" and (z - a) >= state["expected_text_len"]:
                    idx_list = []
                    w_list = []
                    for sp in state["spans"]:
                        s0 = a + sp["start"]
                        s1 = min(z, a + sp["end"])
                        if s1 > s0:
                            idx_list.append(torch.arange(s0, s1, device=device, dtype=torch.long))
                            w_list.append(float(sp["weight"]))
                    if idx_list:
                        res = (idx_list, w_list)
                    break
            state["cache"][ck] = res
            return res

        def make_forward(prev_fn, has_upstream_patch: bool):
            def forward(self_attn, x, rope_freqs=None, transformer_options=None):
                topts = transformer_options if isinstance(transformer_options, dict) else {}
                is_list_input = isinstance(x, list)
                xt = x[0] if is_list_input else x
                s_len = int(xt.shape[0])
                resolved = resolve_text_indices(topts, s_len, xt.device)
                if resolved is None:
                    return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

                idx_list, w_list = resolved
                device, dtype = xt.device, xt.dtype
                n_chunks = max(1, min(int(topts.get("minimax_head_chunks", 4) or 4), self_attn.heads))
                chunk_sizes = [
                    self_attn.heads // n_chunks + (1 if ci < self_attn.heads % n_chunks else 0)
                    for ci in range(n_chunks)
                ]

                if has_upstream_patch:
                    # Chain-safe additive composition: execute upstream patch (e.g. GeiruKeystoneAttention
                    # KA(20) on video rows) intact, then add exact linear projection of delta_text!
                    x_for_prev = [xt] if is_list_input else xt
                    if is_list_input:
                        x.pop()
                    y_prev = prev_fn(x_for_prev, rope_freqs=rope_freqs, transformer_options=transformer_options)
                    q, k, v = _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
                    delta_flat = torch.empty((s_len, self_attn.heads * self_attn.head_dim), dtype=dtype, device=device)
                    hs = 0
                    for size in chunk_sizes:
                        he = hs + size
                        d_chunk, _ = apply_text_brick_keystone_delta_sdpa(
                            q[:, hs:he], k[:, hs:he], v[:, hs:he], idx_list, w_list
                        )
                        delta_flat[:, hs * self_attn.head_dim : he * self_attn.head_dim] = (
                            d_chunk.transpose(1, 2).reshape(s_len, size * self_attn.head_dim)
                        )
                        hs = he
                    delta_y = self_attn.out_proj(delta_flat)
                    bias = getattr(self_attn.out_proj, "bias", None)
                    if bias is not None:
                        delta_y = delta_y - bias.to(device=delta_y.device, dtype=delta_y.dtype)
                    return y_prev + delta_y

                if is_list_input:
                    x.pop()
                q, k, v = _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
                out = torch.empty((s_len, self_attn.heads * self_attn.head_dim), dtype=dtype, device=device)
                hs = 0
                for size in chunk_sizes:
                    he = hs + size
                    o, _ = apply_text_brick_keystone_sdpa(
                        q[:, hs:he], k[:, hs:he], v[:, hs:he], idx_list, w_list
                    )
                    out[:, hs * self_attn.head_dim : he * self_attn.head_dim] = (
                        o.transpose(1, 2).reshape(s_len, size * self_attn.head_dim)
                    )
                    hs = he
                return self_attn.out_proj(out)

            setattr(forward, "_kvdeck_dit_brick_keystone", True)
            return forward

        chained_blocks: List[int] = []
        for bi in chosen:
            attn = h3_blocks[bi].attn
            key_name = f"diffusion_model.blocks.{bi}.attn.forward"
            existing_patch = m.object_patches.get(key_name) if hasattr(m, "object_patches") else None
            has_upstream = existing_patch is not None
            if has_upstream:
                chained_blocks.append(bi)
                prev = existing_patch
            else:
                prev = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(key_name, types.MethodType(make_forward(prev, has_upstream), attn))

        span_desc = ", ".join(f"{s['name']}:{s['weight']:.2f}" for s in spans)
        chain_note = f", chained_upstream={chained_blocks}" if chained_blocks else ""
        report = (
            f"H3 DiT Brick Keystone patched {len(chosen)} blocks "
            f"(mode={eff_mode}, blocks={chosen}{chain_note}, text segment only): [{span_desc}]"
        )
        return (m, report)


class MAINodes_H3PromptCardPatcher:
    """Part 2: Local OpenAI-compatible / kvdeckd incremental prompt-card patcher."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cards_json": ("STRING", {"multiline": True, "default": "[]"}),
                "previous_manifest_json": ("STRING", {"multiline": True, "default": "{}"}),
                "edit_instruction": ("STRING", {"multiline": True, "default": ""}),
                "endpoint_url": ("STRING", {"default": "http://127.0.0.1:18740/v1/chat/completions"}),
                "model_name": ("STRING", {"default": "local-prompt-writer"}),
                "dry_run": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "timeout_seconds": ("FLOAT", {"default": 60.0, "min": 1.0, "max": 600.0, "step": 1.0}),
                "max_tokens": ("INT", {"default": 0, "min": 0, "max": 262144, "step": 1024}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("updated_cards_json", "manifest_json", "patch_report")
    FUNCTION = "patch_cards"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Incremental single-card prompt-writer patcher (Phase 5.5a canonical hash gate + "
        ".kvcore/ B10 dependency tombstones). Rewrites ONLY dependent downstream cards."
    )

    def patch_cards(
        self,
        cards_json: str,
        previous_manifest_json: str,
        edit_instruction: str,
        endpoint_url: str = "http://127.0.0.1:18740/v1/chat/completions",
        model_name: str = "local-prompt-writer",
        dry_run: bool = True,
        api_key: str = "",
        timeout_seconds: float = 60.0,
        max_tokens: int = 0,
    ) -> Tuple[str, str, str]:
        cards = json.loads(cards_json) if cards_json.strip() else []
        if not isinstance(cards, list):
            raise ValueError("cards_json must be a JSON list of card objects.")
        prev_manifest = json.loads(previous_manifest_json) if previous_manifest_json.strip() else {}
        if not isinstance(prev_manifest, dict):
            raise ValueError("previous_manifest_json must be a JSON object.")

        manifest = compute_card_diff_and_tombstones(cards, prev_manifest)
        updated_cards = [dict(c) for c in cards]
        rewritten_ids: List[str] = []

        if not dry_run and manifest["downstream_to_rewrite"]:
            card_map = {str(c["id"]): c for c in updated_cards}
            changed_payload = [card_map[cid] for cid in manifest["directly_changed"] if cid in card_map]
            target_payload = [card_map[cid] for cid in manifest["downstream_to_rewrite"] if cid in card_map]
            rewrites = _call_local_card_rewriter(
                endpoint_url=endpoint_url,
                model_name=model_name,
                changed_cards=changed_payload,
                target_cards=target_payload,
                manifest=manifest,
                edit_instruction=edit_instruction,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
                max_tokens=max_tokens,
            )
            for c in updated_cards:
                cid = str(c["id"])
                if cid in manifest["downstream_to_rewrite"] and cid in rewrites:
                    c["text"] = rewrites[cid]
                    manifest["card_hashes"][cid] = canonical_card_hash(c["text"])
                    rewritten_ids.append(cid)

        report = (
            f"dry_run={bool(dry_run)} | changed={manifest['directly_changed']} | "
            f"tombstoned_downstream={manifest['downstream_to_rewrite']} | "
            f"rewritten={rewritten_ids} | untouched={manifest['unchanged_cards']}"
        )
        return (
            json.dumps(updated_cards, indent=2, ensure_ascii=False),
            json.dumps(manifest, indent=2, ensure_ascii=False),
            report,
        )


class MAINodes_H3RetconShear:
    """RetconShear (B10) — World-State Entity Excision & Zero-Ghost Exit Anchor Gate."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "room_id": ("STRING", {"default": "room_a"}),
                "room_prompt": ("STRING", {"multiline": True, "default": ""}),
                "retconned_entities": ("STRING", {"multiline": False, "default": ""}),
                "added_entities": ("STRING", {"multiline": False, "default": ""}),
                "exit_frame_index": ("INT", {"default": -1, "min": -128, "max": 127, "step": 1}),
            },
            "optional": {
                "doorway_geometry": ("STRING", {"multiline": True, "default": ""}),
                "video_latent": ("LATENT",),
                "post_image": ("IMAGE",),
                "reference_image": ("IMAGE",),
                "roi_box": ("STRING", {"default": ""}),
                "diff_threshold": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 1.0, "step": 0.01}),
                "min_cluster_pixels": ("INT", {"default": 12, "min": 1, "max": 4096, "step": 1}),
                "context_noise_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "cross_room_return": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "LATENT", "STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("cleaned_prompt", "exit_latent", "ref_metadata_json", "zero_residual_ok", "diagnostics")
    FUNCTION = "apply_retconshear"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "RetconShear (B10) World-State Entity Excision & Zero-Ghost Gate: strips deleted/picked-up "
        "props via true omission (zero pink-elephant negative phrasing), supports bidirectional "
        "ADD -> DELETE lifecycles, preserves S1 doorway-framing geometry verbatim, selects post-mutation "
        "exit anchor lat_post (-99.1% ghost respawns vs naive lat=0), runs eye-safe connected-component "
        "residual checks, emits a SHA-256 retconshear_receipt for SceneBank, and flags high-mask "
        "ContextNoise (>= 0.6 vs KA < 0.5 cutoff) donor-pool hazards on cross-room returns."
    )

    def apply_retconshear(
        self,
        room_id: str,
        room_prompt: str,
        retconned_entities: str = "",
        added_entities: str = "",
        exit_frame_index: int = -1,
        doorway_geometry: str = "",
        video_latent: Optional[Dict[str, Any]] = None,
        post_image: Any = None,
        reference_image: Any = None,
        roi_box: str = "",
        diff_threshold: float = 0.15,
        min_cluster_pixels: int = 12,
        context_noise_strength: float = 0.0,
        cross_room_return: bool = True,
    ) -> Tuple[str, Optional[Dict[str, Any]], str, bool, str]:
        excision = retcon_excise_entities(
            room_prompt=room_prompt,
            retconned_entities=retconned_entities,
            added_entities=added_entities,
            doorway_geometry=doorway_geometry,
        )
        cn_info = inspect_context_noise_safety(
            video_latent=video_latent,
            context_noise_strength=context_noise_strength,
            cross_room_return=cross_room_return,
        )
        residual = verify_zero_residual(
            post_frame=post_image,
            reference_frame=reference_image,
            diff_threshold=diff_threshold,
            min_cluster_pixels=min_cluster_pixels,
            roi_box=roi_box,
        )
        # First pass to get exit_info, then embed full deterministic SHA-256 receipt in exit_latent.
        _, exit_info = select_exit_frame(video_latent, frame_index=exit_frame_index, receipt_meta=None)
        receipt = build_retconshear_receipt(
            room_id=room_id,
            excision=excision,
            exit_info=exit_info,
            residual_info=residual,
            context_noise_info=cn_info,
        )
        exit_latent, exit_info = select_exit_frame(
            video_latent, frame_index=exit_frame_index, receipt_meta=receipt
        )

        ref_meta = {
            "room_id": str(room_id or "").strip(),
            "retconshear_receipt": receipt,
            "residual_check": residual,
            "context_noise_safety": cn_info,
            "exit_anchor": exit_info,
        }

        diag_lines: List[str] = [
            f"RetconShear (B10) room={room_id!r} | sha256={receipt['sha256'][:12]} | "
            f"excised={excision['excised_entities']} | active_added={excision['active_added_entities']} | "
            f"pink_elephant_free={excision['pink_elephant_free']} | "
            f"exit_frame={exit_info['resolved_frame_index']}/{exit_info['total_frames']} | "
            f"zero_residual_ok={residual['zero_residual_verified']}"
        ]
        if excision["added_then_excised"]:
            diag_lines.append(
                f"Lifecycle ADD -> DELETE tombstoned: {excision['added_then_excised']}"
            )
        if exit_info["is_pre_mutation_zero_risk"] and excision["excised_entities"]:
            diag_lines.append(
                "[WARNING] exit_frame_index resolved to 0 (lat=0 pre-mutation) while entities were retconned; "
                "use exit_frame_index=-1 (lat_post) to prevent ghost respawns (-99.1% vs lat=0)."
            )
        if residual["checked"] and not residual["zero_residual_verified"]:
            diag_lines.append(
                f"[FAIL] Residual ghost cluster detected: max_cluster={residual['max_cluster_pixels']} px "
                f"(threshold={residual['effective_min_cluster_pixels']} px, clusters={residual['cluster_count']})."
            )
        if cn_info["warning"]:
            diag_lines.append(cn_info["message"])

        zero_ok = bool(residual["zero_residual_verified"]) and bool(excision["omission_complete"])
        return (
            excision["cleaned_prompt"],
            exit_latent,
            json.dumps(ref_meta, indent=2, sort_keys=True, ensure_ascii=False),
            zero_ok,
            "\n".join(diag_lines),
        )


class MAINodes_H3XAttnSalienceTap:
    """Read-only, bit-exact internal `Q_video x K_text` subject salience tap (Zero-Mask)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "entity_keywords": (
                    "STRING",
                    {"multiline": False, "default": DEFAULT_SALIENCE_ENTITY_KEYWORDS},
                ),
                "blocks": ("STRING", {"default": DIT_KEYSTONE_DEFAULT_BLOCKS_STR}),
                "capture_start_frac": (
                    "FLOAT",
                    {"default": DEFAULT_SALIENCE_CAPTURE_START_FRAC, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "capture_end_frac": (
                    "FLOAT",
                    {"default": DEFAULT_SALIENCE_CAPTURE_END_FRAC, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "query_chunk_size": (
                    "INT",
                    {"default": DEFAULT_SALIENCE_QUERY_CHUNK_SIZE, "min": 64, "max": 8192, "step": 64},
                ),
                "head_chunk_size": (
                    "INT",
                    {"default": DEFAULT_SALIENCE_HEAD_CHUNK_SIZE, "min": 1, "max": 64, "step": 1},
                ),
            },
            "optional": {
                "clip": ("CLIP",),
                "conditioning": ("CONDITIONING",),
            },
        }

    RETURN_TYPES = ("MODEL", "H3_SALIENCE_HANDLE", "STRING")
    RETURN_NAMES = ("model", "salience_handle", "report")
    FUNCTION = "attach"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Attach a read-only, bit-exact internal Q_video x K_text cross-attention collector on "
        "MiniMax-H3 Top-8 blocks (16,20,24,28,32,36,40,44) during Source Clip 1 generation. "
        "Zero SAM/DINO/manual masks, normalizes MiniMax-H3 timestep=sigma*1000, uses chunked "
        "query/head reduction (<150 MB transient VRAM, ~75 KB CPU H3_SALIENCE_HANDLE), and is "
        "100% --lowvram / block-streaming / Kijai list-handoff safe."
    )

    def attach(
        self,
        model,
        prompt: str,
        entity_keywords: str = DEFAULT_SALIENCE_ENTITY_KEYWORDS,
        blocks: str = DIT_KEYSTONE_DEFAULT_BLOCKS_STR,
        capture_start_frac: float = DEFAULT_SALIENCE_CAPTURE_START_FRAC,
        capture_end_frac: float = DEFAULT_SALIENCE_CAPTURE_END_FRAC,
        query_chunk_size: int = DEFAULT_SALIENCE_QUERY_CHUNK_SIZE,
        head_chunk_size: int = DEFAULT_SALIENCE_HEAD_CHUNK_SIZE,
        clip: Any = None,
        conditioning: Any = None,
    ) -> Tuple[Any, H3SalienceHandle, str]:
        kw_list = parse_salience_keywords(entity_keywords)
        hf_tok = _extract_hf_tokenizer_from_clip(clip)

        total_text_len: Optional[int] = None
        if isinstance(conditioning, (list, tuple)) and conditioning:
            first = conditioning[0]
            if isinstance(first, (list, tuple)) and first and torch.is_tensor(first[0]) and first[0].ndim >= 2:
                total_text_len = int(first[0].shape[1])

        entity_match = match_dynamic_entity_token_spans(
            prompt,
            kw_list,
            tokenizer=hf_tok,
            total_text_segment_len=total_text_len,
        )

        diffusion_model = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else None
        h3_blocks = getattr(diffusion_model, "blocks", None)
        if not h3_blocks or not hasattr(h3_blocks[0], "attn") or not hasattr(h3_blocks[0].attn, "qkv_proj"):
            handle = H3SalienceHandle(
                prompt=prompt,
                entity_keywords=kw_list,
                entity_match=entity_match,
                blocks=(),
                capture_start_frac=capture_start_frac,
                capture_end_frac=capture_end_frac,
                query_chunk_size=query_chunk_size,
                head_chunk_size=head_chunk_size,
            )
            return (
                model,
                handle,
                "H3 XAttn Salience Tap: model does not expose MiniMax-H3 blocks — passthrough.",
            )

        chosen = parse_block_ranges(blocks, max_blocks=len(h3_blocks))
        if not chosen:
            chosen = [b for b in DIT_KEYSTONE_TOP8_STRIDED_BLOCKS if 0 <= b < len(h3_blocks)]

        start_f = float(min(capture_start_frac, capture_end_frac))
        end_f = float(max(capture_start_frac, capture_end_frac))
        handle = H3SalienceHandle(
            prompt=prompt,
            entity_keywords=kw_list,
            entity_match=entity_match,
            blocks=chosen,
            capture_start_frac=start_f,
            capture_end_frac=end_f,
            query_chunk_size=query_chunk_size,
            head_chunk_size=head_chunk_size,
        )

        m = model.clone()

        def wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
            topts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
            v = x[0] if isinstance(x, (list, tuple)) else x
            lt = int(v.shape[2])
            lh = int(v.shape[3]) + (int(v.shape[3]) % 2)
            lw = int(v.shape[4]) + (int(v.shape[4]) % 2)
            grid_thw = (lt, lh // 2, lw // 2)

            sigmas = topts.get("sample_sigmas", None)
            capture_on = True
            step_idx = 0
            if sigmas is not None:
                sigma_cur = _resolve_sigma_from_timestep(timestep, sigmas, topts)
                s_list = (
                    sigmas.detach().float().cpu().tolist()
                    if torch.is_tensor(sigmas)
                    else [float(s) for s in sigmas]
                )
                n_steps = max(1, len(s_list) - 1)
                active = s_list[:n_steps]
                step_idx = min(range(len(active)), key=lambda i: abs(active[i] - sigma_cur))
                frac = step_idx / float(n_steps)
                capture_on = (start_f - 1e-9) <= frac <= (end_f + 1e-9)

            topts[SALIENCE_TAP_WRAPPER_KEY] = {
                "on": capture_on,
                "grid_thw": grid_thw,
                "step_idx": step_idx,
            }
            return executor(x, timestep, context, topts, *args, **kwargs)

        try:
            import comfy.patcher_extension as pe

            m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, SALIENCE_TAP_WRAPPER_KEY, wrapper)
        except Exception:
            if hasattr(m, "add_wrapper_with_key"):
                m.add_wrapper_with_key("diffusion_model", SALIENCE_TAP_WRAPPER_KEY, wrapper)

        def make_tap_forward(prev_fn: Any, blk_idx: int):
            def forward(self_attn, x, rope_freqs=None, transformer_options=None):
                topts = transformer_options if isinstance(transformer_options, dict) else {}
                st = topts.get(SALIENCE_TAP_WRAPPER_KEY)
                layout = topts.get("minimax_h3_layout")
                # Read-only inspection of Kijai list-wrapped hidden state (NEVER pops `x` before prev_fn!)
                xt = x[0] if isinstance(x, list) else x

                if (
                    st
                    and st.get("on", False)
                    and layout is not None
                    and getattr(layout, "seq_len", None) == int(xt.shape[0])
                ):
                    text_seg = next(((a, z) for a, z, k in layout.segments if k == "text"), None)
                    vid_seg = next(((a, z) for a, z, k in layout.segments if k == "video"), None)
                    grid_thw = st["grid_thw"]
                    if text_seg is not None and vid_seg is not None:
                        va, vz = vid_seg
                        ta, tz = text_seg
                        ent_indices = handle.resolve_entity_indices_for_text_len(tz - ta)
                        if ent_indices and (vz - va) == grid_thw[0] * grid_thw[1] * grid_thw[2]:
                            with torch.no_grad():
                                q, k, _ = _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
                                q_v = q[:, :, va:vz, :]
                                k_t = k[:, :, ta:tz, :]
                                sal = compute_xattn_entity_salience_from_qk(
                                    q_v,
                                    k_t,
                                    ent_indices,
                                    grid_thw,
                                    query_chunk_size=handle.query_chunk_size,
                                    head_chunk_size=handle.head_chunk_size,
                                ).cpu()
                                handle.accumulate_cpu(
                                    sal,
                                    grid_thw,
                                    block_idx=blk_idx,
                                    step_idx=int(st["step_idx"]),
                                )
                                del q, k, q_v, k_t, sal

                # Call original forward UNCHANGED so Source Clip 1 is 100% bit-exact!
                return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

            setattr(forward, "_kvdeck_xattn_salience_tap", True)
            return forward

        for bi in chosen:
            attn = h3_blocks[bi].attn
            key_name = f"diffusion_model.blocks.{bi}.attn.forward"
            prev = m.object_patches.get(key_name) if hasattr(m, "object_patches") else None
            if prev is None:
                prev = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(key_name, types.MethodType(make_tap_forward(prev, bi), attn))

        matched_kws = sorted((entity_match.get("matched_keywords") or {}).keys())
        report = (
            f"H3 XAttn Salience Tap armed on {len(chosen)} blocks ({chosen}) | "
            f"capture=[{start_f:.2f}..{end_f:.2f}] | chunk=(q={handle.query_chunk_size}, h={handle.head_chunk_size}) | "
            f"matched_tokens={len(entity_match['prompt_token_indices'])} | matched_keywords={matched_kws}"
        )
        return (m, handle, report)


def resolve_dynamic_room_brick_preset(
    preset: str = "wide_lock_free_subject",
    *,
    balance: float = DEFAULT_DYN_ROOM_BALANCE,
    gate_start_frac: float = DEFAULT_DYN_ROOM_GATE_START_FRAC,
    gate_end_frac: float = DEFAULT_DYN_ROOM_GATE_END_FRAC,
    ramp_in_frac: float = DEFAULT_DYN_ROOM_RAMP_IN_FRAC,
    taper_out_frac: float = DEFAULT_DYN_ROOM_TAPER_OUT_FRAC,
    autoshear_alpha: float = DEFAULT_DYN_ROOM_AUTOSHEAR_ALPHA,
    autoshear_tau: float = DEFAULT_DYN_ROOM_AUTOSHEAR_TAU,
    autoshear_temp: float = DEFAULT_DYN_ROOM_AUTOSHEAR_TEMP,
    shear_all_blocks: bool = True,
) -> Dict[str, Any]:
    """Resolve `MAINodes_H3DynamicRoomBrick` preset into exact effective control parameters.

    Presets:
      - `"wide_lock_free_subject"` (default): Step-0 wide room lock (`0%–85%`, `taper=0.05`)
        + strong `log(0.01)=-4.605` subject auto-shear across all blocks (`alpha=0.99, tau=0.42, temp=0.05`).
      - `"cinematic_reframe"`: `10%–85%` gate (`2` early layout steps for camera push-in /
        re-blocking) + strong `log(0.01)=-4.605` auto-shear across all blocks.
      - `"loose_story_beat"`: `25%–85%` gate (`ramp=0.05`) + softer `alpha=0.85, tau=0.50, temp=0.06`
        auto-shear for maximum creative re-framing while preserving lighting/palette lock.
      - `"static_tripod_lock"`: Always-on `0%–100%` `KA(20)` on Top-8 with zero auto-shear
        (`alpha=0.0`, `shear_all_blocks=False`) for strict locked-tripod continuity.
      - `"custom"`: Reads every raw dial directly without preset override.
    """
    key = str(preset or "wide_lock_free_subject").strip().lower()
    if key == "custom":
        return {
            "preset": "custom",
            "balance": float(balance),
            "gate_start_frac": float(gate_start_frac),
            "gate_end_frac": float(gate_end_frac),
            "ramp_in_frac": float(ramp_in_frac),
            "taper_out_frac": float(taper_out_frac),
            "autoshear_alpha": float(autoshear_alpha),
            "autoshear_tau": float(autoshear_tau),
            "autoshear_temp": float(autoshear_temp),
            "shear_all_blocks": bool(shear_all_blocks),
        }
    if key not in DYN_ROOM_BRICK_PRESETS:
        raise ValueError(
            f"Unsupported preset: {preset!r} (expected one of {DYN_ROOM_BRICK_PRESET_NAMES})"
        )
    resolved = dict(DYN_ROOM_BRICK_PRESETS[key])
    resolved["preset"] = key
    return resolved


class MAINodes_H3DynamicRoomBrick:
    """Step-0 Static Room Lock + All-Block Internal `log(w_eff)` Auto-Shear Room Brick."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "latent": ("LATENT",),
                "preset": (list(DYN_ROOM_BRICK_PRESET_NAMES), {"default": "wide_lock_free_subject"}),
                "balance": ("FLOAT", {"default": DEFAULT_DYN_ROOM_BALANCE, "min": 1.0, "max": 100.0, "step": 0.5}),
                "ka_blocks": ("STRING", {"default": DIT_KEYSTONE_DEFAULT_BLOCKS_STR}),
                "gate_start_frac": (
                    "FLOAT",
                    {"default": DEFAULT_DYN_ROOM_GATE_START_FRAC, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "gate_end_frac": (
                    "FLOAT",
                    {"default": DEFAULT_DYN_ROOM_GATE_END_FRAC, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "taper_out_frac": (
                    "FLOAT",
                    {"default": DEFAULT_DYN_ROOM_TAPER_OUT_FRAC, "min": 0.0, "max": 0.50, "step": 0.01},
                ),
                "autoshear_alpha": (
                    "FLOAT",
                    {"default": DEFAULT_DYN_ROOM_AUTOSHEAR_ALPHA, "min": 0.0, "max": 0.999, "step": 0.01},
                ),
                "autoshear_tau": (
                    "FLOAT",
                    {"default": DEFAULT_DYN_ROOM_AUTOSHEAR_TAU, "min": 0.05, "max": 0.95, "step": 0.01},
                ),
                "autoshear_temp": (
                    "FLOAT",
                    {"default": DEFAULT_DYN_ROOM_AUTOSHEAR_TEMP, "min": 0.005, "max": 0.50, "step": 0.005},
                ),
                "shear_all_blocks": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "salience_handle": ("H3_SALIENCE_HANDLE",),
                "anchor_lat_idx": ("INT", {"default": -1, "min": -128, "max": 127, "step": 1}),
                "temporal_radius": ("INT", {"default": 1, "min": 0, "max": 8, "step": 1}),
                "ramp_in_frac": (
                    "FLOAT",
                    {"default": DEFAULT_DYN_ROOM_RAMP_IN_FRAC, "min": 0.0, "max": 0.50, "step": 0.01},
                ),
                "brick_compression": (["bf16", "prokv_e8p"], {"default": "bf16"}),
            },
        }

    RETURN_TYPES = ("MODEL", "IMAGE", "STRING")
    RETURN_NAMES = ("model", "salience_preview", "report")
    FUNCTION = "patch"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Step-0 static room lock + internal Q_video x K_text subject auto-shear for MiniMax-H3 "
        "return shots (wire after H3ClownKeyframe with recommended placement='capstone front'). "
        "Choose from 4 measured creative presets (wide_lock_free_subject, cinematic_reframe, "
        "loose_story_beat, static_tripod_lock) or 'custom' to tune every dial directly. "
        "Zero SAM/DINO/manual masks, 100% --lowvram / block-streaming / Kijai list-handoff safe."
    )

    def patch(
        self,
        model,
        latent: Dict[str, Any],
        preset: str = "wide_lock_free_subject",
        balance: float = DEFAULT_DYN_ROOM_BALANCE,
        ka_blocks: str = DIT_KEYSTONE_DEFAULT_BLOCKS_STR,
        gate_start_frac: float = DEFAULT_DYN_ROOM_GATE_START_FRAC,
        gate_end_frac: float = DEFAULT_DYN_ROOM_GATE_END_FRAC,
        taper_out_frac: float = DEFAULT_DYN_ROOM_TAPER_OUT_FRAC,
        autoshear_alpha: float = DEFAULT_DYN_ROOM_AUTOSHEAR_ALPHA,
        autoshear_tau: float = DEFAULT_DYN_ROOM_AUTOSHEAR_TAU,
        autoshear_temp: float = DEFAULT_DYN_ROOM_AUTOSHEAR_TEMP,
        shear_all_blocks: bool = True,
        salience_handle: Optional[H3SalienceHandle] = None,
        anchor_lat_idx: int = -1,
        temporal_radius: int = 1,
        ramp_in_frac: float = DEFAULT_DYN_ROOM_RAMP_IN_FRAC,
        brick_compression: str = "bf16",
    ) -> Tuple[Any, torch.Tensor, str]:
        comp_mode = str(brick_compression or "bf16").strip().lower()
        if comp_mode not in ("bf16", "prokv_e8p"):
            raise ValueError(f"Unsupported brick_compression: {brick_compression!r} (expected 'bf16' or 'prokv_e8p')")
        eff = resolve_dynamic_room_brick_preset(
            preset,
            balance=balance,
            gate_start_frac=gate_start_frac,
            gate_end_frac=gate_end_frac,
            ramp_in_frac=ramp_in_frac,
            taper_out_frac=taper_out_frac,
            autoshear_alpha=autoshear_alpha,
            autoshear_tau=autoshear_tau,
            autoshear_temp=autoshear_temp,
            shear_all_blocks=shear_all_blocks,
        )
        eff_preset = str(eff["preset"])
        eff_balance = float(eff["balance"])
        eff_gate_start = float(eff["gate_start_frac"])
        eff_gate_end = float(eff["gate_end_frac"])
        eff_ramp_in = float(eff["ramp_in_frac"])
        eff_taper_out = float(eff["taper_out_frac"])
        eff_alpha = float(eff["autoshear_alpha"])
        eff_tau = float(eff["autoshear_tau"])
        eff_temp = float(eff["autoshear_temp"])
        eff_shear_all = bool(eff["shear_all_blocks"])

        slots = (
            sorted({int(s) for s in (latent.get("clown_keyframe_slots") or [])})
            if isinstance(latent, dict)
            else []
        )
        has_back = isinstance(latent, dict) and latent.get("clown_keyframe_back") is not None

        eff_anchor_idx = int(anchor_lat_idx)
        if eff_anchor_idx < 0 and isinstance(latent, dict) and latent.get("kvdeck_retconshear_exit_frame_index") is not None:
            eff_anchor_idx = int(latent["kvdeck_retconshear_exit_frame_index"])

        shear_cfg = SoftShearConfig(
            alpha=eff_alpha,
            tau=eff_tau,
            temp=eff_temp,
        )
        gate_cfg = TimestepGateConfig(
            enabled=True,
            start_frac=eff_gate_start,
            end_frac=eff_gate_end,
            ramp_in_frac=eff_ramp_in,
            taper_out_frac=eff_taper_out,
        )

        # Build CPU patch weight map (~1.8 KB) & ComfyUI IMAGE preview if salience is ready
        pw_holder: Dict[str, Optional[torch.Tensor]] = {"pw_cpu": None}
        preview_img = render_salience_preview_image(None, None)
        weight_desc = "autoshear=off"

        if salience_handle is not None and eff_alpha > 0.0:
            if salience_handle.has_data:
                w_patch, s_norm = salience_handle.compute_patch_weights(
                    shear_cfg,
                    anchor_lat_idx=eff_anchor_idx,
                    temporal_radius=int(temporal_radius),
                )
                pw_holder["pw_cpu"] = w_patch.detach().to("cpu", dtype=torch.float32).contiguous()
                preview_img = render_salience_preview_image(s_norm, w_patch)
                w_min = float(w_patch.min().item())
                w_max = float(w_patch.max().item())
                min_bias = math.log(max(1e-3, w_min))
                weight_desc = (
                    f"autoshear=on(alpha={shear_cfg.alpha:.2f}, tau={shear_cfg.tau:.2f}, "
                    f"temp={shear_cfg.temp:.3f}, w=[{w_min:.3f},{w_max:.3f}], min_bias={min_bias:.4f})"
                )
            else:
                weight_desc = (
                    f"autoshear=deferred(alpha={shear_cfg.alpha:.2f}, tau={shear_cfg.tau:.2f}, "
                    f"temp={shear_cfg.temp:.3f}; handle awaits Clip 1 capture)"
                )

        if not slots and not has_back:
            return (
                model,
                preview_img,
                f"H3 Dynamic Room Brick (preset={eff_preset}): no keystone/capstone slots found in latent — "
                "passthrough (wire after H3ClownKeyframe with recommended placement='capstone front').",
            )

        diffusion_model = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else None
        h3_blocks = getattr(diffusion_model, "blocks", None)
        if not h3_blocks or not hasattr(h3_blocks[0], "attn") or not hasattr(h3_blocks[0].attn, "qkv_proj"):
            return (
                model,
                preview_img,
                f"H3 Dynamic Room Brick (preset={eff_preset}): model does not expose MiniMax-H3 blocks — passthrough.",
            )

        chosen_ka = parse_block_ranges(ka_blocks, max_blocks=len(h3_blocks))
        if not chosen_ka:
            chosen_ka = [b for b in DIT_KEYSTONE_TOP8_STRIDED_BLOCKS if 0 <= b < len(h3_blocks)]
        ka_block_set = frozenset(chosen_ka)

        want_shear = salience_handle is not None and eff_alpha > 0.0
        shear_only_blocks = (
            [i for i in range(len(h3_blocks)) if i not in ka_block_set]
            if (eff_shear_all and want_shear)
            else []
        )

        m = model.clone()

        def _get_pw_cpu() -> Optional[torch.Tensor]:
            pw = pw_holder["pw_cpu"]
            if pw is None and want_shear and salience_handle is not None and salience_handle.has_data:
                w_patch, _ = salience_handle.compute_patch_weights(
                    shear_cfg,
                    anchor_lat_idx=eff_anchor_idx,
                    temporal_radius=int(temporal_radius),
                )
                pw = w_patch.detach().to("cpu", dtype=torch.float32).contiguous()
                pw_holder["pw_cpu"] = pw
            return pw

        def wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
            topts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
            sigmas = topts.get("sample_sigmas", None)
            if not gate_cfg.enabled:
                cur_gate = 1.0
            elif sigmas is not None:
                sigma_cur = _resolve_sigma_from_timestep(timestep, sigmas, topts)
                s_list = (
                    sigmas.detach().float().cpu().tolist()
                    if torch.is_tensor(sigmas)
                    else [float(s) for s in sigmas]
                )
                cur_gate, _step_idx = compute_timestep_gate_from_sigma(sigma_cur, s_list, gate_cfg)
            else:
                cur_gate = 1.0

            state: Dict[str, Any] = {
                "key": None,
                "ctx": None,
                "key_weights": None,
                "gate": float(cur_gate),
                "cache": {},
            }
            if cur_gate > 0.0:
                v = x[0] if isinstance(x, (list, tuple)) else x
                lt = int(v.shape[2])
                lh = int(v.shape[3]) + (int(v.shape[3]) % 2)
                lw = int(v.shape[4]) + (int(v.shape[4]) % 2)
                hp, wp = lh // 2, lw // 2
                dmask = kwargs.get("denoise_mask")
                if dmask is None:
                    dmask = topts.get("denoise_mask")
                held = _held_video_latents_mask(dmask, lt)
                if held is not None:
                    held = F.pad(held.float(), (0, lw - held.shape[-1], 0, lh - held.shape[-2]), mode="replicate") > 0.5
                    held = held.reshape(lt, hp, 2, wp, 2).all(dim=4).all(dim=2)
                    anchor = torch.zeros(lt, dtype=torch.bool)
                    for s in slots:
                        if 0 <= s < lt:
                            anchor[s] = True
                    if has_back and lt >= 1:
                        anchor[-1] = True
                    anchor &= held.reshape(lt, -1).all(dim=1).cpu()
                    rows = held.reshape(lt, -1).cpu()
                    key_mask = (anchor[:, None] & rows).reshape(-1)
                    ctx_mask = (~anchor[:, None] & rows).reshape(-1)
                    if bool(key_mask.any()):
                        pw_cpu = _get_pw_cpu()
                        if bool(ctx_mask.any()) or pw_cpu is not None:
                            state["key"] = key_mask
                            state["ctx"] = ctx_mask if bool(ctx_mask.any()) else None
                            if pw_cpu is not None:
                                pw_resized = pw_cpu
                                if tuple(pw_resized.shape) != (hp, wp):
                                    pw_resized = F.interpolate(
                                        pw_resized.unsqueeze(0).unsqueeze(0),
                                        size=(hp, wp),
                                        mode="bilinear",
                                        align_corners=False,
                                    ).squeeze(0).squeeze(0)
                                n_anchor_frames = int(anchor.sum().item())
                                w_flat = pw_resized.reshape(-1).repeat(n_anchor_frames)
                                if w_flat.numel() == int(key_mask.sum().item()):
                                    state["key_weights"] = w_flat

            topts[DYN_ROOM_BRICK_WRAPPER_KEY] = state
            try:
                return executor(x, timestep, context, topts, *args, **kwargs)
            finally:
                # Zero persistent per-step GPU tensor retention across block-streamed steps!
                state["cache"].clear()

        try:
            import comfy.patcher_extension as pe

            m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, DYN_ROOM_BRICK_WRAPPER_KEY, wrapper)
        except Exception:
            if hasattr(m, "add_wrapper_with_key"):
                m.add_wrapper_with_key("diffusion_model", DYN_ROOM_BRICK_WRAPPER_KEY, wrapper)

        def resolve_indices(topts: Dict[str, Any], seq_len: int, device: torch.device):
            st = topts.get(DYN_ROOM_BRICK_WRAPPER_KEY)
            layout = topts.get("minimax_h3_layout")
            if (
                not st
                or st["gate"] <= 0.0
                or st["key"] is None
                or layout is None
                or getattr(layout, "seq_len", None) != seq_len
            ):
                return None
            ck = (id(layout), str(device))
            if ck in st["cache"]:
                return st["cache"][ck]
            res = None
            for a, z, kind in layout.segments:
                if kind == "video" and st["key"].numel() == (z - a):
                    ki = (torch.nonzero(st["key"]).flatten() + a).to(device)
                    ci = (
                        (torch.nonzero(st["ctx"]).flatten() + a).to(device)
                        if st["ctx"] is not None
                        else None
                    )
                    kw = st["key_weights"].to(device) if st["key_weights"] is not None else None
                    res = (ki, ci, kw, float(st["gate"]))
                    break
            st["cache"][ck] = res
            return res

        prokv_brick_cache: Dict[Tuple[Any, ...], Any] = {}

        def make_forward(prev_fn: Any, *, apply_ka_balance: bool, block_idx: int = -1):
            def forward(self_attn, x, rope_freqs=None, transformer_options=None):
                topts = transformer_options if isinstance(transformer_options, dict) else {}
                is_list_input = isinstance(x, list)
                xt = x[0] if is_list_input else x
                s_len = int(xt.shape[0])
                resolved = resolve_indices(topts, s_len, xt.device)
                if resolved is None:
                    # Bit-exact passthrough whenever gate == 0.0 or no anchor slots active!
                    return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

                ki, ci, kw, cur_gate = resolved
                if not apply_ka_balance and kw is None:
                    return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                if apply_ka_balance and ci is None and kw is None:
                    return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

                if is_list_input:
                    xt = x.pop()
                q, k, v = _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
                device, dtype = xt.device, xt.dtype
                del xt

                n_chunks = max(1, min(int(topts.get("minimax_head_chunks", 4) or 4), self_attn.heads))
                chunk_sizes = [
                    self_attn.heads // n_chunks + (1 if idx < self_attn.heads % n_chunks else 0)
                    for idx in range(n_chunks)
                ]
                out = torch.empty((s_len, self_attn.heads * self_attn.head_dim), dtype=dtype, device=device)
                hs = 0
                for size in chunk_sizes:
                    he = hs + size
                    if apply_ka_balance and ci is not None and ci.numel() > 0:
                        o_chunk, _ = apply_dynamic_subject_room_brick_sdpa(
                            q[:, hs:he],
                            k[:, hs:he],
                            v[:, hs:he],
                            ki,
                            ci,
                            balance=eff_balance,
                            timestep_gate=cur_gate,
                            key_patch_weights=kw,
                            brick_compression=comp_mode,
                            block_idx=block_idx,
                            brick_cache=prokv_brick_cache,
                        )
                    else:
                        o_chunk, _ = apply_autoshear_logit_bias_only_sdpa(
                            q[:, hs:he],
                            k[:, hs:he],
                            v[:, hs:he],
                            ki,
                            timestep_gate=cur_gate,
                            key_patch_weights=kw,
                        )
                    out[:, hs * self_attn.head_dim : he * self_attn.head_dim] = (
                        o_chunk.transpose(1, 2).reshape(s_len, size * self_attn.head_dim)
                    )
                    hs = he
                del q, k, v
                return self_attn.out_proj(out)

            setattr(forward, "_kvdeck_dynamic_room_brick", True)
            return forward

        for bi in chosen_ka:
            attn = h3_blocks[bi].attn
            key_name = f"diffusion_model.blocks.{bi}.attn.forward"
            prev = m.object_patches.get(key_name) if hasattr(m, "object_patches") else None
            if prev is None:
                prev = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(key_name, types.MethodType(make_forward(prev, apply_ka_balance=True, block_idx=bi), attn))

        for bi in shear_only_blocks:
            attn = h3_blocks[bi].attn
            key_name = f"diffusion_model.blocks.{bi}.attn.forward"
            prev = m.object_patches.get(key_name) if hasattr(m, "object_patches") else None
            if prev is None:
                prev = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(key_name, types.MethodType(make_forward(prev, apply_ka_balance=False, block_idx=bi), attn))

        total_patched = len(chosen_ka) + len(shear_only_blocks)
        tip = (
            " | [TIP] Back capstone slot detected; placement='capstone front' (front-only) is "
            "recommended for 2.32x subject freedom & 8x lower end-of-clip doorway yank."
            if has_back
            else " | placement=front-only (recommended)"
        )
        comp_suffix = "" if comp_mode == "bf16" else f" | brick_compression={comp_mode}"
        report = (
            f"H3 Dynamic Room Brick [preset={eff_preset}] patched {total_patched}/{len(h3_blocks)} blocks "
            f"(KA({eff_balance:.1f}) on {len(chosen_ka)} blocks={chosen_ka}, "
            f"shear-only on {len(shear_only_blocks)} blocks) | "
            f"gate=[{gate_cfg.start_frac:.2f}..{gate_cfg.end_frac:.2f}, ramp={gate_cfg.ramp_in_frac:.2f}, "
            f"taper={gate_cfg.taper_out_frac:.2f}] | "
            f"{weight_desc}{comp_suffix}{tip}"
        )
        return (m, preview_img, report)


# =============================================================================
# 10. H3SurgicalRetake (v4 — Zero-SAM Intra-Clip Variable-Stiffness Surgical
#     Re-Take with Connected-Component Satellite Pruner & Self-Pinned Room KV)
# =============================================================================

class H3RoomKVBank:
    """Reusable 1-pass Clean-Clip Room KV bank captured at `sigma=0.001` (`t=0.999`).

    Stores `(K_clean, V_clean)` for ONLY the video token segment `[1, H, S_vid, d]` across
    the selected keystone blocks (default Top-8: `[16, 20, 24, 28, 32, 36, 40, 44]`).
    Supports CPU offloading (`storage_device="cpu"` or `"auto"` on low-VRAM cards) so
    consumer 16–24 GB cards pay `0 MB` persistent VRAM across block-streamed steps.
    """

    def __init__(
        self,
        kv_by_block: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        *,
        video_span: Optional[Tuple[int, int]] = None,
        sigma_clean: float = 0.001,
        capture_wall_s: float = 0.0,
        storage_device: str = "cpu",
    ) -> None:
        self.kv_by_block: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = dict(kv_by_block or {})
        self.video_span: Optional[Tuple[int, int]] = (
            (int(video_span[0]), int(video_span[1])) if video_span is not None else None
        )
        self.sigma_clean: float = float(sigma_clean)
        self.capture_wall_s: float = float(capture_wall_s)
        self.storage_device: str = str(storage_device)

    @property
    def blocks(self) -> Tuple[int, ...]:
        return tuple(sorted(self.kv_by_block.keys()))

    @property
    def is_ready(self) -> bool:
        return len(self.kv_by_block) > 0

    def memory_bytes(self) -> int:
        return int(
            sum(
                k.numel() * k.element_size() + v.numel() * v.element_size()
                for k, v in self.kv_by_block.values()
            )
        )

    def to_cpu(self) -> "H3RoomKVBank":
        self.kv_by_block = {
            bi: (k.detach().to("cpu").contiguous(), v.detach().to("cpu").contiguous())
            for bi, (k, v) in self.kv_by_block.items()
        }
        self.storage_device = "cpu"
        return self

    def clear(self) -> None:
        self.kv_by_block.clear()

    def summary(self) -> str:
        mb = self.memory_bytes() / (1024.0 * 1024.0)
        return (
            f"H3RoomKVBank(blocks={list(self.blocks)}, span={self.video_span}, "
            f"mem={mb:.1f}MB, device={self.storage_device}, cap={self.capture_wall_s:.2f}s)"
        )


def _unpack_h3_av_latent(
    latent_dict: Dict[str, Any],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
    """Unpack a ComfyUI `LATENT` dict into `(video_lat, audio_lat_or_None, is_nested_av)`."""
    if not isinstance(latent_dict, dict) or "samples" not in latent_dict:
        raise ValueError("base_latent must be a ComfyUI LATENT dict containing 'samples'.")
    samples = latent_dict["samples"]
    if hasattr(samples, "unbind") and getattr(samples, "is_nested", False):
        parts = samples.unbind()
        if len(parts) >= 2:
            return parts[0], parts[1], True
        return parts[0], None, True
    if isinstance(samples, (tuple, list)):
        v = samples[0]
        a = samples[1] if len(samples) >= 2 else None
        return v, a, True
    return samples, None, False


def _pack_h3_av_latent(
    video_lat: torch.Tensor,
    audio_lat: Optional[torch.Tensor],
    video_mask: torch.Tensor,
    audio_mask: Optional[torch.Tensor],
    *,
    is_nested_av: bool,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pack `(video_lat, audio_lat)` and `(video_mask, audio_mask)` into a ComfyUI `LATENT`."""
    out: Dict[str, Any] = {}
    if is_nested_av and audio_lat is not None:
        try:
            from comfy.nested_tensor import NestedTensor

            out["samples"] = NestedTensor((video_lat.clone(), audio_lat.clone()))
            out["noise_mask"] = NestedTensor((video_mask.clone(), audio_mask.clone()))  # type: ignore[union-attr]
        except Exception:
            out["samples"] = (video_lat.clone(), audio_lat.clone())
            out["noise_mask"] = (video_mask.clone(), audio_mask.clone())
    else:
        out["samples"] = video_lat.clone()
        out["noise_mask"] = video_mask.clone()
    if extra_meta:
        out["kvdeck_surgical_retake_meta"] = extra_meta
    return out


def blend_pinned_video_kv_inplace(
    k_live: torch.Tensor,
    v_live: torch.Tensor,
    k_clean: torch.Tensor,
    v_clean: torch.Tensor,
    pin_weight_11s1: torch.Tensor,
    video_start: int,
    video_end: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """In-place variable-stiffness self-pinned clean-clip Room KV blend on `[video_start:video_end]`.

    Matches `_project_minimax_h3_qkv`'s exact `[1, H, S_len, d]` layout with `+0` extra sequence tokens:
      - `pin_weight == 1.0` (`M == 0`, opening frames + static room outside `M`): exact `(K_clean, V_clean)`.
      - `pin_weight == 0.0` (`M == 1`, active subject/prop edit region): 100% live `(K_live, V_live)`.
      - `0 < pin_weight < 1` (feathered seam band): smooth linear blend.
      - Non-video tokens (`text`, `audio`, `ref_img`, `ref_audio`) outside `[video_start:video_end]`
        are completely untouched!
    """
    pw = pin_weight_11s1.to(device=k_live.device, dtype=k_live.dtype)
    one_minus = 1.0 - pw
    kc = k_clean.to(device=k_live.device, dtype=k_live.dtype)
    vc = v_clean.to(device=k_live.device, dtype=k_live.dtype)
    if (not torch.is_grad_enabled()) or (not k_live.requires_grad and not v_live.requires_grad):
        k_live[:, :, video_start:video_end, :].mul_(one_minus).add_(kc * pw)
        v_live[:, :, video_start:video_end, :].mul_(one_minus).add_(vc * pw)
        return k_live, v_live
    k_out = k_live.clone()
    v_out = v_live.clone()
    k_out[:, :, video_start:video_end, :] = k_live[:, :, video_start:video_end, :] * one_minus + kc * pw
    v_out[:, :, video_start:video_end, :] = v_live[:, :, video_start:video_end, :] * one_minus + vc * pw
    return k_out, v_out


def _resolve_kv_storage_device(storage_device: str, sample_device: torch.device) -> torch.device:
    mode = str(storage_device or "auto").strip().lower()
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "gpu" and sample_device.type == "cuda":
        return sample_device
    if mode == "auto" and sample_device.type == "cuda":
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(sample_device)
            if free_bytes >= 20 * (1024 ** 3):
                return sample_device
        except Exception:
            pass
    return torch.device("cpu")


def capture_h3_clean_clip_room_kv(
    model: Any,
    base_latent: Dict[str, Any],
    base_conditioning: Any,
    *,
    blocks: Sequence[int] = DIT_KEYSTONE_TOP8_STRIDED_BLOCKS,
    storage_device: str = "auto",
) -> Tuple[H3RoomKVBank, Dict[str, Any]]:
    """Capture RoPE-aligned `(K_clean, V_clean)` of the Base Shot video segment in ONE forward pass
    at `sigma_clean = 0.001` (`t = 0.999`, matching MiniMax-H3's native `VISUAL_COND_TIMESTEP`).
    """
    from comfy_extras.nodes_custom_sampler import (
        BasicGuider,
        KSamplerSelect,
        Noise_EmptyNoise,
        SamplerCustomAdvanced,
    )

    t0 = time.perf_counter()
    dm = model.get_model_object("diffusion_model")
    h3_blocks = dm.blocks
    chosen = [int(b) for b in blocks if 0 <= int(b) < len(h3_blocks)]
    kv_by_block: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    meta_cap: Dict[str, Any] = {"blocks_requested": chosen, "video_span": None, "storage_device": "cpu"}

    m_cap = model.clone()

    def make_capture_forward(bi: int, prev_fn: Any):
        def forward(self_attn, x, rope_freqs=None, transformer_options=None):
            topts = transformer_options if isinstance(transformer_options, dict) else {}
            layout = topts.get("minimax_h3_layout")
            is_list = isinstance(x, list)
            xt = x[0] if is_list else x
            s_len = int(xt.shape[0])
            if layout is not None and getattr(layout, "seq_len", None) == s_len and bi not in kv_by_block:
                if is_list:
                    xt = x.pop()
                q, k, v = _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
                device, dtype = xt.device, xt.dtype
                del xt
                target_dev = _resolve_kv_storage_device(storage_device, device)
                meta_cap["storage_device"] = str(target_dev)
                for a, z, kind in layout.segments:
                    if kind == "video":
                        kv_by_block[bi] = (
                            k[:, :, a:z, :].detach().to(device=target_dev, dtype=torch.bfloat16).contiguous(),
                            v[:, :, a:z, :].detach().to(device=target_dev, dtype=torch.bfloat16).contiguous(),
                        )
                        meta_cap["video_span"] = (int(a), int(z))
                        break
                n_chunks = max(1, min(int(topts.get("minimax_head_chunks", 4) or 4), self_attn.heads))
                chunk_sizes = [
                    self_attn.heads // n_chunks + (1 if idx < self_attn.heads % n_chunks else 0)
                    for idx in range(n_chunks)
                ]
                out = torch.empty((s_len, self_attn.heads * self_attn.head_dim), dtype=dtype, device=device)
                hs = 0
                for sz in chunk_sizes:
                    he = hs + sz
                    oc = F.scaled_dot_product_attention(q[:, hs:he], k[:, hs:he], v[:, hs:he])
                    out[:, hs * self_attn.head_dim : he * self_attn.head_dim] = (
                        oc.squeeze(0).transpose(0, 1).reshape(s_len, sz * self_attn.head_dim)
                    )
                    hs = he
                del q, k, v
                return self_attn.out_proj(out)
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        return forward

    for bi in chosen:
        attn = h3_blocks[bi].attn
        key_name = f"diffusion_model.blocks.{bi}.attn.forward"
        prev = m_cap.object_patches.get(key_name) if hasattr(m_cap, "object_patches") else None
        if prev is None:
            prev = types.MethodType(type(attn).forward, attn)
        m_cap.add_object_patch(key_name, types.MethodType(make_capture_forward(bi, prev), attn))

    v_lat, a_lat, is_nested = _unpack_h3_av_latent(base_latent)
    zero_v = torch.zeros((1, 1, v_lat.shape[2], v_lat.shape[3], v_lat.shape[4]), dtype=torch.float32)
    zero_a = (
        torch.zeros((1, 1, 1, a_lat.shape[3]), dtype=torch.float32)
        if a_lat is not None
        else None
    )
    cap_latent = _pack_h3_av_latent(v_lat, a_lat, zero_v, zero_a, is_nested_av=is_nested)

    sampler_euler = KSamplerSelect.execute(sampler_name="euler")[0]
    sigmas_cap = torch.tensor([0.001, 0.0], dtype=torch.float32)
    guider_cap = BasicGuider.execute(model=m_cap, conditioning=base_conditioning)[0]

    with torch.no_grad():
        _ = SamplerCustomAdvanced.execute(
            noise=Noise_EmptyNoise(),
            guider=guider_cap,
            sampler=sampler_euler,
            sigmas=sigmas_cap,
            latent_image=cap_latent,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cap_s = time.perf_counter() - t0
    del m_cap, guider_cap, cap_latent

    bank = H3RoomKVBank(
        kv_by_block=kv_by_block,
        video_span=meta_cap["video_span"],
        sigma_clean=0.001,
        capture_wall_s=cap_s,
        storage_device=meta_cap["storage_device"],
    )
    total_bytes = bank.memory_bytes()
    sample_shape = list(next(iter(kv_by_block.values()))[0].shape) if kv_by_block else []
    tel = {
        "blocks_captured": list(bank.blocks),
        "n_blocks_captured": len(kv_by_block),
        "video_span": list(bank.video_span) if bank.video_span is not None else None,
        "kv_tensor_shape": sample_shape,
        "kv_bank_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "capture_wall_s": round(cap_s, 3),
        "sigma_clean": 0.001,
        "storage_device": bank.storage_device,
    }
    if len(kv_by_block) != len(chosen) or total_bytes <= 0:
        raise RuntimeError(f"H3SurgicalRetake KV capture expected {len(chosen)} blocks, got: {tel}")
    return bank, tel


def patch_model_with_h3_surgical_room_kv(
    model: Any,
    kv_bank: H3RoomKVBank,
    mask_patch_thw: np.ndarray,
    *,
    taper_end_frac: float = DEFAULT_ROOM_KV_TAPER_END_FRAC,
) -> Tuple[Any, Dict[str, Any]]:
    """Patch MiniMax-H3 keystone blocks with in-place self-pinned clean-clip Room KV.

    100% `--lowvram` / Kijai block-streaming safe:
      - `+0` extra sequence tokens (exact in-place blend on `[video_start:video_end]`)
      - Head-chunked SDPA (`minimax_head_chunks`, default 4)
      - Clears per-step `pin_cache` in `finally:` so zero transient GPU tensors persist
      - Handles Kijai's list-wrapped hidden state (`x = [xt]`) cleanly
      - Bit-exact passthrough whenever `gate <= 1e-4` or `minimax_h3_layout` is absent
    """
    dm = model.get_model_object("diffusion_model")
    h3_blocks = dm.blocks
    m = model.clone()

    pin_base_cpu = torch.from_numpy(
        (1.0 - np.asarray(mask_patch_thw, dtype=np.float32)).reshape(1, 1, -1, 1)
    ).clamp(0.0, 1.0)
    s_vid_expected = int(pin_base_cpu.shape[2])

    tel: Dict[str, Any] = {
        "patched_blocks": list(kv_bank.blocks),
        "taper_end_frac": float(taper_end_frac),
        "steps_seen": 0,
        "block_injections": 0,
        "step_gates": {},
        "kijai_list_handoff_seen": False,
    }

    def wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
        topts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        sigmas = topts.get("sample_sigmas", None)
        cur_gate = 1.0
        s_idx = tel["steps_seen"]
        if sigmas is not None:
            sigma_cur = _resolve_sigma_from_timestep(timestep, sigmas, topts)
            s_list = (
                sigmas.detach().float().cpu().tolist()
                if torch.is_tensor(sigmas)
                else [float(s) for s in sigmas]
            )
            n_st = max(1, len(s_list) - 1)
            best_i = min(range(n_st), key=lambda i: abs(s_list[i] - float(sigma_cur)))
            s_idx = int(best_i)
            cur_gate = compute_room_kv_step_gate(best_i, n_st, taper_end_frac=taper_end_frac)
        tel["steps_seen"] += 1
        tel["step_gates"][str(s_idx)] = round(cur_gate, 4)

        state: Dict[str, Any] = {
            "gate": float(cur_gate),
            "pin_cache": {},
        }
        topts[SURGICAL_RETAKE_WRAPPER_KEY] = state
        try:
            return executor(x, timestep, context, topts, *args, **kwargs)
        finally:
            state["pin_cache"].clear()

    try:
        import comfy.patcher_extension as pe

        m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, SURGICAL_RETAKE_WRAPPER_KEY, wrapper)
    except Exception:
        if hasattr(m, "add_wrapper_with_key"):
            m.add_wrapper_with_key("diffusion_model", SURGICAL_RETAKE_WRAPPER_KEY, wrapper)

    def make_inject_forward(bi: int, prev_fn: Any):
        k_clean_ref, v_clean_ref = kv_bank.kv_by_block[bi]

        def forward(self_attn, x, rope_freqs=None, transformer_options=None):
            topts = transformer_options if isinstance(transformer_options, dict) else {}
            st = topts.get(SURGICAL_RETAKE_WRAPPER_KEY)
            layout = topts.get("minimax_h3_layout")
            is_list = isinstance(x, list)
            if is_list:
                tel["kijai_list_handoff_seen"] = True
            xt = x[0] if is_list else x
            s_len = int(xt.shape[0])
            if (
                st is None
                or st["gate"] <= 1e-4
                or layout is None
                or getattr(layout, "seq_len", None) != s_len
            ):
                return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

            vid_span = None
            for a, z, kind in layout.segments:
                if kind == "video" and (z - a) == s_vid_expected:
                    vid_span = (int(a), int(z))
                    break
            if vid_span is None:
                return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

            if is_list:
                xt = x.pop()
            q, k, v = _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
            device, dtype = xt.device, xt.dtype
            del xt

            ck = (str(device), str(dtype))
            pin_w = st["pin_cache"].get(ck)
            if pin_w is None:
                pin_w = (pin_base_cpu * float(st["gate"])).to(device=device, dtype=dtype)
                st["pin_cache"][ck] = pin_w

            va, vb = vid_span
            k, v = blend_pinned_video_kv_inplace(k, v, k_clean_ref, v_clean_ref, pin_w, va, vb)
            tel["block_injections"] += 1

            n_chunks = max(1, min(int(topts.get("minimax_head_chunks", 4) or 4), self_attn.heads))
            chunk_sizes = [
                self_attn.heads // n_chunks + (1 if idx < self_attn.heads % n_chunks else 0)
                for idx in range(n_chunks)
            ]
            out = torch.empty((s_len, self_attn.heads * self_attn.head_dim), dtype=dtype, device=device)
            hs = 0
            for sz in chunk_sizes:
                he = hs + sz
                oc = F.scaled_dot_product_attention(q[:, hs:he], k[:, hs:he], v[:, hs:he])
                out[:, hs * self_attn.head_dim : he * self_attn.head_dim] = (
                    oc.squeeze(0).transpose(0, 1).reshape(s_len, sz * self_attn.head_dim)
                )
                hs = he
            del q, k, v
            return self_attn.out_proj(out)

        setattr(forward, "_kvdeck_surgical_retake_kv", True)
        setattr(
            forward,
            "_kvdeck_retake_room_kv_spec",
            {
                "block_idx": int(bi),
                "k_clean_ref": k_clean_ref,
                "v_clean_ref": v_clean_ref,
                "pin_base_cpu": pin_base_cpu,
                "s_vid_expected": int(s_vid_expected),
                "wrapper_key": SURGICAL_RETAKE_WRAPPER_KEY,
                "telemetry": tel,
            },
        )
        return forward

    for bi in kv_bank.blocks:
        if 0 <= bi < len(h3_blocks):
            attn = h3_blocks[bi].attn
            key_name = f"diffusion_model.blocks.{bi}.attn.forward"
            prev = m.object_patches.get(key_name) if hasattr(m, "object_patches") else None
            if prev is None:
                prev = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(key_name, types.MethodType(make_inject_forward(bi, prev), attn))

    return m, tel


class MAINodes_H3SurgicalRetake:
    """Zero-SAM Intra-Clip Variable-Stiffness Surgical Re-Take for MiniMax-H3 (v4)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "base_latent": ("LATENT",),
                "preset": (list(SURGICAL_RETAKE_PRESET_NAMES), {"default": "surgical_retake"}),
                "edit_start_frame": (
                    "INT",
                    {"default": DEFAULT_H3_EDIT_START_FRAME, "min": 0, "max": 4096, "step": 1},
                ),
                "t_edit": ("FLOAT", {"default": 0.65, "min": 0.05, "max": 1.0, "step": 0.01}),
                "total_steps": ("INT", {"default": DEFAULT_H3_TOTAL_STEPS, "min": 1, "max": 100, "step": 1}),
                "min_component_ratio": (
                    "FLOAT",
                    {"default": DEFAULT_MIN_COMPONENT_RATIO, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "use_room_kv": ("BOOLEAN", {"default": True}),
                "kv_blocks": ("STRING", {"default": DIT_KEYSTONE_DEFAULT_BLOCKS_STR}),
            },
            "optional": {
                "salience_handle": ("H3_SALIENCE_HANDLE",),
                "base_conditioning": ("CONDITIONING",),
                "sigmas": ("SIGMAS",),
                "room_kv_bank": ("H3_ROOM_KV_BANK",),
                "edit_end_frame": ("INT", {"default": -1, "min": -1, "max": 4096, "step": 1}),
                "total_frames": ("INT", {"default": DEFAULT_H3_TOTAL_FRAMES, "min": 5, "max": 4096, "step": 1}),
                "salience_tau": ("FLOAT", {"default": DEFAULT_SURGICAL_TAU, "min": 0.05, "max": 0.95, "step": 0.01}),
                "dilate_spatial": ("INT", {"default": DEFAULT_SURGICAL_DILATE_SPATIAL, "min": 0, "max": 6, "step": 1}),
                "dilate_temporal": ("INT", {"default": DEFAULT_SURGICAL_DILATE_TEMPORAL, "min": 0, "max": 4, "step": 1}),
                "feather_spatial_sigma": (
                    "FLOAT",
                    {"default": DEFAULT_SURGICAL_FEATHER_SIGMA, "min": 0.0, "max": 4.0, "step": 0.1},
                ),
                "feather_temporal_frames": (
                    "INT",
                    {"default": DEFAULT_SURGICAL_FEATHER_TEMPORAL, "min": 0, "max": 8, "step": 1},
                ),
                "quant_levels": ("INT", {"default": DEFAULT_SURGICAL_QUANT_LEVELS, "min": 2, "max": 32, "step": 1}),
                "room_kv_taper_end_frac": (
                    "FLOAT",
                    {"default": DEFAULT_ROOM_KV_TAPER_END_FRAC, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "hard_binary": ("BOOLEAN", {"default": False}),
                "snap_causal_boundary": ("BOOLEAN", {"default": True}),
                "flow_shift": ("FLOAT", {"default": DEFAULT_H3_FLOW_SHIFT, "min": 1.0, "max": 24.0, "step": 0.5}),
                "kv_storage_device": (["auto", "cpu", "gpu"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("MODEL", "LATENT", "SIGMAS", "H3_ROOM_KV_BANK", "IMAGE", "STRING")
    RETURN_NAMES = ("model", "masked_latent", "sigmas", "room_kv_bank", "mask_preview", "report")
    FUNCTION = "prepare_retake"
    CATEGORY = "MAINodes/KVDeck Text Bricks"
    DESCRIPTION = (
        "Zero-SAM, zero-retraining intra-clip surgical video re-take for MiniMax-H3. "
        "Derives a connected-component satellite-pruned, smoothly feathered 3D mask M_soft(t,h,w) "
        "from live MAINodes_H3XAttnSalienceTap, bit-locks opening frames onto the exact causal-VAE "
        "chunk boundary, slices the flow-matching schedule via 3 creator stiffness presets "
        "(micro_tweak 0.45 / surgical_retake 0.65 / bold_reperformance 0.78), and pins clean-clip "
        "Room KV across Top-8 keystone blocks (+0 extra sequence tokens, --lowvram Kijai safe)."
    )

    def prepare_retake(
        self,
        model: Any,
        base_latent: Dict[str, Any],
        preset: str = "surgical_retake",
        edit_start_frame: int = DEFAULT_H3_EDIT_START_FRAME,
        t_edit: float = 0.65,
        total_steps: int = DEFAULT_H3_TOTAL_STEPS,
        min_component_ratio: float = DEFAULT_MIN_COMPONENT_RATIO,
        use_room_kv: bool = True,
        kv_blocks: str = DIT_KEYSTONE_DEFAULT_BLOCKS_STR,
        salience_handle: Optional[H3SalienceHandle] = None,
        base_conditioning: Any = None,
        sigmas: Optional[torch.Tensor] = None,
        room_kv_bank: Optional[H3RoomKVBank] = None,
        edit_end_frame: int = -1,
        total_frames: int = DEFAULT_H3_TOTAL_FRAMES,
        salience_tau: float = DEFAULT_SURGICAL_TAU,
        dilate_spatial: int = DEFAULT_SURGICAL_DILATE_SPATIAL,
        dilate_temporal: int = DEFAULT_SURGICAL_DILATE_TEMPORAL,
        feather_spatial_sigma: float = DEFAULT_SURGICAL_FEATHER_SIGMA,
        feather_temporal_frames: int = DEFAULT_SURGICAL_FEATHER_TEMPORAL,
        quant_levels: int = DEFAULT_SURGICAL_QUANT_LEVELS,
        room_kv_taper_end_frac: float = DEFAULT_ROOM_KV_TAPER_END_FRAC,
        hard_binary: bool = False,
        snap_causal_boundary: bool = True,
        flow_shift: float = DEFAULT_H3_FLOW_SHIFT,
        kv_storage_device: str = "auto",
    ) -> Tuple[Any, Dict[str, Any], torch.Tensor, Optional[H3RoomKVBank], torch.Tensor, str]:
        eff = resolve_surgical_retake_preset(
            preset,
            t_edit=t_edit,
            min_component_ratio=min_component_ratio,
            dilate_spatial=dilate_spatial,
            dilate_temporal=dilate_temporal,
            feather_spatial_sigma=feather_spatial_sigma,
            feather_temporal_frames=feather_temporal_frames,
            quant_levels=quant_levels,
            use_room_kv=use_room_kv,
            room_kv_taper_end_frac=room_kv_taper_end_frac,
            hard_binary=hard_binary,
        )

        v_lat, a_lat, is_nested = _unpack_h3_av_latent(base_latent)
        lt = int(v_lat.shape[2])
        lh = int(v_lat.shape[3])
        lw = int(v_lat.shape[4])
        hp = (lh + (lh % 2)) // 2
        wp = (lw + (lw % 2)) // 2
        audio_t = int(a_lat.shape[3]) if a_lat is not None else DEFAULT_H3_AUDIO_T

        # 1. Exact MiniMax-H3 Causal VAE boundary lock
        start_bound = snap_pixel_frame_to_h3_latent_boundary(
            edit_start_frame,
            n_frames=total_frames,
            n_lat=lt,
            audio_t=audio_t,
            snap_to_chunk_boundary=snap_causal_boundary,
        )
        t_split = int(start_bound["latent_index"])
        aud_split = int(start_bound["audio_split_index"])

        t_end: Optional[int] = None
        aud_end: Optional[int] = None
        if int(edit_end_frame) >= 0:
            end_bound = snap_pixel_frame_to_h3_latent_boundary(
                edit_end_frame,
                n_frames=total_frames,
                n_lat=lt,
                audio_t=audio_t,
                snap_to_chunk_boundary=snap_causal_boundary,
            )
            t_end = max(t_split, int(end_bound["latent_index"]))
            aud_end = max(aud_split, int(end_bound["audio_split_index"]))

        # 2. Build 3D variable-stiffness mask from live Q_v x K_t salience (with CC satellite pruner!)
        mask_bundle: Optional[Dict[str, Any]] = None
        if salience_handle is not None and salience_handle.has_data:
            sal_vol = salience_handle.extract_salience_volume_thw(target_lat_t=lt).float()
            if tuple(sal_vol.shape) != (lt, hp, wp):
                sal_vol = F.interpolate(
                    sal_vol.unsqueeze(0).unsqueeze(0),
                    size=(lt, hp, wp),
                    mode="trilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
            mask_bundle = build_surgical_retake_mask_np(
                sal_vol.cpu().numpy(),
                t_split=t_split,
                t_end=t_end,
                tau=salience_tau,
                min_component_ratio=eff["min_component_ratio"],
                dilate_spatial=eff["dilate_spatial"],
                dilate_temporal=eff["dilate_temporal"],
                feather_spatial_sigma=eff["feather_spatial_sigma"],
                feather_temporal_frames=eff["feather_temporal_frames"],
                quant_levels=eff["quant_levels"],
                hard_binary=eff["hard_binary"],
                audio_t=audio_t,
                audio_split=aud_split,
                audio_end=aud_end,
            )
            mask_patch_np = mask_bundle["mask_patch_thw"]
            mask_lat_np = mask_bundle["mask_latent_thw"][:, :lh, :lw]
            audio_mask_np = mask_bundle["audio_mask_t"]
            mask_stats = mask_bundle["stats"]
            sal_vis = torch.from_numpy(mask_bundle["salience_norm_thw"][t_split : (t_end or lt)])
            m_vis = torch.from_numpy(mask_patch_np[t_split : (t_end or lt)])
            # Right panel shows static room lock weight (1 - M_soft): green=locked room, crimson=editable zone
            preview_img = render_salience_preview_image(
                sal_vis.max(dim=0).values if sal_vis.numel() > 0 else None,
                (1.0 - m_vis.mean(dim=0)) if m_vis.numel() > 0 else None,
            )
        else:
            # Graceful temporal-only fallback when no salience handle is wired
            t1_eff = lt if t_end is None else t_end
            mask_patch_np = np.zeros((lt, hp, wp), dtype=np.float32)
            mask_patch_np[t_split:t1_eff] = 1.0
            mask_lat_np = np.repeat(np.repeat(mask_patch_np, 2, axis=1), 2, axis=2)[:, :lh, :lw]
            audio_mask_np = build_audio_temporal_mask_np(
                audio_t=audio_t,
                audio_split=aud_split,
                audio_end=aud_end,
                ramp_tokens=0 if eff["hard_binary"] else 6,
            )
            mask_stats = {
                "t_split_lat": t_split,
                "t_end_lat": t1_eff,
                "hard_binary": bool(eff["hard_binary"]),
                "min_component_ratio": eff["min_component_ratio"],
                "satellite_area_pruned_pct": 0.0,
                "opening_max_val": float(mask_patch_np[:t_split].max()) if t_split > 0 else 0.0,
                "active_mean_coverage": 1.0,
                "active_frac_strict_zero_room": 0.0,
                "unique_level_count": 2,
                "salience_fallback_temporal_only": True,
            }
            preview_img = render_salience_preview_image(None, None)

        v_mask_t = torch.from_numpy(mask_lat_np.copy()).unsqueeze(0).unsqueeze(0).to(dtype=torch.float32)
        a_mask_t = (
            torch.from_numpy(audio_mask_np.copy()).view(1, 1, 1, -1).to(dtype=torch.float32)
            if a_lat is not None
            else None
        )

        # 3. Slice flow-matching sigmas for creator stiffness preset
        if sigmas is not None and torch.is_tensor(sigmas) and sigmas.numel() >= 2:
            full_sig_np = sigmas.detach().float().cpu().numpy().reshape(-1)
        else:
            full_sig_np = compute_h3_flow_sigmas_np(steps=total_steps, shift=flow_shift)
        sched = slice_flow_sigmas_for_t_edit(full_sig_np, eff["t_edit"])
        sliced_sigmas_t = torch.from_numpy(sched["sigmas"].copy()).to(dtype=torch.float32)

        # 4. Optional 1-pass Self-Pinned Clean-Clip Room KV (capture or reuse bank!)
        out_model = model
        out_bank = room_kv_bank
        kv_desc = "room_kv=off"
        kv_tel: Optional[Dict[str, Any]] = None
        cap_tel: Optional[Dict[str, Any]] = None

        if eff["use_room_kv"]:
            dm = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else None
            h3_blocks = getattr(dm, "blocks", None)
            if h3_blocks and hasattr(h3_blocks[0], "attn") and hasattr(h3_blocks[0].attn, "qkv_proj"):
                chosen_kv = parse_block_ranges(kv_blocks, max_blocks=len(h3_blocks))
                if not chosen_kv:
                    chosen_kv = [b for b in DIT_KEYSTONE_TOP8_STRIDED_BLOCKS if 0 <= b < len(h3_blocks)]

                if out_bank is None or not out_bank.is_ready:
                    if base_conditioning is not None:
                        out_bank, cap_tel = capture_h3_clean_clip_room_kv(
                            model,
                            base_latent,
                            base_conditioning,
                            blocks=chosen_kv,
                            storage_device=kv_storage_device,
                        )
                    else:
                        kv_desc = "room_kv=skipped(wire base_conditioning or room_kv_bank to enable)"

                if out_bank is not None and out_bank.is_ready:
                    out_model, kv_tel = patch_model_with_h3_surgical_room_kv(
                        model,
                        out_bank,
                        mask_patch_np,
                        taper_end_frac=eff["room_kv_taper_end_frac"],
                    )
                    reused = cap_tel is None
                    kv_desc = (
                        f"room_kv=on({'reused' if reused else 'captured'} "
                        f"{len(out_bank.blocks)}blk={list(out_bank.blocks)}, "
                        f"{out_bank.memory_bytes() / (1024.0 * 1024.0):.1f}MB@{out_bank.storage_device}, "
                        f"taper={eff['room_kv_taper_end_frac']:.2f})"
                    )
            else:
                kv_desc = "room_kv=passthrough(non-H3 model)"

        retake_meta = {
            "schema_version": SURGICAL_RETAKE_SCHEMA_VERSION,
            "preset": eff["preset"],
            "t_edit": float(eff["t_edit"]),
            "schedule": {
                "total_steps": int(sched["total_steps"]),
                "start_step": int(sched["start_step"]),
                "n_edit_steps": int(sched["n_edit_steps"]),
                "sigma_start": round(float(sched["sigma_start"]), 5),
                "nominal_speedup": float(sched["nominal_speedup"]),
            },
            "boundary": start_bound,
            "mask_stats": mask_stats,
            "room_kv_capture": cap_tel,
            "room_kv_patch": {
                "patched_blocks": kv_tel["patched_blocks"],
                "taper_end_frac": kv_tel["taper_end_frac"],
            }
            if kv_tel is not None
            else None,
        }
        masked_latent = _pack_h3_av_latent(
            v_lat,
            a_lat,
            v_mask_t,
            a_mask_t,
            is_nested_av=is_nested,
            extra_meta=retake_meta,
        )

        report = (
            f"H3 Surgical Re-Take [preset={eff['preset']}] | "
            f"t_edit={eff['t_edit']:.2f} ({sched['n_edit_steps']}/{sched['total_steps']} steps, "
            f"{sched['nominal_speedup']:.2f}x nominal, sigma_start={sched['sigma_start']:.4f}) | "
            f"lock=f0..{start_bound['locked_frames_end']} (lat 0..{t_split - 1}, "
            f"snapped={start_bound['snapped_frame']}, exact_causal={start_bound['is_exact_causal_chunk_boundary']}) | "
            f"CC_prune={mask_stats.get('satellite_area_pruned_pct', 0.0):.1f}% "
            f"(min_ratio={eff['min_component_ratio']:.2f}) | "
            f"room_zero={mask_stats.get('active_frac_strict_zero_room', 0.0) * 100.0:.1f}% | "
            f"levels={mask_stats.get('unique_level_count', 0)} | {kv_desc}"
        )
        return (out_model, masked_latent, sliced_sigmas_t, out_bank, preview_img, report)


NODE_CLASS_MAPPINGS = {
    "MAINodes_H3TextBrickCompile": MAINodes_H3TextBrickCompile,
    "MAINodes_H3SceneBankStore": MAINodes_H3SceneBankStore,
    "MAINodes_H3TextBrickAssemble": MAINodes_H3TextBrickAssemble,
    "MAINodes_H3TextBrickSaveLoad": MAINodes_H3TextBrickSaveLoad,
    "MAINodes_H3DiTBrickKeystone": MAINodes_H3DiTBrickKeystone,
    "MAINodes_H3PromptCardPatcher": MAINodes_H3PromptCardPatcher,
    "MAINodes_H3RetconShear": MAINodes_H3RetconShear,
    "MAINodes_H3XAttnSalienceTap": MAINodes_H3XAttnSalienceTap,
    "MAINodes_H3DynamicRoomBrick": MAINodes_H3DynamicRoomBrick,
    "MAINodes_H3SurgicalRetake": MAINodes_H3SurgicalRetake,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAINodes_H3TextBrickCompile": "H3 Text Brick Compile (KVDeck)",
    "MAINodes_H3SceneBankStore": "H3 Scene Bank Store (T0/T1 Bus)",
    "MAINodes_H3TextBrickAssemble": "H3 Text Brick Assemble (KVDeck)",
    "MAINodes_H3TextBrickSaveLoad": "H3 Text Brick Save/Load (.kvb)",
    "MAINodes_H3DiTBrickKeystone": "H3 DiT Brick Keystone (Dual-Keystone)",
    "MAINodes_H3PromptCardPatcher": "H3 Prompt Card Patcher (Incremental)",
    "MAINodes_H3RetconShear": "H3 RetconShear (B10 World-State Excision)",
    "MAINodes_H3XAttnSalienceTap": "H3 XAttn Subject Salience Tap (Zero-Mask)",
    "MAINodes_H3DynamicRoomBrick": "H3 Dynamic Subject Room Brick (Step-0 Auto-Shear)",
    "MAINodes_H3SurgicalRetake": "H3 Surgical Re-Take (Zero-SAM Variable-Stiffness)",
}
