"""KVDeck Text Bricks for MiniMax-H3 (`Qwen3-VL-32B`) in ComfyUI-MAINodes.

Zero edits to ComfyUI core. Self-contained runtime engine + 7 ergonomic nodes:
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
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import logging
import os
import re
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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

DEFAULT_T0_PRIMER_TEXT = "Scene description and visual continuity notes:\n"
DIT_KEYSTONE_WRAPPER_KEY = "mainodes_kvdeck_dit_brick_keystone"

DIT_KEYSTONE_BLOCK_MODES = ("top8_strided", "top16_strided", "all_50", "custom")
DIT_KEYSTONE_TOP8_STRIDED_BLOCKS = (16, 20, 24, 28, 32, 36, 40, 44)
DIT_KEYSTONE_TOP16_STRIDED_BLOCKS = (14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44)
DIT_KEYSTONE_DEFAULT_BLOCKS_STR = "16,20,24,28,32,36,40,44"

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
# 10. Seven ComfyUI Nodes (MAINodes Conventions)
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

        def _project_qkv(self_attn, xt: torch.Tensor, rope_freqs: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
                    q = self_attn.q_norm(q.view(s_len, self_attn.heads, self_attn.head_dim))
                    k = self_attn.k_norm(k.view(s_len, self_attn.heads, self_attn.head_dim))
            else:
                q = self_attn.q_norm(q.view(s_len, self_attn.heads, self_attn.head_dim))
                k = self_attn.k_norm(k.view(s_len, self_attn.heads, self_attn.head_dim))
            return (
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
            )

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
                    q, k, v = _project_qkv(self_attn, xt, rope_freqs)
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
                q, k, v = _project_qkv(self_attn, xt, rope_freqs)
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


NODE_CLASS_MAPPINGS = {
    "MAINodes_H3TextBrickCompile": MAINodes_H3TextBrickCompile,
    "MAINodes_H3SceneBankStore": MAINodes_H3SceneBankStore,
    "MAINodes_H3TextBrickAssemble": MAINodes_H3TextBrickAssemble,
    "MAINodes_H3TextBrickSaveLoad": MAINodes_H3TextBrickSaveLoad,
    "MAINodes_H3DiTBrickKeystone": MAINodes_H3DiTBrickKeystone,
    "MAINodes_H3PromptCardPatcher": MAINodes_H3PromptCardPatcher,
    "MAINodes_H3RetconShear": MAINodes_H3RetconShear,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAINodes_H3TextBrickCompile": "H3 Text Brick Compile (KVDeck)",
    "MAINodes_H3SceneBankStore": "H3 Scene Bank Store (T0/T1 Bus)",
    "MAINodes_H3TextBrickAssemble": "H3 Text Brick Assemble (KVDeck)",
    "MAINodes_H3TextBrickSaveLoad": "H3 Text Brick Save/Load (.kvb)",
    "MAINodes_H3DiTBrickKeystone": "H3 DiT Brick Keystone (Dual-Keystone)",
    "MAINodes_H3PromptCardPatcher": "H3 Prompt Card Patcher (Incremental)",
    "MAINodes_H3RetconShear": "H3 RetconShear (B10 World-State Excision)",
}
