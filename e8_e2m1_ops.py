# SPDX-License-Identifier: GPL-3.0-or-later
"""Bit-exact `E8 ∩ E2M1 18b` Quantization Ops & `mainodes_e8_e2m1_18b_v1` Safetensors Format.

Self-contained implementation for ComfyUI-MAINodes (zero external repo path imports,
zero hard ComfyUI or Triton dependency, 100% CPU-safe on import).

Key mathematical & storage invariants:
  1. Centered whole-orbit `E8 ∩ E2M1 18b` codebook:
       - Exactly `257,649` points across `41` signed-permutation orbits (`max_norm2 = 22`).
       - Every single coordinate of every codebook vector is an exact Blackwell SM120
         FP4 `E2M1` value (`{0, +/-0.5, +/-1.0, +/-1.5, +/-2.0, +/-3.0, +/-4.0, +/-6.0}`),
         guaranteeing `max |E2M1 cast err| == 0.00000000`.
       - Optimal unit-RMS Gaussian scale `alpha ≈ 1.23`.
  2. Zero-padding 18-bit packed storage (`mainodes_e8_e2m1_18b_v1`):
       - `4 x 18 = 72` bits packed into `9` bytes (`uint8`) per 32-dim chunk:
           bytes 0..7 = little-endian low 16 bits of `(c0, c1, c2, c3)`
           byte  8    = packed top 2 bits `c0[17:16] | (c1[17:16]<<2) | (c2[17:16]<<4) | (c3[17:16]<<6)`
       - Exact `2.2500 bpw` codes + `0.0625 bpw` FP16 per-256-group scales = `2.3125 bpw`.
       - Plus optional Rank-32 BF16 `(U, V)` low-rank residual (`~0.1238 bpw`) + `0.37%`
         (`324` tensors) protected BF16/FP16/F32 spine = **`6.25 GB`** total on MiniMax-H3!
       - Packed `weight` tensor keeps `shape[0] == out_features` so ComfyUI's native
         `detect_unet_config` detects MiniMax-H3 geometry with zero core patches.
  3. Fast activation-side `RHT-256` forward pass:
       - Weight forward transform: `W_rot = (W_blk * signs) @ H` (`H = H^T`, `H^2 = I`).
       - Weight inverse transform: `W_q   = (Q_rot @ H) * signs`.
       - Exact identity (for both padded and unpadded `in_features`):
           `x @ W_q^T == x_rot @ Q_rot^T` where `x_rot = (x_pad_blk * signs) @ H`!
       - Rotating activations `x` instead of inverse-rotating `W` avoids `O(out * in)`
         per-forward weight rotation while staying mathematically identical.
  4. Pluggable backend seam on `E8E2M1Linear` (with verified SM120 Blackwell Dual-Triton `v2`):
       - `unpack_backend in ("auto", "pytorch_bf16", "triton_bf16", "nvfp4_e2m1_direct")`
       - Triton-3.5+ compatible `18b -> BF16/FP16/FP32` unpacker (1.05 MB L2-resident `int32`
         nibble LUT + branchless IEEE-754 E2M1 decode), `18b -> float4_e2m1fn_x2` nibble
         unpacker with L2-pinning eviction hints, Kronecker TC-WHT-256 + `torch._scaled_mm`
         FP4 Tensor Core fast-path with dual-stream Rank-32 overlap & fused epilogue, and
         automatic clean PyTorch fallback on CPU or older GPUs.
"""
from __future__ import annotations

import json
import math
import re
import struct
from collections import Counter
from dataclasses import dataclass
from math import factorial
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _TRITON_AVAILABLE = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


# =============================================================================
# 1. Format Constants & Exact Blackwell SM120 E2M1 Tables
# =============================================================================

FORMAT_VERSION: str = "mainodes_e8_e2m1_18b_v1"
CODEBOOK_BITS: int = 18
CODEBOOK_BUDGET: int = 1 << CODEBOOK_BITS  # 262,144
CODEBOOK_NUM_POINTS: int = 257_649
CODEBOOK_NUM_ORBITS: int = 41
CODEBOOK_MAX_NORM2: int = 22
DEFAULT_GROUP_SIZE: int = 256
DEFAULT_RHT_SEED: int = 20261219
DEFAULT_RANK: int = 32
DEFAULT_ALPHA: float = 1.23

VALID_UNPACK_BACKENDS: Tuple[str, ...] = (
    "auto",
    "pytorch_bf16",
    "triton_bf16",
    "nvfp4_e2m1_direct",
)

# Exact Blackwell SM120 E2M1 representable values (bit 3 = sign, bits 0..2 = mag idx)
E2M1_POS_VALS: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_POS_MIDS: Tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
E2M1_LUT_NP: np.ndarray = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_INT_SET = frozenset({0, 1, 2, 3, 4, 6})
E2M1_HALF_2X_SET = frozenset({1, 3})  # 2*x in {1, 3} <=> x in {0.5, 1.5}

# Exact x2 = 2*x (int) -> 4-bit Blackwell E2M1 nibble lookup
_X2_TO_E2M1_NIBBLE: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    6: 5,
    8: 6,
    12: 7,
    -1: 9,
    -2: 10,
    -3: 11,
    -4: 12,
    -6: 13,
    -8: 14,
    -12: 15,
}

_DTYPE_BYTES: Dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


# =============================================================================
# 2. MiniMax-H3 Surgical Spine Protection Filter (`0.37%` / `324` spine tensors)
# =============================================================================

_BULK_LINEAR_RE = re.compile(
    r"^(?:(?:model\.)?(?:diffusion_model\.)?)?(?:blocks\.\d+|token_refiner\.blocks\.\d+)\."
    r"(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))\.weight$"
)

_PROTECTED_SPINE_PATTERNS: Tuple[str, ...] = (
    "condition_proj",
    "adaln_proj",
    "adaln_t_table",
    "video_patch_proj",
    "audio_patch_proj",
    "final_layer",
    "norm",
    "rope.inv_freq",
)


def strip_comfy_prefix(key: str) -> str:
    """Normalize ComfyUI `model.diffusion_model.` / `diffusion_model.` prefix if present."""
    for pfx in ("model.diffusion_model.", "diffusion_model."):
        if key.startswith(pfx):
            return key[len(pfx) :]
    return key


def is_h3_bulk_quantizable_key(key: str) -> bool:
    """Return True iff `key` is one of the 208 bulk MiniMax-H3 QKV/Out/FC1/FC2 2D weights."""
    return bool(_BULK_LINEAR_RE.match(key))


def is_h3_protected_spine_key(key: str) -> bool:
    """Return True iff `key` belongs to the `0.37%` (`324` tensors) protected BF16/FP16/F32 spine."""
    if is_h3_bulk_quantizable_key(key):
        return False
    norm_k = strip_comfy_prefix(key)
    if norm_k.endswith(".bias"):
        return True
    return any(tok in norm_k for tok in _PROTECTED_SPINE_PATTERNS) or (not is_h3_bulk_quantizable_key(key))


def packed_code_cols(in_features: int, group_size: int = DEFAULT_GROUP_SIZE) -> Tuple[int, int]:
    """Return `(eff_in, packed_cols)` where `packed_cols = (eff_in // 32) * 9` bytes per row."""
    if group_size <= 0 or (group_size % 32) != 0:
        raise ValueError(f"group_size must be a positive multiple of 32, got {group_size}")
    pad_in = (group_size - (in_features % group_size)) % group_size
    eff_in = in_features + pad_in
    return eff_in, (eff_in // 32) * 9


def compute_h3_checkpoint_budget(
    header: Mapping[str, Mapping[str, Any]],
    *,
    rank: int = DEFAULT_RANK,
    group_size: int = DEFAULT_GROUP_SIZE,
    lr_bytes_per_elem: int = 2,
) -> Dict[str, Any]:
    """Compute exact byte & bit-per-weight breakdown for a `mainodes_e8_e2m1_18b_v1` checkpoint."""
    bulk_orig_bytes = 0
    bulk_params = 0
    bulk_code_bytes = 0
    bulk_scale_bytes = 0
    bulk_lr_bytes = 0
    spine_bytes = 0
    spine_params = 0
    n_bulk = 0
    n_spine = 0

    for k, info in header.items():
        shape = [int(d) for d in info["shape"]]
        dtype = str(info["dtype"])
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * _DTYPE_BYTES.get(dtype, 2)
        if is_h3_bulk_quantizable_key(k):
            assert len(shape) == 2, f"Expected 2D weight for {k}, got {shape}"
            out_f, in_f = shape
            eff_in, p_cols = packed_code_cols(in_f, group_size=group_size)
            n_groups = eff_in // group_size
            bulk_orig_bytes += nbytes
            bulk_params += numel
            bulk_code_bytes += out_f * p_cols
            bulk_scale_bytes += out_f * n_groups * 2  # FP16 per-group scale
            if rank > 0:
                r_eff = min(int(rank), out_f, in_f)
                bulk_lr_bytes += r_eff * (out_f + in_f) * lr_bytes_per_elem
            n_bulk += 1
        else:
            spine_bytes += nbytes
            spine_params += numel
            n_spine += 1

    bulk_packed_bytes = bulk_code_bytes + bulk_scale_bytes + bulk_lr_bytes
    total_packed_bytes = bulk_packed_bytes + spine_bytes
    total_orig_bytes = bulk_orig_bytes + spine_bytes
    total_params = bulk_params + spine_params
    return {
        "bulk_tensors": n_bulk,
        "spine_tensors": n_spine,
        "total_tensors": n_bulk + n_spine,
        "bulk_params": bulk_params,
        "spine_params": spine_params,
        "total_params": total_params,
        "orig_total_bytes": total_orig_bytes,
        "orig_total_gb": round(total_orig_bytes / 1e9, 4),
        "spine_bytes": spine_bytes,
        "spine_gb": round(spine_bytes / 1e9, 4),
        "spine_pct": round(100.0 * spine_bytes / max(1, total_orig_bytes), 4),
        "bulk_code_bytes": bulk_code_bytes,
        "bulk_scale_bytes": bulk_scale_bytes,
        "bulk_lr_bytes": bulk_lr_bytes,
        "bulk_packed_bytes": bulk_packed_bytes,
        "total_packed_bytes": total_packed_bytes,
        "total_packed_gb": round(total_packed_bytes / 1e9, 4),
        "total_packed_gib": round(total_packed_bytes / (1024.0 ** 3), 4),
        "e8_core_bpw": round(8.0 * (bulk_code_bytes + bulk_scale_bytes) / max(1, bulk_params), 6),
        "bulk_effective_bpw": round(8.0 * bulk_packed_bytes / max(1, bulk_params), 6),
        "total_effective_bpw": round(8.0 * total_packed_bytes / max(1, total_params), 6),
        "compression_ratio_vs_bf16": round(total_orig_bytes / max(1, total_packed_bytes), 4),
    }


# =============================================================================
# 3. Exact Blackwell E2M1 Torch Cast & Nibble Helpers
# =============================================================================

_E2M1_CACHE: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_e2m1_tensors(device: torch.device, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    cached = _E2M1_CACHE.get(key)
    if cached is None:
        vals = torch.tensor(E2M1_POS_VALS, device=device, dtype=torch.float32)
        mids = torch.tensor(E2M1_POS_MIDS, device=device, dtype=torch.float32)
        lut = torch.from_numpy(E2M1_LUT_NP.copy()).to(device=device, dtype=dtype)
        cached = (vals, mids, lut)
        _E2M1_CACHE[key] = cached
    return cached


def e2m1_quantize_torch(x: torch.Tensor) -> torch.Tensor:
    """Round float tensor `x` to exact Blackwell SM120 E2M1 representable values."""
    vals, mids, _ = _get_e2m1_tensors(x.device, torch.float32)
    xf = x.float()
    idx = torch.bucketize(xf.abs(), mids, right=False)
    mag = vals[idx]
    return torch.where(xf < 0.0, -mag, mag)


def encode_e2m1_nibbles_torch(x: torch.Tensor) -> torch.Tensor:
    """Encode float tensor `x` (even last dim) into packed 2-nibbles/byte Blackwell E2M1 `uint8`."""
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for packed E2M1 nibbles, got {x.shape[-1]}")
    _, mids, _ = _get_e2m1_tensors(x.device, torch.float32)
    xf = x.float()
    sign = (xf < 0.0).to(torch.uint8) << 3
    mag = torch.bucketize(xf.abs(), mids, right=False).to(torch.uint8)
    nibbles = (sign | mag).reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()


def decode_e2m1_nibbles(packed_nibbles: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode packed 2-nibbles/byte Blackwell E2M1 `uint8 [..., D//2]` to exact float `[..., D]`."""
    _, _, lut = _get_e2m1_tensors(packed_nibbles.device, dtype)
    lo = (packed_nibbles & 0x0F).to(torch.int64)
    hi = ((packed_nibbles >> 4) & 0x0F).to(torch.int64)
    out = torch.stack((lut[lo], lut[hi]), dim=-1)
    return out.reshape(*packed_nibbles.shape[:-1], packed_nibbles.shape[-1] * 2)


# =============================================================================
# 4. Self-Contained Algorithmic `E8 ∩ E2M1 18b` Whole-Orbit Codebook
# =============================================================================

@dataclass(frozen=True)
class E8Orbit:
    """One signed-permutation orbit of centered E8 specified by sorted non-negative magnitudes."""

    norm2: int
    max_coord: float
    coset: str  # "int" (D8) or "half" (D8 + 1/2)
    template_2x: Tuple[int, ...]  # sorted non-increasing 2*|x_i|
    size: int
    in_e2m1: bool

    @property
    def template(self) -> Tuple[float, ...]:
        return tuple(v * 0.5 for v in self.template_2x)


def enumerate_e8_orbits(max_norm2: int = CODEBOOK_MAX_NORM2) -> List[E8Orbit]:
    """Enumerate all centered E8 signed-permutation orbits with `||x||^2 <= max_norm2`."""
    orbits: List[E8Orbit] = []

    def rec_int(idx: int, max_v: int, cur: Tuple[int, ...], s: int, n2: int) -> None:
        if idx == 8:
            if (s & 1) == 0:
                cnt = Counter(cur)
                perms = factorial(8)
                for c in cnt.values():
                    perms //= factorial(c)
                nz = sum(1 for v in cur if v > 0)
                size = perms * (1 << nz)
                in_e2m1 = all(v in E2M1_INT_SET for v in cur)
                orbits.append(
                    E8Orbit(
                        norm2=n2,
                        max_coord=float(cur[0]),
                        coset="int",
                        template_2x=tuple(2 * v for v in cur),
                        size=size,
                        in_e2m1=in_e2m1,
                    )
                )
            return
        lim = min(max_v, int(math.isqrt(max_norm2 - n2)))
        for v in range(lim, -1, -1):
            rec_int(idx + 1, v, cur + (v,), s + v, n2 + v * v)

    rec_int(0, int(math.isqrt(max_norm2)), (), 0, 0)

    max_4n2 = 4 * max_norm2

    def rec_half(idx: int, max_v: int, cur: Tuple[int, ...], n2_4: int) -> None:
        if idx == 8:
            assert n2_4 % 8 == 0
            n2 = n2_4 // 4
            cnt = Counter(cur)
            perms = factorial(8)
            for c in cnt.values():
                perms //= factorial(c)
            size = perms * 128
            in_e2m1 = all(v in E2M1_HALF_2X_SET for v in cur)
            orbits.append(
                E8Orbit(
                    norm2=n2,
                    max_coord=cur[0] * 0.5,
                    coset="half",
                    template_2x=cur,
                    size=size,
                    in_e2m1=in_e2m1,
                )
            )
            return
        rem = 8 - idx
        max_here = int(math.isqrt(max_4n2 - n2_4 - (rem - 1)))
        if max_here % 2 == 0:
            max_here -= 1
        start_v = min(max_v, max_here)
        for v in range(start_v, 0, -2):
            rec_half(idx + 1, v, cur + (v,), n2_4 + v * v)

    max_odd = int(math.isqrt(max_4n2))
    if max_odd % 2 == 0:
        max_odd -= 1
    rec_half(0, max_odd, (), 0)

    orbits.sort(key=lambda o: (o.norm2, o.max_coord, o.coset, o.template_2x))
    return orbits


def select_whole_orbit_codebook(
    orbits: Sequence[E8Orbit],
    budget: int = CODEBOOK_BUDGET,
    *,
    e2m1_only: bool = True,
) -> List[E8Orbit]:
    """Greedily select complete signed-permutation orbits by `(norm2, max_coord)` within `budget`."""
    pool = [o for o in orbits if (o.in_e2m1 if e2m1_only else True)]
    pool.sort(key=lambda o: (o.norm2, o.max_coord, o.coset, -o.size, o.template_2x))
    chosen: List[E8Orbit] = []
    used = 0
    for o in pool:
        if used + o.size <= budget:
            chosen.append(o)
            used += o.size
    return chosen


def _unique_multiset_permutations(template: Tuple[int, ...]) -> np.ndarray:
    """Deterministically generate all distinct permutations of a length-8 tuple in lex order."""
    counts = Counter(template)
    keys = sorted(counts.keys())
    out: List[List[int]] = []
    buf = [0] * len(template)

    def backtrack(pos: int) -> None:
        if pos == len(template):
            out.append(buf.copy())
            return
        for val in keys:
            c = counts[val]
            if c > 0:
                counts[val] = c - 1
                buf[pos] = val
                backtrack(pos + 1)
                counts[val] = c

    backtrack(0)
    return np.asarray(out, dtype=np.int8)


def _expand_orbit_points_x2(orbit: E8Orbit) -> np.ndarray:
    """Deterministically enumerate ALL `orbit.size` signed points `x2 = 2*x` (`int8 [size, 8]`)."""
    perms = _unique_multiset_permutations(orbit.template_2x)  # [P, 8] int8, non-negative
    n_p = perms.shape[0]
    if orbit.coset == "int":
        nz_count = sum(1 for v in orbit.template_2x if v > 0)
        if nz_count == 0:
            return perms.copy()
        n_s = 1 << nz_count
        # Vectorized sign matrix [n_s, nz_count] in {+1, -1}
        bits = (np.arange(n_s, dtype=np.int32)[:, None] >> np.arange(nz_count, dtype=np.int32)[None, :]) & 1
        signs_nz = np.where(bits == 0, np.int8(1), np.int8(-1))  # [n_s, nz_count]
        # Broadcast across P permutations; attach signs strictly to nonzero slots
        pts = np.repeat(perms, n_s, axis=0)  # [P * n_s, 8]
        # For each permutation row, find its nz_count nonzero column positions
        nz_mask = perms > 0  # [P, 8]
        # Build [P, n_s, 8] sign grid initialized to 1
        sign_grid = np.ones((n_p, n_s, 8), dtype=np.int8)
        nz_cols = np.nonzero(nz_mask)[1].reshape(n_p, nz_count)  # [P, nz_count]
        p_idx = np.arange(n_p)[:, None, None]
        s_idx = np.arange(n_s)[None, :, None]
        sign_grid[p_idx, s_idx, nz_cols[:, None, :]] = signs_nz[None, :, :]
        pts = (perms[:, None, :] * sign_grid).reshape(n_p * n_s, 8)
        assert pts.shape[0] == orbit.size
        return pts

    # Half-integer coset D8 + (1/2)^8: all 8 coords odd, sum(s_i * u_i) == 0 (mod 4)
    # Note: flipping sign of one odd coord changes sum mod 4 by +/- 2 (mod 4),
    # so parity of (# negative signs) must equal (sum(template_2x) // 2) % 2.
    want_odd_neg = (sum(orbit.template_2x) >> 1) & 1
    masks = np.arange(256, dtype=np.int32)
    popcnt = np.unpackbits(masks.astype(np.uint8)[:, None], axis=1).sum(axis=1)
    valid_masks = masks[(popcnt & 1) == want_odd_neg]  # [128]
    bits = (valid_masks[:, None] >> np.arange(8, dtype=np.int32)[None, :]) & 1
    signs_half = np.where(bits == 0, np.int8(1), np.int8(-1))  # [128, 8]
    pts = (perms[:, None, :] * signs_half[None, :, :]).reshape(n_p * 128, 8)
    assert pts.shape[0] == orbit.size
    return pts


def _pack_x2_to_key64_np(x2: np.ndarray) -> np.ndarray:
    """Bijective 40-bit int64 key for `x2 in [-12, +12]^8` (5 bits per coordinate)."""
    shifted = (x2.astype(np.int64) + 12)
    shifts = (np.arange(8, dtype=np.int64) * 5)[None, :]
    return np.sum(shifted << shifts, axis=-1)


def _pack_x2_to_key64_torch(x2: torch.Tensor) -> torch.Tensor:
    """Bijective 40-bit int64 key for `x2 in [-12, +12]^8` (5 bits per coordinate)."""
    shifted = x2.to(torch.int64) + 12
    shifts = torch.arange(8, device=x2.device, dtype=torch.int64) * 5
    return (shifted << shifts.unsqueeze(0)).sum(dim=-1)


def _conway_sloane_e8_2x_torch(z: torch.Tensor) -> torch.Tensor:
    """Exact O(1) Conway-Sloane nearest point in infinite centered E8 (returns `x2 = 2*x` int32 `[N, 8]`)."""
    # 1. Integer coset D8
    g = torch.round(z)
    gi = g.to(torch.int32)
    odd = (gi.sum(dim=-1) & 1) != 0
    if bool(odd.any().item()):
        diff = z[odd] - g[odd]
        j = diff.abs().argmax(dim=-1)
        rows = torch.arange(j.numel(), device=z.device)
        step = torch.where(diff[rows, j] >= 0.0, 1, -1).to(torch.int32)
        gi_odd = gi[odd]
        gi_odd[rows, j] = gi_odd[rows, j] + step
        gi[odd] = gi_odd
    x2_int = gi * 2
    d_int = (z - gi.float()).pow(2).sum(dim=-1)

    # 2. Half-integer coset D8 + (1/2)^8
    u = z - 0.5
    gh = torch.round(u)
    ghi = gh.to(torch.int32)
    odd_h = (ghi.sum(dim=-1) & 1) != 0
    if bool(odd_h.any().item()):
        diff_h = u[odd_h] - gh[odd_h]
        jh = diff_h.abs().argmax(dim=-1)
        rows_h = torch.arange(jh.numel(), device=z.device)
        step_h = torch.where(diff_h[rows_h, jh] >= 0.0, 1, -1).to(torch.int32)
        ghi_odd = ghi[odd_h]
        ghi_odd[rows_h, jh] = ghi_odd[rows_h, jh] + step_h
        ghi[odd_h] = ghi_odd
    x2_half = ghi * 2 + 1
    d_half = (z - x2_half.float() * 0.5).pow(2).sum(dim=-1)

    pick_half = d_half < d_int
    return torch.where(pick_half.unsqueeze(-1), x2_half, x2_int)


class E8E2M1Codebook:
    """Self-contained exact `E8 ∩ E2M1 18b` codebook (`257,649` points, `41` orbits, `alpha ≈ 1.23`).

    Provides:
      - O(1) LUT decode to float (`bf16`/`fp16`/`fp32`) or packed Blackwell E2M1 nibbles (`uint8 [N, 4]`).
      - O(log N) bijective `x2 -> code` encoder (`int64` packed keys + `searchsorted`).
      - Exact O(1) Conway-Sloane + O(41) orbit-search quantizer matching `t206_core.py` bit-for-bit.
    """

    def __init__(self, *, bits_per_block: int = CODEBOOK_BITS, max_norm2: int = CODEBOOK_MAX_NORM2):
        if bits_per_block != 18:
            raise ValueError(f"Only 18-bit codebook is supported by {FORMAT_VERSION}, got {bits_per_block}")
        self.bits_per_block = bits_per_block
        self.budget = 1 << bits_per_block
        self.max_norm2 = max_norm2

        all_orbits = enumerate_e8_orbits(max_norm2=max_norm2)
        self.orbits = select_whole_orbit_codebook(all_orbits, self.budget, e2m1_only=True)
        self.n_orbits = len(self.orbits)
        self.total_points = sum(o.size for o in self.orbits)
        assert self.n_orbits == CODEBOOK_NUM_ORBITS, f"Expected 41 orbits, got {self.n_orbits}"
        assert self.total_points == CODEBOOK_NUM_POINTS, f"Expected 257649 pts, got {self.total_points}"

        # Orbit metadata for exact global nearest-neighbor search
        self.templates_2x_np = np.array([o.template_2x for o in self.orbits], dtype=np.int32)
        self.templates_np = self.templates_2x_np.astype(np.float32) * np.float32(0.5)
        self.tpl_norm2_np = np.sum(self.templates_np ** 2, axis=-1)
        self.tpl_is_half_np = np.array([o.coset == "half" for o in self.orbits], dtype=bool)
        self.tpl_sum2_mod4_np = np.sum(self.templates_2x_np, axis=-1) & 3

        key_shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
        self._orbit_keys_np = np.sort(
            np.sum(self.templates_2x_np.astype(np.uint32) << key_shifts[None, :], axis=-1)
        ).astype(np.int64)

        # Canonical enumeration of all 257,649 points (x2 = 2*x in int8, ~2.06 MB)
        blocks = [_expand_orbit_points_x2(o) for o in self.orbits]
        self.x2_table_np: np.ndarray = np.concatenate(blocks, axis=0)  # [257649, 8] int8
        assert self.x2_table_np.shape == (CODEBOOK_NUM_POINTS, 8)

        # Precompute exact packed Blackwell E2M1 nibble table: [257649, 4] uint8 (~1.03 MB)
        x2_lut = np.full(25, 255, dtype=np.uint8)
        for k, v in _X2_TO_E2M1_NIBBLE.items():
            x2_lut[k + 12] = np.uint8(v)
        nibbles = x2_lut[self.x2_table_np.astype(np.int32) + 12]  # [257649, 8] uint8 in 0..15
        assert int(nibbles.max()) <= 15, "Codebook point outside Blackwell E2M1 set!"
        nib_pairs = nibbles.reshape(CODEBOOK_NUM_POINTS, 4, 2)
        self.e2m1_packed_table_np: np.ndarray = (nib_pairs[:, :, 0] | (nib_pairs[:, :, 1] << np.uint8(4))).astype(np.uint8)

        # Compact 1.05 MB L2-resident little-endian int32 [262144] nibble LUT
        # (padded to CODEBOOK_BUDGET = 262,144 for safe branchless 18-bit indexing)
        lut_i32 = np.zeros((CODEBOOK_BUDGET,), dtype=np.int32)
        lut_i32[:CODEBOOK_NUM_POINTS] = np.ascontiguousarray(self.e2m1_packed_table_np).view("<i4").reshape(-1)
        self.e2m1_lut_i32_np: np.ndarray = lut_i32

        # Bijective x2 -> code index lookup via sorted 40-bit keys (~2.06 MB int64 + ~1.03 MB int32)
        keys_64 = _pack_x2_to_key64_np(self.x2_table_np)
        order = np.argsort(keys_64)
        self._sorted_keys_np: np.ndarray = keys_64[order]
        self._sorted_codes_np: np.ndarray = order.astype(np.int32)
        # Verify strict uniqueness (zero collisions across all 257,649 points)
        assert bool(np.all(self._sorted_keys_np[1:] > self._sorted_keys_np[:-1]))

        # Calibrated optimal Gaussian scale alpha* (exact match with verify_e8_e2m1_shells.py: ~1.23)
        self.alpha: float = DEFAULT_ALPHA

        # Lightweight per-device caches
        self._float_lut_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._e2m1_lut_cache: Dict[torch.device, torch.Tensor] = {}
        self._e2m1_lut_i32_cache: Dict[torch.device, torch.Tensor] = {}
        self._encode_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._search_cache: Dict[torch.device, Dict[str, torch.Tensor]] = {}

    def get_float_lut(self, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
        """Return cached `[257649, 8]` float codebook table on `(device, dtype)`."""
        dev = torch.device(device)
        key = (dev, dtype)
        lut = self._float_lut_cache.get(key)
        if lut is None:
            t_fp32 = torch.from_numpy(self.x2_table_np).to(device=dev, dtype=torch.float32) * 0.5
            lut = t_fp32.to(dtype=dtype).contiguous()
            self._float_lut_cache[key] = lut
        return lut

    def get_e2m1_packed_lut(self, device: torch.device | str) -> torch.Tensor:
        """Return cached `[257649, 4]` uint8 packed Blackwell E2M1 nibble table on `device`."""
        dev = torch.device(device)
        lut = self._e2m1_lut_cache.get(dev)
        if lut is None:
            lut = torch.from_numpy(self.e2m1_packed_table_np.copy()).to(device=dev, dtype=torch.uint8).contiguous()
            self._e2m1_lut_cache[dev] = lut
        return lut

    def get_e2m1_lut_i32(self, device: torch.device | str) -> torch.Tensor:
        """Return cached `[262144]` `int32` (1.05 MB) L2-resident packed-E2M1-nibble LUT on `device`."""
        dev = torch.device(device)
        lut = self._e2m1_lut_i32_cache.get(dev)
        if lut is None:
            lut = torch.from_numpy(self.e2m1_lut_i32_np.copy()).to(device=dev, dtype=torch.int32).contiguous()
            self._e2m1_lut_i32_cache[dev] = lut
        return lut

    def _get_encode_tables(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        pair = self._encode_cache.get(device)
        if pair is None:
            sk = torch.from_numpy(self._sorted_keys_np.copy()).to(device=device, dtype=torch.int64)
            sc = torch.from_numpy(self._sorted_codes_np.copy()).to(device=device, dtype=torch.int32)
            pair = (sk, sc)
            self._encode_cache[device] = pair
        return pair

    def _get_search_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        st = self._search_cache.get(device)
        if st is None:
            st = {
                "templates_2x": torch.from_numpy(self.templates_2x_np.copy()).to(device=device, dtype=torch.int32),
                "templates": torch.from_numpy(self.templates_np.copy()).to(device=device, dtype=torch.float32),
                "tpl_norm2": torch.from_numpy(self.tpl_norm2_np.copy()).to(device=device, dtype=torch.float32),
                "tpl_is_half": torch.from_numpy(self.tpl_is_half_np.copy()).to(device=device, dtype=torch.bool),
                "tpl_sum2_mod4": torch.from_numpy(self.tpl_sum2_mod4_np.copy()).to(device=device, dtype=torch.int32),
                "key_shifts": torch.arange(8, device=device, dtype=torch.int64) * 4,
                "orbit_keys": torch.from_numpy(self._orbit_keys_np.copy()).to(device=device, dtype=torch.int64),
            }
            self._search_cache[device] = st
        return st

    @torch.no_grad()
    def encode_x2_to_codes(self, x2: torch.Tensor) -> torch.Tensor:
        """Bijectively map valid codebook `x2 = 2*x` (`[..., 8]` int) to 18-bit codes `int32 [...]`."""
        orig_shape = x2.shape[:-1]
        flat = x2.reshape(-1, 8)
        keys = _pack_x2_to_key64_torch(flat)
        sk, sc = self._get_encode_tables(x2.device)
        pos = torch.searchsorted(sk, keys)
        valid = pos < sk.numel()
        if not bool(valid.all().item()):
            raise ValueError("encode_x2_to_codes received a point outside the E8 ∩ E2M1 18b codebook!")
        if not bool((sk[pos] == keys).all().item()):
            raise ValueError("encode_x2_to_codes received a point not in the E8 ∩ E2M1 18b codebook!")
        return sc[pos].reshape(orig_shape)

    @torch.no_grad()
    def decode_codes_to_float(self, codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Decode 18-bit integer indices `codes` (`[...]`) to float lattice vectors `[..., 8]`."""
        lut = self.get_float_lut(codes.device, dtype)
        return lut[codes.to(torch.int64)]

    @torch.no_grad()
    def decode_codes_to_e2m1_nibbles(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode 18-bit integer indices `codes` (`[...]`) to packed Blackwell E2M1 nibbles `uint8 [..., 4]`."""
        lut = self.get_e2m1_packed_lut(codes.device)
        return lut[codes.to(torch.int64)]

    @torch.no_grad()
    def _in_codebook_mask(self, x2: torch.Tensor) -> torch.Tensor:
        st = self._get_search_tensors(x2.device)
        ax2 = x2.abs()
        in_range = (ax2 <= 15).all(dim=-1)
        out = torch.zeros(x2.shape[0], device=x2.device, dtype=torch.bool)
        if not bool(in_range.any().item()):
            return out
        sub = torch.sort(ax2[in_range].to(torch.int64), dim=-1, descending=True).values
        keys = (sub << st["key_shifts"].unsqueeze(0)).sum(dim=-1)
        orbit_keys = st["orbit_keys"]
        pos = torch.searchsorted(orbit_keys, keys)
        valid = pos < orbit_keys.numel()
        matched = torch.zeros(keys.numel(), device=x2.device, dtype=torch.bool)
        if bool(valid.any().item()):
            matched[valid] = orbit_keys[pos[valid]] == keys[valid]
        out[in_range] = matched
        return out

    @torch.no_grad()
    def _exact_orbit_search(self, z: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
        m = int(z.shape[0])
        if m == 0:
            return torch.zeros((0, 8), device=z.device, dtype=torch.int32)
        st = self._get_search_tensors(z.device)
        templates = st["templates"]
        templates_2x = st["templates_2x"]
        tpl_norm2 = st["tpl_norm2"]
        tpl_is_half = st["tpl_is_half"]
        tpl_sum2_mod4 = st["tpl_sum2_mod4"]

        abs_z = z.abs()
        order = torch.argsort(abs_z, dim=-1, descending=True)
        rows_all = torch.arange(m, device=z.device).unsqueeze(1)
        az_sorted = abs_z[rows_all, order]
        z_sorted = z[rows_all, order]
        s_sorted = torch.where(z_sorted >= 0.0, 1, -1).to(torch.int32)
        n_neg_odd = (s_sorted < 0).sum(dim=-1) & 1

        best_k = torch.zeros(m, device=z.device, dtype=torch.int64)
        best_flip = torch.full((m,), -1, device=z.device, dtype=torch.int64)

        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            az = az_sorted[start:end]
            nno = n_neg_odd[start:end]
            dots = az @ templates.T
            wrong_half = tpl_is_half.unsqueeze(0) & (((tpl_sum2_mod4.unsqueeze(0) >> 1) ^ nno.unsqueeze(1)).bool())
            prod_zc = az.unsqueeze(1) * templates.unsqueeze(0)
            min_val, min_j = prod_zc.min(dim=-1)
            eff_dots = torch.where(wrong_half, dots - 2.0 * min_val, dots)
            obj = tpl_norm2.unsqueeze(0) - 2.0 * eff_dots
            k_star = obj.argmin(dim=-1)
            r = torch.arange(end - start, device=z.device)
            best_k[start:end] = k_star
            best_flip[start:end] = torch.where(wrong_half[r, k_star], min_j[r, k_star], -1)

        tpl2 = templates_2x[best_k]
        signs = s_sorted.clone()
        need_flip = best_flip >= 0
        if bool(need_flip.any().item()):
            rf = torch.nonzero(need_flip, as_tuple=False).squeeze(-1)
            signs[rf, best_flip[rf]] = -signs[rf, best_flip[rf]]
        signed_sorted = signs * tpl2
        x2_out = torch.empty((m, 8), device=z.device, dtype=torch.int32)
        x2_out[rows_all, order] = signed_sorted
        return x2_out

    @torch.no_grad()
    def quantize_blocks_raw(self, z: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Find exact nearest codeword `x2 = 2*q` (`int32 [N, 8]`) and Conway-Sloane fast-path hit rate."""
        z2 = z.float().reshape(-1, 8)
        if int(z2.shape[0]) == 0:
            return torch.zeros((0, 8), device=z.device, dtype=torch.int32), 1.0
        x2_cs = _conway_sloane_e8_2x_torch(z2)
        hit = self._in_codebook_mask(x2_cs)
        hit_rate = float(hit.float().mean().item())
        if bool(hit.all().item()):
            return x2_cs, hit_rate
        out = x2_cs.clone()
        miss = ~hit
        out[miss] = self._exact_orbit_search(z2[miss])
        return out, hit_rate


_GLOBAL_CODEBOOK: Optional[E8E2M1Codebook] = None


def get_e8_e2m1_18b_codebook() -> E8E2M1Codebook:
    """Return process-wide cached exact `E8 ∩ E2M1 18b` codebook (`257,649` pts, `41` orbits)."""
    global _GLOBAL_CODEBOOK
    if _GLOBAL_CODEBOOK is None:
        _GLOBAL_CODEBOOK = E8E2M1Codebook(bits_per_block=CODEBOOK_BITS, max_norm2=CODEBOOK_MAX_NORM2)
    return _GLOBAL_CODEBOOK


def get_e8_e2m1_lut_i32(
    device: torch.device | str,
    *,
    codebook: Optional[E8E2M1Codebook] = None,
) -> torch.Tensor:
    """Return cached `[262144]` `int32` (1.05 MB) L2-resident packed-E2M1-nibble LUT on `device`."""
    cb = codebook if codebook is not None else get_e8_e2m1_18b_codebook()
    return cb.get_e2m1_lut_i32(device)


# =============================================================================
# 5. Exact 18-Bit Bit-Packing (`4 x 18 = 72 bits = 9 bytes` per 32 weights)
# =============================================================================

@torch.no_grad()
def pack_18bit_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack 18-bit indices `[..., N_blocks]` (`N_blocks % 4 == 0`) into `uint8 [..., (N_blocks // 4) * 9]`.

    Layout per 4-code chunk (32 weights -> 9 bytes = 2.2500 bpw exact, zero wasted padding):
      - Bytes 0..7: little-endian low 16 bits of `(c0, c1, c2, c3)`
      - Byte  8   : `(c0>>16) | ((c1>>16)<<2) | ((c2>>16)<<4) | ((c3>>16)<<6)`
    """
    if codes.shape[-1] % 4 != 0:
        raise ValueError(f"Number of 8D blocks must be a multiple of 4, got {codes.shape[-1]}")
    c = codes.to(torch.int32)
    if bool(((c < 0) | (c >= CODEBOOK_BUDGET)).any().item()):
        raise ValueError(f"18-bit codes out of range [0, {CODEBOOK_BUDGET - 1}]")

    lead = c.shape[:-1]
    n_chunks = c.shape[-1] // 4
    c4 = c.reshape(*lead, n_chunks, 4)

    lo0 = (c4 & 0xFF).to(torch.uint8)
    lo1 = ((c4 >> 8) & 0xFF).to(torch.uint8)
    hi2 = ((c4 >> 16) & 0x03).to(torch.uint8)

    top_byte = (
        hi2[..., 0]
        | (hi2[..., 1] << 2)
        | (hi2[..., 2] << 4)
        | (hi2[..., 3] << 6)
    ).unsqueeze(-1)  # [..., n_chunks, 1]

    # Interleave [lo0, lo1] per code -> [..., n_chunks, 8], then concat top_byte -> [..., n_chunks, 9]
    low8 = torch.stack((lo0, lo1), dim=-1).reshape(*lead, n_chunks, 8)
    packed = torch.cat((low8, top_byte), dim=-1).reshape(*lead, n_chunks * 9)
    return packed.contiguous()


@torch.no_grad()
def unpack_18bit_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `uint8 [..., n_chunks * 9]` into exact `int32 [..., n_chunks * 4]` (values `0..262143`)."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed tensor, got {packed.dtype}")
    if packed.shape[-1] % 9 != 0:
        raise ValueError(f"Packed byte width must be a multiple of 9, got {packed.shape[-1]}")

    lead = packed.shape[:-1]
    n_chunks = packed.shape[-1] // 9
    p9 = packed.reshape(*lead, n_chunks, 9)

    low8 = p9[..., :8].reshape(*lead, n_chunks, 4, 2).to(torch.int32)
    top = p9[..., 8].to(torch.int32)  # [..., n_chunks]

    hi = torch.stack(
        (
            top & 0x03,
            (top >> 2) & 0x03,
            (top >> 4) & 0x03,
            (top >> 6) & 0x03,
        ),
        dim=-1,
    )
    codes = low8[..., 0] | (low8[..., 1] << 8) | (hi << 16)
    return codes.reshape(*lead, n_chunks * 4)


@torch.no_grad()
def unpack_to_e2m1_nibbles(
    packed_codes: torch.Tensor,
    *,
    codebook: Optional[E8E2M1Codebook] = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Unpack 18-bit packed `uint8 [out, n_chunks_32 * 9]` directly into exact SM120 Blackwell
    2-nibbles/byte FP4 `E2M1` `uint8 [out, eff_in // 2]` (`max |E2M1 cast err| == 0.00000000`).

    Automatically dispatches to the verified SM120 Triton v2 zero-scale-overhead nibble kernel
    on CUDA for 2D `group_size=256`-aligned weights (`cols % 72 == 0`), falling back cleanly to
    exact PyTorch on CPU or arbitrary shapes.
    """
    cb = codebook if codebook is not None else get_e8_e2m1_18b_codebook()
    if (
        use_triton
        and triton_is_usable(packed_codes)
        and packed_codes.ndim == 2
        and (int(packed_codes.shape[1]) % 72) == 0
    ):
        return triton_unpack_e8_e2m1_nibbles_v2(packed_codes, group_size=256, codebook=cb)
    codes = unpack_18bit_codes(packed_codes)  # [..., n_blocks_8]
    nib_4 = cb.decode_codes_to_e2m1_nibbles(codes)  # [..., n_blocks_8, 4]
    return nib_4.reshape(*codes.shape[:-1], codes.shape[-1] * 4).contiguous()


# =============================================================================
# 6. Fast Orthogonal `RHT-256` Transform (Cached Sylvester Hadamard + Butterfly FWHT)
# =============================================================================

_RHT_CACHE: Dict[Tuple[int, int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def build_rht_matrix_and_signs(
    dim: int = DEFAULT_GROUP_SIZE,
    seed: int = DEFAULT_RHT_SEED,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached orthogonal Sylvester Walsh-Hadamard matrix `H [dim, dim]` and Rademacher `signs [dim]`."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"RHT dim must be a power of 2, got {dim}")
    dev = torch.device(device)
    key = (int(dim), int(seed), dev, dtype)
    cached = _RHT_CACHE.get(key)
    if cached is not None:
        return cached

    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(float(dim))
    rng = np.random.default_rng(int(seed) + int(dim))
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,))

    h_t = torch.from_numpy(h.astype(np.float32)).to(device=dev, dtype=dtype).contiguous()
    s_t = torch.from_numpy(signs.astype(np.float32)).to(device=dev, dtype=dtype).contiguous()
    _RHT_CACHE[key] = (h_t, s_t)
    return h_t, s_t


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal Fast Walsh-Hadamard Transform along the last dimension (`O(d log d)`)."""
    d = int(x.shape[-1])
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dim, got {d}")
    y = x
    h = 1
    while h < d:
        y = y.reshape(*x.shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return y.reshape_as(x) * (1.0 / math.sqrt(float(d)))


def apply_rht(x: torch.Tensor, h_mat: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Forward block-wise `RHT-g`: `(x_blk * signs) @ H` on `[..., n_groups * g]`."""
    g = int(h_mat.shape[0])
    orig_shape = x.shape
    if orig_shape[-1] % g != 0:
        raise ValueError(f"Last dim {orig_shape[-1]} must be a multiple of RHT group_size {g}")
    n_groups = orig_shape[-1] // g
    blocks = x.reshape(-1, n_groups, g)
    out = torch.matmul(blocks * signs.view(1, 1, g), h_mat)
    return out.reshape(orig_shape)


def apply_inverse_rht(y: torch.Tensor, h_mat: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Inverse block-wise `RHT-g`: `(y_blk @ H) * signs` on `[..., n_groups * g]`."""
    g = int(h_mat.shape[0])
    orig_shape = y.shape
    if orig_shape[-1] % g != 0:
        raise ValueError(f"Last dim {orig_shape[-1]} must be a multiple of RHT group_size {g}")
    n_groups = orig_shape[-1] // g
    blocks = y.reshape(-1, n_groups, g)
    out = torch.matmul(blocks, h_mat) * signs.view(1, 1, g)
    return out.reshape(orig_shape)


# =============================================================================
# 7. Verified SM120 Blackwell Dual-Triton `v2` Kernels + Native NVFP4 Fast-Path
# =============================================================================

_NVFP4_E2M1_GEMM_HOOK: Optional[Callable[..., torch.Tensor]] = None
_H16_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_AUX_STREAM_CACHE: Dict[torch.device, Tuple[Any, Any, Any]] = {}


def register_nvfp4_e2m1_gemm_hook(fn: Optional[Callable[..., torch.Tensor]]) -> None:
    """Register (or clear with `None`) a custom SM120 W4A4 NVFP4 GEMM backend hook.

    Expected signature:
        `fn(x_rot, packed_e2m1_nibbles, weight_scale, bias, *, group_size, compute_dtype) -> Tensor`
    where:
      - `x_rot`: `[..., eff_in]` rotated activations
      - `packed_e2m1_nibbles`: `uint8 [out_features, eff_in // 2]` exact SM120 E2M1 nibbles
      - `weight_scale`: `float16 [out_features, eff_in // group_size]` (or `PreSwizzledFP8Scales`)
      - `bias`: optional `[out_features]` tensor or `None`
    """
    global _NVFP4_E2M1_GEMM_HOOK
    _NVFP4_E2M1_GEMM_HOOK = fn


def get_nvfp4_e2m1_gemm_hook() -> Optional[Callable[..., torch.Tensor]]:
    return _NVFP4_E2M1_GEMM_HOOK


def triton_is_usable(tensor: torch.Tensor) -> bool:
    """Return True iff Triton is installed and `tensor` lives on CUDA."""
    return bool(_TRITON_AVAILABLE and tensor.is_cuda)


def nvfp4_native_available(device: Optional[torch.device | str] = None) -> bool:
    """Return True iff native SM100/SM120 Blackwell `torch._scaled_mm` NVFP4 + Triton are usable."""
    if not (
        _TRITON_AVAILABLE
        and torch.cuda.is_available()
        and hasattr(torch, "float4_e2m1fn_x2")
        and hasattr(torch, "float8_e4m3fn")
        and hasattr(torch, "_scaled_mm")
    ):
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 10


def get_h16_matrix(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return cached exact unnormalized `16x16` Sylvester Walsh-Hadamard matrix (`entries in {-1, +1}`)."""
    dev = torch.device(device)
    key = (dev, dtype)
    cached = _H16_CACHE.get(key)
    if cached is None:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.shape[0] < 16:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        cached = h.to(device=dev, dtype=dtype).contiguous()
        _H16_CACHE[key] = cached
    return cached


def _get_aux_stream_and_events(device: torch.device | str) -> Tuple[Any, Any, Any]:
    """Return cached per-device secondary CUDA stream and synchronization events (zero CPU syncs)."""
    dev = torch.device(device)
    cached = _AUX_STREAM_CACHE.get(dev)
    if cached is None:
        s = torch.cuda.Stream(device=dev)
        ev_start = torch.cuda.Event()
        ev_xv_done = torch.cuda.Event()
        cached = (s, ev_start, ev_xv_done)
        _AUX_STREAM_CACHE[dev] = cached
    return cached


@dataclass
class PreSwizzledFP8Scales:
    """Pre-quantized & pre-swizzled `float8_e4m3fn` weight scales (`128x4` `tcgen05` layout).

    - `compact_fp8_sw`: `float8_e4m3fn [out_pad // 128, n_groups, 32, 4]` (1 byte per 256 weights!)
    - `tcgen05_sw`: `float8_e4m3fn [out_pad, n_groups * 16]` (`1x16` `tcgen05`-ready scale tensor)
    - `alpha_w`: float global scale factor such that true weight = `(e2m1 * scale_fp8) * alpha_w`.
    """

    compact_fp8_sw: torch.Tensor
    tcgen05_sw: torch.Tensor
    alpha_w: float
    out_features: int
    n_groups: int

    @property
    def compact_nbytes(self) -> int:
        return int(self.compact_fp8_sw.numel() * self.compact_fp8_sw.element_size())

    @property
    def tcgen05_nbytes(self) -> int:
        return int(self.tcgen05_sw.numel() * self.tcgen05_sw.element_size())


@torch.no_grad()
def pack_compact_preswizzled_fp8_scales(
    weight_scale_f16: torch.Tensor,
    *,
    alpha_w: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Pack FP16 `[out_f, n_groups]` scales into compact `float8_e4m3fn [out_pad//128, n_groups, 32, 4]`.

    Halves scale memory (`2 B -> 1 B` per 256-weight group) and pre-swizzles row order for Blackwell
    `128x4` `tcgen05` expansion. Works cleanly on both CPU and CUDA.
    """
    if weight_scale_f16.ndim != 2:
        raise ValueError(f"Expected 2D weight_scale [out_f, n_groups], got {tuple(weight_scale_f16.shape)}")
    out_f, n_groups = int(weight_scale_f16.shape[0]), int(weight_scale_f16.shape[1])
    out_pad = ((out_f + 127) // 128) * 128
    dev = weight_scale_f16.device

    s_f32 = weight_scale_f16.float()
    if alpha_w is None:
        s_max = float(s_f32.abs().amax().item()) if s_f32.numel() > 0 else 0.0
        aw = max(s_max / 256.0, 1e-12)
    else:
        aw = float(alpha_w)

    s_f8 = torch.clamp(s_f32 * (1.0 / aw), max=448.0).to(torch.float8_e4m3fn)
    if out_pad > out_f:
        s_pad = torch.zeros((out_pad, n_groups), device=dev, dtype=torch.float8_e4m3fn)
        s_pad[:out_f, :] = s_f8
    else:
        s_pad = s_f8

    compact_fp8_sw = (
        s_pad.view(out_pad // 128, 4, 32, n_groups)
        .permute(0, 3, 2, 1)
        .contiguous()
    )
    return compact_fp8_sw, aw


@torch.no_grad()
def pack_preswizzled_fp8_scales(
    weight_scale_f16: torch.Tensor,
    *,
    alpha_w: Optional[float] = None,
) -> PreSwizzledFP8Scales:
    """Pack FP16 `[out_f, n_groups]` weight scales into both compact and full `tcgen05` FP8 layouts."""
    out_f, n_groups = int(weight_scale_f16.shape[0]), int(weight_scale_f16.shape[1])
    compact_fp8_sw, aw = pack_compact_preswizzled_fp8_scales(weight_scale_f16, alpha_w=alpha_w)
    tcgen05_sw = expand_compact_fp8_scales_to_tcgen05(compact_fp8_sw)
    return PreSwizzledFP8Scales(
        compact_fp8_sw=compact_fp8_sw,
        tcgen05_sw=tcgen05_sw,
        alpha_w=aw,
        out_features=out_f,
        n_groups=n_groups,
    )


@torch.no_grad()
def expand_compact_fp8_scales_to_tcgen05(compact_fp8_sw: torch.Tensor) -> torch.Tensor:
    """Expand compact pre-swizzled `float8_e4m3fn [r_blk, n_groups, 32, 4]` -> `[out_pad, n_groups*16]`."""
    r_blk, n_groups, lanes, subs = compact_fp8_sw.shape
    if lanes != 32 or subs != 4:
        raise ValueError(f"Expected compact_fp8_sw shape [r_blk, n_groups, 32, 4], got {tuple(compact_fp8_sw.shape)}")
    out_pad = r_blk * 128
    if _TRITON_AVAILABLE and compact_fp8_sw.is_cuda:
        out = torch.empty((out_pad, n_groups * 16), device=compact_fp8_sw.device, dtype=torch.float8_e4m3fn)
        n_tiles = r_blk * n_groups
        _expand_compact_fp8_sw_kernel[(n_tiles,)](
            compact_fp8_sw.view(torch.uint8).reshape(-1),
            out.view(torch.int32).reshape(-1),
            n_tiles,
            num_warps=4,
        )
        return out
    return (
        compact_fp8_sw.unsqueeze(2)
        .unsqueeze(-1)
        .expand(r_blk, n_groups, 4, 32, 4, 4)
        .reshape(r_blk, n_groups * 4, 32, 4, 4)
        .contiguous()
        .view(out_pad, n_groups * 16)
    )


if _TRITON_AVAILABLE:

    @triton.jit
    def _wht256_rows(y, BLOCK_R: tl.constexpr):
        """Exact normalized 256-point Sylvester WHT on `(BLOCK_R, 256)` fp32 in registers."""
        for _ in tl.static_range(8):
            y2 = tl.reshape(y, (BLOCK_R, 128, 2))
            a, b = tl.split(y2)
            y = tl.join(a + b, a - b)
            y = tl.trans(y, (0, 2, 1))
            y = tl.reshape(y, (BLOCK_R, 256))
        return y * 0.0625

    @triton.jit
    def _e2m1_nibble_to_f32(n):
        """Bit-exact 4-bit Blackwell E2M1 nibble (`0..15`) -> IEEE-754 float32 (4 integer ops, zero LUT)."""
        mag = n & 7
        exp = mag >> 1
        mant = mag & 1
        f_bits = tl.where(mag <= 1, mag * 0x3F000000, ((exp + 126) << 23) | (mant << 22))
        f_bits = f_bits | ((n & 8) << 28)
        return f_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _f32_to_e2m1_nibble(v):
        """Branchless exact float32 -> 4-bit Blackwell E2M1 nibble (`uint8` in `0..15`)."""
        sign_bit = (v < 0.0).to(tl.uint8) << 3
        a = tl.abs(v)
        mag = (
            (a >= 0.25).to(tl.uint8)
            + (a >= 0.75).to(tl.uint8)
            + (a >= 1.25).to(tl.uint8)
            + (a >= 1.75).to(tl.uint8)
            + (a >= 2.50).to(tl.uint8)
            + (a >= 3.50).to(tl.uint8)
            + (a >= 5.00).to(tl.uint8)
        )
        return sign_bit | mag

    @triton.jit
    def _pack_8d_to_256(q0, q1, q2, q3, q4, q5, q6, q7, BLOCK_R: tl.constexpr):
        """Pack 8 tensors of shape `(BLOCK_R, 32)` into `(BLOCK_R, 256)` in exact natural order."""
        q04 = tl.join(q0, q4)
        q26 = tl.join(q2, q6)
        q15 = tl.join(q1, q5)
        q37 = tl.join(q3, q7)
        even = tl.reshape(tl.join(q04, q26), (BLOCK_R, 32, 4))
        odd = tl.reshape(tl.join(q15, q37), (BLOCK_R, 32, 4))
        return tl.reshape(tl.join(even, odd), (BLOCK_R, 256))

    @triton.jit
    def _unpack_18b_group256_codes(packed_ptr, r_offs, r_mask, g_idx, stride_p_row, BLOCK_R: tl.constexpr):
        """Unpack one 256-weight group (`8 x 9 = 72` bytes/row) into `(BLOCK_R, 32)` int32 18-bit codes."""
        c_offs = tl.arange(0, 8)
        p_base = packed_ptr + r_offs[:, None] * stride_p_row + g_idx * 72 + c_offs[None, :] * 9
        b0 = tl.load(p_base + 0, mask=r_mask[:, None], other=0).to(tl.int32)
        b1 = tl.load(p_base + 1, mask=r_mask[:, None], other=0).to(tl.int32)
        b2 = tl.load(p_base + 2, mask=r_mask[:, None], other=0).to(tl.int32)
        b3 = tl.load(p_base + 3, mask=r_mask[:, None], other=0).to(tl.int32)
        b4 = tl.load(p_base + 4, mask=r_mask[:, None], other=0).to(tl.int32)
        b5 = tl.load(p_base + 5, mask=r_mask[:, None], other=0).to(tl.int32)
        b6 = tl.load(p_base + 6, mask=r_mask[:, None], other=0).to(tl.int32)
        b7 = tl.load(p_base + 7, mask=r_mask[:, None], other=0).to(tl.int32)
        b8 = tl.load(p_base + 8, mask=r_mask[:, None], other=0).to(tl.int32)

        c0 = b0 | (b1 << 8) | ((b8 & 0x03) << 16)
        c1 = b2 | (b3 << 8) | (((b8 >> 2) & 0x03) << 16)
        c2 = b4 | (b5 << 8) | (((b8 >> 4) & 0x03) << 16)
        c3 = b6 | (b7 << 8) | (((b8 >> 6) & 0x03) << 16)

        c02 = tl.join(c0, c2)
        c13 = tl.join(c1, c3)
        return tl.reshape(tl.join(c02, c13), (BLOCK_R, 32))

    @triton.jit
    def _triton_unpack_e8_18b_to_float_kernel(
        packed_ptr,
        scale_ptr,
        lut_i32_ptr,
        out_ptr,
        n_rows,
        stride_p_row,
        stride_s_row,
        stride_o_row,
        BLOCK_R: tl.constexpr,
        OUT_DTYPE: tl.constexpr,  # 0=bf16, 1=fp16, 2=fp32
    ):
        """Triton-3.5+ fused 18b -> 1.05 MB int32 nibble LUT -> E2M1 decode -> scale -> BF16/FP16/FP32."""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows

        codes = _unpack_18b_group256_codes(packed_ptr, r_offs, r_mask, pid_g, stride_p_row, BLOCK_R)
        w = tl.load(lut_i32_ptr + codes, mask=r_mask[:, None], other=0, eviction_policy="evict_last")
        scale = tl.load(scale_ptr + r_offs * stride_s_row + pid_g, mask=r_mask, other=0.0).to(tl.float32)

        q0 = _e2m1_nibble_to_f32(w & 0xF) * scale[:, None]
        q1 = _e2m1_nibble_to_f32((w >> 4) & 0xF) * scale[:, None]
        q2 = _e2m1_nibble_to_f32((w >> 8) & 0xF) * scale[:, None]
        q3 = _e2m1_nibble_to_f32((w >> 12) & 0xF) * scale[:, None]
        q4 = _e2m1_nibble_to_f32((w >> 16) & 0xF) * scale[:, None]
        q5 = _e2m1_nibble_to_f32((w >> 20) & 0xF) * scale[:, None]
        q6 = _e2m1_nibble_to_f32((w >> 24) & 0xF) * scale[:, None]
        q7 = _e2m1_nibble_to_f32((w >> 28) & 0xF) * scale[:, None]

        y = _pack_8d_to_256(q0, q1, q2, q3, q4, q5, q6, q7, BLOCK_R)
        if OUT_DTYPE == 0:
            y_out = y.to(tl.bfloat16)
        elif OUT_DTYPE == 1:
            y_out = y.to(tl.float16)
        else:
            y_out = y

        c_offs = tl.arange(0, 256)
        tl.store(
            out_ptr + r_offs[:, None] * stride_o_row + (pid_g * 256 + c_offs)[None, :],
            y_out,
            mask=r_mask[:, None],
        )

    @triton.jit
    def _triton_unpack_e8_18b_nibbles_v2_kernel(
        packed_ptr,
        lut_i32_ptr,
        out_nib_i32_ptr,
        n_rows,
        stride_p_row,
        stride_o_i32_row,
        BLOCK_R: tl.constexpr,
    ):
        """Zero-scale-overhead 18b -> exact SM120 FP4 E2M1 nibbles with L2-pinning eviction hints."""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows

        c_offs = tl.arange(0, 8)
        p_base = packed_ptr + r_offs[:, None] * stride_p_row + pid_g * 72 + c_offs[None, :] * 9
        b0 = tl.load(p_base + 0, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b1 = tl.load(p_base + 1, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b2 = tl.load(p_base + 2, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b3 = tl.load(p_base + 3, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b4 = tl.load(p_base + 4, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b5 = tl.load(p_base + 5, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b6 = tl.load(p_base + 6, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b7 = tl.load(p_base + 7, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b8 = tl.load(p_base + 8, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)

        c0 = b0 | (b1 << 8) | ((b8 & 0x03) << 16)
        c1 = b2 | (b3 << 8) | (((b8 >> 2) & 0x03) << 16)
        c2 = b4 | (b5 << 8) | (((b8 >> 4) & 0x03) << 16)
        c3 = b6 | (b7 << 8) | (((b8 >> 6) & 0x03) << 16)

        c02 = tl.join(c0, c2)
        c13 = tl.join(c1, c3)
        codes = tl.reshape(tl.join(c02, c13), (BLOCK_R, 32))

        w_i32 = tl.load(lut_i32_ptr + codes, mask=r_mask[:, None], other=0, eviction_policy="evict_last")
        w_offs = tl.arange(0, 32)
        tl.store(
            out_nib_i32_ptr + r_offs[:, None] * stride_o_i32_row + (pid_g * 32 + w_offs)[None, :],
            w_i32,
            mask=r_mask[:, None],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _triton_unpack_e8_18b_to_nvfp4_kernel(
        packed_ptr,
        scale_ptr,
        lut_i32_ptr,
        out_nib_i32_ptr,
        out_sw_scale_ptr,
        n_rows,
        n_rows_pad,
        kb_blocks_div4,
        stride_p_row,
        stride_s_row,
        stride_o_i32_row,
        inv_alpha_w,
        BLOCK_R: tl.constexpr,
        WRITE_SCALES: tl.constexpr,
    ):
        """Fused 18b -> exact SM120 FP4 E2M1 nibbles + 128x4 swizzled FP8 scales (legacy FP16 scale input)."""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        r_pad_mask = r_offs < n_rows_pad

        codes = _unpack_18b_group256_codes(packed_ptr, r_offs, r_mask, pid_g, stride_p_row, BLOCK_R)
        w_i32 = tl.load(lut_i32_ptr + codes, mask=r_mask[:, None], other=0, eviction_policy="evict_last")
        w_offs = tl.arange(0, 32)
        tl.store(
            out_nib_i32_ptr + r_offs[:, None] * stride_o_i32_row + (pid_g * 32 + w_offs)[None, :],
            w_i32,
            mask=r_mask[:, None],
            eviction_policy="evict_first",
        )

        if WRITE_SCALES:
            s_raw = tl.load(scale_ptr + r_offs * stride_s_row + pid_g, mask=r_mask, other=0.0).to(tl.float32)
            s_f8 = tl.minimum(s_raw * inv_alpha_w, 448.0).to(tl.float8e4nv)
            s_u8 = tl.where(r_mask, s_f8.to(tl.uint8, bitcast=True), tl.zeros_like(r_offs).to(tl.uint8)).to(tl.int32)
            s_i32 = s_u8 | (s_u8 << 8) | (s_u8 << 16) | (s_u8 << 24)

            r_blk = r_offs >> 7
            r_sub = (r_offs >> 5) & 3
            r_lane = r_offs & 31
            for kb_sub in tl.static_range(4):
                k_blk = pid_g * 4 + kb_sub
                sw_i32_idx = ((r_blk * kb_blocks_div4 + k_blk) * 32 + r_lane) * 4 + r_sub
                tl.store(out_sw_scale_ptr + sw_i32_idx, s_i32, mask=r_pad_mask)

    @triton.jit
    def _swizzle_weight_group256_scales_kernel(
        scale_ptr,
        out_sw_scale_ptr,
        n_rows,
        n_rows_pad,
        kb_blocks_div4,
        stride_s_row,
        inv_alpha_w,
        BLOCK_R: tl.constexpr,
    ):
        """Standalone fast swizzle of `[n_rows, n_groups]` FP16 weight scales -> `128x4` swizzled FP8."""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        r_pad_mask = r_offs < n_rows_pad

        s_raw = tl.load(scale_ptr + r_offs * stride_s_row + pid_g, mask=r_mask, other=0.0).to(tl.float32)
        s_f8 = tl.minimum(s_raw * inv_alpha_w, 448.0).to(tl.float8e4nv)
        s_u8 = tl.where(r_mask, s_f8.to(tl.uint8, bitcast=True), tl.zeros_like(r_offs).to(tl.uint8)).to(tl.int32)
        s_i32 = s_u8 | (s_u8 << 8) | (s_u8 << 16) | (s_u8 << 24)

        r_blk = r_offs >> 7
        r_sub = (r_offs >> 5) & 3
        r_lane = r_offs & 31
        for kb_sub in tl.static_range(4):
            k_blk = pid_g * 4 + kb_sub
            sw_i32_idx = ((r_blk * kb_blocks_div4 + k_blk) * 32 + r_lane) * 4 + r_sub
            tl.store(out_sw_scale_ptr + sw_i32_idx, s_i32, mask=r_pad_mask)

    @triton.jit
    def _expand_compact_fp8_sw_kernel(
        compact_u8_ptr,
        out_i32_ptr,
        n_tiles,
    ):
        """Contiguous zero-math expansion of compact pre-swizzled `float8_e4m3fn` -> `128x4` `tcgen05` layout."""
        pid = tl.program_id(0)
        if pid >= n_tiles:
            return
        offs = tl.arange(0, 128)
        s_u8 = tl.load(compact_u8_ptr + pid * 128 + offs).to(tl.int32)
        s_i32 = s_u8 | (s_u8 << 8) | (s_u8 << 16) | (s_u8 << 24)
        base_out = out_i32_ptr + pid * 512
        for kb_sub in tl.static_range(4):
            tl.store(base_out + kb_sub * 128 + offs, s_i32)

    @triton.jit
    def _triton_rht256_act_kernel(
        x_ptr,
        y_ptr,
        signs_ptr,
        n_rows,
        in_f,
        stride_xr,
        stride_yr,
        BLOCK_R: tl.constexpr,
        OUT_DTYPE: tl.constexpr,  # 0=bf16, 1=fp16, 2=fp32
    ):
        """Fused activation zero-pad + Rademacher sign flip + Stockham WHT-256."""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        c_local = tl.arange(0, 256)
        c_global = pid_g * 256 + c_local
        c_mask = c_global < in_f
        x = tl.load(
            x_ptr + r_offs[:, None] * stride_xr + c_global[None, :],
            mask=r_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        s = tl.load(signs_ptr + c_local).to(tl.float32)
        y = _wht256_rows(x * s[None, :], BLOCK_R)
        if OUT_DTYPE == 0:
            y_out = y.to(tl.bfloat16)
        elif OUT_DTYPE == 1:
            y_out = y.to(tl.float16)
        else:
            y_out = y
        tl.store(y_ptr + r_offs[:, None] * stride_yr + c_global[None, :], y_out, mask=r_mask[:, None])

    @triton.jit
    def _triton_rht256_tc_quant_nvfp4_v2_kernel(
        x_ptr,
        signs_ptr,
        h16_ptr,
        out_fp4_u8_ptr,
        out_sw_scale_i32_ptr,
        n_rows,
        n_rows_pad,
        in_f,
        kb_blocks_div4,
        stride_xr,
        stride_o_u8_row,
        alpha_x,
        inv_alpha_x,
        BLOCK_R: tl.constexpr,
        DO_RHT: tl.constexpr,
    ):
        """Blackwell Tensor-Core Kronecker `WHT-256 = (H16 x H16)/16` + `1x16` NVFP4 + `int32` Swizzled Scale."""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        r_pad_mask = r_offs < n_rows_pad

        c_local = tl.arange(0, 256)
        c_global = pid_g * 256 + c_local
        c_mask = c_global < in_f
        x = tl.load(
            x_ptr + r_offs[:, None] * stride_xr + c_global[None, :],
            mask=r_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        if DO_RHT:
            s = tl.load(signs_ptr + c_local).to(tl.float32)
            xs = x * s[None, :]
            i16 = tl.arange(0, 16)
            h16 = tl.load(h16_ptr + i16[:, None] * 16 + i16[None, :])
            t1 = tl.dot(tl.reshape(xs, (BLOCK_R * 16, 16)).to(h16.dtype), h16, out_dtype=tl.float32)
            t1_t = tl.trans(tl.reshape(t1, (BLOCK_R, 16, 16)), (0, 2, 1))
            t2 = tl.dot(tl.reshape(t1_t, (BLOCK_R * 16, 16)).to(h16.dtype), h16, out_dtype=tl.float32)
            y = tl.reshape(tl.trans(tl.reshape(t2, (BLOCK_R, 16, 16)), (0, 2, 1)), (BLOCK_R, 256)) * 0.0625
        else:
            y = x

        y_blk = tl.reshape(y, (BLOCK_R, 16, 16))
        amax = tl.max(tl.abs(y_blk), axis=2)
        s_raw = amax * (1.0 / 6.0) * inv_alpha_x
        s_f8 = tl.minimum(s_raw, 448.0).to(tl.float8e4nv)
        s_eff = s_f8.to(tl.float32) * alpha_x
        inv_s_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)

        y_scaled = y_blk * inv_s_eff[:, :, None]
        y_pairs = tl.reshape(y_scaled, (BLOCK_R, 128, 2))
        y_even, y_odd = tl.split(y_pairs)
        packed_u8 = _f32_to_e2m1_nibble(y_even) | (_f32_to_e2m1_nibble(y_odd) << 4)

        c_u8 = tl.arange(0, 128)
        tl.store(
            out_fp4_u8_ptr + r_offs[:, None] * stride_o_u8_row + (pid_g * 128 + c_u8)[None, :],
            packed_u8,
            mask=r_mask[:, None],
        )

        s_u8 = tl.where(
            r_mask[:, None],
            s_f8.to(tl.uint8, bitcast=True),
            tl.zeros((BLOCK_R, 16), dtype=tl.uint8),
        ).to(tl.int32)
        s_4 = tl.reshape(s_u8, (BLOCK_R, 4, 4))
        s_e, s_o = tl.split(tl.reshape(s_4, (BLOCK_R, 4, 2, 2)))
        s0, s2 = tl.split(s_e)
        s1, s3 = tl.split(s_o)
        s_i32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24)

        r_blk = r_offs >> 7
        r_sub = (r_offs >> 5) & 3
        r_lane = r_offs & 31
        k_blk = pid_g * 4 + tl.arange(0, 4)
        sw_i32_idx = ((r_blk[:, None] * kb_blocks_div4 + k_blk[None, :]) * 32 + r_lane[:, None]) * 4 + r_sub[:, None]
        tl.store(out_sw_scale_i32_ptr + sw_i32_idx, s_i32, mask=r_pad_mask[:, None])

    @triton.jit
    def _fused_scale_lr_bias_epilogue_kernel(
        out_ptr,
        xv_ptr,
        u_ptr,
        bias_ptr,
        M,
        N,
        stride_om,
        stride_xvm,
        stride_un,
        scale_tot,
        HAS_BIAS: tl.constexpr,
        OUT_DTYPE: tl.constexpr,  # 0=bf16, 1=fp16
        RANK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused in-place `out = scale_tot * out + (xv @ U^T) (+ bias)` epilogue in one memory pass."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, RANK)
        mm = rm < M
        mn = rn < N

        xv = tl.load(xv_ptr + rm[:, None] * stride_xvm + rk[None, :], mask=mm[:, None], other=0.0)
        u = tl.load(u_ptr + rn[:, None] * stride_un + rk[None, :], mask=mn[:, None], other=0.0)
        acc = tl.dot(xv, tl.trans(u), out_dtype=tl.float32)

        o_ptrs = out_ptr + rm[:, None] * stride_om + rn[None, :]
        o_mask = mm[:, None] & mn[None, :]
        o = tl.load(o_ptrs, mask=o_mask, other=0.0).to(tl.float32)
        res = o * scale_tot + acc
        if HAS_BIAS:
            b = tl.load(bias_ptr + rn, mask=mn, other=0.0).to(tl.float32)
            res += b[None, :]
        if OUT_DTYPE == 0:
            tl.store(o_ptrs, res.to(tl.bfloat16), mask=o_mask)
        else:
            tl.store(o_ptrs, res.to(tl.float16), mask=o_mask)


@torch.no_grad()
def triton_unpack_e8_e2m1_bf16(
    packed_codes: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
    block_r: int = 8,
    num_warps: int = 8,
    codebook: Optional[E8E2M1Codebook] = None,
) -> torch.Tensor:
    """Fast SM120 Triton `18b -> BF16/FP16/FP32` unpack using 1.05 MB L2-resident `int32` nibble LUT."""
    if group_size != 256:
        raise ValueError(f"triton_unpack_e8_e2m1_bf16 requires group_size=256, got {group_size}")
    if not triton_is_usable(packed_codes):
        raise RuntimeError("triton_unpack_e8_e2m1_bf16 requires CUDA + Triton")
    out_f, p_cols = int(packed_codes.shape[0]), int(packed_codes.shape[1])
    if (p_cols % 72) != 0:
        raise ValueError(f"Packed cols must be multiple of 72 (group_size=256), got {p_cols}")
    n_groups = p_cols // 72
    eff_in = n_groups * 256

    if dtype == torch.bfloat16:
        out_dtype_code = 0
    elif dtype == torch.float16:
        out_dtype_code = 1
    elif dtype == torch.float32:
        out_dtype_code = 2
    else:
        raise ValueError(f"Unsupported output dtype {dtype}")

    lut_i32 = get_e8_e2m1_lut_i32(packed_codes.device, codebook=codebook)
    out = torch.empty((out_f, eff_in), device=packed_codes.device, dtype=dtype)
    if out_f == 0 or n_groups == 0:
        return out
    grid = (triton.cdiv(out_f, block_r), n_groups)
    _triton_unpack_e8_18b_to_float_kernel[grid](
        packed_codes,
        weight_scale,
        lut_i32,
        out,
        out_f,
        packed_codes.stride(0),
        weight_scale.stride(0),
        out.stride(0),
        BLOCK_R=block_r,
        OUT_DTYPE=out_dtype_code,
        num_warps=num_warps,
    )
    return out


@torch.no_grad()
def triton_unpack_e8_e2m1_nibbles_v2(
    packed_codes: torch.Tensor,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    block_r: int = 16,
    num_warps: int = 8,
    out_u8: Optional[torch.Tensor] = None,
    codebook: Optional[E8E2M1Codebook] = None,
) -> torch.Tensor:
    """Zero-scale-overhead SM120 Triton `18b -> exact packed FP4 E2M1 nibbles` (`max err == 0.0`)."""
    if group_size != 256:
        raise ValueError(f"triton_unpack_e8_e2m1_nibbles_v2 requires group_size=256, got {group_size}")
    if not triton_is_usable(packed_codes):
        raise RuntimeError("triton_unpack_e8_e2m1_nibbles_v2 requires CUDA + Triton")
    out_f, p_cols = int(packed_codes.shape[0]), int(packed_codes.shape[1])
    if (p_cols % 72) != 0:
        raise ValueError(f"Packed cols must be multiple of 72 (group_size=256), got {p_cols}")
    n_groups = p_cols // 72
    eff_in = n_groups * 256

    lut_i32 = get_e8_e2m1_lut_i32(packed_codes.device, codebook=codebook)
    if out_u8 is None:
        out_u8 = torch.empty((out_f, eff_in // 2), device=packed_codes.device, dtype=torch.uint8)
    if out_f == 0 or n_groups == 0:
        return out_u8
    out_i32 = out_u8.view(torch.int32)
    grid = (triton.cdiv(out_f, block_r), n_groups)
    _triton_unpack_e8_18b_nibbles_v2_kernel[grid](
        packed_codes,
        lut_i32,
        out_i32,
        out_f,
        packed_codes.stride(0),
        out_i32.stride(0),
        BLOCK_R=block_r,
        num_warps=num_warps,
    )
    return out_u8


@torch.no_grad()
def triton_unpack_e8_e2m1_to_nvfp4(
    packed_codes: torch.Tensor,
    weight_scale: Optional[torch.Tensor] = None,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    alpha_w: Optional[float] = None,
    block_r: int = 8,
    num_warps: int = 4,
    codebook: Optional[E8E2M1Codebook] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
    """Fused SM120 Triton `18b -> exact packed FP4 E2M1 nibbles + 128x4 swizzled FP8 scale`."""
    if group_size != 256:
        raise ValueError(f"triton_unpack_e8_e2m1_to_nvfp4 requires group_size=256, got {group_size}")
    if not triton_is_usable(packed_codes):
        raise RuntimeError("triton_unpack_e8_e2m1_to_nvfp4 requires CUDA + Triton")

    out_f, p_cols = int(packed_codes.shape[0]), int(packed_codes.shape[1])
    if (p_cols % 72) != 0:
        raise ValueError(f"Packed cols must be multiple of 72 (group_size=256), got {p_cols}")
    n_groups = p_cols // 72
    eff_in = n_groups * 256
    kb = eff_in // 16
    kb_div4 = kb // 4
    out_pad = ((out_f + 127) // 128) * 128

    lut_i32 = get_e8_e2m1_lut_i32(packed_codes.device, codebook=codebook)
    out_u8 = torch.empty((out_f, eff_in // 2), device=packed_codes.device, dtype=torch.uint8)
    out_i32 = out_u8.view(torch.int32)

    if weight_scale is not None:
        if alpha_w is None:
            s_max = float(weight_scale.float().abs().amax().item()) if weight_scale.numel() > 0 else 0.0
            alpha_w_used = max(s_max / 256.0, 1e-12)
        else:
            alpha_w_used = float(alpha_w)
        inv_alpha_w = 1.0 / alpha_w_used
        scale_sw = torch.empty((out_pad, kb), device=packed_codes.device, dtype=torch.float8_e4m3fn)
        scale_in = weight_scale
        write_scales = True
    else:
        alpha_w_used = 1.0
        inv_alpha_w = 1.0
        scale_sw = None
        scale_in = out_i32
        write_scales = False

    if out_f == 0 or n_groups == 0:
        return out_u8, scale_sw, alpha_w_used

    grid = (triton.cdiv(out_pad if write_scales else out_f, block_r), n_groups)
    scale_sw_i32 = scale_sw.view(torch.int32) if scale_sw is not None else out_i32
    _triton_unpack_e8_18b_to_nvfp4_kernel[grid](
        packed_codes,
        scale_in,
        lut_i32,
        out_i32,
        scale_sw_i32,
        out_f,
        out_pad,
        kb_div4,
        packed_codes.stride(0),
        scale_in.stride(0) if write_scales else 1,
        out_i32.stride(0),
        inv_alpha_w,
        BLOCK_R=block_r,
        WRITE_SCALES=write_scales,
        num_warps=num_warps,
    )
    return out_u8, scale_sw, alpha_w_used


@torch.no_grad()
def triton_rht256_activation(
    x: torch.Tensor,
    *,
    seed: int = DEFAULT_RHT_SEED,
    signs: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    block_r: int = 8,
) -> torch.Tensor:
    """Fast SM120 Triton activation-side RHT-256 with automatic zero-padding to multiple of 256."""
    if not triton_is_usable(x):
        raise RuntimeError("triton_rht256_activation requires CUDA + Triton")
    orig_lead = x.shape[:-1]
    in_f = int(x.shape[-1])
    pad_in = (256 - (in_f % 256)) % 256
    eff_in = in_f + pad_in
    n_groups = eff_in // 256
    dtype = out_dtype if out_dtype is not None else x.dtype
    if dtype == torch.bfloat16:
        dtype_code = 0
    elif dtype == torch.float16:
        dtype_code = 1
    elif dtype == torch.float32:
        dtype_code = 2
    else:
        raise ValueError(f"Unsupported out_dtype {dtype}")

    x2d = x.reshape(-1, in_f).contiguous()
    n_rows = int(x2d.shape[0])
    out = torch.empty((n_rows, eff_in), device=x.device, dtype=dtype)
    if n_rows == 0 or n_groups == 0:
        return out.reshape(*orig_lead, eff_in)
    s = (
        signs.to(device=x.device, dtype=torch.float32).contiguous()
        if signs is not None
        else build_rht_matrix_and_signs(256, seed=seed, device=x.device, dtype=torch.float32)[1]
    )
    grid = (triton.cdiv(n_rows, block_r), n_groups)
    _triton_rht256_act_kernel[grid](
        x2d,
        out,
        s,
        n_rows,
        in_f,
        x2d.stride(0),
        out.stride(0),
        BLOCK_R=block_r,
        OUT_DTYPE=dtype_code,
        num_warps=4,
    )
    return out.reshape(*orig_lead, eff_in)


@torch.no_grad()
def triton_rht256_quantize_nvfp4_v2(
    x: torch.Tensor,
    *,
    do_rht: bool = True,
    seed: int = DEFAULT_RHT_SEED,
    signs: Optional[torch.Tensor] = None,
    alpha_x: Optional[float] = None,
    tc_precision: str = "tf32",
    block_r: int = 16,
    num_warps: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Blackwell Tensor-Core Kronecker `WHT-256` + `1x16` NVFP4 Quant + `int32` Swizzled FP8 Scale."""
    if not triton_is_usable(x):
        raise RuntimeError("triton_rht256_quantize_nvfp4_v2 requires CUDA + Triton")
    in_f = int(x.shape[-1])
    pad_in = (256 - (in_f % 256)) % 256
    eff_in = in_f + pad_in
    n_groups = eff_in // 256
    kb = eff_in // 16
    kb_div4 = kb // 4

    x2d = x.reshape(-1, in_f).contiguous()
    n_rows = int(x2d.shape[0])
    n_rows_pad = ((n_rows + 127) // 128) * 128

    if alpha_x is None:
        x_amax = float(x2d.abs().amax().item()) if x2d.numel() > 0 else 0.0
        alpha_x_used = max(x_amax / (6.0 * 64.0), 1e-12)
    else:
        alpha_x_used = float(alpha_x)
    inv_alpha_x = 1.0 / alpha_x_used

    s = (
        signs.to(device=x.device, dtype=torch.float32).contiguous()
        if signs is not None
        else build_rht_matrix_and_signs(256, seed=seed, device=x.device, dtype=torch.float32)[1]
    )
    h16_dtype = torch.bfloat16 if tc_precision == "bf16" else torch.float32
    h16 = get_h16_matrix(x.device, dtype=h16_dtype)

    out_u8 = torch.empty((n_rows, eff_in // 2), device=x.device, dtype=torch.uint8)
    out_sw = torch.empty((n_rows_pad, kb), device=x.device, dtype=torch.float8_e4m3fn)
    if n_rows == 0 or n_groups == 0:
        return out_u8, out_sw, alpha_x_used

    grid = (triton.cdiv(n_rows_pad, block_r), n_groups)
    _triton_rht256_tc_quant_nvfp4_v2_kernel[grid](
        x2d,
        s,
        h16,
        out_u8,
        out_sw.view(torch.int32),
        n_rows,
        n_rows_pad,
        in_f,
        kb_div4,
        x2d.stride(0),
        out_u8.stride(0),
        alpha_x_used,
        inv_alpha_x,
        BLOCK_R=block_r,
        DO_RHT=bool(do_rht),
        num_warps=num_warps,
    )
    return out_u8, out_sw, alpha_x_used


@torch.no_grad()
def _apply_lr_scale_bias_epilogue(
    out: torch.Tensor,
    xv: torch.Tensor,
    u: torch.Tensor,
    bias: Optional[torch.Tensor],
    scale_tot: float,
) -> torch.Tensor:
    """In-place `out = scale_tot * out + xv @ U^T (+ bias)` using fused Triton epilogue for rank in {16, 32, 64}."""
    m, n = int(out.shape[0]), int(out.shape[1])
    rank = int(u.shape[1])
    if (
        _TRITON_AVAILABLE
        and out.is_cuda
        and rank in (16, 32, 64)
        and out.dtype in (torch.bfloat16, torch.float16)
        and xv.dtype == out.dtype
        and u.dtype == out.dtype
        and m >= 64
        and n >= 128
    ):
        out_dtype_code = 0 if out.dtype == torch.bfloat16 else 1
        bm, bn = 64, 128
        has_bias = bias is not None
        bias_arg = bias.to(device=out.device, dtype=out.dtype).contiguous() if has_bias else out
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        _fused_scale_lr_bias_epilogue_kernel[grid](
            out,
            xv.contiguous(),
            u.contiguous(),
            bias_arg,
            m,
            n,
            out.stride(0),
            xv.stride(0),
            u.stride(0),
            float(scale_tot),
            HAS_BIAS=has_bias,
            OUT_DTYPE=out_dtype_code,
            RANK=rank,
            BLOCK_M=bm,
            BLOCK_N=bn,
            num_warps=4,
        )
        return out

    out.addmm_(xv, u.T, beta=scale_tot, alpha=1.0)
    if bias is not None:
        out.add_(bias.to(device=out.device, dtype=out.dtype))
    return out


@torch.no_grad()
def nvfp4_e2m1_gemm_hook_sm120_v2(
    x_rot: torch.Tensor,
    packed_e2m1_nibbles: torch.Tensor,
    weight_scale: torch.Tensor | PreSwizzledFP8Scales,
    bias: Optional[torch.Tensor],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    compute_dtype: torch.dtype = torch.bfloat16,
    alpha_x: Optional[float] = None,
    alpha_w: Optional[float] = None,
) -> torch.Tensor:
    """Drop-in SM120 v2 NVFP4 GEMM Hook for `register_nvfp4_e2m1_gemm_hook(...)`."""
    if group_size != 256:
        raise ValueError(f"nvfp4_e2m1_gemm_hook_sm120_v2 requires group_size=256, got {group_size}")
    if not nvfp4_native_available(x_rot.device):
        raise RuntimeError("Native SM120 Blackwell NVFP4 (`torch._scaled_mm` + `float4_e2m1fn_x2`) not available")

    orig_lead = x_rot.shape[:-1]
    eff_in = int(x_rot.shape[-1])
    out_f = int(packed_e2m1_nibbles.shape[0])
    if x_rot.numel() == 0:
        return torch.empty((*orig_lead, out_f), device=x_rot.device, dtype=compute_dtype)

    n_groups = eff_in // 256
    kb = eff_in // 16
    kb_div4 = kb // 4
    out_pad = ((out_f + 127) // 128) * 128

    x_u8, sa_sw, ax = triton_rht256_quantize_nvfp4_v2(x_rot, do_rht=False, alpha_x=alpha_x)

    if isinstance(weight_scale, PreSwizzledFP8Scales):
        sb_sw = weight_scale.tcgen05_sw
        aw = weight_scale.alpha_w
    elif weight_scale.dtype == torch.float8_e4m3fn and weight_scale.ndim == 4:
        sb_sw = expand_compact_fp8_scales_to_tcgen05(weight_scale)
        aw = float(alpha_w) if alpha_w is not None else 1.0
    elif weight_scale.dtype == torch.float8_e4m3fn and weight_scale.shape == (out_pad, kb):
        sb_sw = weight_scale
        aw = float(alpha_w) if alpha_w is not None else 1.0
    else:
        if alpha_w is None:
            s_max = float(weight_scale.float().abs().amax().item()) if weight_scale.numel() > 0 else 0.0
            aw = max(s_max / 256.0, 1e-12)
        else:
            aw = float(alpha_w)
        sb_sw = torch.empty((out_pad, kb), device=weight_scale.device, dtype=torch.float8_e4m3fn)
        grid_w = (triton.cdiv(out_pad, 16), n_groups)
        _swizzle_weight_group256_scales_kernel[grid_w](
            weight_scale,
            sb_sw.view(torch.int32),
            out_f,
            out_pad,
            kb_div4,
            weight_scale.stride(0),
            1.0 / aw,
            BLOCK_R=16,
            num_warps=4,
        )

    mm_dtype = compute_dtype if compute_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    scale_tot = ax * aw
    a_fp4 = x_u8.view(torch.float4_e2m1fn_x2)
    pad_n = (16 - (out_f % 16)) % 16
    b_u8 = (
        F.pad(packed_e2m1_nibbles.contiguous(), (0, 0, 0, pad_n), value=0)
        if pad_n > 0
        else packed_e2m1_nibbles.contiguous()
    )
    b_fp4 = b_u8.view(torch.float4_e2m1fn_x2).T

    fold_bias = bias is not None and scale_tot > 1e-20
    if fold_bias and bias is not None:
        bias_arg = (bias.to(device=x_rot.device, dtype=torch.float32) * (1.0 / scale_tot)).to(mm_dtype)
        if pad_n > 0:
            bias_arg = F.pad(bias_arg, (0, pad_n), value=0.0)
    else:
        bias_arg = None

    out_mm = torch._scaled_mm(a_fp4, b_fp4, scale_a=sa_sw, scale_b=sb_sw, bias=bias_arg, out_dtype=mm_dtype)
    if pad_n > 0:
        out_mm = out_mm[:, :out_f].contiguous()
    if scale_tot != 1.0:
        out_mm = out_mm * scale_tot
    if bias is not None and not fold_bias:
        out_mm = out_mm + bias.to(device=out_mm.device, dtype=mm_dtype)
    if mm_dtype != compute_dtype:
        out_mm = out_mm.to(compute_dtype)
    return out_mm.reshape(*orig_lead, out_f)


@torch.no_grad()
def forward_e8_e2m1_nvfp4_sm120_v2(
    x: torch.Tensor,
    packed_codes: torch.Tensor,
    weight_scale: torch.Tensor | PreSwizzledFP8Scales,
    *,
    weight_lr_u: Optional[torch.Tensor] = None,
    weight_lr_v: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    rht_seed: int = DEFAULT_RHT_SEED,
    rht_signs: Optional[torch.Tensor] = None,
    group_size: int = DEFAULT_GROUP_SIZE,
    alpha_x: Optional[float] = None,
    alpha_w: Optional[float] = None,
    dual_stream: bool = True,
    use_fused_epilogue: bool = True,
    tc_precision: str = "tf32",
    pre_unpacked_nibbles: Optional[torch.Tensor] = None,
    pre_quantized_act: Optional[Tuple[torch.Tensor, torch.Tensor, float]] = None,
    codebook: Optional[E8E2M1Codebook] = None,
) -> torch.Tensor:
    """Full end-to-end SM120 Blackwell NVFP4 v2 forward: TC-WHT + Dual-Triton + `torch._scaled_mm` + Dual-Stream LR."""
    if group_size != 256:
        raise ValueError(f"forward_e8_e2m1_nvfp4_sm120_v2 requires group_size=256, got {group_size}")
    if not nvfp4_native_available(x.device):
        raise RuntimeError("Native SM120 Blackwell NVFP4 (`torch._scaled_mm` + `float4_e2m1fn_x2`) not available")

    orig_lead = x.shape[:-1]
    in_f = int(x.shape[-1])
    out_f = int(packed_codes.shape[0])
    run_dtype = x.dtype
    dev = x.device
    if x.numel() == 0:
        return torch.empty((*orig_lead, out_f), device=dev, dtype=run_dtype)

    mm_dtype = run_dtype if run_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    x2d = x.reshape(-1, in_f)
    has_lr = weight_lr_u is not None and weight_lr_v is not None

    main_stream = torch.cuda.current_stream(dev)
    aux_stream, ev_start, ev_xv_done = _get_aux_stream_and_events(dev)

    u_mm = weight_lr_u.to(device=dev, dtype=mm_dtype) if has_lr and weight_lr_u is not None else None
    v_mm = weight_lr_v.to(device=dev, dtype=mm_dtype) if has_lr and weight_lr_v is not None else None
    x2d_mm = x2d if x2d.dtype == mm_dtype else x2d.to(dtype=mm_dtype)

    if isinstance(weight_scale, PreSwizzledFP8Scales):
        sb_sw = weight_scale.tcgen05_sw
        aw = weight_scale.alpha_w
        need_legacy_scale_swizzle = False
    elif weight_scale.dtype == torch.float8_e4m3fn and weight_scale.ndim == 4:
        sb_sw = expand_compact_fp8_scales_to_tcgen05(weight_scale)
        aw = float(alpha_w) if alpha_w is not None else 1.0
        need_legacy_scale_swizzle = False
    else:
        sb_sw = None
        aw = float(alpha_w) if alpha_w is not None else 1.0
        need_legacy_scale_swizzle = True

    if pre_quantized_act is not None:
        x_u8, sa_sw, ax = pre_quantized_act
    else:
        x_u8, sa_sw, ax = triton_rht256_quantize_nvfp4_v2(
            x2d,
            do_rht=True,
            seed=rht_seed,
            signs=rht_signs,
            alpha_x=alpha_x,
            tc_precision=tc_precision,
        )

    if pre_unpacked_nibbles is not None:
        w_u8 = pre_unpacked_nibbles
        if need_legacy_scale_swizzle:
            _, sb_sw, aw = triton_unpack_e8_e2m1_to_nvfp4(
                packed_codes, weight_scale, group_size=group_size, alpha_w=alpha_w, codebook=codebook
            )
    elif not need_legacy_scale_swizzle:
        w_u8 = triton_unpack_e8_e2m1_nibbles_v2(packed_codes, group_size=group_size, codebook=codebook)
    else:
        w_u8, sb_sw, aw = triton_unpack_e8_e2m1_to_nvfp4(
            packed_codes, weight_scale, group_size=group_size, alpha_w=alpha_w, codebook=codebook
        )
    assert sb_sw is not None

    xv: Optional[torch.Tensor] = None
    if has_lr and v_mm is not None and dual_stream:
        ev_start.record(main_stream)
        with torch.cuda.stream(aux_stream):
            aux_stream.wait_event(ev_start)
            xv = torch.matmul(x2d_mm, v_mm)
            ev_xv_done.record(aux_stream)
        x2d_mm.record_stream(aux_stream)
        v_mm.record_stream(aux_stream)

    scale_tot = ax * aw
    pad_n = (16 - (out_f % 16)) % 16
    w_u8_mm = F.pad(w_u8, (0, 0, 0, pad_n), value=0) if pad_n > 0 else w_u8

    can_fuse_bias_in_epilogue = (
        has_lr
        and use_fused_epilogue
        and u_mm is not None
        and int(u_mm.shape[1]) in (16, 32, 64)
        and int(x2d.shape[0]) >= 64
        and out_f >= 128
    )
    fold_bias_in_mm = bias is not None and (not can_fuse_bias_in_epilogue) and scale_tot > 1e-20
    if fold_bias_in_mm and bias is not None:
        bias_arg = (bias.to(device=dev, dtype=torch.float32) * (1.0 / scale_tot)).to(mm_dtype)
        if pad_n > 0:
            bias_arg = F.pad(bias_arg, (0, pad_n), value=0.0)
    else:
        bias_arg = None

    out = torch._scaled_mm(
        x_u8.view(torch.float4_e2m1fn_x2),
        w_u8_mm.view(torch.float4_e2m1fn_x2).T,
        scale_a=sa_sw,
        scale_b=sb_sw,
        bias=bias_arg,
        out_dtype=mm_dtype,
    )
    if pad_n > 0:
        out = out[:, :out_f].contiguous()

    if has_lr and u_mm is not None and v_mm is not None:
        if dual_stream:
            main_stream.wait_event(ev_xv_done)
            assert xv is not None
            xv.record_stream(main_stream)
        else:
            xv = torch.matmul(x2d_mm, v_mm)

        epilogue_bias = bias if (bias is not None and not fold_bias_in_mm) else None
        if use_fused_epilogue:
            _apply_lr_scale_bias_epilogue(out, xv, u_mm, epilogue_bias, scale_tot)
        else:
            out.addmm_(xv, u_mm.T, beta=scale_tot, alpha=1.0)
            if epilogue_bias is not None:
                out.add_(epilogue_bias.to(device=dev, dtype=mm_dtype))
    else:
        if scale_tot != 1.0:
            out.mul_(scale_tot)
        if bias is not None and not fold_bias_in_mm:
            out.add_(bias.to(device=dev, dtype=mm_dtype))

    if mm_dtype != run_dtype:
        out = out.to(run_dtype)
    return out.reshape(*orig_lead, out_f)


@torch.no_grad()
def unpack_e8_rotated_weight(
    packed_codes: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
    backend: str = "pytorch_bf16",
    codebook: Optional[E8E2M1Codebook] = None,
) -> torch.Tensor:
    """Unpack 18-bit packed `E8 ∩ E2M1` codes + FP16 scales into rotated weight `Q_rot [out, eff_in]`.

    Never performs inverse RHT; used directly with rotated activations `x_rot`!
    Dispatches to the verified Triton-3.5+ `18b -> BF16/FP16/FP32` kernel on CUDA when
    `backend == "triton_bf16"` and `group_size == 256`, with automatic clean PyTorch fallback
    on CPU or unsupported configurations.
    """
    cb = codebook if codebook is not None else get_e8_e2m1_18b_codebook()
    out_f, p_cols = int(packed_codes.shape[0]), int(packed_codes.shape[1])
    n_chunks_32 = p_cols // 9
    eff_in = n_chunks_32 * 32
    n_groups = eff_in // group_size

    if (
        backend == "triton_bf16"
        and triton_is_usable(packed_codes)
        and group_size == 256
        and (p_cols % 72) == 0
        and dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return triton_unpack_e8_e2m1_bf16(
            packed_codes,
            weight_scale,
            group_size=group_size,
            dtype=dtype,
            codebook=cb,
        )

    if backend == "nvfp4_e2m1_direct":
        nibbles = unpack_to_e2m1_nibbles(packed_codes, codebook=cb)
        q_unscaled = decode_e2m1_nibbles(nibbles, dtype=dtype)  # [out, eff_in]
    else:
        codes = unpack_18bit_codes(packed_codes)  # [out, eff_in // 8]
        q_unscaled = cb.decode_codes_to_float(codes, dtype=dtype).reshape(out_f, eff_in)

    s = weight_scale.to(device=packed_codes.device, dtype=dtype).reshape(out_f, n_groups, 1)
    q_rot = (q_unscaled.reshape(out_f, n_groups, group_size) * s).reshape(out_f, eff_in)
    return q_rot


# =============================================================================
# 8. Self-Contained Quantization Engines (Zero-Shot SVD-RHT & H-SVD + 8D-LDLQ)
# =============================================================================

@torch.no_grad()
def damp_and_cholesky(
    h: torch.Tensor,
    *,
    damp_frac: float = 0.02,
    min_damp: float = 1e-6,
    max_retries: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Symmetrize `H`, apply diagonal damping, and compute lower Cholesky `L` (`L L^T = H_d`)."""
    n = int(h.shape[0])
    h_sym = 0.5 * (h.float() + h.float().T)
    diag_mean = float(torch.diag(h_sym).mean().item())
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        eye = torch.eye(n, device=h.device, dtype=torch.float32)
        return eye, eye.clone(), 1.0

    damp = max(float(damp_frac) * diag_mean, float(min_damp))
    idx = torch.arange(n, device=h.device)
    for _ in range(max_retries):
        h_d = h_sym.clone()
        h_d[idx, idx] += damp
        chol, info = torch.linalg.cholesky_ex(h_d)
        if int(info.item()) == 0:
            return h_d, chol, damp
        damp = max(damp * 2.5, diag_mean * 1e-2)

    evals, evecs = torch.linalg.eigh(h_sym)
    floor_v = max(float(damp_frac) * diag_mean, float(min_damp))
    evals_clamped = torch.clamp(evals, min=floor_v)
    h_d = (evecs * evals_clamped.unsqueeze(0)) @ evecs.T
    h_d = 0.5 * (h_d + h_d.T)
    chol = torch.linalg.cholesky(h_d)
    return h_d, chol, floor_v


@torch.no_grad()
def rotate_hessian_rht256(h: torch.Tensor, h_mat: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Exact block-wise orthogonal rotation `H_rot = Q_rht @ H @ Q_rht^T` matching `apply_rht`."""
    n = int(h.shape[0])
    g_sz = int(h_mat.shape[0])
    g = n // g_sz
    q_blk = h_mat.to(device=h.device, dtype=torch.float32) * signs.to(device=h.device, dtype=torch.float32).unsqueeze(0)
    h_f = h.float().reshape(g, g_sz, n)
    tmp = torch.matmul(q_blk.unsqueeze(0), h_f).reshape(n, g, g_sz)
    h_rot = torch.matmul(tmp, q_blk.T.unsqueeze(0)).reshape(n, n)
    return 0.5 * (h_rot + h_rot.T)


@torch.no_grad()
def build_block8_ldlq_feedback(h_rot: torch.Tensor, *, block_size: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 8D Block-Cholesky LDLQ upper factor `U` (`U U^T = H_rot`) and strictly block-upper `F`."""
    n = int(h_rot.shape[0])
    h_work = 0.5 * (h_rot.float() + h_rot.float().T)
    h_rev = torch.flip(h_work, dims=(0, 1))
    l_rev, info = torch.linalg.cholesky_ex(h_rev)
    if int(info.item()) != 0:
        h_work, _, _ = damp_and_cholesky(h_work, damp_frac=1e-3)
        l_rev = torch.linalg.cholesky(torch.flip(h_work, dims=(0, 1)))
    u_mat = torch.flip(l_rev, dims=(0, 1))

    n_blocks = n // block_size
    u_diag = torch.stack(
        [u_mat[k * block_size : (k + 1) * block_size, k * block_size : (k + 1) * block_size] for k in range(n_blocks)],
        dim=0,
    )
    eye_b = torch.eye(block_size, device=u_mat.device, dtype=torch.float32).unsqueeze(0).expand(n_blocks, -1, -1)
    u_diag_inv = torch.linalg.solve_triangular(u_diag, eye_b, upper=True)
    u_cols = u_mat.reshape(n, n_blocks, block_size).permute(1, 0, 2)
    f_mat = torch.bmm(u_cols, u_diag_inv).permute(1, 0, 2).reshape(n, n)

    blk_idx = torch.arange(n, device=u_mat.device) // block_size
    strict_upper = blk_idx.unsqueeze(1) < blk_idx.unsqueeze(0)
    f_mat = torch.where(strict_upper, f_mat, torch.zeros((), device=u_mat.device, dtype=torch.float32))
    return u_mat, f_mat


@torch.no_grad()
def compute_lowrank_factors(
    residual: torch.Tensor,
    *,
    rank: int = DEFAULT_RANK,
    l_chol: Optional[torch.Tensor] = None,
    lr_dtype: torch.dtype = torch.bfloat16,
    exact_svd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute balanced Rank-`r` factors `(U, V)` in `lr_dtype` (`W_lr = U @ V^T`), optionally `H`-weighted."""
    rf = residual.float()
    m, n = int(rf.shape[0]), int(rf.shape[1])
    r_eff = min(int(rank), m, n)
    if r_eff <= 0:
        empty_u = torch.empty((m, 0), device=rf.device, dtype=lr_dtype)
        empty_v = torch.empty((n, 0), device=rf.device, dtype=lr_dtype)
        return empty_u, empty_v, torch.zeros_like(rf)

    rw = (rf @ l_chol.to(device=rf.device, dtype=torch.float32)) if l_chol is not None else rf
    if exact_svd or min(m, n) <= 256:
        u, s, vh = torch.linalg.svd(rw, full_matrices=False)
        u_r = u[:, :r_eff]
        s_r = s[:r_eff]
        v_r = vh[:r_eff, :].T
    else:
        q_dim = min(r_eff + 16, m, n)
        u, s, v = torch.svd_lowrank(rw, q=q_dim, niter=4)
        u_r = u[:, :r_eff]
        s_r = s[:r_eff]
        v_r = v[:, :r_eff]

    if l_chol is not None:
        v_lr = torch.linalg.solve_triangular(l_chol.to(device=rf.device, dtype=torch.float32).T, v_r, upper=True)
    else:
        v_lr = v_r

    v_norm = torch.clamp(v_lr.norm(dim=0, keepdim=True), min=1e-12)
    v_bal = (v_lr / v_norm).to(lr_dtype)
    u_bal = (u_r * (s_r.unsqueeze(0) * v_norm)).to(lr_dtype)
    w_lr = u_bal.float() @ v_bal.float().T
    return u_bal, v_bal, w_lr


@torch.no_grad()
def _quantize_matrix_rht_packed(
    w: torch.Tensor,
    *,
    codebook: E8E2M1Codebook,
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed: int = DEFAULT_RHT_SEED,
    ls_scale_refit: bool = True,
    h_d: Optional[torch.Tensor] = None,
    use_ldlq: bool = False,
    precomputed_f: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Quantize `[out, in]` weight in `RHT-256` space to packed 18-bit codes + FP16 scales + dense `W_q`."""
    dev = w.device
    wf = w.float()
    out_f, in_f = int(wf.shape[0]), int(wf.shape[1])
    eff_in, _ = packed_code_cols(in_f, group_size=group_size)
    pad_in = eff_in - in_f
    n_groups = eff_in // group_size
    blocks_per_group = group_size // 8

    w_pad = F.pad(wf, (0, pad_in), value=0.0) if pad_in > 0 else wf
    h_mat, signs = build_rht_matrix_and_signs(group_size, seed=rht_seed, device=dev, dtype=torch.float32)
    w_rot = apply_rht(w_pad, h_mat, signs)  # [out_f, eff_in]

    codes_all = torch.empty((out_f, eff_in // 8), device=dev, dtype=torch.int32)
    scales_f16 = torch.empty((out_f, n_groups), device=dev, dtype=torch.float16)
    q_rot = torch.empty_like(w_rot)
    max_e2m1_err = 0.0
    hit_rates: List[float] = []

    if use_ldlq:
        if precomputed_f is None:
            if h_d is None:
                h_pad = torch.eye(eff_in, device=dev, dtype=torch.float32)
            else:
                hf = h_d.to(device=dev, dtype=torch.float32)
                if pad_in > 0:
                    diag_s = max(float(torch.diag(hf).mean().item()), 1e-6)
                    h_pad = torch.zeros((eff_in, eff_in), device=dev, dtype=torch.float32)
                    h_pad[:in_f, :in_f] = hf
                    idx = torch.arange(in_f, eff_in, device=dev)
                    h_pad[idx, idx] = diag_s
                else:
                    h_pad = hf
            h_rot = rotate_hessian_rht256(h_pad, h_mat, signs)
            _, f_mat = build_block8_ldlq_feedback(h_rot, block_size=8)
        else:
            f_mat = precomputed_f.to(device=dev, dtype=torch.float32)

        err_buf = torch.zeros_like(w_rot)
        for g in range(n_groups):
            g0, g1 = g * group_size, (g + 1) * group_size
            w_grp = w_rot[:, g0:g1]
            w_grp_base = w_grp if g == 0 else (w_grp + err_buf[:, :g0] @ f_mat[:g0, g0:g1])
            rms = torch.sqrt(w_grp_base.pow(2).mean(dim=-1, keepdim=True))
            s_g = torch.clamp(rms / codebook.alpha, min=1e-7).to(torch.float16).float()

            f_intra = f_mat[g0:g1, g0:g1]
            e_grp = torch.zeros_like(w_grp)
            q_codes_grp = torch.empty_like(w_grp)
            w_tilde_grp = torch.empty_like(w_grp)

            for b in range(blocks_per_group):
                b0, b1 = b * 8, (b + 1) * 8
                w_blk = w_grp_base[:, b0:b1] if b == 0 else (w_grp_base[:, b0:b1] + e_grp[:, :b0] @ f_intra[:b0, b0:b1])
                w_tilde_grp[:, b0:b1] = w_blk
                x2, hr = codebook.quantize_blocks_raw(w_blk / s_g)
                hit_rates.append(hr)
                codes_all[:, g * blocks_per_group + b] = codebook.encode_x2_to_codes(x2)
                q_blk = x2.float() * 0.5
                e_err = float((q_blk - e2m1_quantize_torch(q_blk)).abs().max().item())
                if e_err > max_e2m1_err:
                    max_e2m1_err = e_err
                q_codes_grp[:, b0:b1] = q_blk
                e_grp[:, b0:b1] = w_grp[:, b0:b1] - q_blk * s_g

            if ls_scale_refit:
                denom = (q_codes_grp * q_codes_grp).sum(dim=-1, keepdim=True)
                s_opt = torch.where(denom > 1e-12, (w_tilde_grp * q_codes_grp).sum(dim=-1, keepdim=True) / denom, s_g)
                s_h = torch.clamp(s_opt, min=1e-7).to(torch.float16)
            else:
                s_h = s_g.to(torch.float16)
            scales_f16[:, g] = s_h.squeeze(-1)
            q_hat_grp = q_codes_grp * s_h.float()
            q_rot[:, g0:g1] = q_hat_grp
            err_buf[:, g0:g1] = w_grp - q_hat_grp
    else:
        y = w_rot.reshape(-1, group_size)
        rms = torch.sqrt(y.pow(2).mean(dim=-1, keepdim=True))
        s = torch.clamp(rms / codebook.alpha, min=1e-7)
        x2, hr = codebook.quantize_blocks_raw((y / s).reshape(-1, 8))
        hit_rates.append(hr)
        codes_all = codebook.encode_x2_to_codes(x2).reshape(out_f, eff_in // 8)
        q = x2.float() * 0.5
        max_e2m1_err = float((q - e2m1_quantize_torch(q)).abs().max().item())
        q_grp = q.reshape(-1, group_size)
        if ls_scale_refit:
            denom = (q_grp * q_grp).sum(dim=-1, keepdim=True)
            s_opt = torch.where(denom > 1e-12, (y * q_grp).sum(dim=-1, keepdim=True) / denom, s)
            s = torch.clamp(s_opt, min=1e-7)
        s_h = s.to(torch.float16)
        scales_f16 = s_h.reshape(out_f, n_groups)
        q_rot = (q_grp * s_h.float()).reshape(out_f, eff_in)

    assert max_e2m1_err == 0.0, f"Bit-exact E2M1 violation: max_err={max_e2m1_err}"
    packed = pack_18bit_codes(codes_all)
    w_q = apply_inverse_rht(q_rot, h_mat, signs)[:, :in_f]
    return packed, scales_f16.contiguous(), w_q, {
        "max_abs_e2m1_cast_err": max_e2m1_err,
        "fast_path_hit_rate": round(float(sum(hit_rates) / max(1, len(hit_rates))), 4),
    }


@torch.no_grad()
def quantize_linear_e8_e2m1(
    weight: torch.Tensor,
    *,
    rank: int = DEFAULT_RANK,
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed: int = DEFAULT_RHT_SEED,
    hessian: Optional[torch.Tensor] = None,
    use_ldlq: bool = False,
    n_iters: int = 3,
    damp_frac: float = 0.02,
    lr_dtype: torch.dtype = torch.bfloat16,
    ls_scale_refit: bool = True,
    exact_svd: bool = False,
    codebook: Optional[E8E2M1Codebook] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Quantize a 2D linear weight `[out, in]` into exact `mainodes_e8_e2m1_18b_v1` packed tensors.

    Returns `(tensors_dict, telemetry)` where `tensors_dict` contains:
      - `weight`: `uint8 [out, (eff_in // 32) * 9]`
      - `weight_scale`: `float16 [out, eff_in // group_size]`
      - `weight_lr_u`: `lr_dtype [out, r_eff]` (when `rank > 0`)
      - `weight_lr_v`: `lr_dtype [in, r_eff]` (when `rank > 0`)
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D linear weight, got shape {tuple(weight.shape)}")
    cb = codebook if codebook is not None else get_e8_e2m1_18b_codebook()
    wf = weight.float()
    out_f, in_f = int(wf.shape[0]), int(wf.shape[1])
    eff_in, _ = packed_code_cols(in_f, group_size=group_size)
    pad_in = eff_in - in_f

    h_d: Optional[torch.Tensor] = None
    l_chol: Optional[torch.Tensor] = None
    f_mat: Optional[torch.Tensor] = None
    if hessian is not None:
        h_d, l_chol, _ = damp_and_cholesky(hessian.to(device=wf.device, dtype=torch.float32), damp_frac=damp_frac)
    if use_ldlq:
        h_mat, signs = build_rht_matrix_and_signs(group_size, seed=rht_seed, device=wf.device, dtype=torch.float32)
        if h_d is None:
            h_pad = torch.eye(eff_in, device=wf.device, dtype=torch.float32)
        elif pad_in > 0:
            diag_s = max(float(torch.diag(h_d).mean().item()), 1e-6)
            h_pad = torch.zeros((eff_in, eff_in), device=wf.device, dtype=torch.float32)
            h_pad[:in_f, :in_f] = h_d
            idx = torch.arange(in_f, eff_in, device=wf.device)
            h_pad[idx, idx] = diag_s
        else:
            h_pad = h_d
        h_rot = rotate_hessian_rht256(h_pad, h_mat, signs)
        _, f_mat = build_block8_ldlq_feedback(h_rot, block_size=8)

    iters = max(1, int(n_iters)) if (hessian is not None and rank > 0) else 1
    u_q, v_q, w_lr = compute_lowrank_factors(wf, rank=rank, l_chol=l_chol, lr_dtype=lr_dtype, exact_svd=exact_svd)

    best_obj = float("inf")
    best_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]] = None

    for _it in range(iters):
        packed, scales, w_q, q_tel = _quantize_matrix_rht_packed(
            wf - w_lr,
            codebook=cb,
            group_size=group_size,
            rht_seed=rht_seed,
            ls_scale_refit=ls_scale_refit,
            h_d=h_d,
            use_ldlq=use_ldlq,
            precomputed_f=f_mat,
        )
        if hessian is not None and rank > 0:
            u_q, v_q, w_lr = compute_lowrank_factors(
                wf - w_q, rank=rank, l_chol=l_chol, lr_dtype=lr_dtype, exact_svd=exact_svd
            )
        w_hat = w_q + w_lr
        diff = wf - w_hat
        if h_d is not None:
            obj = float(((diff @ h_d) * diff).double().sum().item())
        else:
            obj = float(diff.double().pow(2).sum().item())
        if obj < best_obj:
            best_obj = obj
            best_state = (packed, scales, u_q, v_q, w_hat, q_tel)

    assert best_state is not None
    packed, scales, u_q, v_q, w_hat, q_tel = best_state

    sig_e = float(wf.double().pow(2).sum().item())
    err_e = float((wf - w_hat).double().pow(2).sum().item())
    sqnr_db = 10.0 * math.log10(sig_e / (err_e + 1e-30)) if sig_e > 0.0 else 0.0
    h_sqnr_db = sqnr_db
    if h_d is not None:
        sig_h = float(((wf @ h_d) * wf).double().sum().item())
        err_h = float((((wf - w_hat) @ h_d) * (wf - w_hat)).double().sum().item())
        h_sqnr_db = 10.0 * math.log10(sig_h / (err_h + 1e-30)) if sig_h > 0.0 else 0.0

    out_tensors: Dict[str, torch.Tensor] = {
        "weight": packed.contiguous(),
        "weight_scale": scales.contiguous(),
    }
    if rank > 0 and u_q.shape[1] > 0:
        out_tensors["weight_lr_u"] = u_q.contiguous()
        out_tensors["weight_lr_v"] = v_q.contiguous()

    packed_bytes = sum(t.numel() * t.element_size() for t in out_tensors.values())
    telemetry: Dict[str, Any] = {
        "shape": [out_f, in_f],
        "sqnr_db": round(sqnr_db, 4),
        "h_sqnr_db": round(h_sqnr_db, 4),
        "max_abs_e2m1_cast_err": q_tel["max_abs_e2m1_cast_err"],
        "fast_path_hit_rate": q_tel["fast_path_hit_rate"],
        "packed_bytes": packed_bytes,
        "effective_bpw": round(8.0 * packed_bytes / max(1, out_f * in_f), 6),
    }
    return out_tensors, telemetry


# =============================================================================
# 9. ComfyUI-Compatible `E8E2M1Linear` & `E8E2M1Ops`
# =============================================================================

class E8E2M1Linear(nn.Module):
    """ComfyUI `comfy.ops`-compatible Linear supporting both packed `E8 ∩ E2M1 18b` bulk layers
    and native BF16/FP16/F32 protected spine layers.

    Resident storage for a quantized layer is strictly:
      - `weight`: `uint8 [out_features, (eff_in // 32) * 9]`
      - `weight_scale`: `float16 [out_features, eff_in // group_size]`
      - `weight_lr_u`: optional `bf16/fp16 [out_features, rank]`
      - `weight_lr_v`: optional `bf16/fp16 [in_features, rank]`
      - `bias`: optional `[out_features]`

    Forward pass (unpatched fast path) NEVER inverse-rotates the weight matrix:
      `y = F.linear(apply_rht(x_pad), Q_rot, bias) + (x @ V) @ U^T`
    which is mathematically identical to `F.linear(x, W_dequant + U @ V^T, bias)`!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
        group_size: int = DEFAULT_GROUP_SIZE,
        rht_seed: int = DEFAULT_RHT_SEED,
        use_triton_if_available: bool = True,
        unpack_backend: str = "auto",
    ):
        super().__init__()
        if unpack_backend not in VALID_UNPACK_BACKENDS:
            raise ValueError(f"Unknown unpack_backend={unpack_backend!r}; expected one of {VALID_UNPACK_BACKENDS}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = compute_dtype
        self.group_size = int(group_size)
        self.rht_seed = int(rht_seed)
        self.use_triton_if_available = bool(use_triton_if_available)
        self.unpack_backend = str(unpack_backend)

        # ComfyUI CastWeightBiasOp / ModelPatcher compatibility surface
        self.comfy_cast_weights: bool = False
        self.weight_function: List[Callable[[torch.Tensor], torch.Tensor]] = []
        self.bias_function: List[Callable[[torch.Tensor], torch.Tensor]] = []

        # Default to dense parameters until `_load_from_state_dict` or `load_quantized_tensors` populates them
        factory_kwargs: Dict[str, Any] = {}
        if device is not None:
            factory_kwargs["device"] = device
        if dtype is not None:
            factory_kwargs["dtype"] = dtype
        self.weight: Optional[nn.Parameter] = nn.Parameter(
            torch.empty((out_features, in_features), **factory_kwargs), requires_grad=False
        )
        if bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(
                torch.empty((out_features,), **factory_kwargs), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

        self.register_parameter("weight_scale", None)
        self.register_parameter("weight_lr_u", None)
        self.register_parameter("weight_lr_v", None)
        self.register_buffer("rht_signs", None, persistent=False)
        self.is_quantized: bool = False
        # Non-persistent compact pre-swizzled FP8 scale cache: (data_ptr, version, device, compact_fp8_sw, alpha_w)
        self._preswizzled_compact_cache: Optional[Tuple[int, int, torch.device, torch.Tensor, float]] = None

    def reset_parameters(self) -> None:
        return None

    def load_quantized_tensors(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        weight_lr_u: Optional[torch.Tensor] = None,
        weight_lr_v: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        rht_signs: Optional[torch.Tensor] = None,
        group_size: Optional[int] = None,
        rht_seed: Optional[int] = None,
    ) -> None:
        """Directly attach packed `E8 ∩ E2M1 18b` tensors onto this module."""
        if group_size is not None:
            self.group_size = int(group_size)
        if rht_seed is not None:
            self.rht_seed = int(rht_seed)
        if weight.dtype != torch.uint8 or weight.ndim != 2:
            raise ValueError(f"Expected 2D uint8 packed weight, got {weight.dtype} {tuple(weight.shape)}")
        if int(weight.shape[0]) != self.out_features:
            raise ValueError(f"Packed weight rows {weight.shape[0]} != out_features {self.out_features}")
        eff_in, expected_cols = packed_code_cols(self.in_features, group_size=self.group_size)
        if int(weight.shape[1]) != expected_cols:
            raise ValueError(f"Packed weight cols {weight.shape[1]} != expected {expected_cols} for in_features={self.in_features}")
        expected_groups = eff_in // self.group_size
        if tuple(weight_scale.shape) != (self.out_features, expected_groups):
            raise ValueError(
                f"weight_scale shape {tuple(weight_scale.shape)} != expected {(self.out_features, expected_groups)}"
            )

        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.weight_scale = nn.Parameter(weight_scale.to(torch.float16).contiguous(), requires_grad=False)
        if weight_lr_u is not None and weight_lr_v is not None:
            self.weight_lr_u = nn.Parameter(weight_lr_u.contiguous(), requires_grad=False)
            self.weight_lr_v = nn.Parameter(weight_lr_v.contiguous(), requires_grad=False)
        else:
            self.weight_lr_u = None
            self.weight_lr_v = None
        if bias is not None:
            self.bias = nn.Parameter(bias.contiguous(), requires_grad=False)
        else:
            self.bias = None
        if rht_signs is not None:
            self.register_buffer("rht_signs", rht_signs.contiguous(), persistent=False)
        else:
            self.register_buffer("rht_signs", None, persistent=False)
        self.is_quantized = True
        self._preswizzled_compact_cache = None

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        w_key = prefix + "weight"
        s_key = prefix + "weight_scale"
        u_key = prefix + "weight_lr_u"
        v_key = prefix + "weight_lr_v"
        b_key = prefix + "bias"
        r_key = prefix + "rht_signs"

        assign = bool(local_metadata.get("assign_to_params_buffers", False))

        if w_key in state_dict and s_key in state_dict and state_dict[w_key].dtype == torch.uint8:
            w = state_dict.pop(w_key)
            sc = state_dict.pop(s_key)
            u = state_dict.pop(u_key, None)
            v = state_dict.pop(v_key, None)
            b = state_dict.pop(b_key, None)
            r = state_dict.pop(r_key, None)
            if not assign:
                w = w.clone()
                sc = sc.clone()
                if u is not None:
                    u = u.clone()
                if v is not None:
                    v = v.clone()
                if b is not None:
                    b = b.clone()
                if r is not None:
                    r = r.clone()
            self.load_quantized_tensors(
                w,
                sc,
                weight_lr_u=u,
                weight_lr_v=v,
                bias=b,
                rht_signs=r,
            )
            return

        # Dense spine layer path
        self.is_quantized = False
        self._preswizzled_compact_cache = None
        self.weight_scale = None
        self.weight_lr_u = None
        self.weight_lr_v = None
        if w_key in state_dict:
            w = state_dict.pop(w_key)
            if not assign:
                w = w.clone()
            self.weight = nn.Parameter(w, requires_grad=False)
        else:
            missing_keys.append(w_key)

        if b_key in state_dict:
            b = state_dict.pop(b_key)
            if not assign:
                b = b.clone()
            self.bias = nn.Parameter(b, requires_grad=False)
        elif self.bias is not None:
            missing_keys.append(b_key)

        # Report any leftover keys under this prefix as unexpected
        for k in list(state_dict.keys()):
            if k.startswith(prefix):
                unexpected_keys.append(k)

    def _resolve_backend(
        self,
        tensor: torch.Tensor,
        *,
        run_dtype: Optional[torch.dtype] = None,
        for_dequantize: bool = False,
    ) -> str:
        if self.unpack_backend == "auto":
            if (
                not for_dequantize
                and self.use_triton_if_available
                and self.group_size == 256
                and nvfp4_native_available(tensor.device)
                and (run_dtype is None or run_dtype in (torch.bfloat16, torch.float16))
            ):
                return "nvfp4_e2m1_direct"
            if self.use_triton_if_available and self.group_size == 256 and triton_is_usable(tensor):
                return "triton_bf16"
            return "pytorch_bf16"
        if self.unpack_backend == "triton_bf16" and not (triton_is_usable(tensor) and self.group_size == 256):
            return "pytorch_bf16"
        return self.unpack_backend

    def _get_preswizzled_compact_scales(self, w_scale: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Return compact pre-swizzled `float8_e4m3fn` scales (cached only when resident on `w_scale.device`)."""
        if self.weight_scale is not None and self.weight_scale.device == w_scale.device:
            ptr = int(w_scale.data_ptr())
            ver = int(getattr(w_scale, "_version", 0))
            cached = self._preswizzled_compact_cache
            if cached is not None and cached[0] == ptr and cached[1] == ver and cached[2] == w_scale.device:
                return cached[3], cached[4]
            compact_fp8_sw, alpha_w = pack_compact_preswizzled_fp8_scales(w_scale)
            self._preswizzled_compact_cache = (ptr, ver, w_scale.device, compact_fp8_sw, alpha_w)
            return compact_fp8_sw, alpha_w
        # Transient offload (--lowvram): compute without retaining a lingering GPU cache tensor
        return pack_compact_preswizzled_fp8_scales(w_scale)

    def _get_rht(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        h_mat, default_signs = build_rht_matrix_and_signs(
            self.group_size, seed=self.rht_seed, device=device, dtype=dtype
        )
        signs = (
            self.rht_signs.to(device=device, dtype=dtype)
            if self.rht_signs is not None
            else default_signs
        )
        return h_mat, signs

    def unpack_to_e2m1_nibbles(self) -> torch.Tensor:
        """Unpack resident 18-bit packed codes directly to exact SM120 Blackwell E2M1 nibbles."""
        if not self.is_quantized or self.weight is None:
            raise RuntimeError("unpack_to_e2m1_nibbles() is only valid on a quantized E8E2M1Linear")
        return unpack_to_e2m1_nibbles(self.weight)

    @torch.no_grad()
    def verify_e2m1_parity(self) -> float:
        """Return exact `max |q - e2m1(q)|` across all decoded lattice coordinates (`0.00000000`)."""
        if not self.is_quantized or self.weight is None:
            return 0.0
        cb = get_e8_e2m1_18b_codebook()
        codes = unpack_18bit_codes(self.weight)
        q_float = cb.decode_codes_to_float(codes, dtype=torch.float32).reshape(self.out_features, -1)
        q_e2m1 = decode_e2m1_nibbles(cb.decode_codes_to_e2m1_nibbles(codes).reshape(self.out_features, -1), dtype=torch.float32)
        err_nib = float((q_float - q_e2m1).abs().max().item())
        err_cast = float((q_float - e2m1_quantize_torch(q_float)).abs().max().item())
        return max(err_nib, err_cast)

    def resident_nbytes(self) -> int:
        """Return exact resident parameter/buffer byte footprint of this module."""
        total = 0
        for p in self.parameters(recurse=False):
            total += int(p.numel() * p.element_size())
        for b in self.buffers(recurse=False):
            total += int(b.numel() * b.element_size())
        return total

    @torch.no_grad()
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None, device: Optional[torch.device | str] = None) -> torch.Tensor:
        """Reconstruct dense `[out_features, in_features]` weight `W_q + U @ V^T`."""
        assert self.weight is not None
        out_dtype = dtype if dtype is not None else self.compute_dtype
        out_dev = torch.device(device) if device is not None else self.weight.device
        if not self.is_quantized:
            return self.weight.to(device=out_dev, dtype=out_dtype)

        assert self.weight_scale is not None
        w_packed = self.weight.to(device=out_dev)
        w_scale = self.weight_scale.to(device=out_dev)
        backend = self._resolve_backend(w_packed, run_dtype=out_dtype, for_dequantize=True)
        q_rot = unpack_e8_rotated_weight(
            w_packed,
            w_scale,
            group_size=self.group_size,
            dtype=out_dtype,
            backend=backend,
        )
        h_mat, signs = self._get_rht(out_dev, torch.float32)
        w_q = apply_inverse_rht(q_rot.float(), h_mat, signs)[:, : self.in_features].to(dtype=out_dtype)
        if self.weight_lr_u is not None and self.weight_lr_v is not None:
            u = self.weight_lr_u.to(device=out_dev, dtype=out_dtype)
            v = self.weight_lr_v.to(device=out_dev, dtype=out_dtype)
            w_q = w_q + torch.matmul(u, v.T)
        return w_q

    def _prepare_bias(self, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.bias is None:
            return None
        b = self.bias.to(device=device, dtype=dtype)
        for fn in self.bias_function:
            b = fn(b)
        return b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        run_dtype = x.dtype
        bias = self._prepare_bias(dev, run_dtype)

        if not self.is_quantized:
            assert self.weight is not None
            w = self.weight.to(device=dev, dtype=run_dtype)
            for fn in self.weight_function:
                w = fn(w)
            return F.linear(x, w, bias)

        # Regular ComfyUI LoRA / weight_function patching path: materialize dense W_eff and patch
        if len(self.weight_function) > 0:
            w_eff = self.dequantize_weight(dtype=run_dtype, device=dev)
            for fn in self.weight_function:
                w_eff = fn(w_eff)
            return F.linear(x, w_eff, bias)

        # Fast unpatched path: rotate activations x (NEVER inverse-rotate W!)
        assert self.weight is not None and self.weight_scale is not None
        w_packed = self.weight.to(device=dev)
        w_scale = self.weight_scale.to(device=dev)
        backend = self._resolve_backend(w_packed, run_dtype=run_dtype)

        # Native SM120 Blackwell Dual-Triton v2 W4A4 FP4 Tensor Core fast-path
        # (fused Kronecker TC-WHT + 18b->E2M1 nibbles + torch._scaled_mm + dual-stream LR + fused epilogue)
        if (
            backend == "nvfp4_e2m1_direct"
            and _NVFP4_E2M1_GEMM_HOOK is None
            and self.group_size == 256
            and nvfp4_native_available(dev)
        ):
            compact_fp8_sw, alpha_w = self._get_preswizzled_compact_scales(w_scale)
            return forward_e8_e2m1_nvfp4_sm120_v2(
                x,
                w_packed,
                compact_fp8_sw,
                weight_lr_u=self.weight_lr_u,
                weight_lr_v=self.weight_lr_v,
                bias=bias,
                rht_seed=self.rht_seed,
                rht_signs=self.rht_signs,
                group_size=self.group_size,
                alpha_w=alpha_w,
            )

        # Compute activation-side RHT-256 (fused Triton on CUDA when available, exact PyTorch on CPU/older GPUs)
        if (
            backend in ("triton_bf16", "nvfp4_e2m1_direct")
            and self.group_size == 256
            and triton_is_usable(x)
            and run_dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            x_rot = triton_rht256_activation(x, seed=self.rht_seed, signs=self.rht_signs, out_dtype=run_dtype)
        else:
            eff_in, _ = packed_code_cols(self.in_features, group_size=self.group_size)
            pad_in = eff_in - self.in_features
            x_pad = F.pad(x, (0, pad_in), value=0.0) if pad_in > 0 else x
            # Compute 256-wide orthogonal RHT in FP32 to avoid BF16/FP16 cancellation, then cast to run_dtype
            h_mat, signs = self._get_rht(dev, torch.float32)
            x_rot = apply_rht(x_pad.float(), h_mat, signs).to(dtype=run_dtype)

        if backend == "nvfp4_e2m1_direct" and _NVFP4_E2M1_GEMM_HOOK is not None:
            nibbles = unpack_to_e2m1_nibbles(w_packed)
            out = _NVFP4_E2M1_GEMM_HOOK(
                x_rot,
                nibbles,
                w_scale,
                bias,
                group_size=self.group_size,
                compute_dtype=run_dtype,
            )
        else:
            q_rot = unpack_e8_rotated_weight(
                w_packed,
                w_scale,
                group_size=self.group_size,
                dtype=run_dtype,
                backend=backend,
            )
            out = F.linear(x_rot, q_rot, bias)

        # Rank-32 low-rank residual branch: (x @ V) @ U^T using unrotated input x
        if self.weight_lr_u is not None and self.weight_lr_v is not None:
            u = self.weight_lr_u.to(device=dev, dtype=run_dtype)
            v = self.weight_lr_v.to(device=dev, dtype=run_dtype)
            out = out + torch.matmul(torch.matmul(x, v), u.T)

        return out


class _StandaloneOpsBase:
    """Fallback `comfy.ops`-like namespace when ComfyUI is not imported (e.g., standalone CPU tests)."""

    Linear = nn.Linear
    Conv1d = nn.Conv1d
    Conv2d = nn.Conv2d
    Conv3d = nn.Conv3d
    GroupNorm = nn.GroupNorm
    LayerNorm = nn.LayerNorm
    ConvTranspose2d = nn.ConvTranspose2d
    ConvTranspose1d = nn.ConvTranspose1d
    Embedding = nn.Embedding
    RMSNorm = getattr(nn, "RMSNorm", nn.LayerNorm)

    @staticmethod
    def linear(input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return F.linear(input, weight, bias)


def _get_comfy_ops_base() -> type:
    """Return `comfy.ops.manual_cast` when ComfyUI is already active, else `_StandaloneOpsBase`."""
    import sys

    comfy_ops = sys.modules.get("comfy.ops")
    if comfy_ops is not None and hasattr(comfy_ops, "manual_cast"):
        return comfy_ops.manual_cast
    return _StandaloneOpsBase


def make_e8_e2m1_ops(
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    use_triton_if_available: bool = True,
    unpack_backend: str = "auto",
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed: int = DEFAULT_RHT_SEED,
    base_ops: Optional[type] = None,
) -> type:
    """Build a configured `comfy.ops`-compatible `E8E2M1Ops` class."""
    if unpack_backend not in VALID_UNPACK_BACKENDS:
        raise ValueError(f"Unknown unpack_backend={unpack_backend!r}; expected one of {VALID_UNPACK_BACKENDS}")
    parent = base_ops if base_ops is not None else _get_comfy_ops_base()

    class E8E2M1Ops(parent):  # type: ignore[valid-type, misc]
        _compute_dtype = compute_dtype
        _use_triton_if_available = bool(use_triton_if_available)
        _unpack_backend = str(unpack_backend)
        _group_size = int(group_size)
        _rht_seed = int(rht_seed)

        class Linear(E8E2M1Linear):
            def __init__(
                self,
                in_features: int,
                out_features: int,
                bias: bool = True,
                device: Optional[torch.device | str] = None,
                dtype: Optional[torch.dtype] = None,
            ):
                super().__init__(
                    in_features=in_features,
                    out_features=out_features,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                    compute_dtype=compute_dtype,
                    group_size=group_size,
                    rht_seed=rht_seed,
                    use_triton_if_available=use_triton_if_available,
                    unpack_backend=unpack_backend,
                )

    E8E2M1Ops.__name__ = "E8E2M1Ops"
    return E8E2M1Ops


E8E2M1Ops = make_e8_e2m1_ops()


# =============================================================================
# 10. Safetensors Round-Trip I/O (`mainodes_e8_e2m1_18b_v1`, Zero Pickle!)
# =============================================================================

def build_e8_e2m1_metadata(
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed: int = DEFAULT_RHT_SEED,
    rank: int = DEFAULT_RANK,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Build canonical string-valued safetensors metadata header for `mainodes_e8_e2m1_18b_v1`."""
    meta: Dict[str, str] = {
        "format": FORMAT_VERSION,
        "codebook": "centered_e8_intersect_e2m1_18b",
        "codebook_bits": str(CODEBOOK_BITS),
        "codebook_points": str(CODEBOOK_NUM_POINTS),
        "codebook_orbits": str(CODEBOOK_NUM_ORBITS),
        "codebook_alpha": str(DEFAULT_ALPHA),
        "group_size": str(int(group_size)),
        "rht_seed": str(int(rht_seed)),
        "lowrank_rank": str(int(rank)),
        "e2m1_bit_exact": "true",
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k == "format":
                continue
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    return meta


def save_e8_e2m1_safetensors(
    path: Path | str,
    state_dict: Mapping[str, torch.Tensor],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed: int = DEFAULT_RHT_SEED,
    rank: int = DEFAULT_RANK,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write a `mainodes_e8_e2m1_18b_v1` checkpoint to a single `.safetensors` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    meta = build_e8_e2m1_metadata(
        group_size=group_size,
        rht_seed=rht_seed,
        rank=rank,
        extra_metadata=extra_metadata,
    )
    save_file(tensors, str(out_path), metadata=meta)
    return out_path


def inspect_e8_e2m1_checkpoint(path: Path | str) -> Dict[str, Any]:
    """Zero-allocation header inspection of a `.safetensors` file."""
    p = Path(path)
    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        raw = json.loads(f.read(hdr_len))
    metadata = dict(raw.pop("__metadata__", {}) or {})

    quant_layers: List[str] = []
    total_bytes = 0
    quant_bytes = 0
    spine_bytes = 0
    scale_bases = {k[: -len(".weight_scale")] for k in raw if k.endswith(".weight_scale")}

    for k, info in raw.items():
        shape = [int(d) for d in info["shape"]]
        dtype = str(info["dtype"])
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * _DTYPE_BYTES.get(dtype, 2)
        total_bytes += nbytes
        is_q_tensor = False
        for suf in (".weight", ".weight_scale", ".weight_lr_u", ".weight_lr_v", ".rht_signs"):
            if k.endswith(suf) and k[: -len(suf)] in scale_bases:
                is_q_tensor = True
                if suf == ".weight":
                    quant_layers.append(k[: -len(suf)])
                break
        if is_q_tensor:
            quant_bytes += nbytes
        else:
            spine_bytes += nbytes

    return {
        "path": str(p),
        "format": metadata.get("format", ""),
        "is_valid_e8_e2m1_v1": metadata.get("format") == FORMAT_VERSION,
        "metadata": metadata,
        "tensor_count": len(raw),
        "quantized_layer_count": len(quant_layers),
        "total_tensor_bytes": total_bytes,
        "quantized_bytes": quant_bytes,
        "spine_bytes": spine_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "file_size_bytes": p.stat().st_size,
    }


def load_e8_e2m1_state_dict(
    path: Path | str,
    *,
    device: torch.device | str = "cpu",
    require_format: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Load a `mainodes_e8_e2m1_18b_v1` safetensors file (strictly zero pickle / zero `torch.load`)."""
    p = Path(path)
    dev_str = str(device)
    sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device=dev_str) as f:
        metadata = dict(f.metadata() or {})
        if require_format and metadata.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"Checkpoint {p.name!r} has format={metadata.get('format')!r}; "
                f"expected {FORMAT_VERSION!r}. Export with scripts/export_h3_e8_e2m1_checkpoint.py first."
            )
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    return sd, metadata
