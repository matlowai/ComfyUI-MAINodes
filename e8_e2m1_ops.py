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
  4. Pluggable backend seam on `E8E2M1Linear`:
       - `unpack_backend in ("auto", "pytorch_bf16", "triton_bf16", "nvfp4_e2m1_direct")`
       - Includes `unpack_to_e2m1_nibbles(...)` producing exact SM120 2-nibbles/byte FP4
         tensors (`0.00000000` cast error) ready for future SM120 W4A4 Tensor Core kernels.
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
) -> torch.Tensor:
    """Unpack 18-bit packed `uint8 [out, n_chunks_32 * 9]` directly into exact SM120 Blackwell
    2-nibbles/byte FP4 `E2M1` `uint8 [out, eff_in // 2]` (`max |E2M1 cast err| == 0.00000000`).
    """
    cb = codebook if codebook is not None else get_e8_e2m1_18b_codebook()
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
# 7. Optional Guarded Triton Fused Unpack Kernel + SM120 NVFP4 GEMM Hook Seam
# =============================================================================

_NVFP4_E2M1_GEMM_HOOK: Optional[Callable[..., torch.Tensor]] = None


def register_nvfp4_e2m1_gemm_hook(fn: Optional[Callable[..., torch.Tensor]]) -> None:
    """Register (or clear with `None`) a custom SM120 W4A4 NVFP4 GEMM backend hook.

    Expected signature:
        `fn(x_rot, packed_e2m1_nibbles, weight_scale, bias, *, group_size, compute_dtype) -> Tensor`
    where:
      - `x_rot`: `[..., eff_in]` rotated activations
      - `packed_e2m1_nibbles`: `uint8 [out_features, eff_in // 2]` exact SM120 E2M1 nibbles
      - `weight_scale`: `float16 [out_features, eff_in // group_size]`
      - `bias`: optional `[out_features]` tensor or `None`
    """
    global _NVFP4_E2M1_GEMM_HOOK
    _NVFP4_E2M1_GEMM_HOOK = fn


def get_nvfp4_e2m1_gemm_hook() -> Optional[Callable[..., torch.Tensor]]:
    return _NVFP4_E2M1_GEMM_HOOK


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_unpack_e8_18b_kernel(
        packed_ptr,
        scale_ptr,
        lut_ptr,
        out_ptr,
        n_rows,
        n_chunks_32,
        chunks_per_group,
        stride_p_row,
        stride_s_row,
        stride_o_row,
        BLOCK_CHUNKS: tl.constexpr,
    ):
        """Fused 18-bit (9B -> 4x18b) LUT unpack + per-group FP16 scale multiply."""
        row = tl.program_id(0)
        chunk_blk = tl.program_id(1)
        c_offs = chunk_blk * BLOCK_CHUNKS + tl.arange(0, BLOCK_CHUNKS)
        mask = (row < n_rows) & (c_offs < n_chunks_32)

        p_base = packed_ptr + row * stride_p_row + c_offs * 9
        b0 = tl.load(p_base + 0, mask=mask, other=0).to(tl.int32)
        b1 = tl.load(p_base + 1, mask=mask, other=0).to(tl.int32)
        b2 = tl.load(p_base + 2, mask=mask, other=0).to(tl.int32)
        b3 = tl.load(p_base + 3, mask=mask, other=0).to(tl.int32)
        b4 = tl.load(p_base + 4, mask=mask, other=0).to(tl.int32)
        b5 = tl.load(p_base + 5, mask=mask, other=0).to(tl.int32)
        b6 = tl.load(p_base + 6, mask=mask, other=0).to(tl.int32)
        b7 = tl.load(p_base + 7, mask=mask, other=0).to(tl.int32)
        b8 = tl.load(p_base + 8, mask=mask, other=0).to(tl.int32)

        code0 = b0 | (b1 << 8) | ((b8 & 3) << 16)
        code1 = b2 | (b3 << 8) | (((b8 >> 2) & 3) << 16)
        code2 = b4 | (b5 << 8) | (((b8 >> 4) & 3) << 16)
        code3 = b6 | (b7 << 8) | (((b8 >> 6) & 3) << 16)

        grp = c_offs // chunks_per_group
        scale = tl.load(scale_ptr + row * stride_s_row + grp, mask=mask, other=0.0).to(tl.float32)

        o_base = out_ptr + row * stride_o_row + c_offs * 32
        d_offs = tl.arange(0, 8)
        for idx, code in ((0, code0), (1, code1), (2, code2), (3, code3)):
            vals = tl.load(lut_ptr + code[:, None] * 8 + d_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
            scaled = vals * scale[:, None]
            tl.store(o_base[:, None] + idx * 8 + d_offs[None, :], scaled, mask=mask[:, None])


def triton_is_usable(tensor: torch.Tensor) -> bool:
    """Return True iff Triton is installed and `tensor` lives on CUDA."""
    return bool(_TRITON_AVAILABLE and tensor.is_cuda)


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
    """
    cb = codebook if codebook is not None else get_e8_e2m1_18b_codebook()
    out_f, p_cols = int(packed_codes.shape[0]), int(packed_codes.shape[1])
    n_chunks_32 = p_cols // 9
    eff_in = n_chunks_32 * 32
    n_groups = eff_in // group_size

    if backend == "triton_bf16" and triton_is_usable(packed_codes):
        lut_fp32 = cb.get_float_lut(packed_codes.device, torch.float32)
        out = torch.empty((out_f, eff_in), device=packed_codes.device, dtype=dtype)
        chunks_per_group = group_size // 32
        block_chunks = 8
        grid = (out_f, (n_chunks_32 + block_chunks - 1) // block_chunks)
        _triton_unpack_e8_18b_kernel[grid](
            packed_codes,
            weight_scale,
            lut_fp32,
            out,
            out_f,
            n_chunks_32,
            chunks_per_group,
            packed_codes.stride(0),
            weight_scale.stride(0),
            out.stride(0),
            BLOCK_CHUNKS=block_chunks,
        )
        return out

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

    def _resolve_backend(self, tensor: torch.Tensor) -> str:
        if self.unpack_backend == "auto":
            if self.use_triton_if_available and triton_is_usable(tensor):
                return "triton_bf16"
            return "pytorch_bf16"
        if self.unpack_backend == "triton_bf16" and not triton_is_usable(tensor):
            return "pytorch_bf16"
        return self.unpack_backend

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
        backend = self._resolve_backend(w_packed)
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
        eff_in, _ = packed_code_cols(self.in_features, group_size=self.group_size)
        pad_in = eff_in - self.in_features
        x_pad = F.pad(x, (0, pad_in), value=0.0) if pad_in > 0 else x
        # Compute 256-wide orthogonal RHT in FP32 to avoid BF16/FP16 cancellation, then cast to run_dtype
        h_mat, signs = self._get_rht(dev, torch.float32)
        x_rot = apply_rht(x_pad.float(), h_mat, signs).to(dtype=run_dtype)

        w_packed = self.weight.to(device=dev)
        w_scale = self.weight_scale.to(device=dev)
        backend = self._resolve_backend(w_packed)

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
