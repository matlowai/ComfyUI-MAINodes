# SPDX-License-Identifier: GPL-3.0-or-later
"""Alpha v0.3 Surgical Crystal Ops (`Λ_16 ∩ E2M1` + Co-Rotated `RHT-256`/`ConvRot` `INT8` + Top-2% Causal Head Protection).

Self-contained implementation for ComfyUI-MAINodes:
  - Zero external repo path imports; zero hard ComfyUI or Triton dependency; 100% CPU-safe on import.
  - Supports 3 live runtime modes from the exact same `8.25 GB` Alpha v0.3 `.safetensors` file:
      1. `fast_w4a4_w8a8`: Native SM120 `W4A4` FP4 Tensor Cores (`Λ_16`) + `W8A8` (`torch._int_mm`) INT8 Tensor Cores.
      2. `balanced_w4a8_early_sigma`: Early-sigma (`s00..s03`) `W4A16 + W8A16` structural lock switching cleanly
         to `W4A8` (`Λ_16 -> INT8` activation-quantized GEMM) + `W8A8` for late steps (zero weight reload).
      3. `max_w4a16_w8a16`: Full `W4A16 + W8A16` BF16-activation precision across all steps.
  - First-class ComfyUI memory-management support (`comfy.model_management.module_size`, `--lowvram`
    `partially_load` / `partially_unload` / `comfy_cast_weights`, zero lingering GPU cache on CPU-offloaded
    layers, and zero-recapture in-place padded LoRA residual buffers).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

try:
    from . import e8_e2m1_ops as e8ops
except ImportError:
    import e8_e2m1_ops as e8ops  # type: ignore[no-redef]

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _TRITON_AVAILABLE = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


# =============================================================================
# 1. Constants, Runtime Modes & ComfyUI Device-Transfer Helper
# =============================================================================

ALPHA_V03_FORMAT_VERSION: str = "mainodes_lambda16_corotated_int8_v1"
LAMBDA16_FORMAT_VERSION: str = "mainodes_lambda16_e2m1_subblock4x4_v1"
SUPPORTED_ALPHA_V03_FORMATS: Tuple[str, ...] = (
    ALPHA_V03_FORMAT_VERSION,
    LAMBDA16_FORMAT_VERSION,
)

DEFAULT_GROUP_SIZE: int = 256
DEFAULT_RHT_SEED: int = 20261219
DEFAULT_OUT_RHT_SEED: int = 20261220
DEFAULT_BITS: int = 36
DEFAULT_ALGO: str = "subblock_4x4"

H3_NUM_BLOCKS: int = 50
H3_NUM_HEADS: int = 56
H3_HEAD_DIM: int = 128
H3_INNER_DIM: int = H3_NUM_HEADS * H3_HEAD_DIM  # 7168
H3_HIDDEN_DIM: int = 5376
H3_MLP_DIM: int = 14336

VALID_RUNTIME_MODES: Tuple[str, ...] = (
    "fast_w4a4_w8a8",
    "balanced_w4a8_early_sigma",
    "max_w4a16_w8a16",
)

SUPPORTED_BITS: Tuple[int, ...] = (28, 32, 36)

BW16_SPECS: Dict[int, Dict[str, Any]] = {
    28: {
        "bits_per_16d": 28,
        "max_norm2": 9,
        "m4": 36,
        "total_points": 236_785_441,
        "bytes_per_group256": 56,
        "code_bpw": 1.75,
        "total_bpw_e4m3_256": 1.78125,
    },
    32: {
        "bits_per_16d": 32,
        "max_norm2": 13,
        "m4": 52,
        "total_points": 3_768_651_233,
        "bytes_per_group256": 64,
        "code_bpw": 2.00,
        "total_bpw_e4m3_256": 2.03125,
    },
    36: {
        "bits_per_16d": 36,
        "max_norm2": 19,
        "m4": 76,
        "total_points": 53_082_367_265,
        "bytes_per_group256": 72,
        "code_bpw": 2.25,
        "total_bpw_e4m3_256": 2.28125,
    },
}

INT_E2M1_VALS = np.array([-6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
HALF_E2M1_VALS = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
HALF_E2M1_PAR = np.array([0, 1, 0, 1], dtype=np.int32)

VAL_TO_E2M1_NIBBLE: Dict[float, int] = {
    0.0: 0,
    0.5: 1,
    1.0: 2,
    1.5: 3,
    2.0: 4,
    3.0: 5,
    4.0: 6,
    6.0: 7,
    -0.5: 9,
    -1.0: 10,
    -1.5: 11,
    -2.0: 12,
    -3.0: 13,
    -4.0: 14,
    -6.0: 15,
}
E2M1_NIBBLE_TO_VAL = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _comfy_cast_to_device(
    tensor: torch.Tensor,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Transfer `tensor` to `(device, dtype)` respecting `comfy.model_management.cast_to_device` when loaded."""
    target_dtype = dtype if dtype is not None else tensor.dtype
    if tensor.device == device and tensor.dtype == target_dtype:
        return tensor
    mm = sys.modules.get("comfy.model_management")
    if mm is not None and hasattr(mm, "cast_to_device"):
        return mm.cast_to_device(tensor, device, target_dtype, copy=False)
    non_blocking = device.type == "cuda" and tensor.device.type == "cpu" and tensor.is_pinned()
    return tensor.to(device=device, dtype=target_dtype, non_blocking=non_blocking)


def _tensor_sha256(t: torch.Tensor) -> str:
    raw = t.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# 2. Exact `RM(1,4)` + `Λ_16^(0.5) ∩ E2M1` (`subblock_4x4`) Codec Tables & Bitstream
# =============================================================================

def _build_rm14_codewords() -> np.ndarray:
    g = np.zeros((5, 16), dtype=np.int32)
    g[0, :] = 1
    for i in range(16):
        for b in range(4):
            g[b + 1, i] = (i >> b) & 1
    cw = np.zeros((32, 16), dtype=np.int32)
    for m in range(32):
        bits = np.array([(m >> k) & 1 for k in range(5)], dtype=np.int32)
        cw[m] = (bits @ g) & 1
    return cw


RM14_CODEWORDS = _build_rm14_codewords()
RM14_WEIGHTS = np.sum(RM14_CODEWORDS, axis=1).astype(np.int32)
RM14_WEIGHT_CLASS = np.where(RM14_WEIGHTS == 0, 0, np.where(RM14_WEIGHTS == 8, 1, 2)).astype(np.int32)
RM14_PERMS = np.stack(
    [
        np.concatenate([np.nonzero(RM14_CODEWORDS[ci] == 1)[0], np.nonzero(RM14_CODEWORDS[ci] == 0)[0]])
        for ci in range(32)
    ],
    axis=0,
).astype(np.int32)

_inv_perm_arr = np.zeros((32, 16), dtype=np.int32)
_inv_perm64_arr = np.zeros((32,), dtype=np.uint64)
for _ci in range(32):
    _val64 = np.uint64(0)
    for _pos in range(16):
        _inv_perm_arr[_ci, int(RM14_PERMS[_ci, _pos])] = _pos
    for _j in range(16):
        _val64 |= np.uint64(_inv_perm_arr[_ci, _j]) << np.uint64(_j * 4)
    _inv_perm64_arr[_ci] = _val64

RM14_INV_PERMS = _inv_perm_arr
RM14_INV_PERM64 = _inv_perm64_arr


@dataclass
class BW16SubBlock4x4Tables:
    bits: int
    max_norm2: int
    total_points: int
    half4_lut_u16: np.ndarray
    half4_bkt_off: np.ndarray
    half4_bkt_cnt: np.ndarray
    int4_lut_u16: np.ndarray
    int4_par_base: np.ndarray
    int4_bkt_off: np.ndarray
    int4_bkt_cnt: np.ndarray
    blk_ways: np.ndarray
    coset_offsets: np.ndarray
    b_int_pad: int
    cdf_int: np.ndarray
    cdf_half: np.ndarray


@dataclass
class BW16SubBlock4x4TablesGPU:
    bits: int
    max_norm2: int
    b_int_pad: int
    use_u32: bool
    half4_lut_u16: torch.Tensor
    half4_bkt_off: torch.Tensor
    half4_bkt_cnt: torch.Tensor
    int4_lut_u16: torch.Tensor
    int4_par_base: torch.Tensor
    int4_bkt_off: torch.Tensor
    int4_bkt_cnt: torch.Tensor
    coset_offsets: torch.Tensor
    coset_wcls: torch.Tensor
    inv_perm64: torch.Tensor
    cdf_int: torch.Tensor
    cdf_half: torch.Tensor


@dataclass
class BW16SubBlock4x4EncodeTables:
    bits: int
    max_norm2: int
    total_points: int
    x2_to_nib: torch.Tensor
    nib_to_val: torch.Tensor
    rm14_codewords: torch.Tensor
    rm14_perms: torch.Tensor
    coset_wcls: torch.Tensor
    coset_offsets: torch.Tensor
    half4_bkt_map: torch.Tensor
    half4_li_map: torch.Tensor
    half4_bkt_off: torch.Tensor
    half4_bkt_cnt: torch.Tensor
    int4_n2_map: torch.Tensor
    int4_li_map: torch.Tensor
    int4_par_base: torch.Tensor
    int4_bkt_off: torch.Tensor
    int4_bkt_cnt: torch.Tensor
    cdf_half: torch.Tensor
    cdf_int: torch.Tensor


_SB4_CPU_CACHE: Dict[int, BW16SubBlock4x4Tables] = {}
_SB4_GPU_CACHE: Dict[Tuple[int, torch.device], BW16SubBlock4x4TablesGPU] = {}
_ENC_TABLES_CACHE: Dict[Tuple[int, torch.device], BW16SubBlock4x4EncodeTables] = {}


def _pack4_nibbles_u16(vals: Tuple[float, float, float, float]) -> int:
    return (
        VAL_TO_E2M1_NIBBLE[float(vals[0])]
        | (VAL_TO_E2M1_NIBBLE[float(vals[1])] << 4)
        | (VAL_TO_E2M1_NIBBLE[float(vals[2])] << 8)
        | (VAL_TO_E2M1_NIBBLE[float(vals[3])] << 12)
    )


def get_bw16_subblock4x4_tables(bits: int = DEFAULT_BITS) -> BW16SubBlock4x4Tables:
    """Build (and cache) the compact `4x4D` homogeneous sub-block codec tables for `Λ_16^(0.5) ∩ E2M1`."""
    if bits not in BW16_SPECS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {SUPPORTED_BITS}")
    cached = _SB4_CPU_CACHE.get(bits)
    if cached is not None:
        return cached
    spec = BW16_SPECS[bits]
    mn2 = int(spec["max_norm2"])

    half4_buckets: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = {
        (h, p): [] for h in range(5) for p in range(2)
    }
    hv_list = [float(v) for v in HALF_E2M1_VALS]
    hp_map = {float(v): int(p) for v, p in zip(HALF_E2M1_VALS, HALF_E2M1_PAR)}
    hh_map = {float(v): (1 if abs(float(v)) > 1.0 else 0) for v in HALF_E2M1_VALS}
    for a in hv_list:
        for b in hv_list:
            for c in hv_list:
                for d in hv_list:
                    h = hh_map[a] + hh_map[b] + hh_map[c] + hh_map[d]
                    p = hp_map[a] ^ hp_map[b] ^ hp_map[c] ^ hp_map[d]
                    half4_buckets[(h, p)].append((a, b, c, d))

    half4_lut_u16 = np.zeros((256,), dtype=np.uint16)
    half4_bkt_off = np.zeros((10,), dtype=np.int32)
    half4_bkt_cnt = np.zeros((10,), dtype=np.int32)
    for p in range(2):
        cur = p * 128
        for h in range(5):
            vecs = half4_buckets[(h, p)]
            bkt = h * 2 + p
            half4_bkt_off[bkt] = cur
            half4_bkt_cnt[bkt] = len(vecs)
            for li, vec in enumerate(vecs):
                half4_lut_u16[cur + li] = np.uint16(_pack4_nibbles_u16(vec))
            cur += len(vecs)

    iv_list = [float(v) for v in INT_E2M1_VALS if int(round(float(v) ** 2)) <= mn2]
    int4_buckets: Dict[int, List[Tuple[float, float, float, float]]] = {n2: [] for n2 in range(mn2 + 1)}
    for a in iv_list:
        na = int(round(a * a))
        for b in iv_list:
            nab = na + int(round(b * b))
            if nab > mn2:
                continue
            for c in iv_list:
                nabc = nab + int(round(c * c))
                if nabc > mn2:
                    continue
                for d in iv_list:
                    n2 = nabc + int(round(d * d))
                    if n2 <= mn2:
                        int4_buckets[n2].append((a, b, c, d))

    n_even = sum(len(int4_buckets[n2]) for n2 in range(0, mn2 + 1, 2))
    n_odd = sum(len(int4_buckets[n2]) for n2 in range(1, mn2 + 1, 2))
    int4_lut_u16 = np.zeros((n_even + n_odd,), dtype=np.uint16)
    int4_par_base = np.array([0, n_even], dtype=np.int32)
    int4_bkt_off = np.zeros((mn2 + 1,), dtype=np.int32)
    int4_bkt_cnt = np.zeros((mn2 + 1,), dtype=np.int32)
    for p in range(2):
        cur = int(int4_par_base[p])
        for n2 in range(p, mn2 + 1, 2):
            vecs = int4_buckets[n2]
            int4_bkt_off[n2] = cur
            int4_bkt_cnt[n2] = len(vecs)
            for li, vec in enumerate(vecs):
                int4_lut_u16[cur + li] = np.uint16(_pack4_nibbles_u16(vec))
            cur += len(vecs)

    blk_ways = np.zeros((3, 5, mn2 + 1, 2), dtype=np.uint64)
    blk_ways[:, 4, :, 0] = np.uint64(1)
    for wcls, n_half_stages in [(0, 0), (1, 2), (2, 4)]:
        for s in range(3, -1, -1):
            is_half = s < n_half_stages
            nxt = blk_ways[wcls, s + 1]
            cur = blk_ways[wcls, s]
            if is_half:
                for h in range(5):
                    dn2 = 1 + 2 * h
                    if dn2 > mn2:
                        continue
                    for p_blk in range(2):
                        cnt = np.uint64(half4_bkt_cnt[h * 2 + p_blk])
                        cur[dn2:, 0] += cnt * nxt[: mn2 + 1 - dn2, p_blk]
                        cur[dn2:, 1] += cnt * nxt[: mn2 + 1 - dn2, 1 ^ p_blk]
            else:
                for n2_b in range(mn2 + 1):
                    cnt = np.uint64(int4_bkt_cnt[n2_b])
                    if cnt == 0:
                        continue
                    p_blk = n2_b & 1
                    cur[n2_b:, 0] += cnt * nxt[: mn2 + 1 - n2_b, p_blk]
                    cur[n2_b:, 1] += cnt * nxt[: mn2 + 1 - n2_b, 1 ^ p_blk]

    offsets = np.zeros((33,), dtype=np.uint64)
    for ci in range(32):
        offsets[ci + 1] = offsets[ci] + blk_ways[RM14_WEIGHT_CLASS[ci], 0, mn2, 0]
    if int(offsets[32]) != int(spec["total_points"]):
        raise RuntimeError(f"4x4D DP count mismatch for {bits}b: {int(offsets[32])} != {spec['total_points']}")

    b_int_pad = 16 if mn2 < 16 else 32
    cdf_int = np.zeros((3, 3, mn2 + 1, 2, b_int_pad), dtype=np.uint64)
    cdf_half = np.zeros((3, 3, mn2 + 1, 2, 16), dtype=np.uint64)
    for wcls, n_half_stages in [(0, 0), (1, 2), (2, 4)]:
        for s in range(3):
            nxt = blk_ways[wcls, s + 1]
            if s < n_half_stages:
                for rem in range(mn2 + 1):
                    for par in range(2):
                        acc = np.uint64(0)
                        for bkt in range(10):
                            h = bkt >> 1
                            p_blk = bkt & 1
                            dn2 = 1 + 2 * h
                            if dn2 <= rem:
                                acc += np.uint64(half4_bkt_cnt[bkt]) * nxt[rem - dn2, par ^ p_blk]
                            cdf_half[wcls, s, rem, par, bkt] = acc
                        cdf_half[wcls, s, rem, par, 10:] = acc
            else:
                for rem in range(mn2 + 1):
                    for par in range(2):
                        acc = np.uint64(0)
                        for n2_b in range(mn2 + 1):
                            if n2_b <= rem:
                                acc += np.uint64(int4_bkt_cnt[n2_b]) * nxt[rem - n2_b, par ^ (n2_b & 1)]
                            cdf_int[wcls, s, rem, par, n2_b] = acc
                        cdf_int[wcls, s, rem, par, mn2 + 1 :] = acc

    tbl = BW16SubBlock4x4Tables(
        bits=bits,
        max_norm2=mn2,
        total_points=int(spec["total_points"]),
        half4_lut_u16=half4_lut_u16,
        half4_bkt_off=half4_bkt_off,
        half4_bkt_cnt=half4_bkt_cnt,
        int4_lut_u16=int4_lut_u16,
        int4_par_base=int4_par_base,
        int4_bkt_off=int4_bkt_off,
        int4_bkt_cnt=int4_bkt_cnt,
        blk_ways=blk_ways,
        coset_offsets=offsets,
        b_int_pad=b_int_pad,
        cdf_int=cdf_int,
        cdf_half=cdf_half,
    )
    _SB4_CPU_CACHE[bits] = tbl
    return tbl


def get_bw16_subblock4x4_tables_gpu(bits: int, device: torch.device | str) -> BW16SubBlock4x4TablesGPU:
    dev = torch.device(device)
    key = (int(bits), dev)
    cached = _SB4_GPU_CACHE.get(key)
    if cached is not None:
        return cached
    tbl = get_bw16_subblock4x4_tables(bits)
    use_u32 = bits <= 32
    if use_u32:
        cdf_int_t = torch.from_numpy(tbl.cdf_int.astype(np.uint32).view(np.int32).reshape(-1).copy()).to(device=dev)
        cdf_half_t = torch.from_numpy(tbl.cdf_half.astype(np.uint32).view(np.int32).reshape(-1).copy()).to(device=dev)
    else:
        cdf_int_t = torch.from_numpy(tbl.cdf_int.astype(np.int64).reshape(-1).copy()).to(device=dev)
        cdf_half_t = torch.from_numpy(tbl.cdf_half.astype(np.int64).reshape(-1).copy()).to(device=dev)

    h_off = np.zeros((16,), dtype=np.int32)
    h_cnt = np.ones((16,), dtype=np.int32)
    h_off[:10] = tbl.half4_bkt_off
    h_cnt[:10] = tbl.half4_bkt_cnt
    i_off = np.zeros((tbl.b_int_pad,), dtype=np.int32)
    i_cnt = np.ones((tbl.b_int_pad,), dtype=np.int32)
    i_off[: tbl.max_norm2 + 1] = tbl.int4_bkt_off
    i_cnt[: tbl.max_norm2 + 1] = np.maximum(tbl.int4_bkt_cnt, 1)

    gpu_tbl = BW16SubBlock4x4TablesGPU(
        bits=bits,
        max_norm2=tbl.max_norm2,
        b_int_pad=tbl.b_int_pad,
        use_u32=use_u32,
        half4_lut_u16=torch.from_numpy(tbl.half4_lut_u16.astype(np.int32).copy()).to(device=dev),
        half4_bkt_off=torch.from_numpy(h_off).to(device=dev),
        half4_bkt_cnt=torch.from_numpy(h_cnt).to(device=dev),
        int4_lut_u16=torch.from_numpy(tbl.int4_lut_u16.astype(np.int32).copy()).to(device=dev),
        int4_par_base=torch.from_numpy(tbl.int4_par_base.copy()).to(device=dev),
        int4_bkt_off=torch.from_numpy(i_off).to(device=dev),
        int4_bkt_cnt=torch.from_numpy(i_cnt).to(device=dev),
        coset_offsets=torch.from_numpy(tbl.coset_offsets.astype(np.int64).copy()).to(device=dev),
        coset_wcls=torch.from_numpy(RM14_WEIGHT_CLASS.copy()).to(device=dev),
        inv_perm64=torch.from_numpy(RM14_INV_PERM64.view(np.int64).copy()).to(device=dev),
        cdf_int=cdf_int_t.contiguous(),
        cdf_half=cdf_half_t.contiguous(),
    )
    _SB4_GPU_CACHE[key] = gpu_tbl
    return gpu_tbl


def get_bw16_subblock4x4_encode_tables(bits: int, device: torch.device | str) -> BW16SubBlock4x4EncodeTables:
    dev = torch.device(device)
    key = (int(bits), dev)
    cached = _ENC_TABLES_CACHE.get(key)
    if cached is not None:
        return cached
    tbl = get_bw16_subblock4x4_tables(bits)
    mn2 = tbl.max_norm2

    x2_to_nib_np = np.full((25,), -1, dtype=np.int32)
    for val, nib in VAL_TO_E2M1_NIBBLE.items():
        x2_to_nib_np[int(round(val * 2.0)) + 12] = int(nib)

    half4_bkt_np = np.full((65536,), -1, dtype=np.int32)
    half4_li_np = np.full((65536,), -1, dtype=np.int32)
    for bkt in range(10):
        off = int(tbl.half4_bkt_off[bkt])
        cnt = int(tbl.half4_bkt_cnt[bkt])
        for li in range(cnt):
            k16 = int(tbl.half4_lut_u16[off + li])
            half4_bkt_np[k16] = bkt
            half4_li_np[k16] = li

    int4_n2_np = np.full((65536,), -1, dtype=np.int32)
    int4_li_np = np.full((65536,), -1, dtype=np.int32)
    for n2_b in range(mn2 + 1):
        off = int(tbl.int4_bkt_off[n2_b])
        cnt = int(tbl.int4_bkt_cnt[n2_b])
        for li in range(cnt):
            k16 = int(tbl.int4_lut_u16[off + li])
            int4_n2_np[k16] = n2_b
            int4_li_np[k16] = li

    enc_tbl = BW16SubBlock4x4EncodeTables(
        bits=bits,
        max_norm2=mn2,
        total_points=tbl.total_points,
        x2_to_nib=torch.from_numpy(x2_to_nib_np).to(device=dev),
        nib_to_val=torch.from_numpy(E2M1_NIBBLE_TO_VAL.copy()).to(device=dev),
        rm14_codewords=torch.from_numpy(RM14_CODEWORDS.copy()).to(device=dev, dtype=torch.int32),
        rm14_perms=torch.from_numpy(RM14_PERMS.astype(np.int64).copy()).to(device=dev),
        coset_wcls=torch.from_numpy(RM14_WEIGHT_CLASS.astype(np.int64).copy()).to(device=dev),
        coset_offsets=torch.from_numpy(tbl.coset_offsets.astype(np.int64).copy()).to(device=dev),
        half4_bkt_map=torch.from_numpy(half4_bkt_np).to(device=dev),
        half4_li_map=torch.from_numpy(half4_li_np).to(device=dev),
        half4_bkt_off=torch.from_numpy(tbl.half4_bkt_off.astype(np.int64).copy()).to(device=dev),
        half4_bkt_cnt=torch.from_numpy(tbl.half4_bkt_cnt.astype(np.int64).copy()).to(device=dev),
        int4_n2_map=torch.from_numpy(int4_n2_np).to(device=dev),
        int4_li_map=torch.from_numpy(int4_li_np).to(device=dev),
        int4_par_base=torch.from_numpy(tbl.int4_par_base.astype(np.int64).copy()).to(device=dev),
        int4_bkt_off=torch.from_numpy(tbl.int4_bkt_off.astype(np.int64).copy()).to(device=dev),
        int4_bkt_cnt=torch.from_numpy(tbl.int4_bkt_cnt.astype(np.int64).copy()).to(device=dev),
        cdf_half=torch.from_numpy(tbl.cdf_half.astype(np.int64).copy()).to(device=dev),
        cdf_int=torch.from_numpy(tbl.cdf_int.astype(np.int64).copy()).to(device=dev),
    )
    _ENC_TABLES_CACHE[key] = enc_tbl
    return enc_tbl


@torch.no_grad()
def encode_bw16_subblock4x4_torch(
    q_unit: torch.Tensor,
    bits: int = DEFAULT_BITS,
    *,
    chunk_blocks: int = 262144,
) -> torch.Tensor:
    """Exact vectorized `4x4D` homogeneous sub-block encoder (`[..., K] -> int64 [..., K // 16]`)."""
    orig_shape = q_unit.shape
    if q_unit.shape[-1] % 16 != 0:
        raise ValueError(f"Expected last dim divisible by 16, got {tuple(orig_shape)}")
    dev = q_unit.device
    tbl = get_bw16_subblock4x4_encode_tables(bits, dev)

    flat = q_unit.reshape(-1, 16)
    n_tot = int(flat.shape[0])
    out_codes = torch.empty((n_tot,), device=dev, dtype=torch.int64)

    for s0 in range(0, n_tot, chunk_blocks):
        s1 = min(n_tot, s0 + chunk_blocks)
        xf = flat[s0:s1].float()
        x2 = torch.round(xf * 2.0).to(torch.int32)
        nibs = tbl.x2_to_nib[(x2 + 12).clamp(0, 24)]
        if int(nibs.min().item()) < 0:
            raise ValueError("Non-E2M1 coordinate encountered in encode_bw16_subblock4x4_torch")
        if float((xf - tbl.nib_to_val[nibs]).abs().max().item()) != 0.0:
            raise ValueError("Non-exact E2M1 coordinate encountered in encode_bw16_subblock4x4_torch")

        c_bits = x2 & 1
        c0 = c_bits[:, 0]
        ci = (
            c0
            | ((c0 ^ c_bits[:, 1]) << 1)
            | ((c0 ^ c_bits[:, 2]) << 2)
            | ((c0 ^ c_bits[:, 4]) << 3)
            | ((c0 ^ c_bits[:, 8]) << 4)
        ).to(torch.int64)
        if not bool((c_bits == tbl.rm14_codewords[ci]).all().item()):
            raise ValueError("Parity pattern is not a valid RM(1,4) codeword")

        wcls = tbl.coset_wcls[ci]
        n_half_stages = wcls * 2
        nib_p = torch.gather(nibs, 1, tbl.rm14_perms[ci])
        keys16 = (
            nib_p[:, 0::4]
            | (nib_p[:, 1::4] << 4)
            | (nib_p[:, 2::4] << 8)
            | (nib_p[:, 3::4] << 12)
        ).to(torch.int64)

        rem_n2_cur = torch.full((s1 - s0,), tbl.max_norm2, device=dev, dtype=torch.int64)
        need_par_cur = torch.zeros((s1 - s0,), device=dev, dtype=torch.int64)

        stage_is_h: List[torch.Tensor] = []
        stage_bkt: List[torch.Tensor] = []
        stage_pblk: List[torch.Tensor] = []
        stage_li: List[torch.Tensor] = []
        stage_cnt: List[torch.Tensor] = []
        stage_rem: List[torch.Tensor] = []
        stage_par: List[torch.Tensor] = []

        for s in range(4):
            is_h = s < n_half_stages
            k_s = keys16[:, s]
            hb = tbl.half4_bkt_map[k_s].to(torch.int64)
            hli = tbl.half4_li_map[k_s].to(torch.int64)
            ib = tbl.int4_n2_map[k_s].to(torch.int64)
            ili = tbl.int4_li_map[k_s].to(torch.int64)
            if bool((is_h & (hb < 0)).any().item()) or bool(((~is_h) & (ib < 0)).any().item()):
                raise ValueError(f"Out-of-sphere 4D sub-block at stage {s} for bits={bits}")
            hb_s = hb.clamp(min=0)
            ib_s = ib.clamp(min=0)
            bkt = torch.where(is_h, hb_s, ib_s)
            li = torch.where(is_h, hli, ili)
            dn2 = torch.where(is_h, 1 + 2 * (hb_s >> 1), ib_s)
            p_blk = torch.where(is_h, hb_s & 1, ib_s & 1)
            cnt = torch.where(is_h, tbl.half4_bkt_cnt[hb_s], tbl.int4_bkt_cnt[ib_s])

            stage_is_h.append(is_h)
            stage_bkt.append(bkt)
            stage_pblk.append(p_blk)
            stage_li.append(li)
            stage_cnt.append(cnt)
            stage_rem.append(rem_n2_cur)
            stage_par.append(need_par_cur)

            rem_n2_cur = rem_n2_cur - dn2
            need_par_cur = need_par_cur ^ p_blk

        if int(rem_n2_cur.min().item()) < 0 or bool((need_par_cur != 0).any().item()):
            raise ValueError("Λ_16 sphere norm or parity constraint violated")

        is_h3, bkt3, p3, li3 = stage_is_h[3], stage_bkt[3], stage_pblk[3], stage_li[3]
        rem_rank = torch.where(
            is_h3,
            tbl.half4_bkt_off[bkt3.clamp(max=9)] - p3 * 128 + li3,
            tbl.int4_bkt_off[bkt3.clamp(max=tbl.max_norm2)] - tbl.int4_par_base[p3] + li3,
        )
        for s in (2, 1, 0):
            is_h, bkt, li, cnt, r_n2, n_par = (
                stage_is_h[s],
                stage_bkt[s],
                stage_li[s],
                stage_cnt[s],
                stage_rem[s],
                stage_par[s],
            )
            b_prev = (bkt - 1).clamp(min=0)
            cdf_h = tbl.cdf_half[wcls, s, r_n2, n_par, b_prev.clamp(max=15)]
            cdf_i = tbl.cdf_int[wcls, s, r_n2, n_par, b_prev.clamp(max=tbl.max_norm2)]
            cdf_prev = torch.where(bkt > 0, torch.where(is_h, cdf_h, cdf_i), torch.zeros_like(rem_rank))
            rem_rank = cdf_prev + rem_rank * cnt + li

        out_codes[s0:s1] = tbl.coset_offsets[ci] + rem_rank

    return out_codes.reshape(*orig_shape[:-1], orig_shape[-1] // 16)


def decode_bw16_subblock4x4_cpu(codes: np.ndarray, bits: int = DEFAULT_BITS) -> np.ndarray:
    """Exact CPU reference `4x4D` homogeneous sub-block unranker."""
    c_arr = np.asarray(codes, dtype=np.uint64).reshape(-1)
    tbl = get_bw16_subblock4x4_tables(bits)
    mn2 = tbl.max_norm2
    out = np.zeros((c_arr.shape[0], 16), dtype=np.float32)
    for idx in range(c_arr.shape[0]):
        rank = int(c_arr[idx])
        if rank < 0 or rank >= tbl.total_points:
            raise ValueError(f"Code rank {rank} out of bounds [0, {tbl.total_points})")
        ci = int(np.searchsorted(tbl.coset_offsets[1:], np.uint64(rank), side="right"))
        rem_rank = rank - int(tbl.coset_offsets[ci])
        wcls = int(RM14_WEIGHT_CLASS[ci])
        n_half_stages = int(RM14_WEIGHTS[ci]) // 4
        perm = RM14_PERMS[ci]
        rem_n2 = mn2
        need_par = 0
        nib64 = 0
        for s in range(3):
            if s < n_half_stages:
                cdf_row = tbl.cdf_half[wcls, s, rem_n2, need_par, :10]
                bkt = int(np.searchsorted(cdf_row, np.uint64(rem_rank), side="right"))
                cdf_prev = int(cdf_row[bkt - 1]) if bkt > 0 else 0
                in_bkt = rem_rank - cdf_prev
                rem_rank, li = divmod(in_bkt, int(tbl.half4_bkt_cnt[bkt]))
                nib16 = int(tbl.half4_lut_u16[int(tbl.half4_bkt_off[bkt]) + li])
                rem_n2 -= 1 + 2 * (bkt >> 1)
                need_par ^= bkt & 1
            else:
                cdf_row = tbl.cdf_int[wcls, s, rem_n2, need_par, : mn2 + 1]
                n2_b = int(np.searchsorted(cdf_row, np.uint64(rem_rank), side="right"))
                cdf_prev = int(cdf_row[n2_b - 1]) if n2_b > 0 else 0
                in_bkt = rem_rank - cdf_prev
                rem_rank, li = divmod(in_bkt, int(tbl.int4_bkt_cnt[n2_b]))
                nib16 = int(tbl.int4_lut_u16[int(tbl.int4_bkt_off[n2_b]) + li])
                rem_n2 -= n2_b
                need_par ^= n2_b & 1
            nib64 |= nib16 << (s * 16)
        if 3 < n_half_stages:
            nib16 = int(tbl.half4_lut_u16[need_par * 128 + rem_rank])
        else:
            nib16 = int(tbl.int4_lut_u16[int(tbl.int4_par_base[need_par]) + rem_rank])
        nib64 |= nib16 << 48
        for pos in range(16):
            out[idx, perm[pos]] = E2M1_NIBBLE_TO_VAL[(nib64 >> (pos * 4)) & 0xF]
    return out


@torch.no_grad()
def pack_bw16_codes(codes_i64: torch.Tensor, bits: int = DEFAULT_BITS) -> torch.Tensor:
    """Pack `[out_f, n_groups * 16]` `int64` codes into coalesced `uint8 [out_f, n_groups * B_grp]`."""
    if bits not in BW16_SPECS:
        raise ValueError(f"Unsupported bits={bits}")
    if codes_i64.ndim != 2 or (codes_i64.shape[1] % 16) != 0:
        raise ValueError(f"Expected 2D codes [out_f, n_groups*16], got {tuple(codes_i64.shape)}")
    out_f, n_blk = int(codes_i64.shape[0]), int(codes_i64.shape[1])
    n_groups = n_blk // 16
    c = codes_i64.to(torch.int64).reshape(out_f, n_groups, 16)

    if bits == 32:
        return (c & 0xFFFFFFFF).to(torch.int32).contiguous().view(torch.uint8).reshape(out_f, n_groups * 64).contiguous()
    if bits == 28:
        lo16 = (c & 0xFFFF).to(torch.uint16).view(torch.uint8).reshape(out_f, n_groups, 32)
        mid8 = ((c >> 16) & 0xFF).to(torch.uint8)
        hi4_raw = ((c >> 24) & 0xF).to(torch.uint8).reshape(out_f, n_groups, 8, 2)
        hi4 = (hi4_raw[:, :, :, 0] | (hi4_raw[:, :, :, 1] << 4)).contiguous()
        return torch.cat([lo16, mid8, hi4], dim=-1).reshape(out_f, n_groups * 56).contiguous()

    lo32 = (c & 0xFFFFFFFF).to(torch.int32).view(torch.uint8).reshape(out_f, n_groups, 64)
    hi4_raw = ((c >> 32) & 0xF).to(torch.uint8).reshape(out_f, n_groups, 8, 2)
    hi4 = (hi4_raw[:, :, :, 0] | (hi4_raw[:, :, :, 1] << 4)).contiguous()
    return torch.cat([lo32, hi4], dim=-1).reshape(out_f, n_groups * 72).contiguous()


@torch.no_grad()
def unpack_bw16_codes(packed_u8: torch.Tensor, bits: int = DEFAULT_BITS) -> torch.Tensor:
    """Exact inverse of `pack_bw16_codes`: returns `[out_f, n_groups * 16]` `int64` codes."""
    b_grp = int(BW16_SPECS[bits]["bytes_per_group256"])
    out_f, p_cols = int(packed_u8.shape[0]), int(packed_u8.shape[1])
    if p_cols % b_grp != 0:
        raise ValueError(f"Packed cols {p_cols} not divisible by {b_grp}")
    n_groups = p_cols // b_grp
    p = packed_u8.contiguous().reshape(out_f, n_groups, b_grp)

    if bits == 32:
        return p.view(torch.int32).reshape(out_f, n_groups * 16).to(torch.int64) & 0xFFFFFFFF
    if bits == 28:
        lo16 = p[:, :, :32].contiguous().view(torch.uint16).to(torch.int64)
        mid8 = p[:, :, 32:48].to(torch.int64)
        hb = p[:, :, 48:56].to(torch.int64)
        hi4 = torch.stack([hb & 0xF, (hb >> 4) & 0xF], dim=-1).reshape(out_f, n_groups, 16)
        return (lo16 | (mid8 << 16) | (hi4 << 24)).reshape(out_f, n_groups * 16)

    lo32 = p[:, :, :64].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    hb = p[:, :, 64:72].to(torch.int64)
    hi4 = torch.stack([hb & 0xF, (hb >> 4) & 0xF], dim=-1).reshape(out_f, n_groups, 16)
    return (lo32 | (hi4 << 32)).reshape(out_f, n_groups * 16)


# =============================================================================
# 3. Exact Shared-Basis `RHT-256` & `ConvRot` Double-Hadamard Transforms
# =============================================================================

_H16_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_H256_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_RHT_SIGNS_CACHE: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}


def get_rht_signs(
    dim: int = DEFAULT_GROUP_SIZE,
    seed: int = DEFAULT_RHT_SEED,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Exact bit-for-bit match to `e8_e2m1_ops` & Alpha v0.3 RHT-256 sign vector."""
    dev = torch.device(device)
    key = (int(dim), int(seed), dev)
    cached = _RHT_SIGNS_CACHE.get(key)
    if cached is None:
        rng = np.random.default_rng(int(seed) + int(dim))
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(int(dim),))
        cached = torch.from_numpy(signs.astype(np.float32)).to(dev).contiguous()
        _RHT_SIGNS_CACHE[key] = cached
    return cached


def get_h16_matrix(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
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


def get_h256_matrix(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (dev, dtype)
    cached = _H256_CACHE.get(key)
    if cached is None:
        h16 = get_h16_matrix("cpu", torch.float32)
        h256 = torch.kron(h16, h16) * (1.0 / 16.0)
        cached = h256.to(device=dev, dtype=dtype).contiguous()
        _H256_CACHE[key] = cached
    return cached


@torch.no_grad()
def rht256_rows_ref(
    x: torch.Tensor,
    *,
    seed: int = DEFAULT_RHT_SEED,
    signs: Optional[torch.Tensor] = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact FP32 reference block-256 RHT along the last dimension."""
    orig_shape = x.shape
    in_f = int(orig_shape[-1])
    if in_f % 256 != 0:
        raise ValueError(f"rht256_rows_ref requires last dim multiple of 256, got {in_f}")
    x2 = x.reshape(-1, in_f // 256, 256).float()
    s = (
        signs.to(device=x.device, dtype=torch.float32)
        if signs is not None
        else get_rht_signs(256, seed=seed, device=x.device)
    )
    h256 = get_h256_matrix(x.device, torch.float32)
    if not inverse:
        y = torch.matmul(x2 * s.view(1, 1, 256), h256)
    else:
        y = torch.matmul(x2, h256) * s.view(1, 1, 256)
    return y.reshape(orig_shape).to(dtype=x.dtype)


@torch.no_grad()
def convrot_weight_forward_ref(
    w: torch.Tensor,
    *,
    seed_in: int = DEFAULT_RHT_SEED,
    seed_out: int = DEFAULT_OUT_RHT_SEED,
) -> torch.Tensor:
    """Apply Double-Hadamard (`ConvRot`) transform `W_lr = R_out @ W @ R_in^T`."""
    out_f, in_f = int(w.shape[0]), int(w.shape[1])
    if out_f % 256 != 0 or in_f % 256 != 0:
        raise ValueError(f"convrot_weight_forward_ref requires [out_f, in_f] multiples of 256, got {(out_f, in_f)}")
    w_r = rht256_rows_ref(w.float(), seed=seed_in, inverse=False)
    w_lr = rht256_rows_ref(w_r.t().contiguous(), seed=seed_out, inverse=False).t().contiguous()
    return w_lr.to(dtype=w.dtype)


@torch.no_grad()
def convrot_weight_inverse_ref(
    w_lr: torch.Tensor,
    *,
    seed_in: int = DEFAULT_RHT_SEED,
    seed_out: int = DEFAULT_OUT_RHT_SEED,
) -> torch.Tensor:
    """Exact inverse of `convrot_weight_forward_ref`: `W = R_out^T @ W_lr @ R_in`."""
    w_r = rht256_rows_ref(w_lr.float().t().contiguous(), seed=seed_out, inverse=True).t().contiguous()
    w = rht256_rows_ref(w_r, seed=seed_in, inverse=True)
    return w.to(dtype=w_lr.dtype)


# =============================================================================
# 4. Guarded SM120 Triton Kernels (Zero CUDA Side Effects on Import)
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_rht256_bf16_kernel(
        x_ptr,
        signs_ptr,
        h16_ptr,
        out_ptr,
        n_rows,
        stride_xr,
        stride_or,
        BLOCK_R: tl.constexpr,
        INVERSE: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        c_local = tl.arange(0, 256)
        c_global = pid_g * 256 + c_local

        x = tl.load(
            x_ptr + r_offs[:, None] * stride_xr + c_global[None, :],
            mask=r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        s = tl.load(signs_ptr + c_local).to(tl.float32)
        if not INVERSE:
            x = x * s[None, :]

        i16 = tl.arange(0, 16)
        h16 = tl.load(h16_ptr + i16[:, None] * 16 + i16[None, :])
        t1 = tl.dot(tl.reshape(x, (BLOCK_R * 16, 16)).to(h16.dtype), h16, out_dtype=tl.float32)
        t1_t = tl.trans(tl.reshape(t1, (BLOCK_R, 16, 16)), (0, 2, 1))
        t2 = tl.dot(tl.reshape(t1_t, (BLOCK_R * 16, 16)).to(h16.dtype), h16, out_dtype=tl.float32)
        y = tl.reshape(tl.trans(tl.reshape(t2, (BLOCK_R, 16, 16)), (0, 2, 1)), (BLOCK_R, 256)) * 0.0625

        if INVERSE:
            y = y * s[None, :]

        tl.store(
            out_ptr + r_offs[:, None] * stride_or + c_global[None, :],
            y.to(tl.bfloat16),
            mask=r_mask[:, None],
        )

    @triton.jit
    def _triton_quant_rowwise_int8_kernel(
        x_ptr,
        out_i8_ptr,
        scale_ptr,
        n_cols,
        stride_xr,
        stride_or,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_row = x_ptr + row * stride_xr
        o_row = out_i8_ptr + row * stride_or

        amax = tl.zeros((), dtype=tl.float32)
        for off in range(0, n_cols, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            mask = cols < n_cols
            v = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))

        scale = tl.maximum(amax * (1.0 / 127.0), 1e-12)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)

        for off in range(0, n_cols, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            mask = cols < n_cols
            v = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(v * inv_scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(o_row + cols, q, mask=mask)

    @triton.jit
    def _triton_i32_rowcol_rescale_bf16_kernel(
        in_i32_ptr,
        sx_ptr,
        sw_ptr,
        out_bf16_ptr,
        m,
        n,
        stride_im,
        stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        acc = tl.load(in_i32_ptr + rm[:, None] * stride_im + rn[None, :], mask=mask, other=0).to(tl.float32)
        sx = tl.load(sx_ptr + rm, mask=rm < m, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + rn, mask=rn < n, other=0.0).to(tl.float32)
        y = acc * (sx[:, None] * sw[None, :])
        tl.store(out_bf16_ptr + rm[:, None] * stride_om + rn[None, :], y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _triton_dequant_rowwise_to_bf16_kernel(
        w_q_ptr,
        sw_ptr,
        out_bf16_ptr,
        n_rows,
        n_cols,
        stride_qr,
        stride_or,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (rr[:, None] < n_rows) & (rc[None, :] < n_cols)
        wq = tl.load(w_q_ptr + rr[:, None] * stride_qr + rc[None, :], mask=mask, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + rr, mask=rr < n_rows, other=0.0).to(tl.float32)
        tl.store(out_bf16_ptr + rr[:, None] * stride_or + rc[None, :], (wq * sw[:, None]).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _e2m1_nib_to_f32(nib):
        sign = tl.where((nib & 8) != 0, -1.0, 1.0)
        mag = nib & 7
        val = tl.where(
            mag == 0,
            0.0,
            tl.where(
                mag == 1,
                0.5,
                tl.where(
                    mag == 2,
                    1.0,
                    tl.where(
                        mag == 3,
                        1.5,
                        tl.where(mag == 4, 2.0, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0))),
                    ),
                ),
            ),
        )
        return sign * val

    @triton.jit
    def _load_bw16_codes_block(packed_u8_ptr, r_offs, r_mask, pid_g, stride_p_row, BITS: tl.constexpr):
        k16 = tl.arange(0, 16)
        if BITS == 32:
            base = packed_u8_ptr + r_offs[:, None] * stride_p_row + pid_g * 64 + k16[None, :] * 4
            b0 = tl.load(base + 0, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            b1 = tl.load(base + 1, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            b2 = tl.load(base + 2, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            b3 = tl.load(base + 3, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        elif BITS == 28:
            g_base = packed_u8_ptr + r_offs[:, None] * stride_p_row + pid_g * 56
            b0 = tl.load(g_base + k16[None, :] * 2 + 0, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            b1 = tl.load(g_base + k16[None, :] * 2 + 1, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            b2 = tl.load(g_base + 32 + k16[None, :], mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            hb = tl.load(g_base + 48 + (k16[None, :] >> 1), mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            hi4 = (hb >> ((k16[None, :] & 1) * 4)) & 0xF
            return b0 | (b1 << 8) | (b2 << 16) | (hi4 << 24)
        else:
            g_base = packed_u8_ptr + r_offs[:, None] * stride_p_row + pid_g * 72
            b0 = tl.load(g_base + k16[None, :] * 4 + 0, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int64)
            b1 = tl.load(g_base + k16[None, :] * 4 + 1, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int64)
            b2 = tl.load(g_base + k16[None, :] * 4 + 2, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int64)
            b3 = tl.load(g_base + k16[None, :] * 4 + 3, mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int64)
            hb = tl.load(g_base + 64 + (k16[None, :] >> 1), mask=r_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int64)
            hi4 = (hb >> ((k16[None, :] & 1) * 4)) & 0xF
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (hi4 << 32)

    @triton.jit
    def _find_coset_bsearch(rank_i64, coset_offsets_ptr):
        ci = tl.zeros(rank_i64.shape, dtype=tl.int32)
        for step in tl.static_range(5):
            mid = ci + (16 >> step)
            off_m = tl.load(coset_offsets_ptr + mid, eviction_policy="evict_last")
            ci = tl.where(rank_i64 >= off_m, mid, ci)
        off_ci = tl.load(coset_offsets_ptr + ci, eviction_policy="evict_last")
        return ci, rank_i64 - off_ci

    @triton.jit
    def _unpermute_nib64_to_u32_pair(nib64, ip64):
        lo_u32 = tl.zeros(nib64.shape, dtype=tl.uint32)
        hi_u32 = tl.zeros(nib64.shape, dtype=tl.uint32)
        for j in tl.static_range(8):
            src_lo = ((ip64 >> (j * 4)) & 0xF).to(tl.uint64)
            n_lo = ((nib64 >> (src_lo * 4)) & 0xF).to(tl.uint32)
            lo_u32 = lo_u32 | (n_lo << (j * 4))
            src_hi = ((ip64 >> ((j + 8) * 4)) & 0xF).to(tl.uint64)
            n_hi = ((nib64 >> (src_hi * 4)) & 0xF).to(tl.uint32)
            hi_u32 = hi_u32 | (n_hi << (j * 4))
        return lo_u32, hi_u32

    @triton.jit
    def _unrank_subblock4x4_device(
        rank_raw,
        half4_lut_ptr,
        half4_off_ptr,
        half4_cnt_ptr,
        int4_lut_ptr,
        int4_par_base_ptr,
        int4_off_ptr,
        int4_cnt_ptr,
        coset_offsets_ptr,
        coset_wcls_ptr,
        inv_perm64_ptr,
        cdf_int_ptr,
        cdf_half_ptr,
        BITS: tl.constexpr,
        MAX_N2: tl.constexpr,
        B_INT_PAD: tl.constexpr,
    ):
        rank_i64 = rank_raw.to(tl.int64)
        ci, rem_i64 = _find_coset_bsearch(rank_i64, coset_offsets_ptr)
        wcls = tl.load(coset_wcls_ptr + ci, eviction_policy="evict_last")
        ip64 = tl.load(inv_perm64_ptr + ci, eviction_policy="evict_last").to(tl.uint64, bitcast=True)
        n_half_stages = wcls * 2

        USE_U32: tl.constexpr = BITS <= 32
        B_INT_STEPS: tl.constexpr = 4 if B_INT_PAD == 16 else 5
        STRIDE_REM_I: tl.constexpr = 2 * B_INT_PAD
        STRIDE_S_I: tl.constexpr = (MAX_N2 + 1) * STRIDE_REM_I
        STRIDE_CLS_I: tl.constexpr = 3 * STRIDE_S_I

        STRIDE_REM_H: tl.constexpr = 2 * 16
        STRIDE_S_H: tl.constexpr = (MAX_N2 + 1) * STRIDE_REM_H
        STRIDE_CLS_H: tl.constexpr = 3 * STRIDE_S_H

        rem = rem_i64.to(tl.uint32) if USE_U32 else rem_i64
        rem_n2 = tl.full(ci.shape, MAX_N2, dtype=tl.int32)
        need_par = tl.zeros(ci.shape, dtype=tl.int32)
        nib64 = tl.zeros(ci.shape, dtype=tl.uint64)

        for s in tl.static_range(3):
            is_half = s < n_half_stages
            h_row_base = wcls * STRIDE_CLS_H + s * STRIDE_S_H + rem_n2 * STRIDE_REM_H + need_par * 16
            hb = tl.zeros(ci.shape, dtype=tl.int32)
            for st in tl.static_range(4):
                mid = hb + (8 >> st)
                v = tl.load(cdf_half_ptr + h_row_base + mid, mask=is_half & (mid < 10), other=0, eviction_policy="evict_last")
                if USE_U32:
                    v = v.to(tl.uint32, bitcast=True)
                hb = tl.where((mid < 10) & (rem >= v), mid, hb)
            v0 = tl.load(cdf_half_ptr + h_row_base + hb, mask=is_half, other=0, eviction_policy="evict_last")
            if USE_U32:
                v0 = v0.to(tl.uint32, bitcast=True)
            hb = tl.where(rem >= v0, hb + 1, hb)
            h_prev = tl.load(cdf_half_ptr + h_row_base + tl.maximum(hb - 1, 0), mask=is_half & (hb > 0), other=0, eviction_policy="evict_last")
            if USE_U32:
                h_prev = h_prev.to(tl.uint32, bitcast=True)
            h_in = rem - h_prev
            h_cnt = tl.load(half4_cnt_ptr + hb, mask=is_half, other=1, eviction_policy="evict_last")
            h_cnt_t = h_cnt.to(tl.uint32) if USE_U32 else h_cnt.to(tl.int64)
            h_next_rem = h_in // h_cnt_t
            h_li = (h_in - h_next_rem * h_cnt_t).to(tl.int32)
            h_off = tl.load(half4_off_ptr + hb, mask=is_half, other=0, eviction_policy="evict_last")
            h_nib16 = tl.load(half4_lut_ptr + h_off + h_li, mask=is_half, other=0, eviction_policy="evict_last")
            h_dn2 = 1 + 2 * (hb >> 1)
            h_dpar = hb & 1

            is_int = ~is_half
            i_row_base = wcls * STRIDE_CLS_I + s * STRIDE_S_I + rem_n2 * STRIDE_REM_I + need_par * B_INT_PAD
            ib = tl.zeros(ci.shape, dtype=tl.int32)
            for st in tl.static_range(B_INT_STEPS):
                mid = ib + ((B_INT_PAD >> 1) >> st)
                v = tl.load(cdf_int_ptr + i_row_base + mid, mask=is_int & (mid <= MAX_N2), other=0, eviction_policy="evict_last")
                if USE_U32:
                    v = v.to(tl.uint32, bitcast=True)
                ib = tl.where((mid <= MAX_N2) & (rem >= v), mid, ib)
            iv0 = tl.load(cdf_int_ptr + i_row_base + ib, mask=is_int, other=0, eviction_policy="evict_last")
            if USE_U32:
                iv0 = iv0.to(tl.uint32, bitcast=True)
            ib = tl.where(rem >= iv0, ib + 1, ib)
            i_prev = tl.load(cdf_int_ptr + i_row_base + tl.maximum(ib - 1, 0), mask=is_int & (ib > 0), other=0, eviction_policy="evict_last")
            if USE_U32:
                i_prev = i_prev.to(tl.uint32, bitcast=True)
            i_in = rem - i_prev
            i_cnt = tl.load(int4_cnt_ptr + ib, mask=is_int, other=1, eviction_policy="evict_last")
            i_cnt_t = i_cnt.to(tl.uint32) if USE_U32 else i_cnt.to(tl.int64)
            i_next_rem = i_in // i_cnt_t
            i_li = (i_in - i_next_rem * i_cnt_t).to(tl.int32)
            i_off = tl.load(int4_off_ptr + ib, mask=is_int, other=0, eviction_policy="evict_last")
            i_nib16 = tl.load(int4_lut_ptr + i_off + i_li, mask=is_int, other=0, eviction_policy="evict_last")
            i_dn2 = ib
            i_dpar = ib & 1

            rem = tl.where(is_half, h_next_rem, i_next_rem)
            rem_n2 = rem_n2 - tl.where(is_half, h_dn2, i_dn2)
            need_par = need_par ^ tl.where(is_half, h_dpar, i_dpar)
            nib16 = tl.where(is_half, h_nib16, i_nib16).to(tl.uint64)
            nib64 = nib64 | (nib16 << (s * 16))

        is_h3 = 3 < n_half_stages
        rem3 = rem.to(tl.int32)
        h3_nib = tl.load(half4_lut_ptr + need_par * 128 + rem3, mask=is_h3, other=0, eviction_policy="evict_last")
        i3_base = tl.load(int4_par_base_ptr + need_par, mask=~is_h3, other=0, eviction_policy="evict_last")
        i3_nib = tl.load(int4_lut_ptr + i3_base + rem3, mask=~is_h3, other=0, eviction_policy="evict_last")
        nib64 = nib64 | (tl.where(is_h3, h3_nib, i3_nib).to(tl.uint64) << 48)
        return _unpermute_nib64_to_u32_pair(nib64, ip64)

    @triton.jit
    def _triton_unpack_bw16_4x4_nibbles_kernel(
        packed_u8_ptr,
        half4_lut_ptr,
        half4_off_ptr,
        half4_cnt_ptr,
        int4_lut_ptr,
        int4_par_base_ptr,
        int4_off_ptr,
        int4_cnt_ptr,
        coset_offsets_ptr,
        coset_wcls_ptr,
        inv_perm64_ptr,
        cdf_int_ptr,
        cdf_half_ptr,
        out_i32_ptr,
        n_rows,
        stride_p_row,
        stride_o_i32_row,
        BITS: tl.constexpr,
        MAX_N2: tl.constexpr,
        B_INT_PAD: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        codes = _load_bw16_codes_block(packed_u8_ptr, r_offs, r_mask, pid_g, stride_p_row, BITS=BITS)
        lo_u32, hi_u32 = _unrank_subblock4x4_device(
            codes, half4_lut_ptr, half4_off_ptr, half4_cnt_ptr, int4_lut_ptr, int4_par_base_ptr,
            int4_off_ptr, int4_cnt_ptr, coset_offsets_ptr, coset_wcls_ptr, inv_perm64_ptr,
            cdf_int_ptr, cdf_half_ptr, BITS=BITS, MAX_N2=MAX_N2, B_INT_PAD=B_INT_PAD,
        )
        paired = tl.reshape(tl.join(lo_u32.to(tl.int32, bitcast=True), hi_u32.to(tl.int32, bitcast=True)), (BLOCK_R, 32))
        w_offs = tl.arange(0, 32)
        tl.store(
            out_i32_ptr + r_offs[:, None] * stride_o_i32_row + (pid_g * 32 + w_offs)[None, :],
            paired,
            mask=r_mask[:, None],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _triton_unpack_bw16_4x4_bf16_kernel(
        packed_u8_ptr,
        scale_ptr,
        half4_lut_ptr,
        half4_off_ptr,
        half4_cnt_ptr,
        int4_lut_ptr,
        int4_par_base_ptr,
        int4_off_ptr,
        int4_cnt_ptr,
        coset_offsets_ptr,
        coset_wcls_ptr,
        inv_perm64_ptr,
        cdf_int_ptr,
        cdf_half_ptr,
        out_bf16_ptr,
        n_rows,
        stride_p_row,
        stride_s_row,
        stride_o_row,
        alpha_w,
        BITS: tl.constexpr,
        MAX_N2: tl.constexpr,
        B_INT_PAD: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        codes = _load_bw16_codes_block(packed_u8_ptr, r_offs, r_mask, pid_g, stride_p_row, BITS=BITS)
        lo_u32, hi_u32 = _unrank_subblock4x4_device(
            codes, half4_lut_ptr, half4_off_ptr, half4_cnt_ptr, int4_lut_ptr, int4_par_base_ptr,
            int4_off_ptr, int4_cnt_ptr, coset_offsets_ptr, coset_wcls_ptr, inv_perm64_ptr,
            cdf_int_ptr, cdf_half_ptr, BITS=BITS, MAX_N2=MAX_N2, B_INT_PAD=B_INT_PAD,
        )
        s = tl.load(scale_ptr + r_offs * stride_s_row + pid_g, mask=r_mask, other=0.0).to(tl.float32) * alpha_w
        paired_u32 = tl.reshape(tl.join(lo_u32, hi_u32), (BLOCK_R, 32))
        w32 = tl.arange(0, 32)
        base_out = out_bf16_ptr + r_offs[:, None] * stride_o_row + (pid_g * 256 + w32 * 8)[None, :]
        for nib_i in tl.static_range(8):
            n = (paired_u32 >> (nib_i * 4)) & 0xF
            val = (_e2m1_nib_to_f32(n) * s[:, None]).to(tl.bfloat16)
            tl.store(base_out + nib_i, val, mask=r_mask[:, None], eviction_policy="evict_first")

    @triton.jit
    def _triton_unpack_bw16_4x4_int8_kernel(
        packed_u8_ptr,
        ratio_ptr,
        half4_lut_ptr,
        half4_off_ptr,
        half4_cnt_ptr,
        int4_lut_ptr,
        int4_par_base_ptr,
        int4_off_ptr,
        int4_cnt_ptr,
        coset_offsets_ptr,
        coset_wcls_ptr,
        inv_perm64_ptr,
        cdf_int_ptr,
        cdf_half_ptr,
        out_i32_ptr,
        n_rows,
        stride_p_row,
        stride_ratio_row,
        stride_o_i32_row,
        BITS: tl.constexpr,
        MAX_N2: tl.constexpr,
        B_INT_PAD: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused `Λ_16 (subblock_4x4) -> Per-Row INT8` Triton kernel (1 B/elem coalesced int32 writes)."""
        pid_r = tl.program_id(0)
        pid_g = tl.program_id(1)
        r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        codes = _load_bw16_codes_block(packed_u8_ptr, r_offs, r_mask, pid_g, stride_p_row, BITS=BITS)
        lo_u32, hi_u32 = _unrank_subblock4x4_device(
            codes, half4_lut_ptr, half4_off_ptr, half4_cnt_ptr, int4_lut_ptr, int4_par_base_ptr,
            int4_off_ptr, int4_cnt_ptr, coset_offsets_ptr, coset_wcls_ptr, inv_perm64_ptr,
            cdf_int_ptr, cdf_half_ptr, BITS=BITS, MAX_N2=MAX_N2, B_INT_PAD=B_INT_PAD,
        )
        ratio = tl.load(ratio_ptr + r_offs * stride_ratio_row + pid_g, mask=r_mask, other=0.0).to(tl.float32)
        paired_u32 = tl.reshape(tl.join(lo_u32, hi_u32), (BLOCK_R, 32))
        w_lo = tl.zeros((BLOCK_R, 32), dtype=tl.uint32)
        w_hi = tl.zeros((BLOCK_R, 32), dtype=tl.uint32)
        for j in tl.static_range(4):
            n_lo = (paired_u32 >> (j * 4)) & 0xF
            v_lo = _e2m1_nib_to_f32(n_lo) * ratio[:, None]
            q_lo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v_lo), -127.0), 127.0).to(tl.int32)
            w_lo = w_lo | ((q_lo & 0xFF).to(tl.uint32) << (j * 8))

            n_hi = (paired_u32 >> ((j + 4) * 4)) & 0xF
            v_hi = _e2m1_nib_to_f32(n_hi) * ratio[:, None]
            q_hi = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v_hi), -127.0), 127.0).to(tl.int32)
            w_hi = w_hi | ((q_hi & 0xFF).to(tl.uint32) << (j * 8))

        packed_i32 = tl.reshape(
            tl.join(w_lo.to(tl.int32, bitcast=True), w_hi.to(tl.int32, bitcast=True)),
            (BLOCK_R, 64),
        )
        w64 = tl.arange(0, 64)
        tl.store(
            out_i32_ptr + r_offs[:, None] * stride_o_i32_row + (pid_g * 64 + w64)[None, :],
            packed_i32,
            mask=r_mask[:, None],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _triton_i32_rowcol_lr_bias_bf16_kernel(
        in_i32_ptr,
        sx_ptr,
        sw_ptr,
        xv_ptr,
        u_ptr,
        bias_ptr,
        out_bf16_ptr,
        m,
        n,
        stride_im,
        stride_xvm,
        stride_un,
        stride_om,
        HAS_LR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        RANK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Single-pass fused `int32 * s_x * s_w + (xv @ U^T) + bias -> BF16` Tensor-Core epilogue."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = rm < m
        n_mask = rn < n
        mask = m_mask[:, None] & n_mask[None, :]

        acc = tl.load(in_i32_ptr + rm[:, None] * stride_im + rn[None, :], mask=mask, other=0).to(tl.float32)
        sx = tl.load(sx_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
        y = acc * (sx[:, None] * sw[None, :])

        if HAS_LR:
            rk = tl.arange(0, RANK)
            xv_t = tl.load(xv_ptr + rm[:, None] * stride_xvm + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
            u_t = tl.load(u_ptr + rn[:, None] * stride_un + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            y = y + tl.dot(xv_t, tl.trans(u_t), out_dtype=tl.float32)

        if HAS_BIAS:
            b = tl.load(bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
            y = y + b[None, :]

        tl.store(out_bf16_ptr + rm[:, None] * stride_om + rn[None, :], y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _triton_i32_rescale_bias_scatter_cols_bf16_kernel(
        in_i32_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        slice_idx_ptr,
        y_inout_ptr,
        m,
        n_patch,
        stride_im,
        stride_ym,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Zero-clone fused `int32 rescale + bias + direct in-place overwrite` into `y[:, slice_idx]`."""
        pid_m = tl.program_id(0)
        pid_p = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rp = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        m_mask = rm < m
        p_mask = rp < n_patch
        mask = m_mask[:, None] & p_mask[None, :]

        acc = tl.load(in_i32_ptr + rm[:, None] * stride_im + rp[None, :], mask=mask, other=0).to(tl.float32)
        sx = tl.load(sx_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + rp, mask=p_mask, other=0.0).to(tl.float32)
        y = acc * (sx[:, None] * sw[None, :])
        if HAS_BIAS:
            b = tl.load(bias_ptr + rp, mask=p_mask, other=0.0).to(tl.float32)
            y = y + b[None, :]
        dst_cols = tl.load(slice_idx_ptr + rp, mask=p_mask, other=0).to(tl.int64)
        tl.store(y_inout_ptr + rm[:, None] * stride_ym + dst_cols[None, :], y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _triton_gather_quant_rowwise_int8_kernel(
        x_ptr,
        slice_idx_ptr,
        out_i8_ptr,
        scale_ptr,
        n_cols,
        stride_xr,
        stride_or,
        BLOCK_C: tl.constexpr,
    ):
        """Fused column gather (`x[:, slice_idx]`) + per-row symmetric `INT8` quantizer."""
        row = tl.program_id(0)
        x_row = x_ptr + row * stride_xr
        o_row = out_i8_ptr + row * stride_or

        amax = tl.zeros((), dtype=tl.float32)
        for off in range(0, n_cols, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            mask = cols < n_cols
            src_c = tl.load(slice_idx_ptr + cols, mask=mask, other=0).to(tl.int64)
            v = tl.load(x_row + src_c, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))

        scale = tl.maximum(amax * (1.0 / 127.0), 1e-12)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)

        for off in range(0, n_cols, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            mask = cols < n_cols
            src_c = tl.load(slice_idx_ptr + cols, mask=mask, other=0).to(tl.int64)
            v = tl.load(x_row + src_c, mask=mask, other=0.0).to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(v * inv_scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(o_row + cols, q, mask=mask)


# =============================================================================
# 5. High-Level Ops (CPU-Safe Fallback + Fast SM120 GPU Dispatch)
# =============================================================================

@torch.no_grad()
def rht256_bf16(
    x: torch.Tensor,
    *,
    seed: int = DEFAULT_RHT_SEED,
    signs: Optional[torch.Tensor] = None,
    inverse: bool = False,
    use_triton: bool = True,
    block_r: int = 16,
) -> torch.Tensor:
    if not (use_triton and _TRITON_AVAILABLE and x.is_cuda):
        return rht256_rows_ref(x, seed=seed, signs=signs, inverse=inverse)
    orig_shape = x.shape
    in_f = int(orig_shape[-1])
    if in_f % 256 != 0:
        raise ValueError(f"rht256_bf16 requires last dim multiple of 256, got {in_f}")
    x2 = x.reshape(-1, in_f).contiguous()
    n_rows = int(x2.shape[0])
    s = (
        signs.to(device=x.device, dtype=torch.float32).contiguous()
        if signs is not None
        else get_rht_signs(256, seed=seed, device=x.device)
    )
    h16 = get_h16_matrix(x.device, dtype=torch.float32)
    out = torch.empty((n_rows, in_f), device=x.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(n_rows, block_r), in_f // 256)
    _triton_rht256_bf16_kernel[grid](
        x2, s, h16, out, n_rows, x2.stride(0), out.stride(0),
        BLOCK_R=block_r, INVERSE=bool(inverse), num_warps=4,
    )
    return out.reshape(orig_shape).to(dtype=x.dtype)


@torch.no_grad()
def quantize_rowwise_int8(x: torch.Tensor, *, use_triton: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row `INT8` (`[-127, 127]`) quantization with FP32 row scales `[M]`."""
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    m, k = int(x2.shape[0]), int(x2.shape[1])
    if use_triton and _TRITON_AVAILABLE and x2.is_cuda:
        out_i8 = torch.empty((m, k), device=x2.device, dtype=torch.int8)
        scale = torch.empty((m,), device=x2.device, dtype=torch.float32)
        _triton_quant_rowwise_int8_kernel[(m,)](
            x2, out_i8, scale, k, x2.stride(0), out_i8.stride(0),
            BLOCK_C=1024, num_warps=4,
        )
        return out_i8, scale
    xf = x2.float()
    amax = xf.abs().amax(dim=1).clamp(min=1e-12)
    scale = (amax / 127.0).clamp(min=1e-12)
    q = torch.round(xf / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


@torch.no_grad()
def dequantize_rowwise_bf16(w_q: torch.Tensor, s_w: torch.Tensor, *, use_triton: bool = True) -> torch.Tensor:
    n, k = int(w_q.shape[0]), int(w_q.shape[1])
    if use_triton and _TRITON_AVAILABLE and w_q.is_cuda:
        out = torch.empty((n, k), device=w_q.device, dtype=torch.bfloat16)
        grid = (triton.cdiv(n, 32), triton.cdiv(k, 128))
        _triton_dequant_rowwise_to_bf16_kernel[grid](
            w_q, s_w, out, n, k, w_q.stride(0), out.stride(0),
            BLOCK_R=32, BLOCK_C=128, num_warps=4,
        )
        return out
    return (w_q.float() * s_w.float()[:, None]).to(torch.bfloat16)


@torch.no_grad()
def forward_int8_w8a8_safe(
    x2d: torch.Tensor,
    w_i8: torch.Tensor,
    s_w: torch.Tensor,
    *,
    do_rht_in: bool = False,
    seed_in: int = DEFAULT_RHT_SEED,
    do_rht_out_inv: bool = False,
    seed_out: int = DEFAULT_OUT_RHT_SEED,
    use_triton: bool = True,
) -> torch.Tensor:
    """`W8A8` INT8 Tensor Core forward (`torch._int_mm` + fused rescale) safe for ANY `M` & `K`, plus exact CPU fallback."""
    xr = rht256_bf16(x2d, seed=seed_in, inverse=False, use_triton=use_triton) if do_rht_in else x2d
    x_i8, s_x = quantize_rowwise_int8(xr, use_triton=use_triton)
    m, k = int(x_i8.shape[0]), int(x_i8.shape[1])
    n = int(w_i8.shape[0])

    if x_i8.is_cuda and (k % 8 == 0) and (n % 8 == 0):
        need_pad = (m <= 16) or (m % 8 != 0)
        if need_pad:
            m_pad = max(24, ((m + 7) // 8) * 8)
            x_pad = torch.zeros((m_pad, k), device=x_i8.device, dtype=torch.int8)
            x_pad[:m] = x_i8
            out_i32 = torch._int_mm(x_pad, w_i8.t())[:m].contiguous()
            del x_pad
        else:
            out_i32 = torch._int_mm(x_i8, w_i8.t())

        y = torch.empty((m, n), device=x_i8.device, dtype=torch.bfloat16)
        if use_triton and _TRITON_AVAILABLE:
            grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
            _triton_i32_rowcol_rescale_bf16_kernel[grid](
                out_i32, s_x, s_w, y, m, n, out_i32.stride(0), y.stride(0),
                BLOCK_M=64, BLOCK_N=64, num_warps=4,
            )
        else:
            y = (out_i32.float() * (s_x[:, None] * s_w[None, :])).to(torch.bfloat16)
    else:
        out_i32 = torch.matmul(x_i8.to(torch.int32), w_i8.to(torch.int32).t())
        y = (out_i32.float() * (s_x[:, None] * s_w[None, :])).to(torch.bfloat16)

    if do_rht_out_inv:
        y = rht256_bf16(y, seed=seed_out, inverse=True, use_triton=use_triton)
    return y


@torch.no_grad()
def forward_int8_w8a16_safe(
    x2d: torch.Tensor,
    w_i8: torch.Tensor,
    s_w: torch.Tensor,
    *,
    do_rht_in: bool = False,
    seed_in: int = DEFAULT_RHT_SEED,
    do_rht_out_inv: bool = False,
    seed_out: int = DEFAULT_OUT_RHT_SEED,
    use_triton: bool = True,
) -> torch.Tensor:
    """`W8A16` per-row INT8 dequant + BF16/FP32 GEMM (exact CPU + CUDA fallback)."""
    xr = rht256_bf16(x2d, seed=seed_in, inverse=False, use_triton=use_triton) if do_rht_in else x2d
    w_bf16 = dequantize_rowwise_bf16(w_i8, s_w, use_triton=use_triton)
    if xr.is_cuda:
        y = torch.mm(xr.to(torch.bfloat16), w_bf16.t())
    else:
        y = torch.mm(xr.float(), w_bf16.float().t()).to(torch.bfloat16)
    if do_rht_out_inv:
        y = rht256_bf16(y, seed=seed_out, inverse=True, use_triton=use_triton)
    return y


@torch.no_grad()
def unpack_lambda16_rotated_weight(
    packed_codes: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bits: int = DEFAULT_BITS,
    alpha_w: float = 1.0,
    group_size: int = DEFAULT_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
    use_triton: bool = True,
) -> torch.Tensor:
    """Unpack `Λ_16 ∩ E2M1` (`subblock_4x4`) codes + `E4M3/256` scales to rotated float `[out_f, eff_in]`."""
    out_f = int(packed_codes.shape[0])
    b_grp = int(BW16_SPECS[bits]["bytes_per_group256"])
    n_groups = int(packed_codes.shape[1]) // b_grp
    eff_in = n_groups * group_size

    if use_triton and _TRITON_AVAILABLE and packed_codes.is_cuda and group_size == 256:
        s_f32 = weight_scale.to(device=packed_codes.device, dtype=torch.float32).contiguous()
        out_bf16 = torch.empty((out_f, eff_in), device=packed_codes.device, dtype=torch.bfloat16)
        tbl = get_bw16_subblock4x4_tables_gpu(bits, packed_codes.device)
        grid = (triton.cdiv(out_f, 16), n_groups)
        _triton_unpack_bw16_4x4_bf16_kernel[grid](
            packed_codes,
            s_f32,
            tbl.half4_lut_u16,
            tbl.half4_bkt_off,
            tbl.half4_bkt_cnt,
            tbl.int4_lut_u16,
            tbl.int4_par_base,
            tbl.int4_bkt_off,
            tbl.int4_bkt_cnt,
            tbl.coset_offsets,
            tbl.coset_wcls,
            tbl.inv_perm64,
            tbl.cdf_int,
            tbl.cdf_half,
            out_bf16,
            out_f,
            packed_codes.stride(0),
            s_f32.stride(0),
            out_bf16.stride(0),
            float(alpha_w),
            BITS=bits,
            MAX_N2=tbl.max_norm2,
            B_INT_PAD=tbl.b_int_pad,
            BLOCK_R=16,
            num_warps=4,
        )
        return out_bf16 if dtype == torch.bfloat16 else out_bf16.to(dtype=dtype)

    codes = unpack_bw16_codes(packed_codes.detach().cpu(), bits=bits).numpy()
    q_unscaled = torch.from_numpy(decode_bw16_subblock4x4_cpu(codes.reshape(-1), bits=bits)).to(
        device=packed_codes.device, dtype=torch.float32
    ).reshape(out_f, eff_in)
    s_true = weight_scale.to(device=packed_codes.device, dtype=torch.float32) * float(alpha_w)
    q_rot = (q_unscaled.reshape(out_f, n_groups, group_size) * s_true.unsqueeze(-1)).reshape(out_f, eff_in)
    return q_rot.to(dtype=dtype)


@torch.no_grad()
def unpack_lambda16_to_e2m1_nibbles(
    packed_codes: torch.Tensor,
    *,
    bits: int = DEFAULT_BITS,
    use_triton: bool = True,
) -> torch.Tensor:
    """Unpack `Λ_16 ∩ E2M1` codes straight to packed Blackwell `FP4 E2M1` nibbles `uint8 [out_f, eff_in // 2]`."""
    out_f = int(packed_codes.shape[0])
    b_grp = int(BW16_SPECS[bits]["bytes_per_group256"])
    n_groups = int(packed_codes.shape[1]) // b_grp
    eff_in = n_groups * 256

    if use_triton and _TRITON_AVAILABLE and packed_codes.is_cuda:
        out_u8 = torch.empty((out_f, eff_in // 2), device=packed_codes.device, dtype=torch.uint8)
        out_i32 = out_u8.view(torch.int32)
        tbl = get_bw16_subblock4x4_tables_gpu(bits, packed_codes.device)
        block_r = 16
        grid = (triton.cdiv(out_f, block_r), n_groups)
        _triton_unpack_bw16_4x4_nibbles_kernel[grid](
            packed_codes,
            tbl.half4_lut_u16,
            tbl.half4_bkt_off,
            tbl.half4_bkt_cnt,
            tbl.int4_lut_u16,
            tbl.int4_par_base,
            tbl.int4_bkt_off,
            tbl.int4_bkt_cnt,
            tbl.coset_offsets,
            tbl.coset_wcls,
            tbl.inv_perm64,
            tbl.cdf_int,
            tbl.cdf_half,
            out_i32,
            out_f,
            packed_codes.stride(0),
            out_i32.stride(0),
            BITS=bits,
            MAX_N2=tbl.max_norm2,
            B_INT_PAD=tbl.b_int_pad,
            BLOCK_R=block_r,
            num_warps=4,
        )
        return out_u8

    codes = unpack_bw16_codes(packed_codes.detach().cpu(), bits=bits).numpy()
    q_unscaled = torch.from_numpy(decode_bw16_subblock4x4_cpu(codes.reshape(-1), bits=bits)).reshape(out_f, eff_in)
    return e8ops.encode_e2m1_nibbles_torch(q_unscaled).to(device=packed_codes.device)


_BW16_MAX_ABS_E2M1: Dict[int, float] = {28: 3.0, 32: 3.0, 36: 4.0}
_E2M1_EXACT_INT8_MULT: int = 20


@torch.no_grad()
def compute_lambda16_w4a8_row_scales(
    weight_scale: torch.Tensor,
    alpha_w: float,
    *,
    bits: int = DEFAULT_BITS,
    exact_row_amax: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-row `INT8` scale `s_row [N]` and per-group ratio `ratio [N, G] = s[r,g] / s_row[r]`."""
    s_true = weight_scale.detach().float() * float(alpha_w)
    s_max = s_true.amax(dim=1)
    s_min = s_true.amin(dim=1)
    if exact_row_amax is not None:
        row_scale = (exact_row_amax.detach().to(device=s_true.device, dtype=torch.float32) / 127.0).clamp(min=1e-12)
    else:
        max_q = float(_BW16_MAX_ABS_E2M1.get(int(bits), 6.0))
        row_scale_ub = (max_q * s_max / 127.0).clamp(min=1e-12)
        is_uniform = (s_max - s_min) <= (1e-7 * s_max.clamp(min=1e-12))
        row_scale_exact20 = (s_max / float(_E2M1_EXACT_INT8_MULT)).clamp(min=1e-12)
        row_scale = torch.where(is_uniform, row_scale_exact20, row_scale_ub)
    ratio = (s_true / row_scale[:, None]).contiguous()
    return row_scale.contiguous(), ratio


@torch.no_grad()
def triton_unpack_lambda16_int8(
    packed_codes: torch.Tensor,
    group_to_row_ratio: torch.Tensor,
    *,
    bits: int = DEFAULT_BITS,
    use_triton: bool = True,
) -> torch.Tensor:
    """Fused `Λ_16 (subblock_4x4) -> Per-Row INT8` unpacker (`1 B/elem` coalesced writes on GPU, exact ref on CPU)."""
    b_grp = int(BW16_SPECS[bits]["bytes_per_group256"])
    out_f, p_cols = int(packed_codes.shape[0]), int(packed_codes.shape[1])
    n_groups = p_cols // b_grp
    eff_in = n_groups * 256

    if use_triton and _TRITON_AVAILABLE and packed_codes.is_cuda:
        out_i8 = torch.empty((out_f, eff_in), device=packed_codes.device, dtype=torch.int8)
        ratio_f32 = (
            group_to_row_ratio
            if (group_to_row_ratio.dtype == torch.float32 and group_to_row_ratio.is_contiguous())
            else group_to_row_ratio.to(device=packed_codes.device, dtype=torch.float32).contiguous()
        )
        out_i32 = out_i8.view(torch.int32)
        tbl = get_bw16_subblock4x4_tables_gpu(bits, packed_codes.device)
        grid = (triton.cdiv(out_f, 16), n_groups)
        _triton_unpack_bw16_4x4_int8_kernel[grid](
            packed_codes,
            ratio_f32,
            tbl.half4_lut_u16,
            tbl.half4_bkt_off,
            tbl.half4_bkt_cnt,
            tbl.int4_lut_u16,
            tbl.int4_par_base,
            tbl.int4_bkt_off,
            tbl.int4_bkt_cnt,
            tbl.coset_offsets,
            tbl.coset_wcls,
            tbl.inv_perm64,
            tbl.cdf_int,
            tbl.cdf_half,
            out_i32,
            out_f,
            packed_codes.stride(0),
            ratio_f32.stride(0),
            out_i32.stride(0),
            BITS=bits,
            MAX_N2=tbl.max_norm2,
            B_INT_PAD=tbl.b_int_pad,
            BLOCK_R=16,
            num_warps=4,
        )
        return out_i8

    codes = unpack_bw16_codes(packed_codes.detach().cpu(), bits=bits).numpy()
    q_unscaled = torch.from_numpy(decode_bw16_subblock4x4_cpu(codes.reshape(-1), bits=bits)).to(
        device=packed_codes.device, dtype=torch.float32
    ).reshape(out_f, n_groups, 256)
    ratio_f32 = group_to_row_ratio.to(device=packed_codes.device, dtype=torch.float32)
    q_i8 = torch.round(q_unscaled * ratio_f32.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q_i8.reshape(out_f, eff_in).contiguous()


@torch.no_grad()
def _int_mm_padded_safe(x_i8: torch.Tensor, w_i8: torch.Tensor) -> torch.Tensor:
    """Static-shape `torch._int_mm(x_i8, w_i8.T)` safe for ANY `M` on CUDA, exact int32 matmul on CPU."""
    m, k = int(x_i8.shape[0]), int(x_i8.shape[1])
    n = int(w_i8.shape[0])
    if x_i8.is_cuda and (k % 8 == 0) and (n % 8 == 0):
        if (m <= 16) or (m % 8 != 0):
            m_pad = max(24, ((m + 7) // 8) * 8)
            x_pad = torch.zeros((m_pad, k), device=x_i8.device, dtype=torch.int8)
            x_pad[:m] = x_i8
            return torch._int_mm(x_pad, w_i8.t())[:m].contiguous()
        return torch._int_mm(x_i8, w_i8.t())
    return torch.matmul(x_i8.to(torch.int32), w_i8.to(torch.int32).t())


@torch.no_grad()
def apply_i32_rowcol_lr_bias_epilogue(
    out_i32: torch.Tensor,
    s_x: torch.Tensor,
    s_w: torch.Tensor,
    *,
    xv: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_triton: bool = True,
) -> torch.Tensor:
    """Single-pass fused `out_i32 * s_x[:, None] * s_w[None, :] + (xv @ U^T) + bias -> out_dtype`."""
    m, n = int(out_i32.shape[0]), int(out_i32.shape[1])
    has_lr = (xv is not None) and (u is not None) and int(u.shape[1]) > 0
    rank = int(u.shape[1]) if (has_lr and u is not None) else 0
    has_bias = bias is not None

    if (
        use_triton
        and _TRITON_AVAILABLE
        and out_i32.is_cuda
        and out_dtype == torch.bfloat16
        and ((not has_lr) or (rank in (16, 32, 64)))
    ):
        y = torch.empty((m, n), device=out_i32.device, dtype=torch.bfloat16)
        xv_arg = xv.contiguous() if (has_lr and xv is not None) else y
        u_arg = u.contiguous() if (has_lr and u is not None) else y
        b_arg = bias.to(device=out_i32.device, dtype=torch.float32).contiguous() if (has_bias and bias is not None) else s_w
        grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
        _triton_i32_rowcol_lr_bias_bf16_kernel[grid](
            out_i32, s_x, s_w, xv_arg, u_arg, b_arg, y, m, n,
            out_i32.stride(0), xv_arg.stride(0) if has_lr else 1, u_arg.stride(0) if has_lr else 1, y.stride(0),
            HAS_LR=has_lr, HAS_BIAS=has_bias, RANK=rank if has_lr else 16,
            BLOCK_M=64, BLOCK_N=64, num_warps=4,
        )
        return y

    y_f32 = out_i32.float() * (s_x.float()[:, None] * s_w.float()[None, :])
    if has_lr and xv is not None and u is not None:
        y_f32 = y_f32 + torch.matmul(xv.float(), u.float().t())
    if has_bias and bias is not None:
        y_f32 = y_f32 + bias.to(device=out_i32.device, dtype=torch.float32)
    return y_f32.to(dtype=out_dtype)


@torch.no_grad()
def gather_quantize_rowwise_int8(
    x2d: torch.Tensor,
    slice_idx_i64: torch.Tensor,
    *,
    use_triton: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused `x2d[:, slice_idx]` gather + symmetric per-row `INT8` quantization (1 Triton kernel on GPU)."""
    m = int(x2d.shape[0])
    n_cols = int(slice_idx_i64.numel())
    if use_triton and _TRITON_AVAILABLE and x2d.is_cuda:
        out_i8 = torch.empty((m, n_cols), device=x2d.device, dtype=torch.int8)
        scale = torch.empty((m,), device=x2d.device, dtype=torch.float32)
        block_c = 256 if n_cols <= 256 else (512 if n_cols <= 512 else 1024)
        _triton_gather_quant_rowwise_int8_kernel[(m,)](
            x2d, slice_idx_i64, out_i8, scale, n_cols, x2d.stride(0), out_i8.stride(0),
            BLOCK_C=block_c, num_warps=4,
        )
        return out_i8, scale
    x_sub = x2d.index_select(1, slice_idx_i64).contiguous()
    return quantize_rowwise_int8(x_sub, use_triton=use_triton)


@torch.no_grad()
def forward_lambda16_w4a8_safe(
    x2d: torch.Tensor,
    packed_codes: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bits: int = DEFAULT_BITS,
    alpha_w: float = 1.0,
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed: int = DEFAULT_RHT_SEED,
    use_triton: bool = True,
    weight_lr_u: Optional[torch.Tensor] = None,
    weight_lr_v: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    w4a8_row_scale: Optional[torch.Tensor] = None,
    w4a8_group_ratio: Optional[torch.Tensor] = None,
    return_act_int8: bool = False,
) -> Any:
    """Fused SM120 `Λ_16 -> INT8` + `torch._int_mm` `W4A8` forward with fused LR+bias epilogue.

    On CUDA (`M >= 16`, `K % 256 == 0`, `N % 8 == 0`): runs true SM120 fused Triton `Λ_16 -> INT8`
    (`1 B/elem` coalesced writes) + native `torch._int_mm` + single-pass fused rescale/LR/bias epilogue.
    On CPU or tiny `M < 16`: exact integer/float reference semantics with zero CUDA dependency.
    """
    dev = x2d.device
    run_dtype = x2d.dtype
    m_rows, in_f = int(x2d.shape[0]), int(x2d.shape[1])
    n_out = int(packed_codes.shape[0])
    b_grp = int(BW16_SPECS[bits]["bytes_per_group256"])
    eff_in = (int(packed_codes.shape[1]) // b_grp) * group_size
    x_pad = F.pad(x2d, (0, eff_in - in_f), value=0.0) if eff_in > in_f else x2d
    x_rot = rht256_bf16(x_pad, seed=rht_seed, inverse=False, use_triton=use_triton)
    x_i8, s_x = quantize_rowwise_int8(x_rot, use_triton=use_triton)

    use_fused_int8_tc = (
        (group_size == 256)
        and (eff_in % 256 == 0)
        and (n_out % 8 == 0)
        and (not x2d.is_cuda or m_rows >= 16)
    )
    if use_fused_int8_tc:
        if w4a8_row_scale is None or w4a8_group_ratio is None:
            w4a8_row_scale, w4a8_group_ratio = compute_lambda16_w4a8_row_scales(
                weight_scale, alpha_w, bits=bits
            )
        w_i8 = triton_unpack_lambda16_int8(
            packed_codes, w4a8_group_ratio, bits=bits, use_triton=use_triton
        )
        out_i32 = _int_mm_padded_safe(x_i8, w_i8)
        xv: Optional[torch.Tensor] = None
        u_t: Optional[torch.Tensor] = None
        if weight_lr_u is not None and weight_lr_v is not None and int(weight_lr_u.shape[1]) > 0:
            u_t = _comfy_cast_to_device(weight_lr_u, dev, run_dtype)
            v_t = _comfy_cast_to_device(weight_lr_v, dev, run_dtype)
            xv = torch.matmul(x2d.float(), v_t.float()) if dev.type == "cpu" else torch.matmul(x2d, v_t)
        out = apply_i32_rowcol_lr_bias_epilogue(
            out_i32,
            s_x,
            w4a8_row_scale,
            xv=xv,
            u=u_t,
            bias=bias,
            out_dtype=run_dtype,
            use_triton=use_triton,
        )
        if return_act_int8:
            return out, x_i8, s_x
        return out

    # Tiny-M CUDA fallback (`M < 16` where `torch._int_mm` padding isn't needed)
    q_rot = unpack_lambda16_rotated_weight(
        packed_codes,
        weight_scale,
        bits=bits,
        alpha_w=alpha_w,
        group_size=group_size,
        dtype=torch.bfloat16 if x2d.is_cuda else torch.float32,
        use_triton=use_triton,
    )
    x_q = (x_i8.to(torch.float32) * s_x[:, None]).to(dtype=q_rot.dtype)
    out = torch.mm(x_q, q_rot.t()).to(dtype=run_dtype)
    if bias is not None:
        out = out + bias.to(device=dev, dtype=run_dtype)
    if weight_lr_u is not None and weight_lr_v is not None and int(weight_lr_u.shape[1]) > 0:
        u_t = _comfy_cast_to_device(weight_lr_u, dev, run_dtype)
        v_t = _comfy_cast_to_device(weight_lr_v, dev, run_dtype)
        out = out + torch.matmul(torch.matmul(x2d, v_t), u_t.t())
    if return_act_int8:
        return out, x_i8, s_x
    return out


# =============================================================================
# 6. Low-Rank LoRA Fast-Path Extractor for ComfyUI `LowVramPatch` / `weight_function`
# =============================================================================

def _extract_lowrank_lora_pairs_from_patch_list(
    patches: Sequence[Any],
    out_features: int,
    in_features: int,
) -> Optional[List[Tuple[torch.Tensor, torch.Tensor, float]]]:
    """If ALL entries in a ComfyUI `patches` list are pure linear low-rank LoRAs (no DoRA/mid/offset),
    return `[(up, down, scale), ...]` so crystal modules evaluate `y + sum(lora_i(x))` with ZERO dense dequant!
    Returns `None` if any patch requires diff/dense handling."""
    parsed = _extract_crystal_patches_from_patch_list(patches, out_features, in_features)
    if parsed is None:
        return None
    lora_pairs, diff_tensors = parsed
    if diff_tensors:
        return None
    return lora_pairs


def _extract_crystal_patches_from_patch_list(
    patches: Sequence[Any],
    out_features: int,
    in_features: int,
) -> Optional[Tuple[List[Tuple[torch.Tensor, torch.Tensor, float]], List[Tuple[torch.Tensor, float]]]]:
    """Extract BOTH pure low-rank LoRAs AND additive `"diff"` patches (e.g. `CCP6/DopeRef` sparse diff)
    from a ComfyUI `ModelPatcher.patches[key]` list without touching packed crystal weights.

    Returns `(lora_pairs, diff_pairs)` where:
      - `lora_pairs`: `[(up [out_f, r], down [r, in_f], scale), ...]`
      - `diff_pairs`: `[(diff_w [out_f, in_f], strength), ...]`
    Returns `None` if any entry is an unsupported patch kind (e.g. DoRA/offset/custom function).
    """
    lora_pairs: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
    diff_pairs: List[Tuple[torch.Tensor, float]] = []
    for p in patches:
        if not isinstance(p, (tuple, list)) or len(p) < 2:
            return None
        strength = float(p[0])
        v = p[1]
        strength_model = float(p[2]) if len(p) > 2 else 1.0
        offset = p[3] if len(p) > 3 else None
        function = p[4] if len(p) > 4 else None
        if strength_model != 1.0 or offset is not None or function is not None:
            return None
        if strength == 0.0:
            continue

        # Case 1: ComfyUI `LoRAAdapter` instance (duck-typed so ComfyUI is not required at import time)
        if getattr(v, "name", None) == "lora" and hasattr(v, "weights"):
            weights = v.weights
            if not isinstance(weights, (tuple, list)) or len(weights) < 3:
                return None
            up, down, alpha = weights[0], weights[1], weights[2]
            mid = weights[3] if len(weights) > 3 else None
            dora_scale = weights[4] if len(weights) > 4 else None
            reshape = weights[5] if len(weights) > 5 else None
            if mid is not None or dora_scale is not None or reshape is not None:
                return None
            if not (isinstance(up, torch.Tensor) and isinstance(down, torch.Tensor)):
                return None
            if up.ndim != 2 or down.ndim != 2:
                return None
            if int(up.shape[0]) != out_features or int(down.shape[1]) != in_features:
                return None
            rank = int(down.shape[0])
            if int(up.shape[1]) != rank or rank <= 0:
                return None
            alpha_val = float(alpha) if alpha is not None else float(rank)
            lora_pairs.append((up, down, strength * (alpha_val / float(rank))))
            continue

        # Case 2: Raw tuple `("lora", (up, down, alpha, ...))`
        if isinstance(v, (tuple, list)) and len(v) == 2 and v[0] == "lora":
            weights = v[1]
            if not isinstance(weights, (tuple, list)) or len(weights) < 2:
                return None
            up = weights[0]
            down = weights[1]
            alpha = weights[2] if len(weights) > 2 else None
            mid = weights[3] if len(weights) > 3 else None
            dora_scale = weights[4] if len(weights) > 4 else None
            if mid is not None or dora_scale is not None:
                return None
            if not (isinstance(up, torch.Tensor) and isinstance(down, torch.Tensor)):
                return None
            if up.ndim != 2 or down.ndim != 2:
                return None
            if int(up.shape[0]) != out_features or int(down.shape[1]) != in_features:
                return None
            rank = int(down.shape[0])
            if int(up.shape[1]) != rank or rank <= 0:
                return None
            alpha_val = float(alpha) if alpha is not None else float(rank)
            lora_pairs.append((up, down, strength * (alpha_val / float(rank))))
            continue

        # Case 3: Sparse / full `"diff"` patch (`("diff", (diff_tensor, ...))` or `(diff_tensor,)` — e.g. DopeRef)
        diff_t: Optional[torch.Tensor] = None
        if isinstance(v, (tuple, list)) and len(v) == 2 and v[0] == "diff" and isinstance(v[1], (tuple, list)) and len(v[1]) >= 1:
            cand = v[1][0]
            if isinstance(cand, torch.Tensor):
                diff_t = cand
        elif isinstance(v, (tuple, list)) and len(v) == 1 and isinstance(v[0], torch.Tensor):
            diff_t = v[0]
        if diff_t is not None and diff_t.ndim == 2 and tuple(diff_t.shape) == (out_features, in_features):
            diff_pairs.append((diff_t, strength))
            continue

        return None

    return lora_pairs, diff_pairs


# =============================================================================
# 7. Unified ComfyUI Leaf Module: `AlphaV03CrystalLinear`
# =============================================================================

class AlphaV03CrystalLinear(nn.Module):
    """ComfyUI memory-management-native leaf Linear for `Alpha v0.3` (`8.25 GB` `.safetensors`).

    Unifies ALL 4 Alpha v0.3 layer variants in a SINGLE leaf `nn.Module` (zero child modules with
    parameters) so `comfy.model_management.module_size()` reports exact bytes and `--lowvram`
    `partially_load` / `partially_unload` moves every crystal + head-patch + LoRA buffer atomically:
      - `crystal_kind == "dense"`: protected BF16/FP16/F32 spine / `token_refiner`
      - `crystal_kind == "lambda16"`: `Λ_16 ∩ E2M1` (`subblock_4x4`) + `E4M3/256` + `(U_base, V_base)`
      - `crystal_kind == "lambda16_head_patch"`: `Λ_16 ∩ E2M1` + Top-2% Causal Head `INT8` (`qkv_rows` / `out_cols`)
      - `crystal_kind == "corotated_int8"`: full `RHT-256` `INT8` or `ConvRot` `Double-RHT` `INT8` (`B48-B49` cliff)

    Supports zero-requantization Multi-LoRA residual overlays with zero-recapture in-place padded
    rank buffers `(lora_pad_u, lora_pad_v)` preserving `data_ptr()` across strength & swap updates!
    """

    comfy_force_forward: bool = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
        runtime_mode: str = "balanced_w4a8_early_sigma",
        bits: int = DEFAULT_BITS,
        algo: str = DEFAULT_ALGO,
        group_size: int = DEFAULT_GROUP_SIZE,
        rht_seed_in: int = DEFAULT_RHT_SEED,
        rht_seed_out: int = DEFAULT_OUT_RHT_SEED,
        use_triton_if_available: bool = True,
        full_int8_modes: Optional[Mapping[str, str]] = None,
        qkv_head_patches: Optional[Mapping[str, Sequence[int]]] = None,
        out_head_patches: Optional[Mapping[str, Sequence[int]]] = None,
    ) -> None:
        super().__init__()
        if runtime_mode not in VALID_RUNTIME_MODES:
            raise ValueError(f"Unsupported runtime_mode={runtime_mode!r}; expected one of {VALID_RUNTIME_MODES}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = compute_dtype
        self.runtime_mode = str(runtime_mode)
        self.active_precision_tier: str = (
            "hq" if runtime_mode == "max_w4a16_w8a16" else ("w4a8" if runtime_mode == "balanced_w4a8_early_sigma" else "fast")
        )
        self.bits = int(bits)
        self.algo = str(algo)
        self.group_size = int(group_size)
        self.rht_seed_in = int(rht_seed_in)
        self.rht_seed_out = int(rht_seed_out)
        self.use_triton_if_available = bool(use_triton_if_available)

        # Metadata hints used during `_load_from_state_dict`
        self._full_int8_modes: Dict[str, str] = dict(full_int8_modes or {})
        self._qkv_head_patches: Dict[str, List[int]] = {str(k): list(v) for k, v in (qkv_head_patches or {}).items()}
        self._out_head_patches: Dict[str, List[int]] = {str(k): list(v) for k, v in (out_head_patches or {}).items()}

        # ComfyUI CastWeightBiasOp / ModelPatcher compatibility surface
        self.comfy_cast_weights: bool = False
        self.weight_function: List[Callable[[torch.Tensor], torch.Tensor]] = []
        self.bias_function: List[Callable[[torch.Tensor], torch.Tensor]] = []
        self._combined_linear = None

        # Crystal state
        self.crystal_kind: str = "dense"
        self.convrot: bool = False
        self.alpha_w: float = 1.0
        self.head_patch_mode: Optional[str] = None  # "qkv_rows" | "out_cols" | None
        self.head_indices: Tuple[int, ...] = ()
        self.head_patch_rht_out: int = -1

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

        # Optional crystal buffers (registered persistently so `state_dict()` / `module_size()` / `.to()` track them!)
        self.register_buffer("weight_scale", None, persistent=True)
        self.register_buffer("weight_scale_alpha", None, persistent=True)
        self.register_buffer("weight_lr_u", None, persistent=True)
        self.register_buffer("weight_lr_v", None, persistent=True)
        self.register_buffer("head_patch_idx", None, persistent=True)
        self.register_buffer("head_patch_w_i8", None, persistent=True)
        self.register_buffer("head_patch_s_w", None, persistent=True)
        self.register_buffer("head_patch_b", None, persistent=True)

        # Pre-allocated zero-recapture LoRA padded buffers (persistent=True so `module_size()` & `.to()` include them!)
        self.register_buffer("lora_pad_u", None, persistent=True)
        self.register_buffer("lora_pad_v", None, persistent=True)
        # Optional additive sparse/dense diff residual (e.g. `CCP6/DopeRef` `"diff"` adapters — zero crystal mutation!)
        self.register_buffer("crystal_diff_w", None, persistent=True)
        self._lora_active: bool = False
        self._lora_fused_with_base: bool = False
        self._lora_active_rank: int = 0
        self._lora_plan_id: Optional[str] = None
        self._diff_active: bool = False

        # Non-persistent transient GPU caches (unconditionally cleared on `_apply` / offload / unload -> 0 B leak!)
        self._preswizzled_cache: Optional[Tuple[int, int, torch.device, torch.Tensor, float]] = None
        self._w4a8_scale_cache: Optional[Tuple[int, int, torch.device, torch.Tensor, torch.Tensor]] = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "AlphaV03CrystalLinear":
        """Unconditionally clear transient GPU caches whenever the module moves devices (0 B leak on offload!)."""
        self._preswizzled_cache = None
        self._w4a8_scale_cache = None
        return super()._apply(fn, recurse=recurse)

    def clear_runtime_caches(self) -> None:
        """Release any non-persistent CUDA pre-swizzled or W4A8 scale cache (guarantees 0.00 MiB dangling VRAM)."""
        self._preswizzled_cache = None
        self._w4a8_scale_cache = None

    def reset_parameters(self) -> None:
        return None

    @property
    def is_crystal(self) -> bool:
        return self.crystal_kind != "dense"

    @property
    def base_lr_rank(self) -> int:
        if self.weight_lr_u is not None and self.weight_lr_v is not None:
            return int(self.weight_lr_u.shape[1])
        return 0

    def resident_nbytes(self) -> int:
        """Exact resident byte count matching `comfy.model_management.module_size(self)`."""
        return sum(t.nbytes for t in self.state_dict().values())

    def crystal_sha256(self) -> str:
        """Cryptographic SHA-256 over immutable base crystal payload (excluding ephemeral LoRA overlays)."""
        h = hashlib.sha256()
        h.update(self.crystal_kind.encode("utf-8"))
        if self.weight is not None:
            h.update(_tensor_sha256(self.weight).encode("ascii"))
        for buf_name in (
            "weight_scale",
            "weight_scale_alpha",
            "weight_lr_u",
            "weight_lr_v",
            "head_patch_idx",
            "head_patch_w_i8",
            "head_patch_s_w",
            "head_patch_b",
            "bias",
        ):
            t = getattr(self, buf_name, None)
            if t is not None:
                h.update(buf_name.encode("ascii"))
                h.update(_tensor_sha256(t).encode("ascii"))
        return h.hexdigest()

    # ------------------------------------------------------------------
    # Loaders for Each Crystal Variant
    # ------------------------------------------------------------------

    def load_lambda16_tensors(
        self,
        packed_codes: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha_w: float,
        *,
        weight_lr_u: Optional[torch.Tensor] = None,
        weight_lr_v: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        head_patch_mode: Optional[str] = None,
        head_patch_idx: Optional[torch.Tensor] = None,
        head_patch_w_i8: Optional[torch.Tensor] = None,
        head_patch_s_w: Optional[torch.Tensor] = None,
        head_patch_b: Optional[torch.Tensor] = None,
        head_indices: Sequence[int] = (),
        head_patch_rht_out: int = -1,
    ) -> None:
        if packed_codes.dtype != torch.uint8 or packed_codes.ndim != 2:
            raise ValueError(f"Expected 2D uint8 packed_codes, got {packed_codes.dtype} {tuple(packed_codes.shape)}")
        if int(packed_codes.shape[0]) != self.out_features:
            raise ValueError(f"packed_codes rows {packed_codes.shape[0]} != out_features {self.out_features}")

        self.weight = nn.Parameter(packed_codes.contiguous(), requires_grad=False)
        self.register_buffer("weight_scale", weight_scale.contiguous(), persistent=True)
        self.alpha_w = float(alpha_w)
        self.register_buffer(
            "weight_scale_alpha",
            torch.tensor([self.alpha_w], device=packed_codes.device, dtype=torch.float32),
            persistent=True,
        )
        if weight_lr_u is not None and weight_lr_v is not None:
            self.register_buffer("weight_lr_u", weight_lr_u.contiguous(), persistent=True)
            self.register_buffer("weight_lr_v", weight_lr_v.contiguous(), persistent=True)
        else:
            self.register_buffer("weight_lr_u", None, persistent=True)
            self.register_buffer("weight_lr_v", None, persistent=True)
        self.bias = nn.Parameter(bias.contiguous(), requires_grad=False) if bias is not None else None
        self.convrot = False
        self._preswizzled_cache = None

        if head_patch_w_i8 is not None and head_patch_idx is not None and head_patch_s_w is not None:
            if head_patch_mode not in ("qkv_rows", "out_cols"):
                raise ValueError(f"Invalid head_patch_mode={head_patch_mode!r}")
            self.crystal_kind = "lambda16_head_patch"
            self.head_patch_mode = str(head_patch_mode)
            self.head_indices = tuple(sorted(set(int(h) for h in head_indices)))
            self.head_patch_rht_out = int(head_patch_rht_out)
            self.register_buffer("head_patch_idx", head_patch_idx.to(torch.int32).contiguous(), persistent=True)
            self.register_buffer("head_patch_w_i8", head_patch_w_i8.to(torch.int8).contiguous(), persistent=True)
            self.register_buffer("head_patch_s_w", head_patch_s_w.to(torch.float32).contiguous(), persistent=True)
            self.register_buffer(
                "head_patch_b",
                head_patch_b.contiguous() if head_patch_b is not None else None,
                persistent=True,
            )
        else:
            self.crystal_kind = "lambda16"
            self.head_patch_mode = None
            self.head_indices = ()
            self.head_patch_rht_out = -1
            self.register_buffer("head_patch_idx", None, persistent=True)
            self.register_buffer("head_patch_w_i8", None, persistent=True)
            self.register_buffer("head_patch_s_w", None, persistent=True)
            self.register_buffer("head_patch_b", None, persistent=True)

    def load_corotated_int8_tensors(
        self,
        weight_i8: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = False,
        rht_seed_in: Optional[int] = None,
        rht_seed_out: Optional[int] = None,
    ) -> None:
        if weight_i8.dtype != torch.int8 or tuple(weight_i8.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"Expected int8 weight shape {(self.out_features, self.in_features)}, "
                f"got {weight_i8.dtype} {tuple(weight_i8.shape)}"
            )
        if tuple(weight_scale.shape) != (self.out_features,):
            raise ValueError(f"Expected weight_scale shape {(self.out_features,)}, got {tuple(weight_scale.shape)}")
        if rht_seed_in is not None:
            self.rht_seed_in = int(rht_seed_in)
        if rht_seed_out is not None:
            self.rht_seed_out = int(rht_seed_out)
        self.crystal_kind = "corotated_int8"
        self.convrot = bool(convrot)
        self.alpha_w = 1.0
        self.head_patch_mode = None
        self.head_indices = ()
        self.head_patch_rht_out = -1
        self.weight = nn.Parameter(weight_i8.contiguous(), requires_grad=False)
        self.register_buffer("weight_scale", weight_scale.to(torch.float32).contiguous(), persistent=True)
        self.register_buffer("weight_scale_alpha", None, persistent=True)
        self.register_buffer("weight_lr_u", None, persistent=True)
        self.register_buffer("weight_lr_v", None, persistent=True)
        self.register_buffer("head_patch_idx", None, persistent=True)
        self.register_buffer("head_patch_w_i8", None, persistent=True)
        self.register_buffer("head_patch_s_w", None, persistent=True)
        self.register_buffer("head_patch_b", None, persistent=True)
        self.bias = nn.Parameter(bias.contiguous(), requires_grad=False) if bias is not None else None
        self._preswizzled_cache = None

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
        assign = bool(local_metadata.get("assign_to_params_buffers", False))

        def _pop(suf: str) -> Optional[torch.Tensor]:
            k = prefix + suf
            if k not in state_dict:
                return None
            t = state_dict.pop(k)
            return t if assign else t.clone()

        norm_base = e8ops.strip_comfy_prefix(prefix[:-1] if prefix.endswith(".") else prefix)

        # Case 1: Co-Rotated RHT-INT8 / ConvRot-INT8 layer (`weight_i8` + `weight_scale_i8`)
        if (prefix + "weight_i8") in state_dict and (prefix + "weight_scale_i8") in state_dict:
            w_i8 = _pop("weight_i8")
            s_i8 = _pop("weight_scale_i8")
            b = _pop("bias")
            assert w_i8 is not None and s_i8 is not None
            convrot = self._full_int8_modes.get(norm_base, "") == "convrot_lr"
            if not convrot and norm_base.endswith(".attn.out_proj") and norm_base not in self._full_int8_modes:
                convrot = (self.out_features % 256 == 0) and (self.in_features % 256 == 0)
            self.load_corotated_int8_tensors(w_i8, s_i8, bias=b, convrot=convrot)
            return

        # Case 2: Λ_16 ∩ E2M1 crystal layer (+ optional Top-2% Causal Head INT8 patch)
        w_key = prefix + "weight"
        s_key = prefix + "weight_scale"
        if w_key in state_dict and s_key in state_dict and state_dict[w_key].dtype == torch.uint8:
            w_p = _pop("weight")
            sc = _pop("weight_scale")
            al = _pop("weight_scale_alpha")
            u = _pop("weight_lr_u")
            v = _pop("weight_lr_v")
            b = _pop("bias")
            hp_idx = _pop("head_patch_idx")
            hp_w = _pop("head_patch_w_i8")
            hp_s = _pop("head_patch_s_w")
            hp_b = _pop("head_patch_b")
            assert w_p is not None and sc is not None
            alpha_val = float(al.item()) if al is not None else 1.0

            hp_mode: Optional[str] = None
            h_list: Sequence[int] = ()
            hp_rht_out = -1
            if hp_w is not None and hp_idx is not None and hp_s is not None:
                is_qkv = norm_base.endswith(".qkv_proj")
                hp_mode = "qkv_rows" if is_qkv else "out_cols"
                parts = norm_base.split(".")
                bi_str = parts[1] if len(parts) >= 2 and parts[0] == "blocks" else ""
                h_list = self._qkv_head_patches.get(bi_str, ()) if is_qkv else self._out_head_patches.get(bi_str, ())
                if not h_list and hp_idx.numel() > 0:
                    # Infer head indices cleanly from slice_idx if metadata omitted
                    idx_np = hp_idx.detach().cpu().numpy()
                    if is_qkv:
                        h_list = sorted(set(int(i // H3_HEAD_DIM) % H3_NUM_HEADS for i in idx_np))
                    else:
                        h_list = sorted(set(int(i // H3_HEAD_DIM) for i in idx_np))
                if not is_qkv and (self.out_features % 256 == 0):
                    hp_rht_out = self.rht_seed_out

            self.load_lambda16_tensors(
                w_p,
                sc,
                alpha_val,
                weight_lr_u=u,
                weight_lr_v=v,
                bias=b,
                head_patch_mode=hp_mode,
                head_patch_idx=hp_idx,
                head_patch_w_i8=hp_w,
                head_patch_s_w=hp_s,
                head_patch_b=hp_b,
                head_indices=h_list,
                head_patch_rht_out=hp_rht_out,
            )
            return

        # Case 3: Dense BF16/FP16/F32 spine layer
        self.crystal_kind = "dense"
        self.convrot = False
        self.head_patch_mode = None
        self.head_indices = ()
        self._preswizzled_cache = None
        for bn in (
            "weight_scale",
            "weight_scale_alpha",
            "weight_lr_u",
            "weight_lr_v",
            "head_patch_idx",
            "head_patch_w_i8",
            "head_patch_s_w",
            "head_patch_b",
        ):
            self.register_buffer(bn, None, persistent=True)

        w_d = _pop("weight")
        if w_d is not None:
            self.weight = nn.Parameter(w_d, requires_grad=False)
        else:
            missing_keys.append(w_key)

        b_d = _pop("bias")
        if b_d is not None:
            self.bias = nn.Parameter(b_d, requires_grad=False)
        elif self.bias is not None:
            missing_keys.append(prefix + "bias")

        for k in list(state_dict.keys()):
            if k.startswith(prefix):
                unexpected_keys.append(k)

    # ------------------------------------------------------------------
    # Zero-Recapture In-Place Padded Rank Buffers for Multi-LoRA
    # ------------------------------------------------------------------

    def _can_fuse_lora_with_base(self) -> bool:
        """True when `[V_base, V_lora]` can be concatenated into a single GEMM with exact semantics."""
        return self.crystal_kind in ("lambda16", "lambda16_head_patch") and self.head_patch_mode != "qkv_rows"

    @torch.no_grad()
    def prepare_lora_buffers(
        self,
        pad_rank: int,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[int, int]:
        """Pre-allocate persistent `(lora_pad_u, lora_pad_v)` buffers on `self.weight.device`.

        If existing buffers already match `(pad_rank, dtype, device)`, reuses them in-place so
        `data_ptr()` never changes (zero CUDA Graph re-captures!).
        Returns `(u_data_ptr, v_data_ptr)`.
        """
        r_pad = int(pad_rank)
        if r_pad <= 0:
            raise ValueError(f"pad_rank must be > 0, got {r_pad}")
        dev = self.weight.device if self.weight is not None else torch.device("cpu")
        buf_dtype = dtype if dtype is not None else self.compute_dtype

        if (
            self.lora_pad_u is not None
            and self.lora_pad_v is not None
            and tuple(self.lora_pad_u.shape) == (self.out_features, r_pad)
            and tuple(self.lora_pad_v.shape) == (self.in_features, r_pad)
            and self.lora_pad_u.dtype == buf_dtype
            and self.lora_pad_v.dtype == buf_dtype
            and self.lora_pad_u.device == dev
            and self.lora_pad_v.device == dev
        ):
            return int(self.lora_pad_u.data_ptr()), int(self.lora_pad_v.data_ptr())

        u_buf = torch.zeros((self.out_features, r_pad), device=dev, dtype=buf_dtype)
        v_buf = torch.zeros((self.in_features, r_pad), device=dev, dtype=buf_dtype)
        self.register_buffer("lora_pad_u", u_buf, persistent=True)
        self.register_buffer("lora_pad_v", v_buf, persistent=True)
        return int(u_buf.data_ptr()), int(v_buf.data_ptr())

    @torch.no_grad()
    def set_lora_overlay(
        self,
        lora_u: torch.Tensor,
        lora_v: torch.Tensor,
        *,
        pad_rank: Optional[int] = None,
        plan_id: Optional[str] = None,
    ) -> Tuple[int, int]:
        """Write `(lora_u [out_f, r], lora_v [in_f, r])` into zero-recapture padded buffers IN-PLACE.

        NEVER mutates base crystal tensors (`weight`, `weight_scale`, `weight_lr_u`, `weight_lr_v`,
        `head_patch_*`). When `pad_rank` matches existing buffers, `data_ptr()` is guaranteed unchanged!
        """
        if lora_u.ndim != 2 or lora_v.ndim != 2:
            raise ValueError(f"Expected 2D lora_u/lora_v, got {tuple(lora_u.shape)} and {tuple(lora_v.shape)}")
        if int(lora_u.shape[0]) != self.out_features or int(lora_v.shape[0]) != self.in_features:
            raise ValueError(
                f"LoRA shape mismatch: got U={tuple(lora_u.shape)}, V={tuple(lora_v.shape)} "
                f"for Linear({self.in_features}, {self.out_features})"
            )
        r_lora = int(lora_u.shape[1])
        if int(lora_v.shape[1]) != r_lora:
            raise ValueError(f"LoRA rank mismatch: U has {r_lora}, V has {lora_v.shape[1]}")

        fuse_base = self._can_fuse_lora_with_base() and self.base_lr_rank > 0
        r_base = self.base_lr_rank if fuse_base else 0
        req_rank = r_base + r_lora

        if pad_rank is None:
            if self.lora_pad_u is not None and int(self.lora_pad_u.shape[1]) >= req_rank:
                r_pad = int(self.lora_pad_u.shape[1])
            else:
                # Bucket to 64 / 96 / 128 / multiple of 32 for graph stability
                r_pad = max(64, ((req_rank + 31) // 32) * 32)
        else:
            r_pad = int(pad_rank)
            if req_rank > r_pad:
                raise ValueError(
                    f"Required combined rank {req_rank} (base={r_base} + lora={r_lora}) exceeds pad_rank={r_pad}. "
                    "Use `pack_mode='svd_compress'` or a larger `pad_rank`."
                )

        dev = self.weight.device if self.weight is not None else torch.device("cpu")
        buf_dtype = lora_u.dtype if lora_u.dtype in (torch.bfloat16, torch.float16, torch.float32) else self.compute_dtype
        u_ptr, v_ptr = self.prepare_lora_buffers(r_pad, dtype=buf_dtype)
        assert self.lora_pad_u is not None and self.lora_pad_v is not None

        # Write in-place without reallocating storage!
        if fuse_base and self.weight_lr_u is not None and self.weight_lr_v is not None:
            self.lora_pad_u[:, :r_base].copy_(self.weight_lr_u.to(device=dev, dtype=buf_dtype))
            self.lora_pad_v[:, :r_base].copy_(self.weight_lr_v.to(device=dev, dtype=buf_dtype))
        if r_lora > 0:
            self.lora_pad_u[:, r_base : r_base + r_lora].copy_(lora_u.to(device=dev, dtype=buf_dtype))
            self.lora_pad_v[:, r_base : r_base + r_lora].copy_(lora_v.to(device=dev, dtype=buf_dtype))
        if req_rank < r_pad:
            self.lora_pad_u[:, req_rank:].zero_()
            self.lora_pad_v[:, req_rank:].zero_()

        self._lora_active = True
        self._lora_fused_with_base = fuse_base
        self._lora_active_rank = req_rank
        self._lora_plan_id = plan_id
        return u_ptr, v_ptr

    @torch.no_grad()
    def set_diff_residual(self, diff_w: torch.Tensor) -> None:
        """Attach an exact additive BF16/FP32 weight-diff residual (e.g. `CCP6/DopeRef` sparse `"diff"`
        adapter) WITHOUT mutating or requantizing packed crystal weights (`0.00000000` crystal mutation)."""
        if diff_w.ndim != 2 or tuple(diff_w.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"Expected diff_w shape {(self.out_features, self.in_features)}, got {tuple(diff_w.shape)}"
            )
        dev = self.weight.device if self.weight is not None else torch.device("cpu")
        buf_dtype = diff_w.dtype if diff_w.dtype in (torch.bfloat16, torch.float16, torch.float32) else self.compute_dtype
        if (
            self.crystal_diff_w is not None
            and tuple(self.crystal_diff_w.shape) == (self.out_features, self.in_features)
            and self.crystal_diff_w.dtype == buf_dtype
            and self.crystal_diff_w.device == dev
        ):
            self.crystal_diff_w.copy_(diff_w.to(device=dev, dtype=buf_dtype))
        else:
            self.register_buffer("crystal_diff_w", diff_w.to(device=dev, dtype=buf_dtype).contiguous(), persistent=True)
        self._diff_active = True

    @torch.no_grad()
    def clear_diff_residual(self, *, release_buffer: bool = True) -> None:
        """Deactivate and optionally release any additive `"diff"` residual buffer."""
        if release_buffer:
            self.register_buffer("crystal_diff_w", None, persistent=True)
        elif self.crystal_diff_w is not None:
            self.crystal_diff_w.zero_()
        self._diff_active = False

    @torch.no_grad()
    def clear_lora_overlay(self, *, release_buffers: bool = False) -> None:
        """Deactivate LoRA & diff overlays cleanly (preserving `data_ptr()` when `release_buffers=False`)."""
        if release_buffers:
            self.register_buffer("lora_pad_u", None, persistent=True)
            self.register_buffer("lora_pad_v", None, persistent=True)
        elif self.lora_pad_u is not None and self.lora_pad_v is not None:
            self.lora_pad_u.zero_()
            self.lora_pad_v.zero_()
        self.clear_diff_residual(release_buffer=True)
        self.clear_runtime_caches()
        self._lora_active = False
        self._lora_fused_with_base = False
        self._lora_active_rank = 0
        self._lora_plan_id = None

    # ------------------------------------------------------------------
    # Precision Tier Switching (`fast_w4a4_w8a8` | `balanced_w4a8_early_sigma` | `max_w4a16_w8a16`)
    # ------------------------------------------------------------------

    def set_precision_tier(self, tier: str) -> None:
        if tier not in ("fast", "w4a8", "hq"):
            raise ValueError(f"Unsupported precision tier: {tier!r}")
        self.active_precision_tier = tier

    # ------------------------------------------------------------------
    # Dense Reference Dequantization (Audits & Arbitrary Non-LoRA Hooks)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def dequantize_weight(
        self,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
    ) -> torch.Tensor:
        """Reconstruct dense `[out_features, in_features]` effective base weight (excluding active LoRA overlay)."""
        assert self.weight is not None
        out_dtype = dtype if dtype is not None else self.compute_dtype
        out_dev = torch.device(device) if device is not None else self.weight.device

        if self.crystal_kind == "dense":
            return _comfy_cast_to_device(self.weight, out_dev, out_dtype)

        if self.crystal_kind == "corotated_int8":
            assert self.weight_scale is not None
            w_i8 = _comfy_cast_to_device(self.weight, out_dev)
            s_w = _comfy_cast_to_device(self.weight_scale, out_dev, torch.float32)
            w_rot = w_i8.float() * s_w[:, None]
            if self.convrot:
                w = convrot_weight_inverse_ref(w_rot, seed_in=self.rht_seed_in, seed_out=self.rht_seed_out)
            else:
                w = rht256_rows_ref(w_rot, seed=self.rht_seed_in, inverse=True)
            return w.to(dtype=out_dtype)

        # `lambda16` or `lambda16_head_patch`
        assert self.weight_scale is not None
        w_p = _comfy_cast_to_device(self.weight, out_dev)
        s_w = _comfy_cast_to_device(self.weight_scale, out_dev)
        q_rot = unpack_lambda16_rotated_weight(
            w_p,
            s_w,
            bits=self.bits,
            alpha_w=self.alpha_w,
            group_size=self.group_size,
            dtype=torch.float32,
            use_triton=self.use_triton_if_available,
        )
        w = rht256_rows_ref(q_rot, seed=self.rht_seed_in, inverse=True)[:, : self.in_features]
        if self.weight_lr_u is not None and self.weight_lr_v is not None and int(self.weight_lr_u.shape[1]) > 0:
            u = _comfy_cast_to_device(self.weight_lr_u, out_dev, torch.float32)
            v = _comfy_cast_to_device(self.weight_lr_v, out_dev, torch.float32)
            w = w + torch.matmul(u, v.t())

        if (
            self.crystal_kind == "lambda16_head_patch"
            and self.head_patch_idx is not None
            and self.head_patch_w_i8 is not None
            and self.head_patch_s_w is not None
        ):
            idx_l = _comfy_cast_to_device(self.head_patch_idx, out_dev).to(torch.long)
            hw = _comfy_cast_to_device(self.head_patch_w_i8, out_dev).float()
            hs = _comfy_cast_to_device(self.head_patch_s_w, out_dev, torch.float32)
            hw_rec = hw * hs[:, None]
            if self.head_patch_mode == "qkv_rows":
                hw_unrot = rht256_rows_ref(hw_rec, seed=self.rht_seed_in, inverse=True)
                w = w.clone()
                w.index_copy_(0, idx_l, hw_unrot)
            elif self.head_patch_mode == "out_cols":
                if self.head_patch_rht_out >= 0 and (self.out_features % 256 == 0):
                    hw_rec = rht256_rows_ref(
                        hw_rec.t().contiguous(), seed=self.head_patch_rht_out, inverse=True
                    ).t().contiguous()
                w = w.clone()
                w[:, idx_l] = w[:, idx_l] + hw_rec

        return w.to(dtype=out_dtype)

    # ------------------------------------------------------------------
    # Forward Pass (All 3 Runtime Modes + `--lowvram` Safe + Zero-Dequant LoRA!)
    # ------------------------------------------------------------------

    def _get_preswizzled_scales_transient(self, w_scale: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Cache pre-swizzled FP8 scales ONLY when resident on `w_scale.device` (zero GPU leak in `--lowvram`!)."""
        if self.weight_scale is not None and self.weight_scale.device == w_scale.device:
            ptr = int(w_scale.data_ptr())
            ver = int(getattr(w_scale, "_version", 0))
            cached = self._preswizzled_cache
            if cached is not None and cached[0] == ptr and cached[1] == ver and cached[2] == w_scale.device:
                return cached[3], cached[4]
            s_true = w_scale.float() * self.alpha_w
            compact_fp8_sw, alpha_w = e8ops.pack_compact_preswizzled_fp8_scales(s_true)
            self._preswizzled_cache = (ptr, ver, w_scale.device, compact_fp8_sw, alpha_w)
            return compact_fp8_sw, alpha_w
        s_true = w_scale.float() * self.alpha_w
        return e8ops.pack_compact_preswizzled_fp8_scales(s_true)

    def _prepare_bias(self, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.bias is None:
            return None
        b = _comfy_cast_to_device(self.bias, device, dtype)
        for fn in self.bias_function:
            b = fn(b)
        return b

    def _eval_weight_function_fast_or_dense(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[List[Tuple[torch.Tensor, torch.Tensor, float]]],
        Optional[List[Tuple[torch.Tensor, float]]],
    ]:
        """Inspect `self.weight_function`:
        - If all entries are pure low-rank `LowVramPatch` LoRAs and/or additive `"diff"` patches,
          return `(None, lora_pairs, diff_pairs)` (ZERO dense crystal dequantization!).
        - Otherwise materialize dense weight, apply `weight_function`, and return `(y_dense, None, None)`."""
        if not self.weight_function:
            return None, None, None
        all_lora_pairs: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
        all_diff_pairs: List[Tuple[torch.Tensor, float]] = []
        can_fast = True
        for fn in self.weight_function:
            if getattr(fn, "is_lowvram_patch", False) and hasattr(fn, "patches") and hasattr(fn, "key"):
                plist = fn.prepared_patches if getattr(fn, "prepared_patches", None) is not None else fn.patches.get(fn.key, ())
                parsed = _extract_crystal_patches_from_patch_list(plist, self.out_features, self.in_features)
                if parsed is None:
                    can_fast = False
                    break
                l_pairs, d_pairs = parsed
                all_lora_pairs.extend(l_pairs)
                all_diff_pairs.extend(d_pairs)
            else:
                can_fast = False
                break

        if can_fast:
            return None, all_lora_pairs, all_diff_pairs

        # Arbitrary dense weight_function fallback
        w_eff = self.dequantize_weight(dtype=x.dtype, device=x.device)
        for fn in self.weight_function:
            w_eff = fn(w_eff)
        y = F.linear(x, w_eff, bias)
        if self._lora_active and self.lora_pad_u is not None and self.lora_pad_v is not None:
            u = _comfy_cast_to_device(self.lora_pad_u, x.device, x.dtype)
            v = _comfy_cast_to_device(self.lora_pad_v, x.device, x.dtype)
            r_start = self.base_lr_rank if self._lora_fused_with_base else 0
            if r_start < int(u.shape[1]):
                y = y + torch.matmul(torch.matmul(x, v[:, r_start:]), u[:, r_start:].t())
        if self._diff_active and self.crystal_diff_w is not None:
            dw = _comfy_cast_to_device(self.crystal_diff_w, x.device, x.dtype)
            y = y + F.linear(x, dw)
        return y, None, None

    def _get_w4a8_scales_transient(self, w_scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cache W4A8 `(row_scale, group_ratio)` ONLY when resident on `w_scale.device` (0 B leak in `--lowvram`!)."""
        if self.weight_scale is not None and self.weight_scale.device == w_scale.device:
            ptr = int(w_scale.data_ptr())
            ver = int(getattr(w_scale, "_version", 0))
            cached = self._w4a8_scale_cache
            if cached is not None and cached[0] == ptr and cached[1] == ver and cached[2] == w_scale.device:
                return cached[3], cached[4]
            row_scale, group_ratio = compute_lambda16_w4a8_row_scales(w_scale, self.alpha_w, bits=self.bits)
            self._w4a8_scale_cache = (ptr, ver, w_scale.device, row_scale, group_ratio)
            return row_scale, group_ratio
        return compute_lambda16_w4a8_row_scales(w_scale, self.alpha_w, bits=self.bits)

    @torch.no_grad()
    def _forward_lambda16_core(
        self,
        x2d: torch.Tensor,
        w_packed: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        run_dtype: torch.dtype,
        use_u: Optional[torch.Tensor],
        use_v: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        return_act_int8: bool = False,
    ) -> Any:
        dev = x2d.device
        m_rows, in_f = int(x2d.shape[0]), int(x2d.shape[1])
        b_grp = int(BW16_SPECS[self.bits]["bytes_per_group256"])
        eff_in = (int(w_packed.shape[1]) // b_grp) * self.group_size

        # 1. Native SM120 Blackwell W4A4 FP4 Tensor Core fast-path (`fast` tier)
        if (
            self.active_precision_tier == "fast"
            and self.use_triton_if_available
            and _TRITON_AVAILABLE
            and x2d.is_cuda
            and self.group_size == 256
            and m_rows >= 16
            and (in_f % 256 == 0)
            and e8ops.nvfp4_native_available(dev)
            and run_dtype in (torch.bfloat16, torch.float16)
        ):
            nibbles = unpack_lambda16_to_e2m1_nibbles(w_packed, bits=self.bits, use_triton=True)
            compact_fp8_sw, alpha_w = self._get_preswizzled_scales_transient(w_scale)
            x_fp4, s_x_sw, alpha_x = e8ops.triton_rht256_quantize_nvfp4_v2(
                x2d, seed=self.rht_seed_in
            )
            s_w_sw = e8ops.expand_compact_fp8_scales_to_tcgen05(compact_fp8_sw)
            total_scale = float(alpha_x) * float(alpha_w)
            y_mm = torch._scaled_mm(
                x_fp4.view(torch.float4_e2m1fn_x2),
                nibbles.view(torch.float4_e2m1fn_x2).t(),
                scale_a=s_x_sw,
                scale_b=s_w_sw,
                out_dtype=run_dtype,
            )
            out = y_mm * total_scale
            if bias is not None:
                out = out + bias
            if use_u is not None and use_v is not None and int(use_u.shape[1]) > 0:
                u = _comfy_cast_to_device(use_u, dev, run_dtype)
                v = _comfy_cast_to_device(use_v, dev, run_dtype)
                out = out + torch.matmul(torch.matmul(x2d, v), u.t())
            return (out, None, None) if return_act_int8 else out

        # 2. Balanced Fused SM120 `Λ_16 -> INT8` `torch._int_mm` W4A8 path (`w4a8` tier)
        if self.active_precision_tier == "w4a8":
            w4a8_rs, w4a8_gr = self._get_w4a8_scales_transient(w_scale)
            return forward_lambda16_w4a8_safe(
                x2d,
                w_packed,
                w_scale,
                bits=self.bits,
                alpha_w=self.alpha_w,
                group_size=self.group_size,
                rht_seed=self.rht_seed_in,
                use_triton=self.use_triton_if_available,
                weight_lr_u=use_u,
                weight_lr_v=use_v,
                bias=bias,
                w4a8_row_scale=w4a8_rs,
                w4a8_group_ratio=w4a8_gr,
                return_act_int8=return_act_int8,
            )

        # 3. High-Quality W4A16 path (`hq` tier, or CPU fallback for `fast` tier)
        x_pad = F.pad(x2d, (0, eff_in - in_f), value=0.0) if eff_in > in_f else x2d
        if x2d.is_cuda:
            x_rot = rht256_bf16(x_pad, seed=self.rht_seed_in, inverse=False, use_triton=self.use_triton_if_available).to(run_dtype)
            q_rot = unpack_lambda16_rotated_weight(
                w_packed,
                w_scale,
                bits=self.bits,
                alpha_w=self.alpha_w,
                group_size=self.group_size,
                dtype=run_dtype,
                use_triton=self.use_triton_if_available,
            )
            out = F.linear(x_rot, q_rot, bias)
            if use_u is not None and use_v is not None and int(use_u.shape[1]) > 0:
                u = _comfy_cast_to_device(use_u, dev, run_dtype)
                v = _comfy_cast_to_device(use_v, dev, run_dtype)
                out = out + torch.matmul(torch.matmul(x2d, v), u.t())
            return (out, None, None) if return_act_int8 else out

        # Exact FP32-accumulated CPU fallback
        x_rot_f = rht256_rows_ref(x_pad.float(), seed=self.rht_seed_in, inverse=False)
        q_rot_f = unpack_lambda16_rotated_weight(
            w_packed,
            w_scale,
            bits=self.bits,
            alpha_w=self.alpha_w,
            group_size=self.group_size,
            dtype=torch.float32,
            use_triton=False,
        )
        out_f = torch.matmul(x_rot_f, q_rot_f.t())
        if bias is not None:
            out_f = out_f + bias.float()
        if use_u is not None and use_v is not None and int(use_u.shape[1]) > 0:
            u_f = _comfy_cast_to_device(use_u, dev, torch.float32)
            v_f = _comfy_cast_to_device(use_v, dev, torch.float32)
            out_f = out_f + torch.matmul(torch.matmul(x2d.float(), v_f), u_f.t())
        out_c = out_f.to(dtype=run_dtype)
        return (out_c, None, None) if return_act_int8 else out_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        run_dtype = x.dtype
        orig_lead = x.shape[:-1]
        in_f = int(x.shape[-1])
        bias = self._prepare_bias(dev, run_dtype)

        # Dense spine layer
        if self.crystal_kind == "dense":
            assert self.weight is not None
            w = _comfy_cast_to_device(self.weight, dev, run_dtype)
            for fn in self.weight_function:
                w = fn(w)
            y = F.linear(x, w, bias)
            if self._lora_active and self.lora_pad_u is not None and self.lora_pad_v is not None:
                u = _comfy_cast_to_device(self.lora_pad_u, dev, run_dtype)
                v = _comfy_cast_to_device(self.lora_pad_v, dev, run_dtype)
                y = y + torch.matmul(torch.matmul(x, v), u.t())
            return y

        # Check ComfyUI weight_function (intercept low-rank LowVramPatch LoRAs & sparse diffs without dense dequant!)
        dense_out, wf_lora_pairs, wf_diff_pairs = self._eval_weight_function_fast_or_dense(x, bias)
        if dense_out is not None:
            return dense_out

        x2d = x.reshape(-1, in_f).contiguous()
        use_int8_w8a8 = self.active_precision_tier in ("fast", "w4a8")

        if self.crystal_kind == "corotated_int8":
            assert self.weight is not None and self.weight_scale is not None
            w_i8 = _comfy_cast_to_device(self.weight, dev)
            s_w = _comfy_cast_to_device(self.weight_scale, dev, torch.float32)
            if use_int8_w8a8:
                y2d = forward_int8_w8a8_safe(
                    x2d,
                    w_i8,
                    s_w,
                    do_rht_in=True,
                    seed_in=self.rht_seed_in,
                    do_rht_out_inv=self.convrot,
                    seed_out=self.rht_seed_out,
                    use_triton=self.use_triton_if_available,
                )
            else:
                y2d = forward_int8_w8a16_safe(
                    x2d,
                    w_i8,
                    s_w,
                    do_rht_in=True,
                    seed_in=self.rht_seed_in,
                    do_rht_out_inv=self.convrot,
                    seed_out=self.rht_seed_out,
                    use_triton=self.use_triton_if_available,
                )
            if bias is not None:
                y2d = y2d.to(dtype=run_dtype) + bias
            else:
                y2d = y2d.to(dtype=run_dtype)

            # Clean additive BF16 LoRA residual on INT8 cliff layers (zero RHT conversion!)
            if self._lora_active and self.lora_pad_u is not None and self.lora_pad_v is not None:
                u = _comfy_cast_to_device(self.lora_pad_u, dev, run_dtype)
                v = _comfy_cast_to_device(self.lora_pad_v, dev, run_dtype)
                if dev.type == "cpu":
                    y2d = (y2d.float() + torch.matmul(torch.matmul(x2d.float(), v.float()), u.float().t())).to(run_dtype)
                else:
                    y2d = y2d + torch.matmul(torch.matmul(x2d, v), u.t())
        else:
            # `lambda16` or `lambda16_head_patch`
            assert self.weight is not None and self.weight_scale is not None
            w_p = _comfy_cast_to_device(self.weight, dev)
            s_w = _comfy_cast_to_device(self.weight_scale, dev)

            if self._lora_active and self._lora_fused_with_base and self.lora_pad_u is not None and self.lora_pad_v is not None:
                # Single fused GEMM with `[V_base, V_lora, 0]` / `[U_base, U_lora, 0]` (static pad_rank shape!)
                use_u: Optional[torch.Tensor] = self.lora_pad_u
                use_v: Optional[torch.Tensor] = self.lora_pad_v
                post_lora = False
            else:
                use_u = self.weight_lr_u
                use_v = self.weight_lr_v
                post_lora = self._lora_active and self.lora_pad_u is not None and self.lora_pad_v is not None

            want_shared_act = (
                self.crystal_kind == "lambda16_head_patch"
                and self.head_patch_mode == "qkv_rows"
                and use_int8_w8a8
            )
            core_out = self._forward_lambda16_core(
                x2d,
                w_p,
                s_w,
                run_dtype=run_dtype,
                use_u=use_u,
                use_v=use_v,
                bias=bias,
                return_act_int8=want_shared_act,
            )
            if want_shared_act:
                y2d, shared_x_i8, shared_s_x = core_out
            else:
                y2d, shared_x_i8, shared_s_x = core_out, None, None

            # Top-2% Causal Head INT8 Protection (zero-clone scatter on `qkv_rows`, fused gather+quant on `out_cols`)
            if (
                self.crystal_kind == "lambda16_head_patch"
                and self.head_patch_idx is not None
                and self.head_patch_w_i8 is not None
                and self.head_patch_s_w is not None
                and self.head_patch_idx.numel() > 0
            ):
                idx_l = _comfy_cast_to_device(self.head_patch_idx, dev).to(torch.long)
                hp_w = _comfy_cast_to_device(self.head_patch_w_i8, dev)
                hp_s = _comfy_cast_to_device(self.head_patch_s_w, dev, torch.float32)

                if self.head_patch_mode == "qkv_rows":
                    if use_int8_w8a8:
                        if shared_x_i8 is not None and shared_s_x is not None and int(shared_x_i8.shape[1]) == int(hp_w.shape[1]):
                            x_i8_hp, s_x_hp = shared_x_i8, shared_s_x
                        else:
                            xr_hp = rht256_bf16(x2d, seed=self.rht_seed_in, inverse=False, use_triton=self.use_triton_if_available)
                            x_i8_hp, s_x_hp = quantize_rowwise_int8(xr_hp, use_triton=self.use_triton_if_available)
                        out_i32_hp = _int_mm_padded_safe(x_i8_hp, hp_w)
                        if (
                            self.use_triton_if_available
                            and _TRITON_AVAILABLE
                            and y2d.is_cuda
                            and y2d.dtype == torch.bfloat16
                        ):
                            m_hp, n_hp = int(out_i32_hp.shape[0]), int(out_i32_hp.shape[1])
                            has_b_hp = self.head_patch_b is not None
                            b_hp = (
                                _comfy_cast_to_device(self.head_patch_b, dev, torch.float32).contiguous()
                                if has_b_hp and self.head_patch_b is not None
                                else hp_s
                            )
                            grid = (triton.cdiv(m_hp, 64), triton.cdiv(n_hp, 64))
                            _triton_i32_rescale_bias_scatter_cols_bf16_kernel[grid](
                                out_i32_hp, s_x_hp, hp_s, b_hp, idx_l, y2d, m_hp, n_hp,
                                out_i32_hp.stride(0), y2d.stride(0),
                                HAS_BIAS=has_b_hp, BLOCK_M=64, BLOCK_P=64, num_warps=4,
                            )
                        else:
                            y_patch = out_i32_hp.float() * (s_x_hp.float()[:, None] * hp_s.float()[None, :])
                            if self.head_patch_b is not None:
                                y_patch = y_patch + _comfy_cast_to_device(self.head_patch_b, dev, torch.float32)
                            # Zero-clone in-place overwrite into freshly allocated y2d!
                            y2d.index_copy_(-1, idx_l, y_patch.to(dtype=run_dtype))
                    else:
                        y_patch = forward_int8_w8a16_safe(
                            x2d, hp_w, hp_s, do_rht_in=True, seed_in=self.rht_seed_in,
                            do_rht_out_inv=False, use_triton=self.use_triton_if_available,
                        )
                        if self.head_patch_b is not None:
                            y_patch = y_patch + _comfy_cast_to_device(self.head_patch_b, dev, y_patch.dtype)
                        y2d.index_copy_(-1, idx_l, y_patch.to(dtype=run_dtype))
                elif self.head_patch_mode == "out_cols":
                    do_left = (self.head_patch_rht_out >= 0) and (self.out_features % 256 == 0)
                    if use_int8_w8a8:
                        x_sub_i8, s_sub = gather_quantize_rowwise_int8(
                            x2d, idx_l, use_triton=self.use_triton_if_available
                        )
                        out_i32_d = _int_mm_padded_safe(x_sub_i8, hp_w)
                        y_delta = apply_i32_rowcol_lr_bias_epilogue(
                            out_i32_d, s_sub, hp_s, out_dtype=torch.bfloat16 if y2d.is_cuda else run_dtype,
                            use_triton=self.use_triton_if_available,
                        )
                        if do_left:
                            y_delta = rht256_bf16(
                                y_delta, seed=self.head_patch_rht_out, inverse=True, use_triton=self.use_triton_if_available
                            )
                        y2d.add_(y_delta.to(dtype=run_dtype))
                    else:
                        x_sub = x2d.index_select(-1, idx_l).contiguous()
                        y_delta = forward_int8_w8a16_safe(
                            x_sub, hp_w, hp_s, do_rht_in=False,
                            do_rht_out_inv=do_left,
                            seed_out=self.head_patch_rht_out if do_left else DEFAULT_OUT_RHT_SEED,
                            use_triton=self.use_triton_if_available,
                        )
                        y2d.add_(y_delta.to(dtype=run_dtype))

            # Post-head-patch LoRA residual (for `qkv_rows` or zero-base-rank layers)
            if post_lora and self.lora_pad_u is not None and self.lora_pad_v is not None:
                u = _comfy_cast_to_device(self.lora_pad_u, dev, run_dtype)
                v = _comfy_cast_to_device(self.lora_pad_v, dev, run_dtype)
                if dev.type == "cpu":
                    y2d = (y2d.float() + torch.matmul(torch.matmul(x2d.float(), v.float()), u.float().t())).to(run_dtype)
                else:
                    y2d = y2d + torch.matmul(torch.matmul(x2d, v), u.t())

        # Additive sparse/dense `"diff"` residual (e.g. `CCP6/DopeRef` adapter — zero crystal mutation!)
        if self._diff_active and self.crystal_diff_w is not None:
            if dev.type == "cpu":
                dw_f = _comfy_cast_to_device(self.crystal_diff_w, dev, torch.float32)
                y2d = (y2d.float() + F.linear(x2d.float(), dw_f)).to(dtype=run_dtype)
            else:
                dw_t = _comfy_cast_to_device(self.crystal_diff_w, dev, run_dtype)
                y2d = y2d + F.linear(x2d, dw_t)

        # Zero-dequant evaluation of any intercepted ComfyUI `LowVramPatch` LoRAs & sparse diffs in `weight_function`
        if wf_lora_pairs or wf_diff_pairs:
            acc = y2d.float() if dev.type == "cpu" else y2d
            for up_t, down_t, sc in (wf_lora_pairs or ()):
                if dev.type == "cpu":
                    d_f = _comfy_cast_to_device(down_t, dev, torch.float32)
                    u_f = _comfy_cast_to_device(up_t, dev, torch.float32)
                    acc = acc + float(sc) * torch.matmul(torch.matmul(x2d.float(), d_f.t()), u_f.t())
                else:
                    d_t = _comfy_cast_to_device(down_t, dev, run_dtype)
                    u_t = _comfy_cast_to_device(up_t, dev, run_dtype)
                    acc = acc + float(sc) * torch.matmul(torch.matmul(x2d, d_t.t()), u_t.t())
            for diff_t, sc in (wf_diff_pairs or ()):
                if dev.type == "cpu":
                    df = _comfy_cast_to_device(diff_t, dev, torch.float32)
                    acc = acc + float(sc) * F.linear(x2d.float(), df)
                else:
                    dt = _comfy_cast_to_device(diff_t, dev, run_dtype)
                    acc = acc + float(sc) * F.linear(x2d, dt)
            y2d = acc.to(dtype=run_dtype)

        return y2d.reshape(*orig_lead, self.out_features)


# =============================================================================
# 8. Standalone Builders & Step-Precision Controller (`Early-σ` + Live 3-Mode Switching)
# =============================================================================

@torch.no_grad()
def build_corotated_int8_linear_from_bf16(
    w_bf16: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    convrot: bool = False,
    rht_seed_in: int = DEFAULT_RHT_SEED,
    rht_seed_out: int = DEFAULT_OUT_RHT_SEED,
    runtime_mode: str = "balanced_w4a8_early_sigma",
) -> AlphaV03CrystalLinear:
    """Build an `AlphaV03CrystalLinear` (`corotated_int8`) directly from a BF16/FP32 weight matrix."""
    out_f, in_f = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    wf = w_bf16.detach().float()
    w_rot = (
        convrot_weight_forward_ref(wf, seed_in=rht_seed_in, seed_out=rht_seed_out)
        if convrot
        else rht256_rows_ref(wf, seed=rht_seed_in, inverse=False)
    )
    w_i8, s_w = quantize_rowwise_int8(w_rot, use_triton=False)
    mod = AlphaV03CrystalLinear(
        in_features=in_f,
        out_features=out_f,
        bias=bias is not None,
        runtime_mode=runtime_mode,
        rht_seed_in=rht_seed_in,
        rht_seed_out=rht_seed_out,
    )
    mod.load_corotated_int8_tensors(
        w_i8,
        s_w,
        bias=bias.detach().clone() if bias is not None else None,
        convrot=convrot,
    )
    return mod


@dataclass
class AlphaV03StepPrecisionController:
    """Switches every `AlphaV03CrystalLinear` in a model cleanly across the 3 live runtime modes with ZERO reloads.

    - `fast_w4a4_w8a8`: `fast` (`W4A4 + W8A8`) on all steps.
    - `balanced_w4a8_early_sigma`: `hq` (`W4A16 + W8A16`) for early structural commitment
      (`step_idx < early_sigma_steps`, default `s00..s03`, OR `sigma >= early_sigma_cutoff`),
      switching cleanly to `w4a8` (`W4A8 + W8A8`) for all later steps!
    - `max_w4a16_w8a16`: `hq` (`W4A16 + W8A16`) on all steps.
    """

    runtime_mode: str = "balanced_w4a8_early_sigma"
    early_sigma_steps: int = 4
    early_sigma_cutoff: float = 0.965
    crystal_modules: List[AlphaV03CrystalLinear] = field(default_factory=list)
    current_tier: str = "w4a8"
    _step_counter: int = 0
    _last_sigma: Optional[float] = None

    @classmethod
    def from_model(
        cls,
        root_module: nn.Module,
        *,
        runtime_mode: str = "balanced_w4a8_early_sigma",
        early_sigma_steps: int = 4,
        early_sigma_cutoff: float = 0.965,
    ) -> "AlphaV03StepPrecisionController":
        if runtime_mode not in VALID_RUNTIME_MODES:
            raise ValueError(f"Unsupported runtime_mode={runtime_mode!r}; expected one of {VALID_RUNTIME_MODES}")
        mods = [m for m in root_module.modules() if isinstance(m, AlphaV03CrystalLinear) and m.is_crystal]
        ctrl = cls(
            runtime_mode=runtime_mode,
            early_sigma_steps=int(early_sigma_steps),
            early_sigma_cutoff=float(early_sigma_cutoff),
            crystal_modules=mods,
        )
        ctrl.apply_tier(ctrl.tier_for_step(0, sigma=None))
        return ctrl

    def clone(self) -> "AlphaV03StepPrecisionController":
        """Create an isolated per-clone step controller (prevents cross-branch tier/step leakage)."""
        return AlphaV03StepPrecisionController(
            runtime_mode=self.runtime_mode,
            early_sigma_steps=self.early_sigma_steps,
            early_sigma_cutoff=self.early_sigma_cutoff,
            crystal_modules=list(self.crystal_modules),
            current_tier=self.tier_for_step(0, sigma=None),
            _step_counter=0,
            _last_sigma=None,
        )

    def reset_sampling_state(self) -> None:
        self._step_counter = 0
        self._last_sigma = None
        self.apply_tier(self.tier_for_step(0, sigma=None))

    def tier_for_step(self, step_idx: int, sigma: Optional[float] = None) -> str:
        if self.runtime_mode == "fast_w4a4_w8a8":
            return "fast"
        if self.runtime_mode == "max_w4a16_w8a16":
            return "hq"
        # `balanced_w4a8_early_sigma`
        is_early = int(step_idx) < self.early_sigma_steps
        if sigma is not None and float(sigma) >= self.early_sigma_cutoff:
            is_early = True
        return "hq" if is_early else "w4a8"

    def apply_tier(self, tier: str) -> None:
        for m in self.crystal_modules:
            m.set_precision_tier(tier)
        self.current_tier = tier

    def update_for_step(self, step_idx: int, sigma: Optional[float] = None) -> str:
        tier = self.tier_for_step(step_idx, sigma=sigma)
        # Always verify shared modules match this branch's tier (another branch may have run in between!)
        modules_out_of_sync = any(m.active_precision_tier != tier for m in self.crystal_modules)
        if tier != self.current_tier or modules_out_of_sync:
            self.apply_tier(tier)
        return tier

    def update_from_timestep(self, timestep: Any) -> str:
        """ComfyUI `ON_PREPARE_STATE` / wrapper hook receiving a timestep/sigma tensor or scalar."""
        sigma_val: Optional[float] = None
        if isinstance(timestep, torch.Tensor) and timestep.numel() > 0:
            sigma_val = float(timestep.detach().reshape(-1)[0].item())
        elif isinstance(timestep, (int, float)):
            sigma_val = float(timestep)

        if sigma_val is not None:
            # Normalize 0..1000 timestep scale to 0..1 if needed
            norm_sigma = sigma_val / 1000.0 if sigma_val > 1.5 else sigma_val
            if self._last_sigma is None or norm_sigma > self._last_sigma + 1e-4:
                self._step_counter = 0
            elif abs(norm_sigma - self._last_sigma) > 1e-6:
                self._step_counter += 1
            self._last_sigma = norm_sigma
            return self.update_for_step(self._step_counter, sigma=norm_sigma)
        return self.update_for_step(self._step_counter, sigma=None)


# =============================================================================
# 9. `AlphaV03Ops` Factory + Checkpoint Inspection & Safe Loading
# =============================================================================

def make_alpha_v03_ops(
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    runtime_mode: str = "balanced_w4a8_early_sigma",
    use_triton_if_available: bool = True,
    bits: int = DEFAULT_BITS,
    algo: str = DEFAULT_ALGO,
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed_in: int = DEFAULT_RHT_SEED,
    rht_seed_out: int = DEFAULT_OUT_RHT_SEED,
    full_int8_modes: Optional[Mapping[str, str]] = None,
    qkv_head_patches: Optional[Mapping[str, Sequence[int]]] = None,
    out_head_patches: Optional[Mapping[str, Sequence[int]]] = None,
    base_ops: Optional[type] = None,
) -> type:
    """Build a configured `comfy.ops`-compatible `AlphaV03Ops` class."""
    if runtime_mode not in VALID_RUNTIME_MODES:
        raise ValueError(f"Unsupported runtime_mode={runtime_mode!r}; expected one of {VALID_RUNTIME_MODES}")
    parent = base_ops if base_ops is not None else e8ops._get_comfy_ops_base()
    _full_modes = dict(full_int8_modes or {})
    _qkv_hp = {str(k): list(v) for k, v in (qkv_head_patches or {}).items()}
    _out_hp = {str(k): list(v) for k, v in (out_head_patches or {}).items()}

    class AlphaV03Ops(parent):  # type: ignore[valid-type, misc]
        _compute_dtype = compute_dtype
        _runtime_mode = str(runtime_mode)
        _use_triton_if_available = bool(use_triton_if_available)
        _bits = int(bits)
        _algo = str(algo)
        _group_size = int(group_size)
        _rht_seed_in = int(rht_seed_in)
        _rht_seed_out = int(rht_seed_out)

        class Linear(AlphaV03CrystalLinear):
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
                    runtime_mode=runtime_mode,
                    bits=bits,
                    algo=algo,
                    group_size=group_size,
                    rht_seed_in=rht_seed_in,
                    rht_seed_out=rht_seed_out,
                    use_triton_if_available=use_triton_if_available,
                    full_int8_modes=_full_modes,
                    qkv_head_patches=_qkv_hp,
                    out_head_patches=_out_hp,
                )

    AlphaV03Ops.__name__ = "AlphaV03Ops"
    return AlphaV03Ops


AlphaV03Ops = make_alpha_v03_ops()


def inspect_alpha_v03_checkpoint(path: Path | str) -> Dict[str, Any]:
    """Zero-allocation header inspection of an Alpha v0.3 `.safetensors` checkpoint."""
    p = Path(path)
    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        raw = json.loads(f.read(hdr_len))
    metadata = dict(raw.pop("__metadata__", {}) or {})
    fmt = metadata.get("format", "")

    l16_bases = {k[: -len(".weight_scale")] for k in raw if k.endswith(".weight_scale")}
    i8_bases = {k[: -len(".weight_i8")] for k in raw if k.endswith(".weight_i8")}
    hp_bases = {k[: -len(".head_patch_w_i8")] for k in raw if k.endswith(".head_patch_w_i8")}
    total_bytes = sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0]) for v in raw.values())

    return {
        "path": str(p),
        "format": fmt,
        "is_valid_alpha_v03": fmt in SUPPORTED_ALPHA_V03_FORMATS,
        "metadata": metadata,
        "tensor_count": len(raw),
        "lambda16_layer_count": len(l16_bases),
        "corotated_int8_layer_count": len(i8_bases),
        "head_patch_layer_count": len(hp_bases),
        "total_tensor_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "file_size_bytes": p.stat().st_size,
    }


def load_alpha_v03_state_dict(
    path: Path | str,
    *,
    device: torch.device | str = "cpu",
    require_format: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Load an Alpha v0.3 `.safetensors` checkpoint (strictly zero pickle / zero `torch.load`)."""
    p = Path(path)
    sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device=str(device)) as f:
        metadata = dict(f.metadata() or {})
        fmt = metadata.get("format", "")
        if require_format and fmt not in SUPPORTED_ALPHA_V03_FORMATS:
            raise ValueError(
                f"Checkpoint {p.name!r} has format={fmt!r}; expected one of {SUPPORTED_ALPHA_V03_FORMATS}."
            )
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    return sd, metadata


def extract_causal_heads_from_model(
    root_module: nn.Module,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[int, List[int]]:
    """Extract `{block_idx: [causal_head_indices...]}` from loaded Alpha v0.3 crystal modules and/or metadata."""
    heads_by_block: Dict[int, set[int]] = {}
    for name, mod in root_module.named_modules():
        if isinstance(mod, AlphaV03CrystalLinear) and mod.head_indices:
            norm = e8ops.strip_comfy_prefix(name)
            parts = norm.split(".")
            if len(parts) >= 2 and parts[0] == "blocks" and parts[1].isdigit():
                bi = int(parts[1])
                heads_by_block.setdefault(bi, set()).update(int(h) for h in mod.head_indices)

    if metadata:
        raw_ch = metadata.get("causal_heads_json")
        if raw_ch:
            parsed = json.loads(raw_ch) if isinstance(raw_ch, str) else raw_ch
            for item in parsed:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    heads_by_block.setdefault(int(item[0]), set()).add(int(item[1]))
        for key in ("qkv_head_patches_json", "out_head_patches_json"):
            raw_m = metadata.get(key)
            if raw_m:
                pm = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
                for bi_s, h_list in pm.items():
                    if str(bi_s).isdigit():
                        heads_by_block.setdefault(int(bi_s), set()).update(int(h) for h in h_list)

    return {bi: sorted(hs) for bi, hs in sorted(heads_by_block.items())}


def infer_head_dim_from_model(
    root_module: nn.Module,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Optional[int]:
    """Infer attention `head_dim` from loaded Alpha v0.3 head-patched modules or metadata (None -> default `H3_HEAD_DIM`)."""
    if metadata and metadata.get("head_dim"):
        try:
            hd = int(metadata["head_dim"])
            if hd > 0:
                return hd
        except (TypeError, ValueError):
            pass
    for mod in root_module.modules():
        if isinstance(mod, AlphaV03CrystalLinear) and mod.head_indices and mod.head_patch_idx is not None:
            n_h = len(mod.head_indices)
            n_idx = int(mod.head_patch_idx.numel())
            if mod.head_patch_mode == "out_cols" and n_h > 0 and n_idx % n_h == 0:
                return n_idx // n_h
            if mod.head_patch_mode == "qkv_rows" and n_h > 0 and n_idx % (3 * n_h) == 0:
                return n_idx // (3 * n_h)
    return None


def collect_crystal_sha256_map(root_module: nn.Module) -> Dict[str, str]:
    """Return `{module_name: crystal_sha256}` for every crystal linear in `root_module`."""
    shas: Dict[str, str] = {}
    for name, mod in root_module.named_modules():
        if isinstance(mod, AlphaV03CrystalLinear) and mod.is_crystal:
            shas[name] = mod.crystal_sha256()
        elif isinstance(mod, e8ops.E8E2M1Linear) and mod.is_quantized and mod.weight is not None and mod.weight_scale is not None:
            shas[name] = hashlib.sha256(
                (_tensor_sha256(mod.weight) + _tensor_sha256(mod.weight_scale)).encode("ascii")
            ).hexdigest()
    return shas


def audit_loaded_alpha_v03_module(root_module: nn.Module) -> Dict[str, Any]:
    """Audit resident memory and layer counts of a loaded Alpha v0.3 module."""
    counts = {"lambda16": 0, "lambda16_head_patch": 0, "corotated_int8": 0, "dense": 0}
    crystal_bytes = 0
    dense_bytes = 0
    for mod in root_module.modules():
        if isinstance(mod, AlphaV03CrystalLinear):
            counts[mod.crystal_kind] = counts.get(mod.crystal_kind, 0) + 1
            if mod.is_crystal:
                crystal_bytes += mod.resident_nbytes()
            else:
                dense_bytes += mod.resident_nbytes()
    total_bytes = sum(t.nbytes for t in root_module.state_dict().values())
    return {
        "lambda16_layers": counts["lambda16"],
        "head_patch_layers": counts["lambda16_head_patch"],
        "corotated_int8_layers": counts["corotated_int8"],
        "dense_linear_layers": counts["dense"],
        "crystal_bytes": crystal_bytes,
        "dense_linear_bytes": dense_bytes,
        "total_resident_bytes": total_bytes,
        "total_resident_gb": round(total_bytes / 1e9, 4),
        "causal_heads_by_block": extract_causal_heads_from_model(root_module),
    }
