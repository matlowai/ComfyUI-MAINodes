# SPDX-License-Identifier: GPL-3.0-or-later
"""Table 232 PRO-KV + E8P-18b / Keyed-2R 3D-RoPE Codec & A3_folded Scoring for H3DynamicRoomBrick.

Compresses persistent MiniMax-H3 saved room K, V caches (`D=128`, 3D-RoPE `(t, h, w)` block-diagonal
2x2 rotations) via pre-RoPE per-channel mean removal (`mu_k`), orthogonal `Keyed-2R` (`U_K`),
E8P-18b packed 9B/4-codes + FP16 scale (`38 B/row` @ `D=128`), and `A3_folded` query-side scoring:
  <q, U_K^T r_tilde + R_3D(pos) mu_k> = <U_K q, r_tilde> + <R_3D(-pos) q, mu_k>
with 48-bit Pure-FP32 Dekker phase reduction (zero FP64 ops) and an optional lazy Triton SM120 hook.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import product
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BRICK_FORMAT_PROKV_E8P_V1: str = "prokv_e8p_v1"
BRICK_COMPRESSION_MODES: Tuple[str, ...] = ("bf16", "prokv_e8p")
DEFAULT_PROKV_KEY: bytes = b"kvlink-t232-h3-room-brick"
DEFAULT_H3_AXES_DIMS: Tuple[int, int, int] = (32, 48, 48)
DEFAULT_ROPE_THETA: float = 10000.0
E8P18B_CALIBRATED_ALPHA: float = 1.19
ENCODE_MISS_CHUNK_SIZE: int = 8192
TWO_PI_F64: float = 2.0 * math.pi
_VELTKAMP_SPLIT_F32: float = 4097.0  # 2^12 + 1 for exact FP32 Dekker product

_ABS_CODEBOOK_CACHE: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
_E8P_TABLE_CACHE: Dict[Tuple[str, float], Dict[str, torch.Tensor]] = {}


def _get_e8p_device_tables(device: torch.device, alpha: float) -> Dict[str, torch.Tensor]:
    """Return cached per-device E8P-18b lookup tables (avoids 32 MiB H2D churn per codec init)."""
    dev = torch.device(device)
    cache_key = (str(dev), float(alpha))
    cached = _E8P_TABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    abs_2c, abs_c, abs_norm2, abs_parity, abs_hash = _build_e8p_abs_tables()
    tables = {
        "abs_2c": torch.from_numpy(abs_2c.copy()).to(dev, dtype=torch.int32),
        "abs_c": torch.from_numpy(abs_c.copy()).to(dev, dtype=torch.float32),
        "abs_norm2": torch.from_numpy(abs_norm2.copy()).to(dev, dtype=torch.float32),
        "abs_parity": torch.from_numpy(abs_parity.copy()).to(dev, dtype=torch.int32),
        "abs_hash": torch.from_numpy(abs_hash.copy()).to(dev),
        "key_shifts": (torch.arange(8, device=dev, dtype=torch.long) * 3).view(1, 8),
        "shifts7": torch.arange(7, device=dev, dtype=torch.int32),
    }
    _E8P_TABLE_CACHE[cache_key] = tables
    return tables


def _build_e8p_abs_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 1024-entry bounded spherical-shell E8P-18b codebook tables (cached)."""
    global _ABS_CODEBOOK_CACHE
    if _ABS_CODEBOOK_CACHE is not None:
        return _ABS_CODEBOOK_CACHE
    cands = sorted(
        (sum(v * v for v in t), max(t), -sum(t), t)
        for t in product((1, 3, 5, 7, 9), repeat=8)
        if sum(v * v for v in t) <= 64
    )
    abs_2c = np.array([c[3] for c in cands[:1024]], dtype=np.uint8)
    abs_c = abs_2c.astype(np.float32) * np.float32(0.5)
    abs_norm2 = np.sum(abs_c ** 2, axis=-1).astype(np.float32)
    abs_parity = ((np.sum(abs_2c.astype(np.int32), axis=-1) & 3) >> 1).astype(np.int32)
    abs_hash = np.full(1 << 24, -1, dtype=np.int16)
    keys = np.sum(((abs_2c.astype(np.int64) - 1) >> 1) << (np.arange(8, dtype=np.int64) * 3)[None, :], axis=-1)
    abs_hash[keys] = np.arange(1024, dtype=np.int16)
    _ABS_CODEBOOK_CACHE = (abs_2c, abs_c, abs_norm2, abs_parity, abs_hash)
    return _ABS_CODEBOOK_CACHE


def _derive_rademacher(dim: int, seed_bytes: bytes) -> np.ndarray:
    needed, out, ctr = (dim + 7) // 8, bytearray(), 0
    while len(out) < needed:
        out.extend(hashlib.blake2b(seed_bytes + ctr.to_bytes(4, "little"), digest_size=64).digest())
        ctr += 1
    bits = np.unpackbits(np.frombuffer(bytes(out[:needed]), dtype=np.uint8))[:dim]
    return np.where(bits == 1, np.float32(-1.0), np.float32(1.0))


def _derive_permutation(dim: int, seed_bytes: bytes) -> np.ndarray:
    h = hashlib.blake2b(b"perm:" + seed_bytes, digest_size=32).digest()
    return np.random.default_rng(int.from_bytes(h[:16], "little")).permutation(dim).astype(np.int64)


def stockham_wht_torch(x: torch.Tensor, *, normalized: bool = True) -> torch.Tensor:
    """Exact normalized Walsh-Hadamard transform along the last dimension."""
    d, orig_shape = int(x.shape[-1]), x.shape
    y = x.to(torch.float32).reshape(-1, d)
    for _ in range(int(round(math.log2(d)))):
        y2 = y.reshape(-1, d // 2, 2)
        y = torch.stack((y2[:, :, 0] + y2[:, :, 1], y2[:, :, 0] - y2[:, :, 1]), dim=1).reshape(-1, d)
    return (y * (1.0 / math.sqrt(float(d))) if normalized else y).reshape(orig_shape)


def make_3d_inv_freq_dekker(
    axes_dims: Tuple[int, int, int] = DEFAULT_H3_AXES_DIMS,
    theta: float = DEFAULT_ROPE_THETA,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute 48-bit Pure-FP32 Dekker cycle frequencies `(c_hi, c_lo)` & axis indices for 3D-RoPE."""
    if len(axes_dims) != 3 or any(d <= 0 or (d % 2) != 0 for d in axes_dims):
        raise ValueError(f"axes_dims must be 3 positive even integers, got {axes_dims!r}")
    inv_f64 = torch.cat([1.0 / (float(theta) ** (torch.arange(0, d, 2, device=device, dtype=torch.float64) / float(d))) for d in axes_dims])
    axis_idx = torch.cat([torch.full((d // 2,), ax, device=device, dtype=torch.long) for ax, d in enumerate(axes_dims)])
    cyc64 = inv_f64 / TWO_PI_F64
    c_hi = cyc64.to(torch.float32).contiguous()
    c_lo = (cyc64 - c_hi.to(torch.float64)).to(torch.float32).contiguous()
    return c_hi, c_lo, axis_idx.contiguous()


def dekker_3d_cos_sin(
    pos_3d: torch.Tensor, c_hi: torch.Tensor, c_lo: torch.Tensor, axis_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """48-bit Pure-FP32 Dekker phase reduction for 3D-RoPE `(t, h, w)` (ZERO FP64 ops!)."""
    p = pos_3d.to(device=c_hi.device, dtype=torch.float32).index_select(-1, axis_idx)
    prod_hi = p * c_hi
    p_sp = _VELTKAMP_SPLIT_F32 * p; p_hi = p_sp - (p_sp - p); p_lo = p - p_hi
    c_sp = _VELTKAMP_SPLIT_F32 * c_hi; c_h = c_sp - (c_sp - c_hi); c_l = c_hi - c_h
    prod_err = ((p_hi * c_h - prod_hi) + p_hi * c_l + p_lo * c_h) + p_lo * c_l
    ang = ((prod_hi - torch.floor(prod_hi)) + prod_err + p * c_lo) * float(TWO_PI_F64)
    return torch.cos(ang), torch.sin(ang)


def apply_rope_3d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Apply half-split 3D-RoPE block-diagonal 2x2 rotations to `x` (`[..., D]`)."""
    d2 = x.shape[-1] // 2
    x1, x2, s = x[..., :d2], x[..., d2:], (-sin if inverse else sin)
    return torch.cat((x1 * cos - x2 * s, x2 * cos + x1 * s), dim=-1)


def default_3d_positions(t_len: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Deterministic 3D `(t, h, w)` grid coordinates for `t_len` room tokens when none are supplied."""
    idx = torch.arange(int(t_len), device=device, dtype=torch.int32)
    return torch.stack((idx // 256, (idx // 16) % 16, idx % 16), dim=-1)


class Keyed2RTransform:
    """Orthogonal BLAKE2b Keyed-2R transform (`U_K = H_D D_2 Pi H_D D_1`) matching Table 232."""

    def __init__(self, dim: int = 128, key: bytes = DEFAULT_PROKV_KEY, device: torch.device = torch.device("cpu")):
        if dim not in (128, 256):
            raise ValueError(f"Keyed2RTransform supports dim in (128, 256), got {dim}")
        self.dim, self.key, self.device = int(dim), bytes(key), torch.device(device)
        d1 = torch.from_numpy(_derive_rademacher(dim, b"rht-k2-d1:" + self.key).copy()).to(self.device)
        d2 = torch.from_numpy(_derive_rademacher(dim, b"rht-k2-d2:" + self.key).copy()).to(self.device)
        perm = torch.from_numpy(_derive_permutation(dim, b"rht-k2-perm:" + self.key).copy()).to(self.device)
        eye = torch.eye(dim, device=self.device, dtype=torch.float32)
        y = stockham_wht_torch(eye * d1, normalized=True).index_select(-1, perm)
        self.U_T = stockham_wht_torch(y * d2, normalized=True).contiguous()  # x @ U_T == U_K(x)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x.float(), self.U_T)

    @torch.no_grad()
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return torch.matmul(y.float(), self.U_T.transpose(0, 1))


def _cs_d8_plus_half_torch(z: torch.Tensor) -> torch.Tensor:
    """Vectorized Conway-Sloane nearest D8 + 1/2 lattice point (returns odd integer 2*u)."""
    w = z - 0.5
    g = torch.round(w)
    gi = g.to(torch.int32)
    odd = (gi.sum(dim=-1) & 1) != 0
    if odd.any():
        d = w - g
        best_j = d.abs().argmax(dim=-1, keepdim=True)
        step = torch.where(d.gather(-1, best_j) >= 0.0, 1, -1).to(torch.int32)
        gi = torch.where(odd.unsqueeze(-1), gi + torch.zeros_like(gi).scatter_(-1, best_j, step), gi)
    return (gi << 1) + 1


def _pack_18b_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack `[..., N_BLK]` int32 18-bit codes into `[..., (N_BLK//4)*9]` uint8 (Table 232 layout)."""
    c = codes.to(torch.int32).reshape(*codes.shape[:-1], -1, 4)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    packed = torch.stack((
        c0 & 0xFF, (c0 >> 8) & 0xFF, ((c0 >> 16) & 0x03) | ((c1 & 0x3F) << 2),
        (c1 >> 6) & 0xFF, ((c1 >> 14) & 0x0F) | ((c2 & 0x0F) << 4), (c2 >> 4) & 0xFF,
        ((c2 >> 12) & 0x3F) | ((c3 & 0x03) << 6), (c3 >> 2) & 0xFF, (c3 >> 10) & 0xFF,
    ), dim=-1).to(torch.uint8)
    return packed.reshape(*codes.shape[:-1], -1).contiguous()


def _unpack_18b_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `[..., (N_BLK//4)*9]` uint8 into `[..., N_BLK]` int32 18-bit codes."""
    p = packed.to(torch.int32).reshape(*packed.shape[:-1], -1, 9)
    b = [p[..., i] for i in range(9)]
    c0 = b[0] | (b[1] << 8) | ((b[2] & 0x03) << 16)
    c1 = (b[2] >> 2) | (b[3] << 6) | ((b[4] & 0x0F) << 14)
    c2 = (b[4] >> 4) | (b[5] << 4) | ((b[6] & 0x3F) << 12)
    c3 = (b[6] >> 6) | (b[7] << 2) | (b[8] << 10)
    return torch.stack((c0, c1, c2, c3), dim=-1).reshape(*packed.shape[:-1], -1)


def _try_triton_sm120_a3_folded_qk(
    q_rot: torch.Tensor, r_tilde: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, scale: float,
) -> Optional[torch.Tensor]:
    """Optional lazy CUDA+Triton SM120 hook; returns None cleanly on CPU or when unavailable."""
    if not q_rot.is_cuda:
        return None
    try:
        import triton  # noqa: F401
    except Exception:
        return None
    return None


@dataclass
class H3ProKvE8pBrick:
    """Persistent compressed MiniMax-H3 room-scene KV brick (`PRO-KV + E8P-18b`)."""

    brick_format: str
    k_packed: torch.Tensor       # [B, H, T, row_bytes] uint8
    k_scales_f16: torch.Tensor   # [B, H, T] float16
    v_packed: torch.Tensor       # [B, H, T, row_bytes] uint8
    v_scales_f16: torch.Tensor   # [B, H, T] float16
    mu_k: torch.Tensor           # [B, H, D] float16 (pre-RoPE per-head mean)
    pos_3d: torch.Tensor         # [T, 3] int32
    axes_dims: Tuple[int, int, int]
    rope_theta: float
    head_dim: int
    source_seq_len: int
    metadata: Dict[str, Any]

    @property
    def compressed_bytes(self) -> int:
        return int(
            self.k_packed.numel() + self.k_scales_f16.numel() * 2
            + self.v_packed.numel() + self.v_scales_f16.numel() * 2 + self.mu_k.numel() * 2
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "brick_format": self.brick_format, "k_packed": self.k_packed, "k_scales_f16": self.k_scales_f16,
            "v_packed": self.v_packed, "v_scales_f16": self.v_scales_f16, "mu_k": self.mu_k,
            "pos_3d": self.pos_3d, "axes_dims": tuple(int(x) for x in self.axes_dims),
            "rope_theta": float(self.rope_theta), "head_dim": int(self.head_dim),
            "source_seq_len": int(self.source_seq_len), "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "H3ProKvE8pBrick":
        fmt = str(data.get("brick_format", ""))
        if fmt != BRICK_FORMAT_PROKV_E8P_V1:
            raise ValueError(f"Unsupported brick_format {fmt!r}; expected {BRICK_FORMAT_PROKV_E8P_V1!r}")
        ax = tuple(int(x) for x in data["axes_dims"])
        return cls(
            brick_format=fmt, k_packed=data["k_packed"], k_scales_f16=data["k_scales_f16"],
            v_packed=data["v_packed"], v_scales_f16=data["v_scales_f16"], mu_k=data["mu_k"],
            pos_3d=data["pos_3d"], axes_dims=(ax[0], ax[1], ax[2]), rope_theta=float(data["rope_theta"]),
            head_dim=int(data["head_dim"]), source_seq_len=int(data["source_seq_len"]),
            metadata=dict(data.get("metadata", {})),
        )


class H3ProKvE8pBrickCodec:
    """PRO-KV + E8P-18b / Keyed-2R codec & A3_folded 3D-RoPE scorer for MiniMax-H3 room bricks."""

    def __init__(
        self,
        *,
        head_dim: int = 128,
        axes_dims: Tuple[int, int, int] = DEFAULT_H3_AXES_DIMS,
        rope_theta: float = DEFAULT_ROPE_THETA,
        key: bytes = DEFAULT_PROKV_KEY,
        device: torch.device | str = "cpu",
    ):
        if sum(axes_dims) != head_dim:
            raise ValueError(f"sum(axes_dims)={sum(axes_dims)} != head_dim={head_dim}")
        self.head_dim, self.axes_dims = int(head_dim), (int(axes_dims[0]), int(axes_dims[1]), int(axes_dims[2]))
        self.rope_theta, self.device = float(rope_theta), torch.device(device)
        self.transform = Keyed2RTransform(dim=self.head_dim, key=key, device=self.device)
        self.c_hi, self.c_lo, self.axis_idx = make_3d_inv_freq_dekker(self.axes_dims, self.rope_theta, self.device)
        self.alpha = E8P18B_CALIBRATED_ALPHA
        tables = _get_e8p_device_tables(self.device, self.alpha)
        self.abs_2c = tables["abs_2c"]
        self.abs_c = tables["abs_c"]
        self.abs_norm2 = tables["abs_norm2"]
        self.abs_parity = tables["abs_parity"]
        self.abs_hash = tables["abs_hash"]
        self._key_shifts = tables["key_shifts"]
        self._shifts7 = tables["shifts7"]

    @torch.no_grad()
    def _encode_rows(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, H, T, D]` tensor via Keyed-2R + E8P-18b into `(packed_uint8, scales_f16)`."""
        b_sz, n_heads, t_len, dim = x.shape
        y = self.transform.forward(x.to(self.device, dtype=torch.float32)).reshape(-1, dim)
        n_rows, n_blk_row = y.shape[0], dim // 8
        s = (torch.sqrt((y * y).mean(dim=-1).clamp_min(1e-14)) / self.alpha).clamp_min(1e-7)
        xs = (y / s.unsqueeze(-1)).reshape(n_rows * n_blk_row, 8)

        u0 = _cs_d8_plus_half_torch(xs + 0.25); p0 = u0.float() * 0.5 - 0.25
        u1 = _cs_d8_plus_half_torch(-xs + 0.25); p1 = -(u1.float() * 0.5 - 0.25)
        pick1 = ((xs - p1) ** 2).sum(dim=-1) < ((xs - p0) ** 2).sum(dim=-1)
        u = torch.where(pick1.unsqueeze(-1), u1, u0)
        q_blk = torch.where(pick1.unsqueeze(-1), p1, p0)
        coset = pick1.to(torch.int32)
        au = u.abs()
        key = (((au.clamp(1, 9).to(torch.long) - 1) >> 1) << self._key_shifts).sum(dim=-1)
        abs_idx = torch.where((au <= 9).all(dim=-1), self.abs_hash[key].to(torch.int32), torch.full_like(coset, -1))
        shifts7 = self._shifts7
        codes = abs_idx | (((u[:, :7] < 0).to(torch.int32) << shifts7).sum(dim=-1) << 10) | (coset << 17)

        miss_mask = abs_idx < 0
        if miss_mask.any():
            miss_idx = torch.nonzero(miss_mask, as_tuple=False).flatten()
            n_miss = int(miss_idx.shape[0])
            for m0 in range(0, n_miss, ENCODE_MISS_CHUNK_SIZE):
                chunk_idx = miss_idx[m0 : m0 + ENCODE_MISS_CHUNK_SIZE]
                xm = xs[chunk_idx]
                best_d2 = torch.full((xm.shape[0],), float("inf"), device=self.device)
                best_code = torch.zeros((xm.shape[0],), device=self.device, dtype=torch.int32)
                best_pt = torch.zeros_like(xm)
                for c_bit, c_sgn in ((0, 1.0), (1, -1.0)):
                    z = c_sgn * xm + 0.25
                    az, nno = z.abs(), (z < 0).sum(dim=-1) & 1
                    prods = az.unsqueeze(1) * self.abs_c.unsqueeze(0)
                    dot, mp = prods.sum(dim=-1), prods.min(dim=-1).values
                    del prods
                    eff_dot = torch.where(nno.unsqueeze(1) != self.abs_parity.unsqueeze(0), dot - 2.0 * mp, dot)
                    del dot, mp
                    a_win = (self.abs_norm2.unsqueeze(0) - 2.0 * eff_dot).argmin(dim=-1)
                    del eff_dot
                    c_win, sgn = self.abs_c[a_win], torch.where(z >= 0.0, 1.0, -1.0)
                    need_flip = nno != self.abs_parity[a_win]
                    if need_flip.any():
                        min_j = (az[need_flip] * c_win[need_flip]).argmin(dim=-1)
                        s_sub = sgn[need_flip].clone()
                        s_sub[torch.arange(min_j.shape[0], device=self.device), min_j] *= -1.0
                        sgn[need_flip] = s_sub
                    pt = (sgn * c_win - 0.25) * c_sgn
                    d2 = ((xm - pt) ** 2).sum(dim=-1)
                    better = d2 < best_d2
                    s7 = ((sgn[:, :7] < 0).to(torch.int32) << shifts7).sum(dim=-1)
                    best_d2 = torch.where(better, d2, best_d2)
                    best_code = torch.where(better, a_win.to(torch.int32) | (s7 << 10) | (c_bit << 17), best_code)
                    best_pt = torch.where(better.unsqueeze(-1), pt, best_pt)
                codes[chunk_idx], q_blk[chunk_idx] = best_code, best_pt

        q_rows, xs_rows = q_blk.reshape(n_rows, dim), xs.reshape(n_rows, dim)
        scales_f16 = (s * ((xs_rows * q_rows).sum(dim=-1) / (q_rows * q_rows).sum(dim=-1).clamp_min(1e-12))).to(torch.float16)
        return _pack_18b_codes(codes.reshape(b_sz, n_heads, t_len, n_blk_row)), scales_f16.reshape(b_sz, n_heads, t_len).contiguous()

    @torch.no_grad()
    def _decode_lattice_rows(self, packed: torch.Tensor, scales_f16: torch.Tensor) -> torch.Tensor:
        """Decode packed E8P-18b codes into scaled lattice-domain vectors `r_tilde = s * q_e8`."""
        codes = _unpack_18b_codes(packed.to(self.device))
        c2 = self.abs_2c[codes & 0x3FF]
        bits = (((codes >> 10) & 0x7F).unsqueeze(-1) >> torch.arange(7, device=self.device, dtype=torch.int32)) & 1
        s06 = 1 - (bits << 1)
        s7 = torch.where((((s06 * c2[..., :7]).sum(dim=-1) + c2[..., 7]) & 3) == 0, 1, -1).unsqueeze(-1)
        sc = torch.where(((codes >> 17) & 0x1) == 1, -1.0, 1.0).unsqueeze(-1)
        q_e8 = ((torch.cat((s06, s7), dim=-1) * c2).float() * 0.5 - 0.25) * sc
        return q_e8.reshape(*packed.shape[:-1], self.head_dim) * scales_f16.to(self.device, dtype=torch.float32).unsqueeze(-1)

    @torch.no_grad()
    def encode(
        self, k: torch.Tensor, v: torch.Tensor, *, pos_3d: Optional[torch.Tensor] = None,
        k_is_post_rope: bool = True, source_seq_len: Optional[int] = None, metadata: Optional[Dict[str, Any]] = None,
        offload_to_cpu: bool = True,
    ) -> H3ProKvE8pBrick:
        """Compress `[B, H, T, D]` room K, V cache with PRO-KV pre-RoPE mean removal + E8P-18b."""
        if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape or k.shape[-1] != self.head_dim:
            raise ValueError(f"Expected matching [B, H, T, {self.head_dim}] K/V, got {tuple(k.shape)} & {tuple(v.shape)}")
        b_sz, n_heads, t_len, dim = k.shape
        pos = default_3d_positions(t_len, self.device) if pos_3d is None else pos_3d.to(self.device, dtype=torch.int32)
        if pos.shape != (t_len, 3):
            raise ValueError(f"pos_3d must have shape ({t_len}, 3), got {tuple(pos.shape)}")
        cos, sin = dekker_3d_cos_sin(pos, self.c_hi, self.c_lo, self.axis_idx)
        c4, s4 = cos.view(1, 1, t_len, dim // 2), sin.view(1, 1, t_len, dim // 2)
        k_f32 = k.to(self.device, dtype=torch.float32)
        if k_is_post_rope:
            mu_k_f16 = apply_rope_3d(k_f32, c4, s4, inverse=True).mean(dim=2).to(torch.float16).contiguous()
            r_post = k_f32 - apply_rope_3d(mu_k_f16.float().unsqueeze(2), c4, s4)
        else:
            mu_k_f16 = k_f32.mean(dim=2).to(torch.float16).contiguous()
            r_post = apply_rope_3d(k_f32 - mu_k_f16.float().unsqueeze(2), c4, s4)

        k_packed, k_scales = self._encode_rows(r_post)
        v_packed, v_scales = self._encode_rows(v)
        if offload_to_cpu and self.device.type != "cpu":
            k_packed, k_scales = k_packed.cpu(), k_scales.cpu()
            v_packed, v_scales = v_packed.cpu(), v_scales.cpu()
            mu_k_f16, pos = mu_k_f16.cpu(), pos.cpu()
        src_s = int(t_len if source_seq_len is None else source_seq_len)
        brick = H3ProKvE8pBrick(
            brick_format=BRICK_FORMAT_PROKV_E8P_V1, k_packed=k_packed, k_scales_f16=k_scales,
            v_packed=v_packed, v_scales_f16=v_scales, mu_k=mu_k_f16, pos_3d=pos,
            axes_dims=self.axes_dims, rope_theta=self.rope_theta, head_dim=self.head_dim,
            source_seq_len=src_s, metadata=dict(metadata or {}),
        )
        c_bytes = max(1, brick.compressed_bytes)
        uncomp_bf16, uncomp_fp32 = int(k.numel() * 2 + v.numel() * 2), int(k.numel() * 4 + v.numel() * 4)
        full_seq_bf16 = int(b_sz * n_heads * src_s * dim * 4)
        brick.metadata.update({
            "brick_format": BRICK_FORMAT_PROKV_E8P_V1, "source_dtype": str(k.dtype),
            "compressed_bytes": c_bytes, "uncompressed_bf16_bytes": uncomp_bf16,
            "uncompressed_fp32_bytes": uncomp_fp32, "full_seq_bf16_bytes": full_seq_bf16,
            "compression_ratio_vs_bf16": round(uncomp_bf16 / c_bytes, 4),
            "compression_ratio_vs_fp32": round(uncomp_fp32 / c_bytes, 4),
            "anchor_compression_ratio_vs_bf16": round(full_seq_bf16 / c_bytes, 4),
        })
        return brick

    @torch.no_grad()
    def decode_k(self, brick: H3ProKvE8pBrick, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Explicitly materialize `U_K^T r_tilde + R_3D(pos) mu_k` for reference verification."""
        r_hat = self.transform.inverse(self._decode_lattice_rows(brick.k_packed, brick.k_scales_f16))
        cos, sin = dekker_3d_cos_sin(brick.pos_3d, self.c_hi, self.c_lo, self.axis_idx)
        t_len = int(brick.pos_3d.shape[0])
        mu_rot = apply_rope_3d(
            brick.mu_k.to(self.device, dtype=torch.float32).unsqueeze(2),
            cos.view(1, 1, t_len, self.head_dim // 2), sin.view(1, 1, t_len, self.head_dim // 2),
        )
        return (r_hat + mu_rot).to(out_dtype)

    @torch.no_grad()
    def decode_v(self, brick: H3ProKvE8pBrick, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.transform.inverse(self._decode_lattice_rows(brick.v_packed, brick.v_scales_f16)).to(out_dtype)

    @torch.no_grad()
    def score_qk_a3_folded(self, q: torch.Tensor, brick: H3ProKvE8pBrick, *, scale: Optional[float] = None) -> torch.Tensor:
        """Exact A3_folded 3D-RoPE QK scoring: `(<U_K q, r_tilde> + <R_3D(-pos) q, mu_k>) * scale`."""
        sc = float(self.head_dim) ** -0.5 if scale is None else float(scale)
        q_f32 = q.to(self.device, dtype=torch.float32)
        q_rot = self.transform.forward(q_f32)
        r_tilde = self._decode_lattice_rows(brick.k_packed, brick.k_scales_f16)
        d2 = self.head_dim // 2
        q1, q2 = q_f32[..., :d2], q_f32[..., d2:]
        mu = brick.mu_k.to(self.device, dtype=torch.float32).unsqueeze(2)
        mu1, mu2 = mu[..., :d2], mu[..., d2:]
        alpha, beta = q1 * mu1 + q2 * mu2, q2 * mu1 - q1 * mu2
        cos, sin = dekker_3d_cos_sin(brick.pos_3d, self.c_hi, self.c_lo, self.axis_idx)
        triton_out = _try_triton_sm120_a3_folded_qk(q_rot, r_tilde, alpha, beta, cos, sin, sc)
        if triton_out is not None:
            return triton_out
        term_res = torch.matmul(q_rot, r_tilde.transpose(-1, -2))
        term_mean = torch.matmul(alpha, cos.transpose(0, 1)) + torch.matmul(beta, sin.transpose(0, 1))
        return (term_res + term_mean) * sc

    @torch.no_grad()
    def attend_a3_folded(
        self, q: torch.Tensor, brick: H3ProKvE8pBrick, *, attn_mask: Optional[torch.Tensor] = None, scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Full A3_folded SDPA against a compressed `H3ProKvE8pBrick`."""
        logits = self.score_qk_a3_folded(q, brick, scale=scale)
        if attn_mask is not None:
            logits = logits + attn_mask.to(device=logits.device, dtype=torch.float32)
        v_hat = self.decode_v(brick, out_dtype=torch.float32)
        return torch.matmul(F.softmax(logits, dim=-1), v_hat).to(device=q.device, dtype=q.dtype)
