# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python/NumPy §4 Relationship Coupler operators (Beat, Subject-Pair, Temporal-Viscosity).

Implements §4.1 of `MAINODES_SELF_ATTN_BRICK_DIALS_SPEC.md`:
  a_j(q, k) = 1 + (gain_j - 1) * f_j(q, k)
  A(q, k)   = prod_j a_j(q, k)            (canonicalized by stable rule_id)
  P_C(q, k) = P_base(q, k) * A(q, k) / Z_C

Computed BEFORE forming base `L_0` for stem partitioning, with exact log-domain `A == 0`
exclusion (zero `-inf * 0 = NaN` hazards) and bit-exact `gain == 1.0` neutral bypass.

STRICT ZERO-TORCH / ZERO-COMFY INVARIANT:
  This module imports ONLY Python stdlib + NumPy (no `torch`, no `comfy`).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .mass import compute_group_lse_and_output, stable_logsumexp
from .schema import CouplerSpec


def canonicalize_coupler_rules(
    rules: Sequence[CouplerSpec],
) -> Tuple[CouplerSpec, ...]:
    """Filter neutral rules and sort remaining active rules by stable `rule.id`."""
    active = [r for r in rules if not r.is_neutral()]
    return tuple(sorted(active, key=lambda r: r.id))


def compute_beat_eligibility(
    n_queries: int,
    n_keys: int,
    video_query_mask: np.ndarray,
    selected_audio_key_mask: np.ndarray,
    *,
    curve_q: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Beat coupler eligibility `f(q, k)`: 1 on `(target video Q, selected target audio K)`."""
    vq = np.asarray(video_query_mask, dtype=bool).reshape(n_queries)
    ak = np.asarray(selected_audio_key_mask, dtype=bool).reshape(n_keys)
    f = (vq[:, None] & ak[None, :]).astype(np.float64)
    if curve_q is not None:
        cq = np.asarray(curve_q, dtype=np.float64).reshape(n_queries)
        if np.any(~np.isfinite(cq)) or np.any(cq < 0.0) or np.any(cq > 1.0):
            raise ValueError("curve_q must be finite in [0.0, 1.0]")
        f = f * cq[:, None]
    return f


def compute_pair_eligibility(
    mask_a_q: np.ndarray,
    mask_b_k: np.ndarray,
    direction: str = "both",
    *,
    mask_b_q: Optional[np.ndarray] = None,
    mask_a_k: Optional[np.ndarray] = None,
    curve_q: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Subject-pair eligibility `f(q, k)` over target video positions.

    - `a_reads_b`: `M_A(q) * M_B(k)`
    - `b_reads_a`: `M_B(q) * M_A(k)`
    - `both`: bounded union `1 - (1 - f_AB) * (1 - f_BA)` (prevents double-dosing soft edges)
    """
    ma_q = np.asarray(mask_a_q, dtype=np.float64).reshape(-1)
    mb_k = np.asarray(mask_b_k, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(ma_q)) or np.any(ma_q < 0.0) or np.any(ma_q > 1.0):
        raise ValueError("mask_a_q must be finite in [0.0, 1.0]")
    if np.any(~np.isfinite(mb_k)) or np.any(mb_k < 0.0) or np.any(mb_k > 1.0):
        raise ValueError("mask_b_k must be finite in [0.0, 1.0]")

    if direction == "a_reads_b":
        q_len = ma_q.shape[0]
        f = ma_q[:, None] * mb_k[None, :]
    elif direction == "b_reads_a":
        if mask_b_q is None or mask_a_k is None:
            raise ValueError("direction='b_reads_a' requires explicit mask_b_q and mask_a_k")
        mb_q_arr = np.asarray(mask_b_q, dtype=np.float64).reshape(-1)
        ma_k_arr = np.asarray(mask_a_k, dtype=np.float64).reshape(-1)
        if np.any(~np.isfinite(mb_q_arr)) or np.any(mb_q_arr < 0.0) or np.any(mb_q_arr > 1.0):
            raise ValueError("mask_b_q must be finite in [0.0, 1.0]")
        if np.any(~np.isfinite(ma_k_arr)) or np.any(ma_k_arr < 0.0) or np.any(ma_k_arr > 1.0):
            raise ValueError("mask_a_k must be finite in [0.0, 1.0]")
        q_len = mb_q_arr.shape[0]
        f = mb_q_arr[:, None] * ma_k_arr[None, :]
    elif direction == "both":
        if mask_b_q is None or mask_a_k is None:
            raise ValueError("direction='both' requires explicit mask_b_q and mask_a_k")
        mb_q_arr = np.asarray(mask_b_q, dtype=np.float64).reshape(-1)
        ma_k_arr = np.asarray(mask_a_k, dtype=np.float64).reshape(-1)
        if np.any(~np.isfinite(mb_q_arr)) or np.any(mb_q_arr < 0.0) or np.any(mb_q_arr > 1.0):
            raise ValueError("mask_b_q must be finite in [0.0, 1.0]")
        if np.any(~np.isfinite(ma_k_arr)) or np.any(ma_k_arr < 0.0) or np.any(ma_k_arr > 1.0):
            raise ValueError("mask_a_k must be finite in [0.0, 1.0]")
        if mb_q_arr.shape[0] != ma_q.shape[0]:
            raise ValueError(
                f"direction='both' requires len(mask_b_q) == len(mask_a_q), got {mb_q_arr.shape[0]} vs {ma_q.shape[0]}"
            )
        if ma_k_arr.shape[0] != mb_k.shape[0]:
            raise ValueError(
                f"direction='both' requires len(mask_a_k) == len(mask_b_k), got {ma_k_arr.shape[0]} vs {mb_k.shape[0]}"
            )
        q_len = ma_q.shape[0]
        f_ab = ma_q[:, None] * mb_k[None, :]
        f_ba = mb_q_arr[:, None] * ma_k_arr[None, :]
        f = 1.0 - (1.0 - f_ab) * (1.0 - f_ba)
    else:
        raise ValueError(f"Unsupported pair direction: {direction!r}")

    if curve_q is not None:
        cq = np.asarray(curve_q, dtype=np.float64).reshape(-1)
        if cq.shape[0] != q_len:
            raise ValueError(f"curve_q length {cq.shape[0]} does not match query length {q_len}")
        if np.any(~np.isfinite(cq)) or np.any(cq < 0.0) or np.any(cq > 1.0):
            raise ValueError("curve_q must be finite in [0.0, 1.0]")
        f = f * cq[:, None]
    return np.clip(f, 0.0, 1.0)


def check_viscosity_support(
    frame_centers: np.ndarray,
    radius_frames: int | float,
) -> bool:
    """True iff at least one distinct pair `(t_q != t_k)` has `|t_q - t_k| < radius_frames`."""
    r = float(radius_frames)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"radius_frames must be finite > 0, got {radius_frames!r}")
    t = np.unique(np.asarray(frame_centers, dtype=np.float64).reshape(-1))
    if t.size < 2:
        return False
    min_sep = float(np.min(np.diff(t)))
    return min_sep < r


def compute_viscosity_eligibility(
    t_q: np.ndarray,
    t_k: np.ndarray,
    radius_frames: int | float,
    *,
    is_video_q: Optional[np.ndarray] = None,
    is_video_k: Optional[np.ndarray] = None,
    curve_q: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Temporal viscosity eligibility: `max(0, 1 - |t_q - t_k| / R)` for distinct video times."""
    r = float(radius_frames)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"radius_frames must be finite > 0, got {radius_frames!r}")
    tq = np.asarray(t_q, dtype=np.float64).reshape(-1)
    tk = np.asarray(t_k, dtype=np.float64).reshape(-1)
    dt = np.abs(tq[:, None] - tk[None, :])
    distinct = dt > 0.0
    f = np.where(distinct, np.maximum(0.0, 1.0 - dt / r), 0.0)

    if is_video_q is not None:
        vq = np.asarray(is_video_q, dtype=bool).reshape(tq.shape[0])
        f = np.where(vq[:, None], f, 0.0)
    if is_video_k is not None:
        vk = np.asarray(is_video_k, dtype=bool).reshape(tk.shape[0])
        f = np.where(vk[None, :], f, 0.0)
    if curve_q is not None:
        cq = np.asarray(curve_q, dtype=np.float64).reshape(tq.shape[0])
        if np.any(~np.isfinite(cq)) or np.any(cq < 0.0) or np.any(cq > 1.0):
            raise ValueError("curve_q must be finite in [0.0, 1.0]")
        f = f * cq[:, None]
    return f


def apply_coupling_to_scores(
    base_scores: np.ndarray,
    rules: Sequence[Tuple[str, float, np.ndarray]],
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply canonicalized coupling rules `(rule_id, gain, f_qk)` to `base_scores` in log domain.

    - Neutral (`gain == 1.0` or no active rules): returns `(base_scores, valid_mask)` by identity.
    - Exact `A == 0.0`: excluded via `-inf` / `valid_mask=False` (never `-inf * 0 = NaN`).
    - Rejects any query row whose coupled denominator becomes zero (all keys excluded).
    """
    active = []
    for rid, gain, f_qk in rules:
        g = float(gain)
        if not math.isfinite(g) or g < 0.0:
            raise ValueError(f"rule[{rid}]: gain must be finite >= 0.0, got {gain!r}")
        if g == 1.0:
            continue
        f_arr = np.asarray(f_qk, dtype=np.float64)
        if np.any(~np.isfinite(f_arr)) or np.any(f_arr < 0.0) or np.any(f_arr > 1.0):
            raise ValueError(f"rule[{rid}]: eligibility f(q, k) must be finite in [0.0, 1.0]")
        if not np.any(f_arr > 0.0):
            continue
        active.append((str(rid), g, f_arr))

    if not active:
        return base_scores, valid_mask

    # Canonicalize product order strictly by stable rule_id
    active.sort(key=lambda item: item[0])

    sc = np.asarray(base_scores, dtype=np.float64)
    vm = np.ones(sc.shape, dtype=bool) if valid_mask is None else np.broadcast_to(
        np.asarray(valid_mask, dtype=bool), sc.shape
    ).copy()

    a_prod = np.ones(sc.shape, dtype=np.float64)
    for _, g, f_arr in active:
        a_j = 1.0 + (g - 1.0) * f_arr
        a_prod = a_prod * a_j

    excluded = a_prod <= 0.0
    eff_vm = vm & (~excluded)
    if not np.all(np.any(eff_vm, axis=-1)):
        raise ValueError("Coupling produced a zero-denominator query row (all legal keys excluded)")

    safe_a = np.where(eff_vm, a_prod, 1.0)
    log_a = np.log(safe_a)
    coupled_scores = np.where(eff_vm, sc + log_a, -np.inf)
    return coupled_scores, eff_vm


def coupled_attention_reference(
    base_scores: np.ndarray,
    values: np.ndarray,
    rules: Sequence[Tuple[str, float, np.ndarray]],
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Direct full reference returning `(O_0_coupled, L_0_coupled)` BEFORE stem partitioning."""
    coupled_sc, eff_vm = apply_coupling_to_scores(base_scores, rules, valid_mask=valid_mask)
    l0, o0 = compute_group_lse_and_output(coupled_sc, values, valid_mask=eff_vm)
    return o0, l0


def coupled_attention_tiled(
    base_scores: np.ndarray,
    values: np.ndarray,
    rules: Sequence[Tuple[str, float, np.ndarray]],
    valid_mask: Optional[np.ndarray] = None,
    *,
    q_tile: int = 16,
    k_tile: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Online log-domain tiled reference for `(O_0_coupled, L_0_coupled)` (C07 cross-check)."""
    sc = np.asarray(base_scores, dtype=np.float64)
    val = np.asarray(values, dtype=np.float64)
    if sc.ndim != 2 or val.ndim != 2:
        raise ValueError("coupled_attention_tiled expects 2D [Q, K] scores and [K, D] values")
    q_len, k_len = sc.shape
    d_dim = val.shape[1]
    qt = max(1, int(q_tile))
    kt = max(1, int(k_tile))

    # Filter & canonicalize once
    active = sorted(
        [(str(rid), float(g), np.asarray(f, dtype=np.float64)) for rid, g, f in rules if float(g) != 1.0],
        key=lambda item: item[0],
    )
    if not active:
        l0, o0 = compute_group_lse_and_output(sc, val, valid_mask=valid_mask)
        return o0, l0

    vm_full = np.ones((q_len, k_len), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    out = np.zeros((q_len, d_dim), dtype=np.float64)
    lse = np.full((q_len,), -np.inf, dtype=np.float64)

    for q0 in range(0, q_len, qt):
        q1 = min(q_len, q0 + qt)
        m_acc = np.full((q1 - q0,), -np.inf, dtype=np.float64)
        l_acc = np.zeros((q1 - q0,), dtype=np.float64)
        o_acc = np.zeros((q1 - q0, d_dim), dtype=np.float64)

        for k0 in range(0, k_len, kt):
            k1 = min(k_len, k0 + kt)
            tile_sc = sc[q0:q1, k0:k1]
            tile_vm = vm_full[q0:q1, k0:k1].copy()
            tile_a = np.ones_like(tile_sc)
            for rid, g, f_full in active:
                if not math.isfinite(g) or g < 0.0:
                    raise ValueError(f"rule[{rid}]: invalid gain {g!r}")
                f_tile = f_full[q0:q1, k0:k1]
                if np.any(~np.isfinite(f_tile)) or np.any(f_tile < 0.0) or np.any(f_tile > 1.0):
                    raise ValueError(f"rule[{rid}]: invalid eligibility in tile")
                tile_a = tile_a * (1.0 + (g - 1.0) * f_tile)

            tile_vm &= tile_a > 0.0
            safe_a = np.where(tile_vm, tile_a, 1.0)
            tile_eff = np.where(tile_vm, tile_sc + np.log(safe_a), -np.inf)

            tile_m = np.max(tile_eff, axis=-1)
            new_m = np.maximum(m_acc, tile_m)
            has_any = ~np.isneginf(new_m)
            safe_new_m = np.where(has_any, new_m, 0.0)

            alpha = np.where(np.isneginf(m_acc), 0.0, np.exp(m_acc - safe_new_m))
            tile_exp = np.where(tile_vm, np.exp(tile_eff - safe_new_m[:, None]), 0.0)

            l_acc = l_acc * alpha + np.sum(tile_exp, axis=-1)
            o_acc = o_acc * alpha[:, None] + np.matmul(tile_exp, val[k0:k1])
            m_acc = new_m

        if np.any(l_acc <= 0.0) or np.any(np.isneginf(m_acc)):
            raise ValueError("Tiled coupling produced a zero-denominator query row")
        lse[q0:q1] = m_acc + np.log(l_acc)
        out[q0:q1] = o_acc / l_acc[:, None]

    return out, lse
