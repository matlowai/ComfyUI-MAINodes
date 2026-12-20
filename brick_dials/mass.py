# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python/NumPy exact RAMP LSE mass conservation & Surgical Retake composition.

Implements §3.3 and §5.2 of `MAINODES_SELF_ATTN_BRICK_DIALS_SPEC.md`:
  L_g = logsumexp_j x_gj
  O_g = sum_j exp(x_gj - L_g) V_gj
  p_g = exp(L_g - logsumexp_h L_h)
  w_i = s_i * p_i
  w_0 = 1 - sum_i w_i
  O_mix = w_0 O_0 + sum_i w_i O_i
  O_final = O_U + R(q) * (O_mix - O_U)

STRICT ZERO-TORCH / ZERO-COMFY INVARIANT:
  This module imports ONLY Python stdlib + NumPy (no `torch`, no `comfy`).
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np


def stable_logsumexp(
    x: np.ndarray,
    axis: int = -1,
    keepdims: bool = False,
) -> np.ndarray:
    """Numerically stable FP64 log-sum-exp that preserves `-inf` rows without `NaN`."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[axis] == 0:
        raise ValueError("stable_logsumexp: cannot reduce over empty axis")
    m = np.max(arr, axis=axis, keepdims=True)
    all_neg_inf = np.isneginf(m)
    safe_m = np.where(all_neg_inf, 0.0, m)
    shifted = np.where(all_neg_inf, -np.inf, arr - safe_m)
    sum_exp = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = safe_m + np.log(sum_exp)
    out = np.where(all_neg_inf, -np.inf, out)
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def compute_group_lse_and_output(
    scores: np.ndarray,
    values: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    *,
    allow_all_masked: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact `(L_g, O_g)` in FP64 for a single key/value group.

    Args:
        scores: `[..., Q, K]` scaled Q*K logits.
        values: `[..., K, D]` value vectors.
        valid_mask: optional boolean `[..., Q, K]` mask (`True` = legal key).
    Returns:
        `(lse, out)` with shapes `[..., Q]` and `[..., Q, D]`.
    """
    sc = np.asarray(scores, dtype=np.float64)
    val = np.asarray(values, dtype=np.float64)
    if sc.ndim < 2 or val.ndim < 2:
        raise ValueError(f"Expected >=2D scores and values, got {sc.shape} and {val.shape}")
    if sc.shape[-1] == 0:
        raise ValueError("Group has zero keys (empty group is illegal)")
    if sc.shape[-1] != val.shape[-2]:
        raise ValueError(f"Key count mismatch: scores K={sc.shape[-1]} vs values K={val.shape[-2]}")

    if valid_mask is not None:
        vm = np.broadcast_to(np.asarray(valid_mask, dtype=bool), sc.shape)
        if np.any(~np.isfinite(sc[vm])):
            raise ValueError("Non-finite score on legal key")
        eff_sc = np.where(vm, sc, -np.inf)
    else:
        if np.any(~np.isfinite(sc)):
            raise ValueError("Non-finite score in unmasked group")
        eff_sc = sc

    if np.any(~np.isfinite(val)):
        raise ValueError("Non-finite value tensor in group")

    lse = stable_logsumexp(eff_sc, axis=-1, keepdims=False)
    all_masked = np.isneginf(lse)
    if np.any(all_masked) and not allow_all_masked:
        raise ValueError("All-masked query row encountered (zero legal key support)")

    safe_lse = np.where(all_masked, 0.0, lse)[..., None]
    weights = np.where(all_masked[..., None], 0.0, np.exp(eff_sc - safe_lse))
    out = np.matmul(weights, val)
    return lse, out


def compute_natural_shares(
    lse_groups: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute exact natural partition shares `p_g = exp(L_g - logsumexp_h L_h)`.

    Args:
        lse_groups: sequence `[L_0, L_1, ..., L_K]` where index 0 is the mandatory base group.
    Returns:
        `p` of shape `[G, ...]` in FP64 with `p >= 0` and `sum(p, axis=0) == 1.0`.
    """
    if len(lse_groups) < 1:
        raise ValueError("lse_groups must include at least the base group (index 0)")
    stacked = np.stack([np.asarray(lg, dtype=np.float64) for lg in lse_groups], axis=0)
    if np.any(np.isnan(stacked)) or np.any(np.isposinf(stacked)):
        raise ValueError("Non-finite (+inf or NaN) LSE encountered")
    if np.any(np.isneginf(stacked[0])):
        raise ValueError("Base group (index 0) has -inf LSE (missing base support)")

    l_total = stable_logsumexp(stacked, axis=0, keepdims=True)
    p = np.exp(stacked - l_total)
    if np.any(p < 0.0) or np.any(~np.isfinite(p)):
        raise ValueError("Invalid negative or non-finite natural share")
    return p


def compute_effective_stem_gate(
    strength: float,
    band_gain: float,
    route_mask: np.ndarray | float,
    curve_val: np.ndarray | float,
    spatial_mask: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Compute `s_i = strength * band_gain * route * curve * mask` strictly in `[0, 1]`."""
    s = (
        np.asarray(strength, dtype=np.float64)
        * np.asarray(band_gain, dtype=np.float64)
        * np.asarray(route_mask, dtype=np.float64)
        * np.asarray(curve_val, dtype=np.float64)
        * np.asarray(spatial_mask, dtype=np.float64)
    )
    if np.any(~np.isfinite(s)) or np.any(s < 0.0) or np.any(s > 1.0):
        raise ValueError("Effective stem gate s_i must be finite and in [0.0, 1.0]")
    return s


def mix_lse_stems(
    base_out: np.ndarray,
    base_lse: np.ndarray,
    stem_outs: Sequence[np.ndarray],
    stem_lses: Sequence[np.ndarray],
    stem_gates: Sequence[np.ndarray | float],
    *,
    active_stem_mask: Optional[Sequence[bool]] = None,
) -> dict[str, Any]:
    """Exact RAMP LSE mass-conserving simultaneous stem mixer (§3.3).

    - Globally inactive stems (`active_stem_mask[i] == False`) are excluded BEFORE forming `p_g`.
    - Locally zero gates (`s_i(q) == 0`) remain inside the fixed block union so denominators stay
      continuous across soft mask/curve edges, returning unused natural mass cleanly to base `w_0`.
    - If no active stems remain, or every active stem gate is identically `0.0`, returns `base_out`
      by exact identity (bit-identical `0.0` diff!).
    """
    if not (len(stem_outs) == len(stem_lses) == len(stem_gates)):
        raise ValueError("stem_outs, stem_lses, and stem_gates must have equal length")

    n_stems = len(stem_outs)
    if active_stem_mask is None:
        keep_idx = list(range(n_stems))
    else:
        if len(active_stem_mask) != n_stems:
            raise ValueError("active_stem_mask length mismatch")
        keep_idx = [i for i, flag in enumerate(active_stem_mask) if bool(flag)]

    if not keep_idx:
        ones = np.ones_like(np.asarray(base_lse, dtype=np.float64))
        return {
            "output": base_out,
            "w_base": ones,
            "w_stems": np.zeros((0,) + ones.shape, dtype=np.float64),
            "p_natural": ones[None, ...],
            "max_conservation_err": 0.0,
            "bypassed": True,
        }

    base_lse_f64 = np.asarray(base_lse, dtype=np.float64)
    gates_arr: list[np.ndarray] = []
    all_zero = True
    for idx in keep_idx:
        g = np.broadcast_to(np.asarray(stem_gates[idx], dtype=np.float64), base_lse_f64.shape)
        if np.any(~np.isfinite(g)) or np.any(g < 0.0) or np.any(g > 1.0):
            raise ValueError(f"Stem {idx}: gate s_i must be finite in [0.0, 1.0]")
        if np.any(g > 0.0):
            all_zero = False
        gates_arr.append(g)

    lse_list = [base_lse_f64] + [np.asarray(stem_lses[i], dtype=np.float64) for i in keep_idx]
    p_natural = compute_natural_shares(lse_list)

    if all_zero:
        return {
            "output": base_out,
            "w_base": np.ones_like(base_lse_f64),
            "w_stems": np.zeros((len(keep_idx),) + base_lse_f64.shape, dtype=np.float64),
            "p_natural": p_natural,
            "max_conservation_err": 0.0,
            "bypassed": True,
        }

    s_stack = np.stack(gates_arr, axis=0)  # [K_act, ...]
    w_stems = s_stack * p_natural[1:]
    w_sum_stems = np.sum(w_stems, axis=0)
    w_base = 1.0 - w_sum_stems

    if np.any(w_base < p_natural[0] - 1e-12):
        raise ValueError("Mass conservation invariant violated: w_0 < p_0")

    o0 = np.asarray(base_out, dtype=np.float64)
    o_mix = w_base[..., None] * o0
    for k_pos, orig_i in enumerate(keep_idx):
        o_mix = o_mix + w_stems[k_pos][..., None] * np.asarray(stem_outs[orig_i], dtype=np.float64)

    # Exact passthrough on rows where every stem gate is locally zero
    any_nonzero_q = np.any(s_stack > 0.0, axis=0)
    if not np.all(any_nonzero_q):
        o_mix = np.where(any_nonzero_q[..., None], o_mix, o0)

    total_w = w_base + w_sum_stems
    max_err = float(np.max(np.abs(total_w - 1.0)))
    return {
        "output": o_mix,
        "w_base": w_base,
        "w_stems": w_stems,
        "p_natural": p_natural,
        "max_conservation_err": max_err,
        "bypassed": False,
    }


def compose_retake_output(
    o_upstream: np.ndarray,
    o_mix: np.ndarray,
    retake_gate: np.ndarray | float,
) -> np.ndarray:
    """Exact §5.2 Surgical Retake composition: `O_final = O_U + R(q) * (O_mix - O_U)`.

    Rows with `R(q) == 0.0` (locked opening / outside retake region) select `o_upstream`
    bit-identically without double-multiplying `R` into any stem gate `s_i`.
    """
    r = np.asarray(retake_gate, dtype=np.float64)
    if np.any(~np.isfinite(r)) or np.any(r < 0.0) or np.any(r > 1.0):
        raise ValueError("retake_gate R(q) must be finite and in [0.0, 1.0]")
    if np.all(r == 0.0):
        return o_upstream
    ou = np.asarray(o_upstream, dtype=np.float64)
    om = np.asarray(o_mix, dtype=np.float64)
    r_exp = r[..., None] if r.ndim == ou.ndim - 1 else r
    blended = ou + r_exp * (om - ou)
    return np.where(r_exp == 0.0, ou, blended)


def dense_indicator_shares(
    union_scores: np.ndarray,
    group_slices: Sequence[Tuple[int, int]],
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact dense indicator-V route (§3.3) returning natural shares `[G, ..., Q]`."""
    sc = np.asarray(union_scores, dtype=np.float64)
    k_total = sc.shape[-1]
    n_groups = len(group_slices)
    if n_groups < 1:
        raise ValueError("group_slices must be non-empty")
    ind_v = np.zeros((k_total, n_groups), dtype=np.float64)
    for g_idx, (s, e) in enumerate(group_slices):
        if s < 0 or e <= s or e > k_total:
            raise ValueError(f"Invalid group slice ({s}, {e}) for K={k_total}")
        ind_v[s:e, g_idx] = 1.0
    _, out = compute_group_lse_and_output(sc, ind_v, valid_mask=valid_mask)
    return np.moveaxis(out, -1, 0)
