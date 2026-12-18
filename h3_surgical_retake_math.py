"""Pure-NumPy/stdlib mathematical primitives for `MAINodes_H3SurgicalRetake` (v4).

STRICT ZERO-TORCH / ZERO-SCIPY INVARIANT:
  This module NEVER imports `torch` or `scipy`, so every causal-VAE boundary snap,
  connected-component satellite pruner, variable-stiffness mask featherer, flow-matching
  sigma slicer, and stiffness preset invariant is fast and deterministically verifiable
  on pure CPU without CUDA or heavy ML imports.
"""
from __future__ import annotations

import collections
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. Canonical MiniMax-H3 Geometry & Creator Stiffness Presets
# =============================================================================

SURGICAL_RETAKE_SCHEMA_VERSION: str = "kvdeck.h3.surgical_retake.v4"

DEFAULT_H3_TOTAL_FRAMES: int = 141
DEFAULT_H3_LAT_T: int = 42
DEFAULT_H3_AUDIO_T: int = 235
DEFAULT_H3_EDIT_START_FRAME: int = 56
DEFAULT_H3_TOTAL_STEPS: int = 20
DEFAULT_H3_FLOW_SHIFT: float = 12.0
DEFAULT_MIN_COMPONENT_RATIO: float = 0.10
DEFAULT_ROOM_KV_TAPER_END_FRAC: float = 0.90
DEFAULT_SURGICAL_TAU: float = 0.32
DEFAULT_SURGICAL_DILATE_SPATIAL: int = 2
DEFAULT_SURGICAL_DILATE_TEMPORAL: int = 1
DEFAULT_SURGICAL_FEATHER_SIGMA: float = 1.4
DEFAULT_SURGICAL_FEATHER_TEMPORAL: int = 2
DEFAULT_SURGICAL_QUANT_LEVELS: int = 16

SURGICAL_RETAKE_PRESET_NAMES: Tuple[str, ...] = (
    "micro_tweak",
    "surgical_retake",
    "bold_reperformance",
    "custom",
)

SURGICAL_RETAKE_PRESETS: Dict[str, Dict[str, Any]] = {
    "micro_tweak": {
        "t_edit": 0.45,
        "dilate_spatial": 1,
        "dilate_temporal": 1,
        "feather_spatial_sigma": 1.2,
        "feather_temporal_frames": 2,
        "quant_levels": 16,
        "use_room_kv": True,
        "room_kv_taper_end_frac": 0.90,
        "hard_binary": False,
        "description": "9/20 steps (~2.2x faster): subtle facial expression, gaze, or local lighting polish.",
    },
    "surgical_retake": {
        "t_edit": 0.65,
        "dilate_spatial": 2,
        "dilate_temporal": 1,
        "feather_spatial_sigma": 1.4,
        "feather_temporal_frames": 2,
        "quant_levels": 16,
        "use_room_kv": True,
        "room_kv_taper_end_frac": 0.90,
        "hard_binary": False,
        "description": "13/20 steps (~1.5x faster): default prop swap & localized subject action rewrite.",
    },
    "bold_reperformance": {
        "t_edit": 0.78,
        "dilate_spatial": 2,
        "dilate_temporal": 1,
        "feather_spatial_sigma": 1.4,
        "feather_temporal_frames": 2,
        "quant_levels": 16,
        "use_room_kv": True,
        "room_kv_taper_end_frac": 0.90,
        "hard_binary": False,
        "description": "16/20 steps (~1.25x faster): dramatic large-limb pose + lighting rewrite with room & opening locked.",
    },
}


def resolve_surgical_retake_preset(
    preset: str = "surgical_retake",
    *,
    t_edit: float = 0.65,
    min_component_ratio: float = DEFAULT_MIN_COMPONENT_RATIO,
    dilate_spatial: int = DEFAULT_SURGICAL_DILATE_SPATIAL,
    dilate_temporal: int = DEFAULT_SURGICAL_DILATE_TEMPORAL,
    feather_spatial_sigma: float = DEFAULT_SURGICAL_FEATHER_SIGMA,
    feather_temporal_frames: int = DEFAULT_SURGICAL_FEATHER_TEMPORAL,
    quant_levels: int = DEFAULT_SURGICAL_QUANT_LEVELS,
    use_room_kv: bool = True,
    room_kv_taper_end_frac: float = DEFAULT_ROOM_KV_TAPER_END_FRAC,
    hard_binary: bool = False,
) -> Dict[str, Any]:
    """Resolve a creator stiffness preset into effective surgical re-take parameters.

    `min_component_ratio` (default 0.10; 0.0 disables satellite pruning) is always honored
    across every preset so creators can tune satellite elimination independently.
    """
    key = str(preset or "surgical_retake").strip().lower()
    mcr = float(min(1.0, max(0.0, min_component_ratio)))
    if key == "custom":
        te = float(t_edit)
        if not (0.0 < te <= 1.0):
            raise ValueError(f"t_edit must be in (0, 1], got {te}")
        return {
            "preset": "custom",
            "t_edit": te,
            "min_component_ratio": mcr,
            "dilate_spatial": max(0, int(dilate_spatial)),
            "dilate_temporal": max(0, int(dilate_temporal)),
            "feather_spatial_sigma": max(0.0, float(feather_spatial_sigma)),
            "feather_temporal_frames": max(0, int(feather_temporal_frames)),
            "quant_levels": max(2, int(quant_levels)),
            "use_room_kv": bool(use_room_kv),
            "room_kv_taper_end_frac": float(min(1.0, max(0.0, room_kv_taper_end_frac))),
            "hard_binary": bool(hard_binary),
        }
    if key not in SURGICAL_RETAKE_PRESETS:
        raise ValueError(
            f"Unsupported surgical retake preset: {preset!r} "
            f"(expected one of {SURGICAL_RETAKE_PRESET_NAMES})"
        )
    resolved = dict(SURGICAL_RETAKE_PRESETS[key])
    resolved["preset"] = key
    resolved["min_component_ratio"] = mcr
    # Respect explicit user opt-out of Room KV even on named presets
    resolved["use_room_kv"] = bool(use_room_kv)
    return resolved


# =============================================================================
# 2. Exact MiniMax-H3 Causal Video VAE Boundary Lock
# =============================================================================

def _is_standard_h3_causal_vae_geometry(n_frames: int, n_lat: int) -> bool:
    """True when `(n_frames, n_lat)` follows MiniMax-H3's causal VAE chunking:
    chunk 0 = 2 latents (5 frames); each subsequent chunk = 5 latents (17 frames).
    """
    nf = int(n_frames)
    nl = int(n_lat)
    if nl < 2 or nf < 5:
        return False
    if nl == 2 and nf == 5:
        return True
    if (nl - 2) % 5 != 0 or (nf - 5) % 17 != 0:
        return False
    return ((nl - 2) // 5) == ((nf - 5) // 17)


def pixel_frame_to_h3_latent_index(
    frame_idx: int,
    *,
    n_frames: int = DEFAULT_H3_TOTAL_FRAMES,
    n_lat: int = DEFAULT_H3_LAT_T,
) -> int:
    """Map pixel frame index `[0..n_frames-1]` -> exact MiniMax-H3 latent index `[0..n_lat-1]`."""
    nf = max(1, int(n_frames))
    nl = max(1, int(n_lat))
    f = max(0, min(nf - 1, int(frame_idx)))
    if _is_standard_h3_causal_vae_geometry(nf, nl):
        if f < 5:
            return min(1, int(round(f / 4.0)))
        rel = f - 5
        chunk = rel // 17
        in_chunk = rel % 17
        lat = 2 + chunk * 5 + min(4, int((in_chunk * 5) // 17))
        return max(0, min(nl - 1, lat))
    return max(0, min(nl - 1, int(round(f * (nl - 1) / max(1, nf - 1)))))


def h3_causal_chunk_boundaries(
    *,
    n_frames: int = DEFAULT_H3_TOTAL_FRAMES,
    n_lat: int = DEFAULT_H3_LAT_T,
) -> List[Tuple[int, int]]:
    """Return exact `(latent_start, pixel_frame_start)` causal VAE chunk boundaries."""
    nf = max(1, int(n_frames))
    nl = max(1, int(n_lat))
    if not _is_standard_h3_causal_vae_geometry(nf, nl):
        return [(0, 0)]
    bounds: List[Tuple[int, int]] = [(0, 0)]
    n_chunks = (nl - 2) // 5
    for k in range(n_chunks):
        lat_s = 2 + 5 * k
        pix_s = 5 + 17 * k
        if lat_s < nl and pix_s < nf:
            bounds.append((lat_s, pix_s))
    return bounds


def snap_pixel_frame_to_h3_latent_boundary(
    edit_start_frame: int,
    *,
    n_frames: int = DEFAULT_H3_TOTAL_FRAMES,
    n_lat: int = DEFAULT_H3_LAT_T,
    audio_t: int = DEFAULT_H3_AUDIO_T,
    snap_to_chunk_boundary: bool = True,
) -> Dict[str, Any]:
    """Snap a requested pixel edit start frame cleanly onto a MiniMax-H3 latent boundary.

    When `snap_to_chunk_boundary=True` and `(n_frames, n_lat)` matches MiniMax-H3's causal
    video VAE (`5 + 17*k` frames / `2 + 5*k` latents), snaps to the nearest exact causal VAE
    chunk boundary (`f=0->lat 0, f=5->lat 2, f=22->lat 7, f=39->lat 12, f=56->lat 17, ...`)
    so opening frames `0..(snapped_frame - 1)` decode with ZERO cross-chunk causal VAE bleed!
    """
    nf = max(1, int(n_frames))
    nl = max(1, int(n_lat))
    at = max(1, int(audio_t))
    req = max(0, min(nf, int(edit_start_frame)))

    if req == 0:
        return {
            "requested_frame": 0,
            "snapped_frame": 0,
            "latent_index": 0,
            "locked_frames_end": -1,
            "is_exact_causal_chunk_boundary": True,
            "audio_split_index": 0,
        }

    if req >= nf:
        return {
            "requested_frame": req,
            "snapped_frame": nf,
            "latent_index": nl,
            "locked_frames_end": nf - 1,
            "is_exact_causal_chunk_boundary": True,
            "audio_split_index": at,
        }

    if _is_standard_h3_causal_vae_geometry(nf, nl):
        bounds = h3_causal_chunk_boundaries(n_frames=nf, n_lat=nl)
        if snap_to_chunk_boundary:
            best_lat, best_f = min(bounds, key=lambda pair: (abs(pair[1] - req), pair[1]))
            aud_split = max(0, min(at, int(round(best_f / float(nf) * at))))
            return {
                "requested_frame": req,
                "snapped_frame": int(best_f),
                "latent_index": int(best_lat),
                "locked_frames_end": int(best_f) - 1,
                "is_exact_causal_chunk_boundary": True,
                "audio_split_index": int(aud_split),
            }
        lat_idx = pixel_frame_to_h3_latent_index(req, n_frames=nf, n_lat=nl)
        is_exact = any(b_lat == lat_idx and b_f == req for b_lat, b_f in bounds)
        aud_split = max(0, min(at, int(round(req / float(nf) * at))))
        return {
            "requested_frame": req,
            "snapped_frame": int(req),
            "latent_index": int(lat_idx),
            "locked_frames_end": int(req) - 1,
            "is_exact_causal_chunk_boundary": bool(is_exact),
            "audio_split_index": int(aud_split),
        }

    # General fallback for arbitrary non-141f synthetic test grids
    lat_idx = max(0, min(nl, int(round(req * nl / float(nf)))))
    snapped_f = max(0, min(nf, int(round(lat_idx * nf / float(nl)))))
    aud_split = max(0, min(at, int(round(snapped_f / float(nf) * at))))
    return {
        "requested_frame": req,
        "snapped_frame": int(snapped_f),
        "latent_index": int(lat_idx),
        "locked_frames_end": int(snapped_f) - 1,
        "is_exact_causal_chunk_boundary": False,
        "audio_split_index": int(aud_split),
    }


# =============================================================================
# 3. Pure-NumPy Connected-Component Satellite Pruner, Dilation & Gaussian Blur
# =============================================================================

def _prune_cc_single_2d(
    mask_hw: np.ndarray,
    min_component_ratio: float,
) -> Tuple[np.ndarray, int, int, int]:
    """8-connected component satellite pruner on a single 2D `(H, W)` boolean mask.

    Keeps every connected component whose patch count is `>= max_area * min_component_ratio`
    (always preserving the largest subject/prop component!). Returns:
      `(pruned_hw, comps_before, comps_after, patches_removed)`
    """
    m = np.asarray(mask_hw, dtype=bool)
    h, w = int(m.shape[0]), int(m.shape[1])
    if min_component_ratio <= 0.0 or not bool(m.any()):
        n_active = int(m.sum())
        c = 1 if n_active > 0 else 0
        return m.copy(), c, c, 0

    visited = np.zeros((h, w), dtype=bool)
    components: List[List[Tuple[int, int]]] = []
    nbrs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    ys, xs = np.nonzero(m)
    for y0_i, x0_i in zip(ys.tolist(), xs.tolist()):
        if visited[y0_i, x0_i]:
            continue
        comp: List[Tuple[int, int]] = []
        q: collections.deque[Tuple[int, int]] = collections.deque([(y0_i, x0_i)])
        visited[y0_i, x0_i] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        components.append(comp)

    if not components:
        return np.zeros((h, w), dtype=bool), 0, 0, 0

    max_area = max(len(c) for c in components)
    min_area = float(max_area) * float(min_component_ratio)
    out = np.zeros((h, w), dtype=bool)
    kept = 0
    removed_px = 0
    for comp in components:
        if len(comp) >= min_area or len(comp) == max_area:
            kept += 1
            for cy, cx in comp:
                out[cy, cx] = True
        else:
            removed_px += len(comp)

    return out, len(components), kept, removed_px


def prune_connected_components_2d(
    mask_arr: np.ndarray,
    min_component_ratio: float = DEFAULT_MIN_COMPONENT_RATIO,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Remove tiny disconnected background/door satellite patches from 2D `(H, W)` or 3D `(T, H, W)` masks.

    Preserves the primary subject+prop cluster(s) whose 8-connected area is at least
    `min_component_ratio` (default `0.10` = 10%) of the largest component on each frame.
    """
    arr = np.asarray(mask_arr, dtype=bool)
    mcr = float(min(1.0, max(0.0, min_component_ratio)))
    if arr.ndim == 2:
        pruned, cb, ca, rem = _prune_cc_single_2d(arr, mcr)
        before_px = int(arr.sum())
        after_px = int(pruned.sum())
        return pruned, {
            "min_component_ratio": round(mcr, 4),
            "components_before": int(cb),
            "components_after": int(ca),
            "satellites_removed": int(max(0, cb - ca)),
            "patches_before": before_px,
            "patches_after": after_px,
            "patches_removed": int(rem),
            "patches_removed_pct": round(100.0 * rem / max(1, before_px), 2),
        }
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D (H, W) or 3D (T, H, W) mask, got shape {arr.shape}")

    t_len = int(arr.shape[0])
    out = np.zeros_like(arr, dtype=bool)
    tot_cb = 0
    tot_ca = 0
    tot_rem = 0
    before_px = int(arr.sum())
    for ti in range(t_len):
        p_t, cb, ca, rem = _prune_cc_single_2d(arr[ti], mcr)
        out[ti] = p_t
        tot_cb += cb
        tot_ca += ca
        tot_rem += rem
    after_px = int(out.sum())
    return out, {
        "min_component_ratio": round(mcr, 4),
        "components_before": int(tot_cb),
        "components_after": int(tot_ca),
        "satellites_removed": int(max(0, tot_cb - tot_ca)),
        "patches_before": before_px,
        "patches_after": after_px,
        "patches_removed": int(tot_rem),
        "patches_removed_pct": round(100.0 * tot_rem / max(1, before_px), 2),
    }


def _dilate_tube_np(bin_thw: np.ndarray, dilate_spatial: int, dilate_temporal: int) -> np.ndarray:
    """Pure-NumPy 2D circular disk dilation + 1D temporal dilation on `(T, H, W)` bool."""
    out = np.asarray(bin_thw, dtype=bool).copy()
    ds = max(0, int(dilate_spatial))
    dt = max(0, int(dilate_temporal))
    if ds > 0 and out.size > 0:
        t_len, h, w = out.shape
        padded = np.pad(out, ((0, 0), (ds, ds), (ds, ds)), mode="constant", constant_values=False)
        acc = np.zeros_like(out, dtype=bool)
        r2 = ds * ds + 0.5
        for dy in range(-ds, ds + 1):
            for dx in range(-ds, ds + 1):
                if dy * dy + dx * dx <= r2:
                    acc |= padded[:, ds + dy : ds + dy + h, ds + dx : ds + dx + w]
        out = acc
    if dt > 0 and out.shape[0] > 1:
        t_len = out.shape[0]
        padded_t = np.pad(out, ((dt, dt), (0, 0), (0, 0)), mode="constant", constant_values=False)
        acc_t = np.zeros_like(out, dtype=bool)
        for d in range(-dt, dt + 1):
            acc_t |= padded_t[dt + d : dt + d + t_len]
        out = acc_t
    return out


def _gaussian_blur_2d_np(img_hw: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy separable 2D Gaussian filter with nearest-edge padding."""
    sig = float(sigma)
    arr = np.asarray(img_hw, dtype=np.float32)
    if sig <= 1e-6 or arr.size == 0:
        return arr.copy()
    radius = max(1, int(math.ceil(4.0 * sig)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (xs / sig) ** 2)
    kern /= float(kern.sum())

    # Horizontal pass
    h, w = arr.shape
    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros((h, w), dtype=np.float32)
    for idx, kv in enumerate(kern.tolist()):
        tmp += kv * pad_x[:, idx : idx + w]

    # Vertical pass
    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros((h, w), dtype=np.float32)
    for idx, kv in enumerate(kern.tolist()):
        out += kv * pad_y[idx : idx + h, :]
    return out


def build_audio_temporal_mask_np(
    *,
    audio_t: int = DEFAULT_H3_AUDIO_T,
    audio_split: int = 93,
    audio_end: Optional[int] = None,
    ramp_tokens: int = 6,
) -> np.ndarray:
    """1D audio temporal mask in `[0, 1]`: strictly `0.0` before `audio_split`."""
    at = max(1, int(audio_t))
    s = max(0, min(at, int(audio_split)))
    e = at if audio_end is None else max(s, min(at, int(audio_end)))
    m = np.zeros((at,), dtype=np.float32)
    m[s:e] = 1.0
    r = max(0, int(ramp_tokens))
    if r > 0 and s < e:
        for k in range(min(r, e - s)):
            m[s + k] = float(k + 1) / float(r + 1)
    return m


# =============================================================================
# 4. 3D Spatiotemporal Variable-Stiffness Dirty Mask M(t, h, w) Builder
# =============================================================================

def build_surgical_retake_mask_np(
    salience_vol_thw: np.ndarray,
    *,
    t_split: int = 17,
    t_end: Optional[int] = None,
    tau: float = DEFAULT_SURGICAL_TAU,
    min_component_ratio: float = DEFAULT_MIN_COMPONENT_RATIO,
    dilate_spatial: int = DEFAULT_SURGICAL_DILATE_SPATIAL,
    dilate_temporal: int = DEFAULT_SURGICAL_DILATE_TEMPORAL,
    temporal_union_weight: float = 0.50,
    feather_spatial_sigma: float = DEFAULT_SURGICAL_FEATHER_SIGMA,
    feather_temporal_frames: int = DEFAULT_SURGICAL_FEATHER_TEMPORAL,
    quant_levels: int = DEFAULT_SURGICAL_QUANT_LEVELS,
    hard_binary: bool = False,
    min_spatial_cov: float = 0.14,
    max_spatial_cov: float = 0.45,
    audio_t: int = DEFAULT_H3_AUDIO_T,
    audio_split: int = 93,
    audio_end: Optional[int] = None,
) -> Dict[str, Any]:
    """Build 3D spatiotemporal surgical mask `M(t, hp, wp)` from internal `Q_v x K_t` salience.

    Pipeline:
      1. Robust `p99` normalization + temporal union envelope over `[t_split:t_end]`.
      2. Adaptive threshold safeguard (`[min_spatial_cov, max_spatial_cov]`).
      3. Connected-Component Satellite Pruner (`min_component_ratio`, default `0.10`) applied
         to raw thresholded `M_core` BEFORE dilation (preventing isolated background/door
         speckles from blooming into `+`-shaped islands!) and once more post-dilation BEFORE
         feathering.
      4. Smooth spatial Gaussian feather + temporal ramp-in + discrete quantization
         (`<= quant_levels + 1` unique levels for fast MiniMax-H3 continuous per-token AdaLN).
      5. Strict opening bit-lock (`M[:t_split] == 0.0` and `audio_mask[:audio_split] == 0.0`).
    """
    vol = np.asarray(salience_vol_thw, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D salience volume (Lt, Hp, Wp), got shape {vol.shape}")
    lt, hp, wp = int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2])
    t0 = max(0, min(lt, int(t_split)))
    t1 = lt if t_end is None else max(t0, min(lt, int(t_end)))

    active_sal = np.maximum(0.0, vol[t0:t1].copy())
    if active_sal.size == 0 or float(active_sal.max()) <= 1e-8:
        raise ValueError("Salience volume has zero energy in active edit window [t_split:t_end]")

    p99 = float(np.percentile(active_sal, 99.0))
    scale = p99 if p99 > 1e-8 else float(active_sal.max())
    sal_norm_full = np.clip(np.maximum(0.0, vol) / scale, 0.0, 1.0)
    sal_active = sal_norm_full[t0:t1]

    sal_env = np.max(sal_active, axis=0, keepdims=True)
    w_u = float(np.clip(temporal_union_weight, 0.0, 1.0))
    sal_blend = (1.0 - w_u) * sal_active + w_u * sal_env

    eff_tau = float(tau)
    ds_eff = max(0, int(dilate_spatial))
    dt_eff = max(0, int(dilate_temporal))
    core_bin = sal_blend >= eff_tau
    unpruned_dilated = _dilate_tube_np(core_bin, ds_eff, dt_eff)
    cov = float(unpruned_dilated.mean())

    if cov < min_spatial_cov:
        for cand_tau in np.linspace(eff_tau, 0.12, 12):
            cand_core = sal_blend >= float(cand_tau)
            cand_dil = _dilate_tube_np(cand_core, ds_eff, dt_eff)
            if float(cand_dil.mean()) >= min_spatial_cov:
                core_bin = cand_core
                unpruned_dilated = cand_dil
                eff_tau = float(cand_tau)
                cov = float(unpruned_dilated.mean())
                break
    elif cov > max_spatial_cov:
        ds_shrunk = max(1, ds_eff - 1) if ds_eff > 0 else 0
        for cand_tau in np.linspace(eff_tau, 0.80, 14):
            cand_core = sal_blend >= float(cand_tau)
            cand_dil = _dilate_tube_np(cand_core, ds_shrunk, dt_eff)
            if float(cand_dil.mean()) <= max_spatial_cov:
                core_bin = cand_core
                unpruned_dilated = cand_dil
                eff_tau = float(cand_tau)
                ds_eff = ds_shrunk
                cov = float(unpruned_dilated.mean())
                break

    # Connected-Component Satellite Pruner BEFORE dilation & feathering!
    mcr = float(min(1.0, max(0.0, min_component_ratio)))
    pruned_core, cc_core_stats = prune_connected_components_2d(core_bin, min_component_ratio=mcr)
    dilated = _dilate_tube_np(pruned_core, ds_eff, dt_eff)
    dilated, cc_post_stats = prune_connected_components_2d(dilated, min_component_ratio=mcr)

    raw_dil_area = int(unpruned_dilated.sum())
    pruned_dil_area = int(dilated.sum())
    area_pruned_pct = round(100.0 * max(0, raw_dil_area - pruned_dil_area) / max(1, raw_dil_area), 2)

    mask_unpruned_hard = np.zeros((lt, hp, wp), dtype=np.float32)
    mask_unpruned_hard[t0:t1] = unpruned_dilated.astype(np.float32)
    mask_unpruned_hard[:t0] = 0.0
    if t1 < lt:
        mask_unpruned_hard[t1:] = 0.0

    mask_hard = np.zeros((lt, hp, wp), dtype=np.float32)
    mask_hard[t0:t1] = dilated.astype(np.float32)
    mask_hard[:t0] = 0.0
    if t1 < lt:
        mask_hard[t1:] = 0.0

    mask_patch = np.zeros((lt, hp, wp), dtype=np.float32)
    if hard_binary:
        mask_patch[t0:t1] = dilated.astype(np.float32)
    else:
        soft = np.zeros_like(dilated, dtype=np.float32)
        sig = max(0.0, float(feather_spatial_sigma))
        for ti in range(dilated.shape[0]):
            core_f = dilated[ti].astype(np.float32)
            if sig > 0.0:
                blurred = _gaussian_blur_2d_np(core_f, sigma=sig)
                mx = float(blurred.max())
                if mx > 1e-6:
                    blurred = np.clip(blurred / mx, 0.0, 1.0)
                soft[ti] = np.where(blurred <= 0.04, 0.0, np.clip((blurred - 0.04) / 0.68, 0.0, 1.0))
            else:
                soft[ti] = core_f

        ft = max(0, int(feather_temporal_frames))
        if ft > 0 and soft.shape[0] > 0:
            for k in range(min(ft, soft.shape[0])):
                ramp = float(k + 1) / float(ft + 1)
                soft[k] *= ramp

        q = max(2, int(quant_levels))
        soft = np.round(soft * q) / float(q)
        soft = np.clip(soft, 0.0, 1.0).astype(np.float32)
        mask_patch[t0:t1] = soft

    # STRICT causal-VAE opening bit-lock invariant
    mask_patch[:t0] = 0.0
    if t1 < lt:
        mask_patch[t1:] = 0.0

    # Exact 2x2 repeat to latent spatial resolution (Lt, 2*Hp, 2*Wp)
    mask_latent = np.repeat(np.repeat(mask_patch, 2, axis=1), 2, axis=2).astype(np.float32)

    audio_mask = build_audio_temporal_mask_np(
        audio_t=audio_t,
        audio_split=audio_split,
        audio_end=audio_end,
        ramp_tokens=0 if hard_binary else 6,
    )

    active_m = mask_patch[t0:t1]
    unique_vals = sorted(float(v) for v in np.unique(np.round(mask_patch, 5)))
    stats = {
        "t_split_lat": int(t0),
        "t_end_lat": int(t1),
        "hard_binary": bool(hard_binary),
        "eff_tau": round(eff_tau, 4),
        "eff_dilate_spatial": int(ds_eff),
        "min_component_ratio": round(mcr, 4),
        "raw_hard_active_coverage": round(float(unpruned_dilated.mean()), 4),
        "pruned_hard_active_coverage": round(float(dilated.mean()), 4),
        "pruned_hard_strict_zero_room": round(float((~dilated).mean()), 4),
        "satellite_area_pruned_pct": float(area_pruned_pct),
        "satellites_removed_core": int(cc_core_stats["satellites_removed"]),
        "satellites_removed_post_dilate": int(cc_post_stats["satellites_removed"]),
        "core_patches_removed_pct": float(cc_core_stats["patches_removed_pct"]),
        "opening_max_val": float(mask_patch[:t0].max()) if t0 > 0 else 0.0,
        "active_mean_coverage": round(float(active_m.mean()), 4),
        "active_frac_gt_050": round(float((active_m > 0.50).mean()), 4),
        "active_frac_strict_zero_room": round(float((active_m == 0.0).mean()), 4),
        "active_frac_feather_band": round(float(((active_m > 0.0) & (active_m < 1.0)).mean()), 4),
        "full_clip_locked_frac": round(float((mask_patch == 0.0).mean()), 4),
        "unique_level_count": len(unique_vals),
    }

    return {
        "mask_patch_thw": mask_patch,
        "mask_latent_thw": mask_latent,
        "mask_hard_pruned_thw": mask_hard,
        "mask_hard_unpruned_thw": mask_unpruned_hard,
        "audio_mask_t": audio_mask,
        "salience_norm_thw": sal_norm_full,
        "stats": stats,
    }


# =============================================================================
# 5. Flow-Matching Schedule Slicer, Room KV Taper & Velocity Jacobian Math
# =============================================================================

def compute_h3_flow_sigmas_np(
    steps: int = DEFAULT_H3_TOTAL_STEPS,
    shift: float = DEFAULT_H3_FLOW_SHIFT,
) -> np.ndarray:
    """Exact pure-NumPy MiniMax-H3 `ModelSamplingDiscreteFlow(shift=12.0)` + `'simple'` sigmas."""
    n = max(1, int(steps))
    t_vals = np.linspace(1.0, 0.0, n + 1, dtype=np.float64)
    sh = float(shift)
    sigmas = np.where(t_vals <= 0.0, 0.0, (sh * t_vals) / (1.0 + (sh - 1.0) * t_vals))
    sigmas[0] = 1.0
    sigmas[-1] = 0.0
    return sigmas.astype(np.float32)


def slice_flow_sigmas_for_t_edit(
    full_sigmas: Sequence[float],
    t_edit: float,
) -> Dict[str, Any]:
    """Slice a `(total_steps + 1)` sigma schedule to `n_edit_steps = round(total_steps * t_edit)`.

    On 20 steps:
      - `micro_tweak`        (`t_edit=0.45`) -> `9/20`  steps (`start_step=11`, `2.22x` nominal)
      - `surgical_retake`    (`t_edit=0.65`) -> `13/20` steps (`start_step=7`,  `1.54x` nominal)
      - `bold_reperformance` (`t_edit=0.78`) -> `16/20` steps (`start_step=4`,  `1.25x` nominal)
      - full reroll          (`t_edit=1.00`) -> `20/20` steps (`start_step=0`,  `1.00x` nominal)
    """
    arr = np.asarray(full_sigmas, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"full_sigmas must have length >= 2, got {arr.size}")
    total_steps = int(arr.size - 1)
    te = float(t_edit)
    if not (0.0 < te <= 1.0):
        raise ValueError(f"t_edit must be in (0, 1], got {te}")
    n_edit_steps = max(1, min(total_steps, int(round(total_steps * te))))
    start_step = total_steps - n_edit_steps
    sliced = arr[start_step:].copy()
    return {
        "sigmas": sliced,
        "total_steps": total_steps,
        "start_step": int(start_step),
        "n_edit_steps": int(n_edit_steps),
        "sigma_start": float(sliced[0]),
        "sigma_end": float(sliced[-1]),
        "nominal_speedup": round(float(total_steps) / float(n_edit_steps), 4),
    }


def compute_room_kv_step_gate(
    step_idx: int,
    n_edit_steps: int,
    taper_end_frac: float = DEFAULT_ROOM_KV_TAPER_END_FRAC,
) -> float:
    """Raised-cosine Room KV pin weight gate across active edit steps `[0 .. n_edit_steps-1]`."""
    n_st = max(1, int(n_edit_steps))
    if n_st <= 1:
        return 1.0
    frac = float(max(0, min(n_st - 1, int(step_idx)))) / float(n_st - 1)
    te = float(min(1.0, max(0.0, taper_end_frac)))
    if frac <= te:
        return 1.0
    u = min(1.0, (frac - te) / max(1e-4, 1.0 - te))
    return float(0.5 * (1.0 + math.cos(math.pi * u)))


def compute_masked_const_velocity_jacobian_step(
    z_clean: np.ndarray,
    eps: np.ndarray,
    mask: np.ndarray,
    sigma: float,
    *,
    z_base: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Exact pure-NumPy continuous-mask CONST flow-matching Jacobian identity check:

      t_tok = clamp(1 - m * sigma, max=0.999)
      x_in  = (m * sigma) * eps + (1 - m * sigma) * z_clean
      v_out = (eps - z_clean) * m
      x0    = x_in - v_out * sigma   (recovers z_clean identically for every m in [0, 1]!)
      out   = x0 * m + z_base * (1 - m)  (locks m == 0 to exact z_base!)
    """
    zc = np.asarray(z_clean, dtype=np.float32)
    ep = np.asarray(eps, dtype=np.float32)
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    zb = zc if z_base is None else np.asarray(z_base, dtype=np.float32)
    s = float(sigma)
    t_row = np.minimum(1.0 - m * s, 0.999).astype(np.float32)
    x_in = (m * s) * ep + (1.0 - m * s) * zc
    v_out = (ep - zc) * m
    x0_pred = x_in - v_out * s
    out_inpaint = x0_pred * m + zb * (1.0 - m)
    return {
        "t_row": t_row,
        "x_in": x_in,
        "v_out": v_out,
        "x0_pred": x0_pred,
        "out_inpaint": out_inpaint,
    }
