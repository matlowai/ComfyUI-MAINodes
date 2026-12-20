# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python/NumPy Zero-SAM Step-0 contrastive mask geometry & Fred Bliss 797379b9 head atlas.

Implements §3.5 of `MAINODES_SELF_ATTN_BRICK_DIALS_SPEC.md` matching Fred Bliss `797379b9`:
  - Moving video: Stage-1 mover head `B45 H43` (threshold_z=1.80) intersected with Stage-2
    contrastive word-binding heads `(46,13), (48,3), (48,29), (47,17)` (threshold_z=1.35)
    gated strictly by `(support > 0)`.
  - Static `t=1` still: `shipped_b35_b40` (`B35`, `B40` all-head mean, threshold_z=1.35).
  - Never turns an empty/missing target into a full-frame edit via `invert=True`.

STRICT ZERO-TORCH / ZERO-COMFY INVARIANT:
  This module imports ONLY Python stdlib + NumPy (no `torch`, no `comfy`).
"""
from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np

# Fred Bliss 797379b9 verified head-atlas constants
VIDEO_MOVER_HEAD: Tuple[int, int] = (45, 43)
VIDEO_CONTRAST_HEADS: Tuple[Tuple[int, int], ...] = (
    (46, 13),
    (48, 3),
    (48, 29),
    (47, 17),
)
STILL_SEMANTIC_BLOCKS: Tuple[int, ...] = (35, 40)
DEFAULT_LIP_SYNC_HEADS: Tuple[Tuple[int, int], ...] = (
    (5, 13),
    (5, 29),
    (10, 7),
    (15, 29),
    (18, 2),
    (21, 53),
    (23, 50),
    (23, 54),
    (28, 27),
    (36, 54),
)

DEFAULT_MOVER_THRESHOLD_Z: float = 1.80
DEFAULT_CONTRAST_THRESHOLD_Z: float = 1.35
DEFAULT_STILL_THRESHOLD_Z: float = 1.35
DEFAULT_SOFTNESS: float = 0.25
DEFAULT_SPARSE_FLOOR: float = 0.10
DEFAULT_CROSS_TIME_SCALE_FLOOR: float = 0.55


def select_head_atlas(
    *,
    is_still: bool,
    has_contrast: bool = False,
    requested_preset: str = "auto",
) -> dict[str, Any]:
    """Select and validate the Step-0 head atlas for video vs `t=1` still.

    Explicitly rejects `movers_b45_h43` on a `t=1` still (motion head fails on stills).
    """
    preset = str(requested_preset or "auto").strip().lower()
    if preset not in ("auto", "movers_b45_h43", "shipped_b35_b40"):
        raise ValueError(f"Unsupported head preset: {requested_preset!r}")

    if is_still:
        if preset == "movers_b45_h43":
            raise ValueError(
                "head_preset='movers_b45_h43' is forbidden on t=1 stills (use 'shipped_b35_b40' or 'auto')"
            )
        return {
            "preset": "shipped_b35_b40",
            "mode": "still",
            "stage1_blocks": STILL_SEMANTIC_BLOCKS,
            "stage1_heads": "all",
            "contrast_heads": VIDEO_CONTRAST_HEADS if has_contrast else (),
            "default_threshold_z": DEFAULT_STILL_THRESHOLD_Z,
            "qualified_still_contrast": False if has_contrast else True,
        }

    if preset == "shipped_b35_b40":
        return {
            "preset": "shipped_b35_b40",
            "mode": "video",
            "stage1_blocks": STILL_SEMANTIC_BLOCKS,
            "stage1_heads": "all",
            "contrast_heads": VIDEO_CONTRAST_HEADS if has_contrast else (),
            "default_threshold_z": DEFAULT_CONTRAST_THRESHOLD_Z,
            "qualified_still_contrast": True,
        }

    return {
        "preset": "movers_b45_h43",
        "mode": "video",
        "stage1_blocks": (VIDEO_MOVER_HEAD[0],),
        "stage1_heads": (VIDEO_MOVER_HEAD,),
        "contrast_heads": VIDEO_CONTRAST_HEADS if has_contrast else (),
        "default_threshold_z": DEFAULT_MOVER_THRESHOLD_Z,
        "qualified_still_contrast": True,
    }


def _norm_piece(piece: str) -> Tuple[str, bool]:
    starts_word = piece.startswith(("Ġ", "▁", " ", "\n", "\t"))
    cleaned = piece.lstrip("Ġ▁ \n\t").strip().lower()
    return cleaned, starts_word


def resolve_phrase_tokens(
    target_chips: Sequence[str],
    token_pieces: Sequence[str],
    *,
    contrast_chips: Sequence[str] = (),
    excluded_indices: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Match Unicode phrase chips against actual tokenizer pieces without fabricating indices.

    - Preserves repeated occurrences, deduplicates, excludes padding/reference tags (`excluded_indices`).
    - Strips shared tokens between target and contrast when residual target tokens remain.
    - Rejects missing targets or 100% target/contrast overlap.
    """
    if not target_chips:
        raise ValueError("target_chips must be non-empty")
    if not token_pieces:
        raise ValueError("token_pieces must be non-empty")

    norm_pieces = [_norm_piece(str(p))[0] for p in token_pieces]

    def _match_chip(chip: str) -> list[int]:
        words = [w for w in chip.strip().lower().split() if w]
        if not words:
            return []
        matched: list[int] = []
        n = len(norm_pieces)
        for i in range(n):
            if i in excluded_indices or not norm_pieces[i]:
                continue
            # Try matching multi-token / subword span starting at i
            joined = ""
            span: list[int] = []
            target_concat = "".join(words)
            for j in range(i, min(n, i + max(8, len(words) * 4))):
                if j in excluded_indices:
                    break
                piece_txt = norm_pieces[j]
                if not piece_txt:
                    continue
                joined += piece_txt
                span.append(j)
                if joined == target_concat:
                    matched.extend(span)
                    break
                if not target_concat.startswith(joined):
                    break
        return sorted(set(matched))

    raw_target: list[int] = []
    missing_targets: list[str] = []
    for chip in target_chips:
        hits = _match_chip(chip)
        if not hits:
            missing_targets.append(chip)
        raw_target.extend(hits)
    target_set = sorted(set(raw_target))
    if not target_set or missing_targets:
        raise ValueError(f"Unresolved target phrase chip(s) in current prompt: {missing_targets or list(target_chips)}")

    raw_contrast: list[int] = []
    missing_contrasts: list[str] = []
    for chip in contrast_chips:
        hits = _match_chip(chip)
        if not hits:
            missing_contrasts.append(chip)
        raw_contrast.extend(hits)
    contrast_set = sorted(set(raw_contrast))
    if contrast_chips and (not contrast_set or missing_contrasts):
        raise ValueError(f"Unresolved contrast phrase chip(s) in current prompt: {missing_contrasts or list(contrast_chips)}")

    overlap = sorted(set(target_set) & set(contrast_set))
    eff_target = [i for i in target_set if i not in overlap]
    eff_contrast = [i for i in contrast_set if i not in overlap]
    if contrast_chips and (not eff_target or not eff_contrast):
        raise ValueError(
            f"Target and contrast phrases completely overlap (shared indices={overlap})"
        )

    return {
        "target_indices": eff_target if contrast_chips else target_set,
        "contrast_indices": eff_contrast,
        "shared_stripped": overlap,
    }


def spatial_blur_3x3_np(x_thw: np.ndarray) -> np.ndarray:
    """Separable reflected `[1, 2, 1] / 4` 2D spatial blur over `[T, H, W]`."""
    arr = np.asarray(x_thw, dtype=np.float32)
    _, h, w = arr.shape
    if h < 2 or w < 2:
        return arr.copy()
    # Horizontal reflect pad
    px = np.pad(arr, ((0, 0), (0, 0), (1, 1)), mode="reflect")
    hx = 0.25 * px[:, :, :-2] + 0.50 * px[:, :, 1:-1] + 0.25 * px[:, :, 2:]
    # Vertical reflect pad
    py = np.pad(hx, ((0, 0), (1, 1), (0, 0)), mode="reflect")
    return (0.25 * py[:, :-2, :] + 0.50 * py[:, 1:-1, :] + 0.25 * py[:, 2:, :]).astype(np.float32)


def temporal_smooth_thw_np(x_thw: np.ndarray) -> np.ndarray:
    """`[0.25, 0.50, 0.25]` temporal smoothing with edge replication (`T >= 3`)."""
    arr = np.asarray(x_thw, dtype=np.float32)
    if arr.shape[0] < 3:
        return arr.copy()
    out = arr.copy()
    out[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
    out[0] = 0.75 * arr[0] + 0.25 * arr[1]
    out[-1] = 0.25 * arr[-2] + 0.75 * arr[-1]
    return out


def max_pool_3x3_np(x_thw: np.ndarray, passes: int = 1) -> np.ndarray:
    """3x3 spatial max-pool with `-inf` padding matching `F.max_pool2d(..., 3, 1, 1)`."""
    out = np.asarray(x_thw, dtype=np.float32).copy()
    n_passes = max(0, int(passes))
    _, h, w = out.shape
    if n_passes == 0 or h < 3 or w < 3:
        return out
    for _ in range(n_passes):
        pad = np.pad(out, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=-np.inf)
        acc = np.full_like(out, -np.inf)
        for dy in range(3):
            for dx in range(3):
                acc = np.maximum(acc, pad[:, dy : dy + h, dx : dx + w])
        out = acc
    return out


def z_score_per_frame_np(x_thw: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Robust per-frame `(x - median) / (max(1.4826 * MAD, 0.5 * std_pop) + eps)`."""
    arr = np.asarray(x_thw, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    t_len = arr.shape[0]
    flat = arr.reshape(t_len, -1)
    med = np.median(flat, axis=1, keepdims=True)
    mad = np.median(np.abs(flat - med), axis=1, keepdims=True) * 1.4826
    std = np.std(flat, axis=1, ddof=0, keepdims=True)
    scale = np.maximum(mad, std * 0.5) + float(eps)
    return ((flat - med) / scale).reshape(arr.shape).astype(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def synthesize_attention_mask_np(
    raw_scores_thw: np.ndarray,
    *,
    threshold_z: float = DEFAULT_STILL_THRESHOLD_Z,
    softness: float = DEFAULT_SOFTNESS,
    dilation_passes: int = 0,
    spatial_blur: bool = True,
    temporal_smooth: bool = True,
    invert: bool = False,
    sparse_floor: float = DEFAULT_SPARSE_FLOOR,
    cross_time_scale_floor: float = DEFAULT_CROSS_TIME_SCALE_FLOOR,
    require_nonempty_before_invert: bool = True,
) -> Tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy Step-0 attention mask synthesis matching Fred Bliss `live_policy.py`."""
    s = np.asarray(raw_scores_thw, dtype=np.float32)
    if s.ndim == 2:
        s = s[None, :, :]
    if s.ndim != 3 or s.size == 0:
        raise ValueError(f"raw_scores_thw must be non-empty [T, H, W], got {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("raw_scores_thw contains non-finite values")

    if spatial_blur:
        s = spatial_blur_3x3_np(s)
    if temporal_smooth and s.shape[0] > 1:
        s = temporal_smooth_thw_np(s)

    t_len, ph, pw = s.shape
    flat = s.reshape(t_len, -1)
    med = np.median(flat, axis=1, keepdims=True)
    mad = np.median(np.abs(flat - med), axis=1, keepdims=True) * 1.4826
    std = np.std(flat, axis=1, ddof=0, keepdims=True)
    scale = np.maximum(np.maximum(mad, std * 0.5), 1e-5)
    if t_len > 1:
        ct_floor = max(0.0, float(cross_time_scale_floor))
        scale = np.maximum(scale, ct_floor * np.max(scale, axis=0, keepdims=True))
        scale = np.maximum(scale, 1e-5)
    z = ((flat - med) / scale).reshape(t_len, ph, pw)

    if dilation_passes > 0:
        z = max_pool_3x3_np(z, passes=dilation_passes)

    soft = max(float(softness), 1e-3)
    prob = _sigmoid_np((z - float(threshold_z)) / soft)
    fl = max(0.0, min(0.45, float(sparse_floor)))
    if fl > 0.0:
        prob = np.clip((prob - fl) / max(1.0 - 2.0 * fl, 1e-4), 0.0, 1.0).astype(np.float32)
    else:
        prob = np.clip(prob, 0.0, 1.0).astype(np.float32)

    pre_invert_max = float(prob.max())
    if invert:
        if require_nonempty_before_invert and pre_invert_max <= 0.0:
            raise ValueError(
                "Refusing to invert empty attention mask (missing/zero target cannot become full-frame edit)"
            )
        prob = np.clip(1.0 - prob, 0.0, 1.0).astype(np.float32)

    stats = {
        "shape_thw": [int(t_len), int(ph), int(pw)],
        "coverage_mean": round(float(prob.mean()), 4),
        "hard_coverage_mean": round(float((prob >= 0.5).mean()), 4),
        "sparse_zero_frac": round(float((prob == 0.0).mean()), 4),
        "pre_invert_max": round(pre_invert_max, 4),
        "inverted": bool(invert),
    }
    return prob, stats


def synthesize_contrastive_mask_np(
    stage1_scores_thw: np.ndarray,
    contrast_diff_maps_thw: Sequence[np.ndarray],
    *,
    threshold_z: float = DEFAULT_MOVER_THRESHOLD_Z,
    contrast_threshold_z: float = DEFAULT_CONTRAST_THRESHOLD_Z,
    softness: float = DEFAULT_SOFTNESS,
    dilation_passes: int = 1,
    spatial_blur: bool = True,
    temporal_smooth: bool = True,
    invert: bool = False,
    sparse_floor: float = DEFAULT_SPARSE_FLOOR,
    cross_time_scale_floor: float = DEFAULT_CROSS_TIME_SCALE_FLOOR,
) -> Tuple[np.ndarray, dict[str, Any]]:
    """Two-stage contrastive mask: `M = Mask(min(Z(mover), mean_h Z(diff_h)), 1.35) * 1[support > 0]`."""
    if not contrast_diff_maps_thw:
        raise ValueError("contrast_diff_maps_thw must be non-empty")

    s1 = np.asarray(stage1_scores_thw, dtype=np.float32)
    if s1.ndim == 2:
        s1 = s1[None, :, :]
    for idx, dm in enumerate(contrast_diff_maps_thw):
        arr = np.asarray(dm, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.shape != s1.shape:
            raise ValueError(f"contrast_diff_maps_thw[{idx}] shape {arr.shape} != stage1 shape {s1.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"contrast_diff_maps_thw[{idx}] contains non-finite values")

    support_thw, _ = synthesize_attention_mask_np(
        s1,
        threshold_z=threshold_z,
        softness=softness,
        dilation_passes=dilation_passes,
        spatial_blur=spatial_blur,
        temporal_smooth=temporal_smooth,
        invert=False,
        sparse_floor=sparse_floor,
        cross_time_scale_floor=cross_time_scale_floor,
    )
    z_mover = z_score_per_frame_np(s1)
    z_word = np.mean(np.stack([z_score_per_frame_np(dm) for dm in contrast_diff_maps_thw], axis=0), axis=0)
    fused = np.minimum(z_mover, z_word)

    raw_thw, _ = synthesize_attention_mask_np(
        fused,
        threshold_z=contrast_threshold_z,
        softness=softness,
        dilation_passes=dilation_passes,
        spatial_blur=spatial_blur,
        temporal_smooth=temporal_smooth,
        invert=False,
        sparse_floor=sparse_floor,
        cross_time_scale_floor=cross_time_scale_floor,
    )
    prob = (raw_thw * (support_thw > 0.0).astype(np.float32)).astype(np.float32)
    pre_invert_max = float(prob.max())
    if invert:
        if pre_invert_max <= 0.0:
            raise ValueError(
                "Refusing to invert empty contrastive mask (missing/zero target cannot become full-frame edit)"
            )
        prob = np.clip(1.0 - prob, 0.0, 1.0).astype(np.float32)

    stats = {
        "shape_thw": [int(d) for d in prob.shape],
        "coverage_mean": round(float(prob.mean()), 4),
        "hard_coverage_mean": round(float((prob >= 0.5).mean()), 4),
        "sparse_zero_frac": round(float((prob == 0.0).mean()), 4),
        "support_coverage_mean": round(float((support_thw > 0.0).mean()), 4),
        "pre_invert_max": round(pre_invert_max, 4),
        "inverted": bool(invert),
    }
    return prob, stats
