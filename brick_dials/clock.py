# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python/NumPy H3 clock, temporal curve evaluation, 3-band EQ, and GuardedSpark alignment.

STRICT ZERO-TORCH / ZERO-COMFY INVARIANT:
  This module imports ONLY Python stdlib + NumPy (no `torch`, no `comfy`).
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

from .schema import BandEQ, H3_NUM_BLOCKS, TemporalCurve

H3_FPS: float = 24.0
H3_AUDIO_LATENT_FPS: float = 40.0
H3_FRAME_PER_TOKEN: Tuple[int, ...] = (1, 4, 4, 4, 4)
H3_BAND_RANGES: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]] = (
    (0, 14),
    (15, 29),
    (30, 49),
)

NON_VIDEO_PREFIX_KINDS: frozenset[str] = frozenset({
    "text",
    "cond",
    "cond_audio",
    "ref_img",
    "ref_audio",
    "ref_video",
    "audio",
})
TARGET_VIDEO_KIND: str = "video"


def is_standard_h3_causal_clip(n_frames: int, n_lat: int) -> bool:
    """True when `(n_frames, n_lat)` matches MiniMax-H3 causal VAE `(5 + 17*k, 2 + 5*k)`."""
    nf = int(n_frames)
    nl = int(n_lat)
    if nl < 2 or nf < 5:
        return False
    if nl == 2 and nf == 5:
        return True
    if (nl - 2) % 5 != 0 or (nf - 5) % 17 != 0:
        return False
    return ((nl - 2) // 5) == ((nf - 5) // 17)


def frames_to_latent_t(n_frames: int) -> int:
    """Map exact H3 pixel frame count (`1` still or `5 + 17*k` video) -> latent count `T`."""
    nf = int(n_frames)
    if nf == 1:
        return 1
    if nf >= 5 and (nf - 5) % 17 == 0:
        return 2 + 5 * ((nf - 5) // 17)
    raise ValueError(
        f"Non-standard H3 frame count {nf}: expected 1 (still) or 5 + 17*k "
        f"(e.g., 22, 39, 56, 73, 90, 107, 124, 141)"
    )


def latent_t_to_frames(latent_t: int) -> int:
    """Map H3 video latent count `T` -> total covered pixel frames."""
    lt = int(latent_t)
    if lt < 1:
        raise ValueError(f"latent_t must be >= 1, got {lt}")
    if lt == 1:
        return 1
    return sum(H3_FRAME_PER_TOKEN[i % 5] for i in range(lt))


def video_latent_frame_spans(latent_t: int) -> list[Tuple[int, int]]:
    """Return inclusive-start, exclusive-end pixel-frame spans `[(s_i, e_i)]` per video latent."""
    lt = int(latent_t)
    if lt < 1:
        raise ValueError(f"latent_t must be >= 1, got {lt}")
    if lt == 1:
        return [(0, 1)]
    spans: list[Tuple[int, int]] = []
    cur = 0
    for i in range(lt):
        step = H3_FRAME_PER_TOKEN[i % 5]
        spans.append((cur, cur + step))
        cur += step
    return spans


def video_latent_frame_centers(latent_t: int) -> np.ndarray:
    """Return pixel-frame center positions (FP64) for each video latent instant."""
    spans = video_latent_frame_spans(latent_t)
    return np.array([0.5 * (s + (e - 1)) for s, e in spans], dtype=np.float64)


def audio_latent_times(audio_t: int) -> np.ndarray:
    """Return audio latent start times in seconds (`j / 40.0`)."""
    at = int(audio_t)
    if at < 0:
        raise ValueError(f"audio_t must be >= 0, got {at}")
    return np.arange(at, dtype=np.float64) / H3_AUDIO_LATENT_FPS


def validate_stereo_audio_layout(total_audio_rows: int) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
    """Validate channel-major stereo audio `[L_0..L_{T-1}, R_0..R_{T-1}]`.

    Rejects odd or zero lengths so mono/unknown packs never carry channel-specific edits.
    """
    n = int(total_audio_rows)
    if n < 2 or (n % 2) != 0:
        raise ValueError(
            f"Stereo channel-major audio requires even row count >= 2, got {n}"
        )
    half = n // 2
    return half, (0, half), (half, n)


def clip_duration_seconds(latent_t: int, audio_t: int = 0) -> float:
    """Return authoritative clip duration in seconds (video duration, or audio-only fallback)."""
    lt = int(latent_t)
    at = int(audio_t)
    if lt > 0:
        return float(latent_t_to_frames(lt)) / H3_FPS
    if at > 0:
        return float(at) / H3_AUDIO_LATENT_FPS
    raise ValueError("Unknown time base: both latent_t and audio_t are 0")


def resolve_band_eq_gain(eq: BandEQ, block_idx: int, *, num_blocks: int = H3_NUM_BLOCKS) -> float:
    """Resolve 3-band EQ gain for block `block_idx` on a 50-block H3 model."""
    if int(num_blocks) != H3_NUM_BLOCKS:
        raise ValueError(
            f"Unsupported block count {num_blocks}: 3-band EQ profile requires {H3_NUM_BLOCKS} blocks"
        )
    b = int(block_idx)
    if b < 0 or b >= H3_NUM_BLOCKS:
        raise ValueError(f"block_idx {b} out of range [0, {H3_NUM_BLOCKS - 1}]")
    if b <= 14:
        return eq.layout
    if b <= 29:
        return eq.motion
    return eq.look


def _bernstein_cubic(t: float, p0: float, p1: float, p2: float, p3: float) -> float:
    mt = 1.0 - t
    return (mt * mt * mt) * p0 + 3.0 * (mt * mt) * t * p1 + 3.0 * mt * (t * t) * p2 + (t * t * t) * p3


def _eval_curve_scalar(curve: TemporalCurve, u: float) -> float:
    if not math.isfinite(u):
        raise ValueError(f"Non-finite normalized time u={u!r}")
    pts = curve.points
    if u <= 0.0:
        return pts[0][1]
    if u >= 1.0:
        return pts[-1][1]

    # Locate segment [seg_i, seg_i + 1]
    seg_i = 0
    for i in range(len(pts) - 1):
        if pts[i][0] <= u <= pts[i + 1][0]:
            seg_i = i
            break

    u0, y0 = pts[seg_i]
    u3, y3 = pts[seg_i + 1]
    if u == u0:
        return y0
    if u == u3:
        return y3

    if curve.kind == "linear":
        alpha = (u - u0) / (u3 - u0)
        return y0 + alpha * (y3 - y0)

    # Monotonic cubic Bezier bisection in parameter t in [0, 1]
    u1, y1, u2, y2 = curve.handles[seg_i]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        u_mid = _bernstein_cubic(mid, u0, u1, u2, u3)
        if u_mid < u:
            lo = mid
        else:
            hi = mid
    t_star = 0.5 * (lo + hi)
    return float(min(1.0, max(0.0, _bernstein_cubic(t_star, y0, y1, y2, y3))))


def eval_temporal_curve(curve: TemporalCurve, u: float | np.ndarray) -> np.ndarray:
    """Evaluate a validated `TemporalCurve` at scalar or array of normalized times in `[0, 1]`."""
    arr = np.asarray(u, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("eval_temporal_curve: non-finite time coordinate")
    flat = arr.reshape(-1)
    out = np.array([_eval_curve_scalar(curve, float(v)) for v in flat], dtype=np.float64)
    return out.reshape(arr.shape)


def eval_video_latent_curve(
    curve: TemporalCurve,
    latent_t: int,
    *,
    holds: Sequence[int] | None = None,
    is_retimed: bool = False,
) -> np.ndarray:
    """Evaluate `curve` per video latent instant using H3's exact `1,4,4,4,4` pixel-frame clock.

    - Still (`latent_t == 1`): evaluates at `u = 0.0`.
    - Retimed graph without validated `holds`: rejects non-constant curves (per spec §3.4).
    """
    lt = int(latent_t)
    if lt < 1:
        raise ValueError(f"latent_t must be >= 1, got {lt}")
    if is_retimed and holds is None and not curve.is_constant():
        raise ValueError("Non-constant curve blocked on retimed graph without validated hold map")
    if lt == 1:
        return np.array([_eval_curve_scalar(curve, 0.0)], dtype=np.float64)

    spans = video_latent_frame_spans(lt)
    total_frames = spans[-1][1]
    if holds is not None:
        hold_list = [int(h) for h in holds]
        if any(h < 1 for h in hold_list):
            raise ValueError("holds entries must all be >= 1")
        if sum(hold_list) != total_frames:
            raise ValueError(
                f"Hold map stretches to {sum(hold_list)} frames, expected {total_frames}"
            )
        real_frame_idx = np.repeat(np.arange(len(hold_list), dtype=np.float64), hold_list)
        denom = float(len(hold_list))
        out = np.empty(lt, dtype=np.float64)
        for i, (s, e) in enumerate(spans):
            us = real_frame_idx[s:e] / denom
            out[i] = float(np.mean(eval_temporal_curve(curve, us)))
        return out

    denom = float(total_frames)
    out = np.empty(lt, dtype=np.float64)
    for i, (s, e) in enumerate(spans):
        us = np.arange(s, e, dtype=np.float64) / denom
        out[i] = float(np.mean(eval_temporal_curve(curve, us)))
    return out


def eval_audio_latent_curve(
    curve: TemporalCurve,
    audio_t: int,
    *,
    duration_s: float | None = None,
    holds: Sequence[int] | None = None,
    is_retimed: bool = False,
) -> np.ndarray:
    """Evaluate `curve` per audio latent instant (`j / 40.0 s` normalized by clip duration)."""
    at = int(audio_t)
    if at < 0:
        raise ValueError(f"audio_t must be >= 0, got {at}")
    if at == 0:
        return np.zeros((0,), dtype=np.float64)
    if is_retimed and holds is None and not curve.is_constant():
        raise ValueError("Non-constant curve blocked on retimed graph without validated hold map")

    times = audio_latent_times(at)
    if holds is not None:
        hold_list = [int(h) for h in holds]
        if any(h < 1 for h in hold_list):
            raise ValueError("holds entries must all be >= 1")
        stretched_edges = np.cumsum([0] + hold_list, dtype=np.float64) / H3_FPS
        real_edges = np.arange(len(hold_list) + 1, dtype=np.float64) / H3_FPS
        real_times = np.interp(times, stretched_edges, real_edges)
        denom = float(len(hold_list)) / H3_FPS
        return eval_temporal_curve(curve, np.clip(real_times / denom, 0.0, 1.0))

    dur = float(duration_s) if duration_s is not None else float(at) / H3_AUDIO_LATENT_FPS
    if not math.isfinite(dur) or dur <= 0.0:
        raise ValueError(f"Invalid audio duration_s={dur!r}")
    return eval_temporal_curve(curve, np.clip(times / dur, 0.0, 1.0))


def compute_guard_sink_blocks(
    guard_end: int,
    block_size: int,
) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
    """Compute dynamic GuardedSpark `N = ceil(guard_end / block_size)` and `[0, N]` ranges.

    ZERO hardcoded block sizes (64) or guard lengths (464): both are derived at runtime.
    Returns `(n_sink, sink_blocks, sink_q)`.
    """
    if isinstance(guard_end, bool) or not isinstance(guard_end, int) or guard_end < 0:
        raise ValueError(f"guard_end must be integer >= 0, got {guard_end!r}")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be integer >= 1, got {block_size!r}")
    n_sink = 0 if guard_end == 0 else int(math.ceil(guard_end / block_size))
    rng = (0, n_sink)
    return n_sink, rng, rng


def compute_guard_end_from_segments(
    segments: Sequence[Tuple[str, int, int]],
) -> int:
    """Compute exclusive `guard_end` of the non-target-video prefix from packed layout segments.

    Each segment is `(kind, start, end)`. Validates contiguous packing and rejects interleaved
    non-target-video segments appearing after target `video` rows.
    """
    if not segments:
        raise ValueError("Packed layout segments must be non-empty")
    cursor = 0
    seen_video = False
    guard_end = 0
    for idx, seg in enumerate(segments):
        if len(seg) != 3:
            raise ValueError(f"segments[{idx}]: expected (kind, start, end)")
        kind, start, end = str(seg[0]), int(seg[1]), int(seg[2])
        if start != cursor or end < start:
            raise ValueError(
                f"segments[{idx}] ({kind}): non-contiguous range [{start}, {end}) at cursor {cursor}"
            )
        cursor = end
        if kind == TARGET_VIDEO_KIND:
            seen_video = True
        elif kind in NON_VIDEO_PREFIX_KINDS:
            if seen_video:
                raise ValueError(
                    f"segments[{idx}] ({kind}): protected prefix segment interleaved after target video"
                )
            guard_end = end
        else:
            raise ValueError(f"segments[{idx}]: unknown segment kind {kind!r}")
    return guard_end
