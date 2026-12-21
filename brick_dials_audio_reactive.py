# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio-Reactive Temporal Curves & 3D Spatio-Temporal SAM2/SAM3 Mask Shaper for H3 Brick Dials.

Pure NumPy/PyTorch FFT/STFT DSP (< 5 ms CPU, zero librosa/scipy dependency).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from brick_dials.schema import SCHEMA_VERSION, TemporalCurve, parse_rack_json
from brick_dials_ops import adapt_spatial_temporal_mask_to_video_tokens

CATEGORY_BRICK_DIALS: str = "MAINodes/KVDeck Text Bricks"
EMPTY_RACK_JSON: str = '{"v":1,"enabled":true,"rows":[]}'

AUDIO_BANDS: Tuple[str, ...] = ("full", "sub_bass", "bass", "mid", "vocal", "high", "onset_flux")
CURVE_MODES: Tuple[str, ...] = ("envelope", "onset_pulse", "gate_binary", "invert", "constant_one")
SPATIAL_MODES: Tuple[str, ...] = (
    "auto_base_or_full", "full_frame", "base_mask_multiply", "base_mask_invert",
    "radial_center", "radial_edge_vignette", "bottom_up_eq", "horizontal_sweep",
)
_BAND_HZ_RANGES: Dict[str, Tuple[float, float]] = {
    "sub_bass": (20.0, 80.0), "bass": (60.0, 250.0), "mid": (250.0, 2000.0),
    "vocal": (300.0, 3400.0), "high": (4000.0, 12000.0),
}


def _extract_mono_audio(audio: Mapping[str, Any]) -> Tuple[np.ndarray, int]:
    if not isinstance(audio, Mapping) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("audio must be a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'")
    sr = int(audio["sample_rate"])
    if sr <= 0:
        raise ValueError(f"audio sample_rate must be > 0, got {sr}")
    wf = audio["waveform"]
    arr = wf.detach().to(device="cpu", dtype=torch.float32).numpy() if torch.is_tensor(wf) else np.asarray(wf, dtype=np.float32)
    if arr.ndim == 3:
        mono = arr[0].mean(axis=0)
    elif arr.ndim == 2:
        mono = arr.mean(axis=0)
    elif arr.ndim == 1:
        mono = arr
    else:
        raise ValueError(f"Unsupported audio waveform shape {tuple(arr.shape)}")
    if not np.all(np.isfinite(mono)):
        raise ValueError("audio waveform contains non-finite values (NaN/Inf)")
    return np.ascontiguousarray(mono, dtype=np.float32), sr


def _compute_frame_spectra(mono: np.ndarray, sample_rate: int, fps: float, num_frames: int) -> Tuple[np.ndarray, np.ndarray, float]:
    n_samples = int(mono.shape[0])
    if n_samples == 0:
        return np.zeros((num_frames, 1), dtype=np.float32), np.zeros((1,), dtype=np.float32), 0.0
    spf = float(sample_rate) / float(fps)
    win_len = max(256, min(4096, int(round(spf))))
    win_len += win_len % 2
    n_fft = max(4096, 1 << (win_len - 1).bit_length())
    half = win_len // 2

    padded = np.pad(mono, (half, half + win_len), mode="constant")
    starts = np.clip(np.round(np.arange(num_frames, dtype=np.float64) * spf).astype(np.int64), 0, max(0, n_samples - 1))
    frames = padded[starts[:, None] + np.arange(win_len, dtype=np.int64)[None, :]]
    rms_peak = float(np.max(np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)))) if frames.size else 0.0

    window = np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate)).astype(np.float32)
    return mag, freqs, rms_peak


def _envelope_follower(raw: np.ndarray, fps: float, attack_ms: float, release_ms: float) -> np.ndarray:
    dt_ms = 1000.0 / float(fps)
    alpha_a = 1.0 - math.exp(-dt_ms / float(attack_ms)) if float(attack_ms) > 0.0 else 1.0
    alpha_r = 1.0 - math.exp(-dt_ms / float(release_ms)) if float(release_ms) > 0.0 else 1.0
    out = np.empty(raw.shape[0], dtype=np.float64)
    cur = float(raw[0])
    out[0] = cur
    for i in range(1, raw.shape[0]):
        x = float(raw[i])
        cur += (alpha_a if x >= cur else alpha_r) * (x - cur)
        out[i] = cur
    return out


def _detect_onset_frames(flux_norm: np.ndarray, threshold: float) -> List[int]:
    n, thr = int(flux_norm.shape[0]), float(threshold)
    return [
        i for i in range(n)
        if float(flux_norm[i]) >= thr and float(flux_norm[i]) > 0.0
        and (i == 0 or float(flux_norm[i]) >= float(flux_norm[i - 1]))
        and (i == n - 1 or float(flux_norm[i]) > float(flux_norm[i + 1]))
    ]


def _build_temporal_window(num_frames: int, start_frame: int, end_frame: int, fade_frames: int) -> Tuple[np.ndarray, int, int]:
    t = int(num_frames)
    s = max(0, min(t, int(start_frame)))
    e = t if int(end_frame) < 0 else max(0, min(t, int(end_frame)))
    w = np.zeros(t, dtype=np.float64)
    if e <= s:
        return w, s, e
    w[s:e] = 1.0
    ff = max(0, int(fade_frames))
    if ff > 0:
        n_edge = min(ff, e - s)
        k = np.arange(n_edge, dtype=np.float64)
        w[s : s + n_edge] = np.minimum(w[s : s + n_edge], 0.5 * (1.0 - np.cos(math.pi * (k + 0.5) / float(ff))))
        w[e - n_edge : e] = np.minimum(w[e - n_edge : e], 0.5 * (1.0 - np.cos(math.pi * (n_edge - 0.5 - k) / float(ff))))
    return w, s, e


def _normalize_base_mask(base_mask: torch.Tensor, num_frames: int) -> torch.Tensor:
    if not torch.is_tensor(base_mask):
        raise ValueError(f"base_mask must be a torch.Tensor, got {type(base_mask).__name__}")
    if not bool(torch.isfinite(base_mask).all().item()):
        raise ValueError("base_mask contains non-finite values (NaN/Inf)")
    bm = base_mask.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
    if bm.ndim == 2:
        bm = bm.unsqueeze(0)
    elif bm.ndim == 4 and int(bm.shape[1]) == 1:
        bm = bm.squeeze(1)
    elif bm.ndim != 3:
        raise ValueError(f"Unsupported base_mask shape {tuple(bm.shape)}")
    t_in, h, w = int(bm.shape[0]), int(bm.shape[1]), int(bm.shape[2])
    if t_in <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"base_mask has empty dimension: {tuple(bm.shape)}")
    if t_in == num_frames:
        return bm
    if t_in == 1:
        return bm.repeat(num_frames, 1, 1)
    flat = bm.reshape(t_in, h * w).transpose(0, 1).unsqueeze(0)
    if t_in > num_frames:
        res = F.interpolate(flat, size=int(num_frames), mode="area")
    else:
        res = F.interpolate(flat, size=int(num_frames), mode="linear", align_corners=False)
    return res.squeeze(0).transpose(0, 1).reshape(num_frames, h, w).clamp(0.0, 1.0)


def _apply_morph_and_feather(mask_thw: torch.Tensor, dilate_px: int, feather_px: float) -> torch.Tensor:
    x = mask_thw.unsqueeze(1)
    d = int(dilate_px)
    if d != 0:
        r, k = abs(d), 2 * abs(d) + 1
        xp = F.pad(x, (r, r, r, r), mode="replicate")
        x = F.max_pool2d(xp, kernel_size=k, stride=1) if d > 0 else -F.max_pool2d(-xp, kernel_size=k, stride=1)
    fp = float(feather_px)
    if fp > 0.0:
        sigma = max(0.25, fp * 0.5)
        rad = max(1, int(math.ceil(2.5 * sigma)))
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
        k1 = k1 / k1.sum()
        x = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, rad, rad), mode="replicate"), k1.view(1, 1, -1, 1))
    return x.squeeze(1).clamp(0.0, 1.0)


def _build_spatial_mask(
    curve_vals: np.ndarray, spatial_mode: str, base_thw: Optional[torch.Tensor],
    mask_h: int, mask_w: int, invert_mask: bool, dilate_px: int, feather_px: float,
) -> torch.Tensor:
    t = int(curve_vals.shape[0])
    h, w = (int(base_thw.shape[1]), int(base_thw.shape[2])) if base_thw is not None else (int(mask_h), int(mask_w))
    c = torch.from_numpy(curve_vals.astype(np.float32)).view(t, 1, 1)

    if spatial_mode in ("auto_base_or_full", "base_mask_multiply"):
        spatial = base_thw if base_thw is not None else torch.ones((t, h, w), dtype=torch.float32)
        out = _apply_morph_and_feather(spatial, dilate_px, feather_px) * c
    elif spatial_mode == "full_frame":
        out = torch.ones((t, h, w), dtype=torch.float32) * c
    elif spatial_mode == "base_mask_invert":
        spatial = (1.0 - base_thw) if base_thw is not None else torch.ones((t, h, w), dtype=torch.float32)
        out = _apply_morph_and_feather(spatial, dilate_px, feather_px) * c
    elif spatial_mode in ("radial_center", "radial_edge_vignette"):
        yy = torch.linspace(-1.0, 1.0, h, dtype=torch.float32).view(h, 1)
        xx = torch.linspace(-1.0, 1.0, w, dtype=torch.float32).view(1, w)
        rad = torch.sqrt(xx * xx + yy * yy) / math.sqrt(2.0)
        field = (1.0 - rad) if spatial_mode == "radial_center" else rad
        out = _apply_morph_and_feather(field.clamp(0.0, 1.0).unsqueeze(0).expand(t, h, w).clone(), dilate_px, feather_px) * c
    elif spatial_mode == "bottom_up_eq":
        h_norm = torch.linspace(1.0, 0.0, h, dtype=torch.float32).view(1, h, 1)
        edge = max(1.0 / max(h, 1), 0.04)
        out = _apply_morph_and_feather(((c - h_norm) / edge + 0.5).clamp(0.0, 1.0).expand(t, h, w).clone(), dilate_px, feather_px)
    elif spatial_mode == "horizontal_sweep":
        x_norm = torch.linspace(0.0, 1.0, w, dtype=torch.float32).view(1, 1, w)
        u_t = torch.linspace(0.0, 1.0, t, dtype=torch.float32).view(t, 1, 1)
        sweep = torch.exp(-0.5 * ((x_norm - u_t) / 0.15) ** 2)
        out = _apply_morph_and_feather((sweep * c).expand(t, h, w).clone(), dilate_px, feather_px)
    else:
        raise ValueError(f"Unsupported spatial_mode: {spatial_mode!r}")

    return (1.0 - out if invert_mask else out).clamp(0.0, 1.0).to(dtype=torch.float32)


def _curve_to_temporal_curve(values: np.ndarray, max_knots: int = 128) -> TemporalCurve:
    n = int(values.shape[0])
    if n <= 1:
        y0 = round(float(np.clip(values[0], 0.0, 1.0)), 6) if n == 1 else 1.0
        return TemporalCurve(kind="linear", points=((0.0, y0), (1.0, y0)))
    indices = np.arange(n, dtype=np.int64) if n <= max_knots else np.unique(np.round(np.linspace(0, n - 1, max_knots)).astype(np.int64))
    denom = float(n - 1)
    pts = tuple(
        (0.0 if pos == 0 else (1.0 if pos == len(indices) - 1 else round(float(idx) / denom, 6)),
         round(float(np.clip(values[idx], 0.0, 1.0)), 6))
        for pos, idx in enumerate(indices)
    )
    return TemporalCurve(kind="linear", points=pts)


def _inject_curve_into_rack(rack: str, curve: TemporalCurve, row_index: int) -> str:
    if not rack or not rack.strip():
        return EMPTY_RACK_JSON
    enabled, rows = parse_rack_json(rack)
    idx = int(row_index)
    if idx >= len(rows):
        raise ValueError(f"row_index {idx} out of range for rack with {len(rows)} row(s)")
    updated = [replace(r, curve=curve) if (idx < 0 or i == idx) else r for i, r in enumerate(rows)]
    return json.dumps({"v": SCHEMA_VERSION, "enabled": enabled, "rows": [r.to_dict() for r in updated]}, separators=(",", ":"), ensure_ascii=False)


class MAINodes_H3AudioReactiveDialMask:
    """Audio-reactive temporal curve & 3D spatio-temporal SAM2/SAM3 mask generator for H3 Brick Dials."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "band": (list(AUDIO_BANDS), {"default": "bass"}),
                "curve_mode": (list(CURVE_MODES), {"default": "envelope"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.5}),
                "num_frames": ("INT", {"default": 73, "min": 1, "max": 4096, "step": 1}),
                "attack_ms": ("FLOAT", {"default": 25.0, "min": 0.0, "max": 2000.0, "step": 1.0}),
                "release_ms": ("FLOAT", {"default": 140.0, "min": 0.0, "max": 5000.0, "step": 5.0}),
                "threshold": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 8.0, "step": 0.05}),
                "floor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "ceiling": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "row_index": ("INT", {"default": -1, "min": -1, "max": 64, "step": 1}),
                "spatial_mode": (list(SPATIAL_MODES), {"default": "auto_base_or_full"}),
                "invert_mask": ("BOOLEAN", {"default": False}),
                "dilate_px": ("INT", {"default": 0, "min": -64, "max": 64, "step": 1}),
                "feather_px": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5}),
                "temporal_start_frame": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1}),
                "temporal_end_frame": ("INT", {"default": -1, "min": -1, "max": 4096, "step": 1}),
                "fade_frames": ("INT", {"default": 0, "min": 0, "max": 512, "step": 1}),
                "mask_width": ("INT", {"default": 84, "min": 1, "max": 4096, "step": 1}),
                "mask_height": ("INT", {"default": 48, "min": 1, "max": 4096, "step": 1}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Optional ComfyUI AUDIO dict {'waveform': [B,C,S], 'sample_rate': int}."}),
                "base_mask": ("MASK", {"tooltip": "Optional 2D/3D/4D SAM2/SAM3/Kijai MASK ([H,W], [1,H,W], [T,H,W], [T,1,H,W])."}),
                "rack": ("STRING", {"default": "", "multiline": False, "forceInput": False, "tooltip": "Optional H3BrickDial rack JSON to inject the generated temporal curve into."}),
            },
        }

    RETURN_TYPES = ("MASK", "STRING", "STRING")
    RETURN_NAMES = ("mask", "rack", "curve_json")
    FUNCTION = "generate"
    CATEGORY = CATEGORY_BRICK_DIALS

    def generate(
        self, band: str = "bass", curve_mode: str = "envelope", fps: float = 24.0, num_frames: int = 73,
        attack_ms: float = 25.0, release_ms: float = 140.0, threshold: float = 0.25, gamma: float = 1.0,
        floor: float = 0.0, ceiling: float = 1.0, row_index: int = -1, spatial_mode: str = "auto_base_or_full",
        invert_mask: bool = False, dilate_px: int = 0, feather_px: float = 0.0, temporal_start_frame: int = 0,
        temporal_end_frame: int = -1, fade_frames: int = 0, mask_width: int = 84, mask_height: int = 48,
        audio: Optional[Mapping[str, Any]] = None, base_mask: Optional[torch.Tensor] = None, rack: str = "",
    ) -> Tuple[torch.Tensor, str, str]:
        if band not in AUDIO_BANDS:
            raise ValueError(f"Unsupported band: {band!r}")
        if curve_mode not in CURVE_MODES:
            raise ValueError(f"Unsupported curve_mode: {curve_mode!r}")
        if spatial_mode not in SPATIAL_MODES:
            raise ValueError(f"Unsupported spatial_mode: {spatial_mode!r}")
        t, fps_f = int(num_frames), float(fps)
        if t < 1:
            raise ValueError(f"num_frames must be >= 1, got {t}")
        if not math.isfinite(fps_f) or fps_f <= 0.0:
            raise ValueError(f"fps must be finite and > 0, got {fps!r}")

        rms_peak, onset_frames = 0.0, []
        if audio is not None:
            mono, sr = _extract_mono_audio(audio)
            mag, freqs, rms_peak = _compute_frame_spectra(mono, sr, fps_f, t)
            full_amp = np.sqrt(np.sum(mag * mag, axis=1, dtype=np.float64))
            full_peak = float(np.max(full_amp)) if full_amp.size else 0.0

            prev_mag = np.vstack([np.zeros((1, mag.shape[1]), dtype=np.float32), mag[:-1]])
            flux = np.sum(np.maximum(0.0, mag - prev_mag), axis=1, dtype=np.float64)
            flux_peak = float(np.max(flux)) if flux.size else 0.0
            flux_norm = (flux / flux_peak) if flux_peak > 1e-8 else np.zeros(t, dtype=np.float64)
            onset_frames = _detect_onset_frames(flux_norm, float(threshold))

            if band == "onset_flux":
                raw = flux_norm
            elif full_peak <= 1e-8:
                raw = np.zeros(t, dtype=np.float64)
            elif band == "full":
                raw = full_amp / full_peak
            else:
                lo_hz, hi_hz = _BAND_HZ_RANGES[band]
                bmask = (freqs >= lo_hz) & (freqs <= hi_hz)
                raw = np.clip(np.sqrt(np.sum(mag[:, bmask] ** 2, axis=1, dtype=np.float64)) / full_peak, 0.0, 1.0) if np.any(bmask) else np.zeros(t, dtype=np.float64)

            env = _envelope_follower(raw, fps_f, float(attack_ms), float(release_ms))
            if curve_mode == "envelope":
                shaped = env
            elif curve_mode == "onset_pulse":
                shaped = _envelope_follower(np.where(flux_norm >= float(threshold), flux_norm, 0.0), fps_f, float(attack_ms), float(release_ms))
            elif curve_mode == "gate_binary":
                shaped = (env >= float(threshold)).astype(np.float64)
            elif curve_mode == "invert":
                shaped = 1.0 - np.clip(env, 0.0, 1.0)
            else:
                shaped = np.ones(t, dtype=np.float64)
        else:
            shaped = np.zeros(t, dtype=np.float64) if curve_mode == "invert" else np.ones(t, dtype=np.float64)

        g = float(gamma)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {gamma!r}")
        mapped = np.clip(float(floor) + (float(ceiling) - float(floor)) * (np.clip(shaped, 0.0, 1.0) ** g), 0.0, 1.0)
        window, win_s, win_e = _build_temporal_window(t, temporal_start_frame, temporal_end_frame, fade_frames)
        final_vals = np.clip(mapped * window, 0.0, 1.0)

        base_thw = _normalize_base_mask(base_mask, t) if base_mask is not None else None
        out_mask = _build_spatial_mask(
            final_vals, spatial_mode, base_thw, int(mask_height), int(mask_width),
            bool(invert_mask), int(dilate_px), float(feather_px),
        )
        out_rack = _inject_curve_into_rack(rack, _curve_to_temporal_curve(final_vals), int(row_index))

        telemetry = {
            "fps": fps_f, "num_frames": t, "band": band, "curve_mode": curve_mode, "spatial_mode": spatial_mode,
            "temporal_window": {"start_frame": win_s, "end_frame": win_e, "fade_frames": max(0, int(fade_frames))},
            "values": [round(float(v), 6) for v in final_vals], "onset_frames": onset_frames,
            "rms_peak": round(rms_peak, 6), "mean_value": round(float(np.mean(final_vals)), 6),
        }
        return (out_mask, out_rack, json.dumps(telemetry, separators=(",", ":"), ensure_ascii=False))


NODE_CLASS_MAPPINGS: Dict[str, Any] = {"MAINodes_H3AudioReactiveDialMask": MAINodes_H3AudioReactiveDialMask}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {"MAINodes_H3AudioReactiveDialMask": "H3 Audio-Reactive Dial & Mask"}

__all__ = [
    "AUDIO_BANDS", "CURVE_MODES", "SPATIAL_MODES",
    "MAINodes_H3AudioReactiveDialMask", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS",
    "adapt_spatial_temporal_mask_to_video_tokens",
]
