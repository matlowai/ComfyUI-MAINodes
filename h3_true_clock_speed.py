# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 True-24fps Speed Multiplier (0.5x Slow / 1.0x Normal / 2.0x Fast).

Clean-room Apache-2.0 ComfyUI nodes (Table 214g):
  - `MAINodes_H3SpeedRetimePrewarp`: Single `speed_multiplier` widget (0.5 = G2 slow-mo,
    1.0 = bypass, 2.0+ = fast) + `full_band_rope` (G3 b0..49, k_lo=0.0). Runs uniform-Delta-u
    bidirectional DIS optical-flow pre-warp with Brox/Sundaram visibility & foreground
    Z-splatting (PyTorch linear fallback if `cv2` absent) + exact audio resampling.
  - `MAINodes_H3SpeedDeRoPEPatch`: Identity at 1.0x; else clones `model` and installs
    Block-Stratified `TrueClock YaRN` / `DeRoPE` temporal RoPE scaling on `blocks[0..block_end-1]`.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:
    cv2, _HAS_CV2 = None, False  # type: ignore

FRAME_PER_TOKEN: Tuple[int, ...] = (1, 4, 4, 4, 4)
LEGAL_STEP: int = 17
ROPE_UNITS_PER_FRAME: float = 5.0 / 3.0
H3_NUM_BLOCKS: int = 50
H3_ROPE_INV_FREQ_LEN: int = 16
H3_ROPE_THETA: float = 10000.0


def resolve_speed_params(
    speed_multiplier: float, full_band_rope: bool = False
) -> Tuple[float, float, int, float, float]:
    """Return `(speed, inject_strength, block_end, k_lo, k_hi)` from speed & full_band_rope."""
    spd = float(max(0.25, min(4.0, speed_multiplier)))
    if abs(spd - 1.0) < 1e-4:
        return (1.0, 0.0, 0, 1.0, 5.0)
    inject = 0.38 if spd < 1.0 else 0.28
    return (spd, inject, 50 if full_band_rope else 42, 0.0 if full_band_rope else 1.0, 5.0)


def legal_h3_target_frames(src_frames: int, speed: float) -> int:
    """Compute legal MiniMax-H3 `17*k + 5` (k >= 2, min 39f) target frame count."""
    n_src = int(src_frames)
    if n_src <= 1 or abs(float(speed) - 1.0) < 1e-4:
        return n_src
    raw = float(n_src) / float(speed)
    if float(speed) < 1.0:
        k = max(2, -(-(int(math.ceil(raw)) - 5) // LEGAL_STEP))
        return LEGAL_STEP * k + 5
    k = max(2, int(round((raw - 5.0) / float(LEGAL_STEP))))
    return LEGAL_STEP * k + 5


def uniform_timestamps(src_frames: int, dst_frames: int) -> np.ndarray:
    """Uniform fractional source timestamps u(t) = t * (src_frames - 1) / (dst_frames - 1)."""
    if src_frames < 2 or dst_frames < 2:
        return np.zeros((max(1, dst_frames),), dtype=np.float64)
    return np.arange(dst_frames, dtype=np.float64) * (float(src_frames - 1) / float(dst_frames - 1))


def _make_grid(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


def _fb_vis_one(
    flow_a: np.ndarray, flow_b: np.ndarray, gx: np.ndarray, gy: np.ndarray, inv_2sig2: np.float32
) -> np.ndarray:
    h, w = flow_a.shape[:2]
    mx, my = gx + flow_a[..., 0], gy + flow_a[..., 1]
    inside = (mx >= 0.0) & (mx <= float(w - 1)) & (my >= 0.0) & (my <= float(h - 1))
    opp = cv2.remap(flow_b, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = flow_a + opp
    err = np.hypot(diff[..., 0], diff[..., 1])
    mag_sq = flow_a[..., 0] ** 2 + flow_a[..., 1] ** 2 + opp[..., 0] ** 2 + opp[..., 1] ** 2
    excess = np.maximum(0.0, err - np.sqrt(0.01 * mag_sq + 0.5))
    vis = np.exp(-(excess * excess) * inv_2sig2).astype(np.float32)
    vis[~inside] = 0.0
    return vis


def _compute_fb_visibility(
    flow_01: np.ndarray, flow_10: np.ndarray, gx: np.ndarray, gy: np.ndarray, sigma_occ: float = 1.5
) -> Tuple[np.ndarray, np.ndarray]:
    inv_2sig2 = np.float32(1.0 / max(2.0 * sigma_occ * sigma_occ, 1e-6))
    return _fb_vis_one(flow_01, flow_10, gx, gy, inv_2sig2), _fb_vis_one(flow_10, flow_01, gx, gy, inv_2sig2)


def _splat_flow_to_time(
    flow_src: np.ndarray, vis_src: np.ndarray, scale: float, gx: np.ndarray, gy: np.ndarray, fg_beta: float = 0.15
) -> Tuple[np.ndarray, np.ndarray]:
    """Forward-splat flow onto intermediate grid with foreground-priority Z-weighting."""
    h, w = flow_src.shape[:2]
    fx, fy = flow_src[..., 0], flow_src[..., 1]
    z_prio = np.exp(np.float32(fg_beta) * np.minimum(np.hypot(fx, fy), np.float32(35.0)))
    bw_flat = ((vis_src.astype(np.float32) + np.float32(0.05)) * z_prio).ravel()
    tx, ty = gx + np.float32(scale) * fx, gy + np.float32(scale) * fy
    x0, y0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
    dx, dy = (tx - x0).astype(np.float32), (ty - y0).astype(np.float32)

    n_pix = h * w
    acc_w = np.zeros(n_pix, dtype=np.float64)
    acc_fx = np.zeros(n_pix, dtype=np.float64)
    acc_fy = np.zeros(n_pix, dtype=np.float64)
    fx_flat, fy_flat = fx.ravel(), fy.ravel()
    for cx, cy, cw in (
        (x0, y0, (1.0 - dx) * (1.0 - dy)),
        (x0 + 1, y0, dx * (1.0 - dy)),
        (x0, y0 + 1, (1.0 - dx) * dy),
        (x0 + 1, y0 + 1, dx * dy),
    ):
        valid = ((cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)).ravel()
        idx = (cy.ravel()[valid] * w + cx.ravel()[valid]).astype(np.intp)
        wt = (bw_flat[valid] * cw.ravel()[valid]).astype(np.float64)
        acc_w += np.bincount(idx, weights=wt, minlength=n_pix)
        acc_fx += np.bincount(idx, weights=wt * fx_flat[valid], minlength=n_pix)
        acc_fy += np.bincount(idx, weights=wt * fy_flat[valid], minlength=n_pix)

    w_map = acc_w.reshape(h, w).astype(np.float32)
    out_flow = np.zeros((h, w, 2), dtype=np.float32)
    ok = w_map > np.float32(1e-4)
    out_flow[..., 0][ok] = (acc_fx.reshape(h, w)[ok] / acc_w.reshape(h, w)[ok]).astype(np.float32)
    out_flow[..., 1][ok] = (acc_fy.reshape(h, w)[ok] / acc_w.reshape(h, w)[ok]).astype(np.float32)
    return out_flow, w_map


def _synthesize_intermediate_frame(
    img0_u8: np.ndarray, img1_u8: np.ndarray, flow_01: np.ndarray, flow_10: np.ndarray,
    vis0: np.ndarray, vis1: np.ndarray, alpha: float, gx: np.ndarray, gy: np.ndarray,
) -> np.ndarray:
    """Synthesize zero-ghosting intermediate RGB uint8 frame at fractional time alpha in [0, 1]."""
    a = float(alpha)
    if a <= 1e-6:
        return img0_u8.copy()
    if a >= 1.0 - 1e-6:
        return img1_u8.copy()

    h, w = img0_u8.shape[:2]
    splat_01, w_s0 = _splat_flow_to_time(flow_01, vis0, a, gx, gy)
    splat_10, w_s1 = _splat_flow_to_time(flow_10, vis1, 1.0 - a, gx, gy)
    c0, c1 = np.clip(w_s0, 0.0, 1.0) * np.float32(1.0 - a), np.clip(w_s1, 0.0, 1.0) * np.float32(a)
    csum = c0 + c1
    denom_c = csum[..., None] + np.float32(1e-5)

    f_t0_e = np.float32(-a * (1.0 - a)) * flow_01 + np.float32(a * a) * flow_10
    f_t1_e = np.float32((1.0 - a) * (1.0 - a)) * flow_01 - np.float32(a * (1.0 - a)) * flow_10
    f_t0_s = (c0[..., None] * (np.float32(-a) * splat_01) + c1[..., None] * (np.float32(a) * splat_10)) / denom_c
    f_t1_s = (c0[..., None] * (np.float32(1.0 - a) * splat_01) + c1[..., None] * (np.float32(-(1.0 - a)) * splat_10)) / denom_c

    hb = np.clip(csum * np.float32(5.0), 0.0, 1.0)[..., None]
    f_t0 = cv2.GaussianBlur(hb * f_t0_s + (np.float32(1.0) - hb) * f_t0_e, (5, 5), sigmaX=1.2, borderType=cv2.BORDER_REPLICATE)
    f_t1 = cv2.GaussianBlur(hb * f_t1_s + (np.float32(1.0) - hb) * f_t1_e, (5, 5), sigmaX=1.2, borderType=cv2.BORDER_REPLICATE)

    m0x, m0y = (gx + f_t0[..., 0]).astype(np.float32), (gy + f_t0[..., 1]).astype(np.float32)
    m1x, m1y = (gx + f_t1[..., 0]).astype(np.float32), (gy + f_t1[..., 1]).astype(np.float32)
    warp0 = cv2.remap(img0_u8.astype(np.float32), m0x, m0y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    warp1 = cv2.remap(img1_u8.astype(np.float32), m1x, m1y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    vis0_t = cv2.remap(vis0, m0x, m0y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    vis1_t = cv2.remap(vis1, m1x, m1y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    in0 = (m0x >= 0.0) & (m0x <= float(w - 1)) & (m0y >= 0.0) & (m0y <= float(h - 1))
    in1 = (m1x >= 0.0) & (m1x <= float(w - 1)) & (m1y >= 0.0) & (m1y <= float(h - 1))
    num0 = np.float32(1.0 - a) * np.clip(vis0_t * in0.astype(np.float32), 0.0, 1.0)
    num1 = np.float32(a) * np.clip(vis1_t * in1.astype(np.float32), 0.0, 1.0)
    denom = num0 + num1
    w0 = np.where(denom > np.float32(1e-4), num0 / (denom + np.float32(1e-4)), np.float32(1.0 - a)).astype(np.float32)
    w0 = np.clip(cv2.GaussianBlur(w0, (3, 3), sigmaX=0.8, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)
    return np.clip(np.round(w0[..., None] * warp0 + (np.float32(1.0) - w0)[..., None] * warp1), 0.0, 255.0).astype(np.uint8)


def _linear_temporal_resample(images: torch.Tensor, dst_frames: int) -> torch.Tensor:
    """Pure-PyTorch uniform-Delta-u temporal linear blend fallback & fast-mo resampler."""
    src_n = int(images.shape[0])
    if src_n == dst_frames:
        return images
    u = torch.linspace(0.0, float(src_n - 1), steps=int(dst_frames), device=images.device, dtype=torch.float32)
    i0 = torch.floor(u).to(torch.long).clamp(0, src_n - 1)
    i1 = (i0 + 1).clamp(0, src_n - 1)
    alpha = (u - i0.to(torch.float32)).view(-1, *([1] * (images.ndim - 1)))
    out = images.index_select(0, i0).to(torch.float32) * (1.0 - alpha) + images.index_select(0, i1).to(torch.float32) * alpha
    return out.clamp(0.0, 1.0).to(dtype=images.dtype)


def _nearest_temporal_resample(images: torch.Tensor, dst_frames: int) -> torch.Tensor:
    """Pure-PyTorch uniform-Delta-u nearest-frame resampler (zero double-exposure ghosting on fast speeds)."""
    src_n = int(images.shape[0])
    if src_n == dst_frames:
        return images
    u = torch.linspace(0.0, float(src_n - 1), steps=int(dst_frames), device=images.device, dtype=torch.float32)
    idx = torch.round(u).to(torch.long).clamp(0, src_n - 1)
    return images.index_select(0, idx).contiguous()


def _dis_flow_prewarp_tensor(
    images: torch.Tensor, dst_frames: int, *, half_res: bool = True
) -> Tuple[torch.Tensor, str]:
    """Run Table 214g DIS optical-flow pre-warp on `[T, H, W, C]` IMAGE tensor (or PyTorch fallback).

    When `half_res=True` and `H >= 64, W >= 64`, computes bidirectional DIS optical flow at 0.5x
    resolution and upsamples + scales flow vectors by `(W / w_half, H / h_half)` (~4-5x faster on CPU
    with equivalent smoothness).
    """
    src_n = int(images.shape[0])
    if not _HAS_CV2 or cv2 is None or images.ndim != 4 or int(images.shape[-1]) != 3:
        if dst_frames < src_n:
            return _nearest_temporal_resample(images, dst_frames), "torch_nearest_fallback"
        return _linear_temporal_resample(images, dst_frames), "torch_linear_fallback"

    cv2.setNumThreads(min(8, max(1, os.cpu_count() or 1)))
    src_u8 = images.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
    src_n, h, w, _ = src_u8.shape
    u_times = uniform_timestamps(src_n, dst_frames)

    interval_targets: Dict[int, List[Tuple[int, float]]] = {}
    for t_idx, u_val in enumerate(u_times):
        if u_val <= 1e-9:
            interval_targets.setdefault(0, []).append((t_idx, 0.0))
        elif u_val >= float(src_n - 1) - 1e-9:
            interval_targets.setdefault(src_n - 2, []).append((t_idx, 1.0))
        else:
            i = min(int(math.floor(u_val)), src_n - 2)
            interval_targets.setdefault(i, []).append((t_idx, float(u_val - i)))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setVariationalRefinementIterations(5)
    gx, gy = _make_grid(h, w)
    out_u8 = np.empty((dst_frames, h, w, 3), dtype=np.uint8)
    grays = [cv2.cvtColor(src_u8[i], cv2.COLOR_RGB2GRAY) for i in range(src_n)]

    use_half = bool(half_res) and h >= 64 and w >= 64
    if use_half:
        w_half = max(16, w // 2)
        h_half = max(16, h // 2)
        sx = np.float32(float(w) / float(w_half))
        sy = np.float32(float(h) / float(h_half))
        grays_flow = [cv2.resize(g, (w_half, h_half), interpolation=cv2.INTER_AREA) for g in grays]
    else:
        grays_flow = grays
        sx = np.float32(1.0)
        sy = np.float32(1.0)

    for i in range(src_n - 1):
        targets = interval_targets.get(i, [])
        if not targets:
            continue
        if not any(1e-6 < a < 1.0 - 1e-6 for _, a in targets):
            for t_idx, a in targets:
                out_u8[t_idx] = src_u8[i] if a <= 0.5 else src_u8[i + 1]
            continue
        flow_01 = dis.calc(grays_flow[i], grays_flow[i + 1], None)
        flow_10 = dis.calc(grays_flow[i + 1], grays_flow[i], None)
        if use_half:
            flow_01 = cv2.resize(flow_01, (w, h), interpolation=cv2.INTER_LINEAR)
            flow_10 = cv2.resize(flow_10, (w, h), interpolation=cv2.INTER_LINEAR)
            flow_01[..., 0] *= sx
            flow_01[..., 1] *= sy
            flow_10[..., 0] *= sx
            flow_10[..., 1] *= sy
        vis0, vis1 = _compute_fb_visibility(flow_01, flow_10, gx, gy)
        for t_idx, a in targets:
            out_u8[t_idx] = _synthesize_intermediate_frame(
                src_u8[i], src_u8[i + 1], flow_01, flow_10, vis0, vis1, a, gx, gy
            )

    out_t = torch.from_numpy(out_u8).to(device=images.device, dtype=torch.float32).div_(255.0).to(dtype=images.dtype)
    return out_t, ("dis_optical_flow_zsplat_halfres" if use_half else "dis_optical_flow_zsplat")


def resample_audio_to_frames(
    audio: Optional[Dict[str, Any]], target_frames: int, fps: int
) -> Optional[Dict[str, Any]]:
    """Resample ComfyUI AUDIO dict to exact `round(target_frames / fps * sample_rate)` samples."""
    if audio is None or not isinstance(audio, dict) or "waveform" not in audio:
        return audio
    sr = int(audio.get("sample_rate", 32000))
    wav = audio["waveform"]
    target_samples = max(1, int(round((float(target_frames) / float(max(1, int(fps)))) * float(sr))))
    if int(wav.shape[-1]) == target_samples:
        clean = torch.nan_to_num(wav.to(torch.float32), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        return {**audio, "waveform": clean.to(dtype=wav.dtype), "sample_rate": sr}

    orig_ndim = wav.ndim
    w3 = wav.to(torch.float32)
    w3 = w3.unsqueeze(0) if orig_ndim == 2 else (w3.view(1, 1, -1) if orig_ndim == 1 else w3)
    w3 = torch.nan_to_num(w3, nan=0.0, posinf=1.0, neginf=-1.0)
    stretched = F.interpolate(w3, size=target_samples, mode="linear", align_corners=False)
    stretched = torch.nan_to_num(stretched, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    stretched = stretched.squeeze(0) if orig_ndim == 2 else (stretched.view(-1) if orig_ndim == 1 else stretched)
    return {**audio, "waveform": stretched.to(dtype=wav.dtype).contiguous(), "sample_rate": sr}


class MAINodes_H3SpeedRetimePrewarp:
    """Dead-simple 0.5x Slow / 1.0x Normal / 2.0x Fast True-24fps Pre-Warp & Audio Retimer."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "speed_multiplier": (
                    "FLOAT",
                    {
                        "default": 0.5, "min": 0.25, "max": 4.0, "step": 0.5, "round": 0.01,
                        "tooltip": (
                            "Playback speed multiplier: <1.0 = smooth slow-mo (0.5 = half-time G2), "
                            "1.0 = passthrough, >1.0 = fast (2.0/3.0/4.0). Click arrows to step by 0.5 "
                            "or click field to type any value (e.g. 0.5, 0.75, 1.5, 2.0, 3.0, 4.0)."
                        ),
                    },
                ),
                "fps": ("INT", {"default": 24, "min": 8, "max": 60}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "full_band_rope": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "False = G2 (b0..41, k_lo=1.0, recommended); True = G3 full-band (b0..49, k_lo=0.0).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "FLOAT", "FLOAT", "INT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = (
        "images", "audio", "target_frames", "speed_used", "inject_strength", "block_end", "k_lo", "k_hi", "report"
    )
    FUNCTION = "retime"
    CATEGORY = "MAINodes/MiniMax-H3 Motion"

    def retime(
        self, images: torch.Tensor, speed_multiplier: float = 0.5, fps: int = 24,
        audio: Optional[Dict[str, Any]] = None, full_band_rope: bool = False,
    ) -> Tuple[Any, ...]:
        src_frames = int(images.shape[0])
        speed, inject_strength, block_end, k_lo, k_hi = resolve_speed_params(
            speed_multiplier, full_band_rope=bool(full_band_rope)
        )
        if abs(speed - 1.0) < 1e-4:
            rep = json.dumps({
                "mode": "bypass", "full_band_rope": bool(full_band_rope),
                "src_frames": src_frames, "target_frames": src_frames,
                "speed_used": 1.0, "inject_strength": 0.0, "block_end": 0, "k_lo": k_lo, "k_hi": k_hi,
            })
            return (images, audio, src_frames, 1.0, 0.0, 0, float(k_lo), float(k_hi), rep)

        target_frames = legal_h3_target_frames(src_frames, speed)
        # Route both slow (<1.0x) and fast (>1.0x) through DIS optical-flow Z-splat
        # (with nearest-frame fallback on fast speeds if cv2 is absent) to prevent
        # linear alpha-blend double-exposure ghosting on peak-velocity turns.
        out_images, method = _dis_flow_prewarp_tensor(images, target_frames)

        # Exact snapped legal-grid time ratio delta_u so MAINodes_H3SpeedDeRoPEPatch
        # matches the exact pixel-clock cadence (fixes VAE-Rhythm C_4 elevation).
        delta_u = float(max(1, src_frames - 1)) / float(max(1, target_frames - 1))

        out_audio = resample_audio_to_frames(audio, target_frames, int(fps))
        rep = json.dumps({
            "mode": "slow" if speed < 1.0 else "fast", "method": method, "full_band_rope": bool(full_band_rope),
            "src_frames": src_frames, "target_frames": target_frames,
            "delta_u": round(delta_u, 6),
            "speed_requested": round(float(speed), 4),
            "speed_used": round(delta_u, 6), "inject_strength": float(inject_strength),
            "block_end": int(block_end), "k_lo": float(k_lo), "k_hi": float(k_hi),
        })
        return (
            out_images, out_audio, int(target_frames), float(delta_u),
            float(inject_strength), int(block_end), float(k_lo), float(k_hi), rep,
        )


def _yarn_frequency_ramp(n_bands: int, k_lo: float, k_hi: float, device: Optional[torch.device] = None) -> torch.Tensor:
    k = torch.arange(n_bands, dtype=torch.float64, device=device)
    span = float(k_hi) - float(k_lo)
    if span <= 1e-12:
        return (k >= float(k_hi)).to(torch.float64)
    return 0.5 * (1.0 - torch.cos(math.pi * ((k - float(k_lo)) / span).clamp(0.0, 1.0)))


def _stock_t_grid(t_lat: int, origin: float, device: Optional[torch.device] = None) -> torch.Tensor:
    spans = torch.tensor(
        [ROPE_UNITS_PER_FRAME * FRAME_PER_TOKEN[k % 5] for k in range(int(t_lat))],
        dtype=torch.float64, device=device,
    )
    if spans.numel() == 0:
        return spans
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64, device=device), spans[:-1].cumsum(0)])


def build_speed_yarn_rope_table(
    position_ids: torch.Tensor, inv_freq: torch.Tensor, *,
    video_start: int, video_end: int, latent_t: int,
    speed_multiplier: float, k_lo: float, k_hi: float, dtype: torch.dtype,
) -> torch.Tensor:
    """Build `[1, S, 1, 48, 2, 2]` frequency-selective TrueClock YaRN rotation table for speed scaling."""
    device = inv_freq.device
    pos_f64 = position_ids.to(device=device, dtype=torch.float64)
    inv_f32 = inv_freq.to(device=device, dtype=torch.float32)
    per_axis = pos_f64.to(torch.float32).unsqueeze(-1) * inv_f32.view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    rows_per_frame = max(1, (int(video_end) - int(video_start)) // max(1, int(latent_t)))
    origin = float(pos_f64[video_start, 0].item())
    t_native = _stock_t_grid(latent_t, origin, device=device)
    t_scaled = origin + (t_native - origin) * float(speed_multiplier)
    gamma = _yarn_frequency_ramp(int(inv_f32.shape[0]), float(k_lo), float(k_hi), device=device)
    t_eff_rows = (t_native[:, None] + gamma[None, :] * (t_scaled - t_native)[:, None]).repeat_interleave(rows_per_frame, dim=0)
    t_f_mod = t_f.clone()
    t_f_mod[video_start:video_end] = t_eff_rows.to(torch.float32) * inv_f32.view(1, -1)
    half = torch.cat((t_f_mod, h_f, w_f), dim=-1)
    c, s = torch.cos(half), torch.sin(half)
    return torch.stack([c, -s, s, c], dim=-1).reshape(1, position_ids.shape[0], 1, half.shape[-1], 2, 2).to(dtype)


def _find_video_segment(layout: Any) -> Tuple[int, int, int]:
    _text_len, latent_t, _lh, _lw, _audio_t = layout.signature
    for a, b, kind in layout.segments:
        if kind == "video":
            return int(a), int(b), int(latent_t)
    raise RuntimeError("No 'video' segment found in MiniMax-H3 PackedLayout")


class MAINodes_H3SpeedDeRoPEPatch:
    """Block-Stratified TrueClock YaRN / DeRoPE temporal RoPE scaling patch for MiniMax-H3."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "speed_multiplier": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 4.0, "step": 0.5, "round": 0.01}),
                "block_end": ("INT", {"default": 42, "min": 0, "max": H3_NUM_BLOCKS}),
                "k_lo": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 15.0, "step": 0.5}),
                "k_hi": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 15.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "MAINodes/MiniMax-H3 Motion"

    def patch(
        self, model: Any, speed_multiplier: float = 0.5, block_end: int = 42, k_lo: float = 1.0, k_hi: float = 5.0
    ) -> Tuple[Any]:
        spd, b_end = float(speed_multiplier), int(block_end)
        if abs(spd - 1.0) < 1e-4 or b_end <= 0:
            return (model,)
        k_lo_f, k_hi_f = float(min(k_lo, k_hi)), float(max(k_lo, k_hi))
        mp = model.clone()
        dm = getattr(getattr(mp, "model", None), "diffusion_model", None)
        n_blocks = len(getattr(dm, "blocks", [])) if dm is not None else H3_NUM_BLOCKS
        b_hi = min(n_blocks if n_blocks > 0 else H3_NUM_BLOCKS, max(0, b_end))
        t_opts = mp.model_options.setdefault("transformer_options", {})
        t_opts["h3_speed_derope"] = {
            "speed_multiplier": spd, "block_start": 0, "block_end": b_hi, "k_lo": k_lo_f, "k_hi": k_hi_f,
        }
        existing_dit = t_opts.get("patches_replace", {}).get("dit", {})
        cache: Dict[str, Any] = {}

        for bi in range(b_hi):
            prev_patch = existing_dit.get(("double_block", bi))

            def _make_patch(prev_fn: Optional[Callable[..., Any]]):
                def _patch_fn(args: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
                    layout, h = args.get("layout"), args.get("img")
                    if layout is None or h is None:
                        return prev_fn(args, extra) if prev_fn is not None else extra["original_block"](args)
                    va, vb, latent_t = _find_video_segment(layout)
                    ckey = (layout.signature, va, vb, h.device, h.dtype)
                    if cache.get("key") != ckey:
                        rope_mod = getattr(dm, "rope", None)
                        if rope_mod is not None and hasattr(rope_mod, "inv_freq"):
                            inv_freq = rope_mod.inv_freq.to(device=h.device, dtype=torch.float32)
                        else:
                            k_idx = torch.arange(H3_ROPE_INV_FREQ_LEN, dtype=torch.float64, device=h.device)
                            inv_freq = torch.pow(
                                torch.tensor(H3_ROPE_THETA, dtype=torch.float64, device=h.device),
                                -k_idx / float(H3_ROPE_INV_FREQ_LEN),
                            ).to(torch.float32)
                        cache["rope"] = build_speed_yarn_rope_table(
                            layout.position_ids, inv_freq, video_start=va, video_end=vb,
                            latent_t=latent_t, speed_multiplier=spd, k_lo=k_lo_f, k_hi=k_hi_f, dtype=h.dtype,
                        )
                        cache["key"] = ckey
                    call_args = {**args, "rope_freqs": cache["rope"]}
                    return prev_fn(call_args, extra) if prev_fn is not None else extra["original_block"](call_args)

                return _patch_fn

            patch_fn = _make_patch(prev_patch)
            if hasattr(mp, "set_model_patch_replace"):
                mp.set_model_patch_replace(patch_fn, "dit", "double_block", bi)
            else:
                t_opts.setdefault("patches_replace", {}).setdefault("dit", {})[("double_block", bi)] = patch_fn

        return (mp,)


NODE_CLASS_MAPPINGS = {
    "MAINodes_H3SpeedRetimePrewarp": MAINodes_H3SpeedRetimePrewarp,
    "MAINodes_H3SpeedDeRoPEPatch": MAINodes_H3SpeedDeRoPEPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAINodes_H3SpeedRetimePrewarp": "H3 Speed Multiplier Pre-Warp (0.5x / 1x / 2x)",
    "MAINodes_H3SpeedDeRoPEPatch": "H3 Speed Multiplier DeRoPE Patch",
}
