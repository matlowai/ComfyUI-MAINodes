# SPDX-License-Identifier: GPL-3.0-or-later
"""1-Pass Self-Guided Audio-Reactive Concept Mask & Full-Stem Masked Velocity Guider for MiniMax-H3.

Implements the `202121df` 1-pass zero-SAM architecture natively for ComfyUI's
`SamplerCustomAdvanced` / `CFGGuider` runtime:

  1. Steps `0 .. fork_step - 1`: 100% unpatched native MiniMax-H3 forward with `positive_base`.
     Lightweight read-only forward pre-hooks tap `Q_video x K_text(concept_word)` across
     `mask_blocks` during `mask_start_step .. mask_end_step` (chunked `float32`, `< 150 MB`
     transient VRAM) and fuse standalone + semantic salience into `m_concept(t, h, w)`.
  2. Probe steps `audio_probe_steps` (default `7, 8, 12`): decodes `x0_hat_audio` (~37 ms)
     through `audio_vae` with reflect-padding, extracts a soft-knee RMS/p90 envelope `e(t)`
     via `MAINodes_H3AudioReactiveDialMask`, and builds `M_3D = m_concept * e(t)`.
  3. Steps `fork_step .. end` (when `max(M_3D) > 0`): maintains a self-contained `x_base`
     forked at `fork_step` using exact `float32` `sigmas` Euler arithmetic, evaluates native
     unpatched `v_base` and `v_stem`, and applies the masked velocity lock strictly on the
     video latent slice:
         dv_active = dv_base_cur + (w_k * m) * clamp(dv_stem_cur - dv_base_cur, -3.5, 3.5)
         dv_eff    = where(m == 0.0, dv_base_clean, lerp(dv_base_clean, dv_active, edge_alpha))
         da_eff    = da_base_clean   (exact 0.0 4D stereo audio lock!)
  4. All hooks and transient caches are unconditionally cleaned up in `finally:`.

100% CPU-safe on import (no top-level `comfy.*` or CUDA initialization).
"""
from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .brick_dials.clock import latent_t_to_frames, video_latent_frame_spans
    from .brick_dials_audio_reactive import AUDIO_BANDS, MAINodes_H3AudioReactiveDialMask
    from .brick_dials_stems import (
        _encode_text_with_clip,
        _infer_qkv_in_features,
        _project_block_stem_kv,
        _project_text_to_model_space,
        project_qkv_for_block,
    )
    from .h3_surgical_retake_math import prune_connected_components_2d
    from .kvdeck_text_bricks import compute_xattn_entity_salience_from_qk
except ImportError:
    from brick_dials.clock import latent_t_to_frames, video_latent_frame_spans  # type: ignore[no-redef]
    from brick_dials_audio_reactive import AUDIO_BANDS, MAINodes_H3AudioReactiveDialMask  # type: ignore[no-redef]
    from brick_dials_stems import (  # type: ignore[no-redef]
        _encode_text_with_clip,
        _infer_qkv_in_features,
        _project_block_stem_kv,
        _project_text_to_model_space,
        project_qkv_for_block,
    )
    from h3_surgical_retake_math import prune_connected_components_2d  # type: ignore[no-redef]
    from kvdeck_text_bricks import compute_xattn_entity_salience_from_qk  # type: ignore[no-redef]

log = logging.getLogger("MAINodes.h3_self_guided_audio_face_guider")

CATEGORY_SELF_GUIDED: str = "MAINodes/KVDeck Text Bricks"

DEFAULT_CONCEPT_WORD: str = "face"
DEFAULT_CONCEPT_CARRIER: str = "Close-up portrait of a person's face"
DEFAULT_MASK_BLOCKS: str = "16,20,24,28,32,36,40,44"
DEFAULT_EARLY_PROBE_BLOCKS: Tuple[int, ...] = (6, 10, 14)
DEFAULT_AUDIO_PROBE_STEPS: str = "7,8,12"

DEFAULT_AUDIO_SR: int = 32000
DEFAULT_FPS: float = 24.0
DEFAULT_AUDIO_THRESHOLD: float = 0.20
DEFAULT_AUDIO_ATTACK_MS: float = 18.0
DEFAULT_AUDIO_RELEASE_MS: float = 110.0
DEFAULT_DELTA_CLAMP: float = 3.5
DEFAULT_BG_CONTRAST_PROMPT: str = "Empty dark background wall floor room"


# =============================================================================
# 1. Pure Helpers: Parsing, Gaussian Smoothing, Concept Salience & Audio Envelope
# =============================================================================

def parse_int_csv(spec: str, *, field_name: str, allow_empty: bool = False) -> Tuple[int, ...]:
    """Parse a comma/space-separated list of non-negative integers."""
    raw = str(spec or "").replace(";", ",").replace(" ", ",")
    vals: List[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            iv = int(tok)
        except ValueError as exc:
            raise ValueError(f"{field_name}: invalid integer token {tok!r} in {spec!r}") from exc
        if iv < 0:
            raise ValueError(f"{field_name}: negative index {iv} is not allowed")
        vals.append(iv)
    if not vals and not allow_empty:
        raise ValueError(f"{field_name}: must contain at least one integer index")
    return tuple(sorted(set(vals)))


def _gaussian_blur_2d_np(img_hw: np.ndarray, kernel_size: int, sigma: float) -> np.ndarray:
    """Pure-PyTorch separable 2D Gaussian blur matching OpenCV reflect border semantics."""
    h, w = int(img_hw.shape[0]), int(img_hw.shape[1])
    if h == 0 or w == 0 or kernel_size <= 1 or sigma <= 0.0:
        return img_hw.astype(np.float32, copy=True)
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1
    rad = k // 2
    coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    k1 = k1 / k1.sum()
    t = torch.from_numpy(np.ascontiguousarray(img_hw, dtype=np.float32)).view(1, 1, h, w)
    pad_mode_w = "reflect" if w > rad else "replicate"
    pad_mode_h = "reflect" if h > rad else "replicate"
    t = F.conv2d(F.pad(t, (rad, rad, 0, 0), mode=pad_mode_w), k1.view(1, 1, 1, k))
    t = F.conv2d(F.pad(t, (0, 0, rad, rad), mode=pad_mode_h), k1.view(1, 1, k, 1))
    return t.view(h, w).numpy().astype(np.float32, copy=False)


def _dilate_3x3_np(mask_hw: np.ndarray) -> np.ndarray:
    """Pure-PyTorch 3x3 binary/float dilation (zero cv2 dependency)."""
    h, w = int(mask_hw.shape[0]), int(mask_hw.shape[1])
    if h == 0 or w == 0:
        return mask_hw.astype(np.float32, copy=True)
    t = torch.from_numpy(np.ascontiguousarray(mask_hw, dtype=np.float32)).view(1, 1, h, w)
    out = F.max_pool2d(F.pad(t, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    return out.view(h, w).numpy().astype(np.float32, copy=False)


@torch.no_grad()
def compute_standalone_concept_salience_from_qk(
    q_video: torch.Tensor,
    k_prompt: torch.Tensor,
    k_concept: torch.Tensor,
    grid_thw: Tuple[int, int, int],
    *,
    query_chunk_size: int = 1024,
    head_chunk_size: int = 4,
) -> torch.Tensor:
    """Chunked `Q_video x [K_prompt, K_concept]` standalone concept salience `[T_lat, H_p, W_p]`."""
    t_lat, h_p, w_p = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    n_expected = t_lat * h_p * w_p
    n_heads, n_vid, head_dim = int(q_video.shape[1]), int(q_video.shape[2]), int(q_video.shape[3])
    if n_vid != n_expected:
        raise ValueError(f"N_video={n_vid} != T*H*W={t_lat}*{h_p}*{w_p}={n_expected}")
    l_p = int(k_prompt.shape[2])
    k_joint = torch.cat([k_prompt, k_concept], dim=2)
    scale = float(head_dim) ** -0.5

    acc = torch.zeros((n_vid,), dtype=torch.float32, device=q_video.device)
    q_step = max(1, int(query_chunk_size))
    h_step = max(1, int(head_chunk_size))
    for h0 in range(0, n_heads, h_step):
        h1 = min(n_heads, h0 + h_step)
        kj_t = k_joint[:, h0:h1, :, :].float().transpose(-2, -1)
        for q0 in range(0, n_vid, q_step):
            q1 = min(n_vid, q0 + q_step)
            qv = q_video[:, h0:h1, q0:q1, :].float()
            probs = torch.softmax(torch.matmul(qv, kj_t) * scale, dim=-1)
            acc[q0:q1] += probs[..., l_p:].sum(dim=-1).mean(dim=0).sum(dim=0)
        del kj_t
    return (acc / float(max(1, n_heads))).reshape(t_lat, h_p, w_p).contiguous()


def smooth_and_normalize_salience_3d(
    sal_thw: np.ndarray,
    *,
    bg_percentile: float = 75.0,
    hi_percentile: float = 99.0,
    soft_lo: float = 0.30,
    soft_hi: float = 0.72,
    feather_floor: float = 0.08,
    keep_largest_cc: bool = True,
) -> Tuple[np.ndarray, float]:
    """Spatio-temporal smoothing, percentile normalization, soft-ramp & largest-CC pruning."""
    arr = np.nan_to_num(np.asarray(sal_thw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 3:
        raise ValueError(f"sal_thw must be 3D [T, H, W], got shape {tuple(arr.shape)}")
    t_len = int(arr.shape[0])
    sm = np.empty_like(arr)
    for ti in range(t_len):
        sm[ti] = _gaussian_blur_2d_np(arr[ti], 5, 0.9)
    if t_len >= 3:
        sm_t = np.empty_like(sm)
        sm_t[0] = 0.75 * sm[0] + 0.25 * sm[1]
        sm_t[-1] = 0.25 * sm[-2] + 0.75 * sm[-1]
        sm_t[1:-1] = 0.20 * sm[:-2] + 0.60 * sm[1:-1] + 0.20 * sm[2:]
        sm = sm_t

    p10, p50, p95, p99 = np.percentile(sm, [10.0, 50.0, 95.0, 99.0])
    sharpness = float((p95 - p50) / max(float(p99 - p10), 1e-6))

    bg_p = float(np.clip(bg_percentile, 0.0, 99.5))
    hi_p = float(np.clip(hi_percentile, max(bg_p + 0.5, 50.0), 100.0))
    g_lo = float(np.percentile(sm, bg_p))
    g_hi = float(np.percentile(sm, hi_p))
    norm = np.empty_like(sm)
    for ti in range(t_len):
        f_lo = 0.5 * g_lo + 0.5 * float(np.percentile(sm[ti], bg_p))
        f_hi = 0.5 * g_hi + 0.5 * float(np.percentile(sm[ti], hi_p))
        norm[ti] = np.clip((sm[ti] - f_lo) / max(f_hi - f_lo, 1e-6), 0.0, 1.0)

    slo = float(soft_lo)
    shi = max(slo + 1e-4, float(soft_hi))
    floor = max(0.0, float(feather_floor))
    soft = np.clip((norm - slo) / (shi - slo), 0.0, 1.0)
    if floor > 0.0:
        soft[soft < floor] = 0.0

    if keep_largest_cc:
        cc_thr = max(0.14, floor)
        for ti in range(t_len):
            if float(soft[ti].max()) > 0.0:
                pruned_bool, _ = prune_connected_components_2d(soft[ti] >= cc_thr, min_component_ratio=0.40)
                if bool(np.any(pruned_bool)):
                    support = _dilate_3x3_np(pruned_bool.astype(np.float32))
                    soft[ti] = np.clip(soft[ti] * support, 0.0, 1.0)
                soft[ti] = _gaussian_blur_2d_np(soft[ti], 3, 0.55)
                if floor > 0.0:
                    soft[ti][soft[ti] < floor] = 0.0
    return np.clip(soft, 0.0, 1.0).astype(np.float32, copy=False), round(sharpness, 4)


def compute_soft_knee_audio_envelope(
    audio_dict: Mapping[str, Any],
    *,
    num_frames: int,
    fps: float = DEFAULT_FPS,
    audio_band: str = "full",
    threshold: float = DEFAULT_AUDIO_THRESHOLD,
    attack_ms: float = DEFAULT_AUDIO_ATTACK_MS,
    release_ms: float = DEFAULT_AUDIO_RELEASE_MS,
    noise_floor: float = 0.08,
    ar_node: Optional[MAINodes_H3AudioReactiveDialMask] = None,
) -> np.ndarray:
    """Soft-knee RMS/p90 normalization: exact `0.0` on quiet frames, `[0.55..1.0]` on active audio."""
    node = ar_node if ar_node is not None else MAINodes_H3AudioReactiveDialMask()
    _, _, cj = node.generate(
        band=audio_band,
        curve_mode="envelope",
        fps=float(fps),
        num_frames=int(num_frames),
        attack_ms=float(attack_ms),
        release_ms=float(release_ms),
        threshold=float(threshold),
        gamma=1.0,
        floor=0.0,
        ceiling=1.0,
        audio=audio_dict,
    )
    raw = np.asarray(json.loads(cj)["values"], dtype=np.float64)
    if raw.size == 0 or float(np.max(raw)) <= 1e-6:
        return np.zeros(int(num_frames), dtype=np.float64)
    nf = max(0.0, float(noise_floor))
    active = raw[raw > nf]
    p90 = float(np.percentile(active, 90.0)) if active.size >= 4 else float(np.max(raw))
    rms_a = float(np.sqrt(np.mean(active * active))) if active.size >= 4 else float(np.max(raw))
    ref = max(0.5 * p90 + 0.5 * rms_a, 0.25 * float(np.max(raw)), 1e-6)
    base_knee = min(0.06, nf)
    u = np.maximum(0.0, (raw - base_knee) / max(ref - base_knee, 1e-6))
    sk = np.tanh(1.15 * u) / math.tanh(1.15)
    sk = np.clip(sk, 0.0, 1.0)
    if nf > 0.0:
        sk[raw < nf] = 0.0
    return sk


def frame_envelope_to_video_latent_curve(
    env_frames: np.ndarray,
    latent_t: int,
    *,
    noise_floor: float = 0.08,
) -> np.ndarray:
    """Project 24 fps pixel-frame envelope onto MiniMax-H3 causal `(1,4,4,4,4)` video latent tokens."""
    spans = video_latent_frame_spans(int(latent_t))
    n_env = int(len(env_frames))
    out = np.empty(int(latent_t), dtype=np.float32)
    for i, (s, e) in enumerate(spans):
        s_c = min(s, max(0, n_env - 1))
        e_c = min(e, n_env)
        seg = env_frames[s_c:e_c] if e_c > s_c else env_frames[s_c : s_c + 1]
        out[i] = float(max(float(np.mean(seg)), 0.90 * float(np.max(seg))))
    nf = max(0.0, float(noise_floor))
    if nf > 0.0:
        out[out < nf] = 0.0
    return np.clip(out, 0.0, 1.0)


def upsample_m3d_to_video_latent(
    m_3d_thw: np.ndarray,
    env_lat: np.ndarray,
    latent_h: int,
    latent_w: int,
) -> torch.Tensor:
    """Upsample patch-grid `M_3D (T_lat, H_p, W_p)` -> `(1, 1, T_lat, H_lat, W_lat)` preserving exact zeros."""
    t_m = torch.from_numpy(np.ascontiguousarray(m_3d_thw, dtype=np.float32)).unsqueeze(1)
    up = F.interpolate(t_m, size=(int(latent_h), int(latent_w)), mode="bilinear", align_corners=False)
    for ti in range(min(int(env_lat.shape[0]), int(up.shape[0]))):
        if float(env_lat[ti]) <= 0.0:
            up[ti].zero_()
    up[up < 1e-4] = 0.0
    return up.clamp_(0.0, 1.0).permute(1, 0, 2, 3).unsqueeze(0).contiguous()


def apply_aura_bloom_to_mask_3d(
    m_concept_thw: Any,
    audio_env_t: Optional[Any] = None,
    *,
    radius: float = 0.0,
    audio_reactive: bool = True,
    feather: float = 1.5,
    strength: float = 0.75,
    prune_detached_ghosts: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Pure-PyTorch 3D spatial Aura Bloom halo + optional 2D connected-component ghost pruner.

    Guarantees:
      - Strict bit-exact no-op when `radius <= 0.0` and `not prune_detached_ghosts`.
      - `m_out >= m_core` everywhere after optional ghost pruning (core concept stays 100% intact).
      - When `audio_reactive=True` and `e_t == 0.0`, `m_out[t] == m_core[t]` (zero bloom on quiet frames).
      - Far outer background tokens (`dist > r_t + 2 * feather`) snap strictly to `0.0`.
    """
    m_in = (
        m_concept_thw.detach().to(dtype=torch.float32)
        if torch.is_tensor(m_concept_thw)
        else torch.as_tensor(np.asarray(m_concept_thw, dtype=np.float32), dtype=torch.float32)
    )
    if m_in.ndim != 3:
        raise ValueError(f"m_concept_thw must be 3D [T, H, W], got shape {tuple(m_in.shape)}")

    t_len, h_p, w_p = int(m_in.shape[0]), int(m_in.shape[1]), int(m_in.shape[2])
    eff_radius = max(0.0, float(radius))
    eff_feather = max(0.5, float(feather))
    eff_strength = max(0.0, min(1.0, float(strength)))
    do_prune = bool(prune_detached_ghosts)

    if eff_radius <= 0.0 and not do_prune:
        core_frac = round(float((m_in > 0.05).float().mean().item()), 6) if m_in.numel() > 0 else 0.0
        return m_in.clone(), {
            "aura_bloom_radius": eff_radius,
            "aura_bloom_audio_reactive": bool(audio_reactive),
            "aura_bloom_core_active_frac": core_frac,
            "aura_bloom_halo_active_frac": core_frac,
            "aura_bloom_ghost_cells_pruned": 0,
        }

    m_core = m_in.clone()
    ghost_cells_pruned = 0
    if do_prune and h_p > 0 and w_p > 0:
        for ti in range(t_len):
            frame_np = m_core[ti].detach().cpu().numpy()
            active_np = frame_np > 0.0
            if bool(active_np.any()):
                kept_bool, _ = prune_connected_components_2d(active_np, min_component_ratio=0.20)
                removed = active_np & (~kept_bool)
                ghost_cells_pruned += int(removed.sum())
                if bool(removed.any()):
                    kept_t = torch.from_numpy(kept_bool.astype(np.float32)).to(device=m_core.device, dtype=m_core.dtype)
                    m_core[ti] = m_core[ti] * kept_t

    core_frac = round(float((m_core > 0.05).float().mean().item()), 6) if m_core.numel() > 0 else 0.0

    if eff_radius <= 0.0 or eff_strength <= 0.0 or h_p == 0 or w_p == 0:
        return m_core, {
            "aura_bloom_radius": eff_radius,
            "aura_bloom_audio_reactive": bool(audio_reactive),
            "aura_bloom_core_active_frac": core_frac,
            "aura_bloom_halo_active_frac": core_frac,
            "aura_bloom_ghost_cells_pruned": int(ghost_cells_pruned),
        }

    env_t: Optional[torch.Tensor] = None
    if audio_reactive and audio_env_t is not None:
        env_t = (
            audio_env_t.detach().to(device=m_core.device, dtype=torch.float32).reshape(-1)
            if torch.is_tensor(audio_env_t)
            else torch.as_tensor(np.asarray(audio_env_t, dtype=np.float32), device=m_core.device, dtype=torch.float32).reshape(-1)
        )

    yy = torch.arange(h_p, device=m_core.device, dtype=torch.float32)
    xx = torch.arange(w_p, device=m_core.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    grid_xy = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)  # [H*W, 2]

    m_out = m_core.clone()
    for ti in range(t_len):
        if audio_reactive and env_t is not None and int(env_t.numel()) > 0:
            e_val = max(0.0, min(1.0, float(env_t[min(ti, int(env_t.numel()) - 1)].item())))
            r_t = eff_radius * e_val
        else:
            r_t = eff_radius

        if r_t <= 1e-6:
            continue

        frame = m_core[ti]
        peak_val = float(frame.max().item())
        if peak_val <= 0.0:
            continue

        core_mask = frame > 0.05
        if not bool(core_mask.any().item()):
            core_mask = frame > 0.0
        core_xy = torch.nonzero(core_mask, as_tuple=False).to(dtype=torch.float32)  # [N_core, 2]
        if int(core_xy.shape[0]) == 0:
            continue

        # Chunked exact Euclidean distance transform in patch-cell units (zero OOM on large grids)
        n_grid = int(grid_xy.shape[0])
        min_dist = torch.empty((n_grid,), device=m_core.device, dtype=torch.float32)
        chunk = 2048
        for g0 in range(0, n_grid, chunk):
            g1 = min(n_grid, g0 + chunk)
            dists = torch.cdist(grid_xy[g0:g1], core_xy, p=2.0)
            min_dist[g0:g1] = dists.min(dim=1).values
        dist_hw = min_dist.reshape(h_p, w_p)

        cutoff = r_t + 2.0 * eff_feather
        excess = (dist_hw - r_t).clamp(min=0.0)
        halo_t = torch.exp(-0.5 * (excess / eff_feather) ** 2) * peak_val
        halo_t = torch.where(dist_hw > cutoff, torch.zeros_like(halo_t), halo_t)
        m_out[ti] = torch.maximum(frame, torch.clamp(halo_t * eff_strength, 0.0, 1.0))

    halo_frac = round(float((m_out > 0.05).float().mean().item()), 6) if m_out.numel() > 0 else 0.0
    return m_out, {
        "aura_bloom_radius": eff_radius,
        "aura_bloom_audio_reactive": bool(audio_reactive),
        "aura_bloom_core_active_frac": core_frac,
        "aura_bloom_halo_active_frac": halo_frac,
        "aura_bloom_ghost_cells_pruned": int(ghost_cells_pruned),
    }


@torch.no_grad()
def decode_audio_latent_reflect(
    z_a: torch.Tensor,
    audio_vae: Any,
    *,
    target_samples: Optional[int] = None,
    pad_frames: int = 4,
    default_sr: int = DEFAULT_AUDIO_SR,
) -> Tuple[Dict[str, Any], float]:
    """Self-contained FP32 reflect-pad MiniMax-H3 Audio VAE decode (~37 ms on GPU)."""
    t0 = time.perf_counter()
    lat = z_a.detach().float()
    if lat.ndim != 4:
        raise ValueError(f"Expected 4D stereo audio latent [B, C, 2, T], got shape {tuple(lat.shape)}")
    t_orig = int(lat.shape[-1])
    pf = max(0, int(pad_frames))
    hop = int(getattr(getattr(audio_vae, "first_stage_model", None), "hop_length", 800))

    if pf > 0 and t_orig > pf:
        b, c, s, t = lat.shape
        lat_3d = lat.reshape(b * c * s, 1, t)
        lat_in = F.pad(lat_3d, (pf, pf), mode="reflect").reshape(b, c, s, t + 2 * pf)
        left_crop = pf * hop
    else:
        lat_in = lat
        left_crop = 0

    decoded = audio_vae.decode(lat_in)
    if isinstance(decoded, Mapping) and "waveform" in decoded:
        wf = decoded["waveform"].detach().float()
        sr = int(decoded.get("sample_rate", default_sr))
    else:
        if not torch.is_tensor(decoded):
            raise ValueError(f"audio_vae.decode returned unexpected type {type(decoded).__name__}")
        wf = decoded.detach().float()
        # ComfyUI Audio VAE returns [B, L, C]; normalize to [B, C, L]
        if wf.ndim == 3 and wf.shape[-1] <= 8 and wf.shape[1] > wf.shape[-1]:
            wf = wf.movedim(-1, 1)
        elif wf.ndim == 2:
            wf = wf.unsqueeze(0)
        sr = int(getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", default_sr)))

    orig_len = t_orig * hop
    if left_crop > 0 and int(wf.shape[-1]) >= left_crop + orig_len:
        wf = wf[..., left_crop : left_crop + orig_len].contiguous()

    std = torch.std(wf, dim=[1, 2], keepdim=True) * 5.0
    std = torch.where(std < 1.0, torch.ones_like(std), std)
    wf = wf / std

    wf_cpu = wf.cpu().contiguous()
    if target_samples is not None and int(target_samples) > 0:
        n_tgt = int(target_samples)
        if int(wf_cpu.shape[-1]) > n_tgt:
            wf_cpu = wf_cpu[..., :n_tgt].contiguous()
        elif int(wf_cpu.shape[-1]) < n_tgt:
            wf_cpu = F.pad(wf_cpu, (0, n_tgt - int(wf_cpu.shape[-1])))

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"waveform": wf_cpu, "sample_rate": sr}, ms


def _extract_cond_tensor(cond: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(cond):
        t = cond.detach().float().cpu()
        return t[0] if t.ndim == 3 else t
    if isinstance(cond, (list, tuple)) and len(cond) > 0:
        first = cond[0]
        raw = first[0] if isinstance(first, (list, tuple)) and len(first) > 0 else first
        if torch.is_tensor(raw):
            t = raw.detach().float().cpu()
            return t[0] if t.ndim == 3 else t
    return None


@torch.no_grad()
def prepare_concept_bundle(
    clip: Any,
    *,
    concept_word: str,
    concept_carrier: str,
    positive_base: Any,
    positive_stem: Any,
) -> Dict[str, Any]:
    """Prepare standalone concept carrier embeddings + zero-oracle semantic prompt token indices."""
    word = str(concept_word or DEFAULT_CONCEPT_WORD).strip().lower()
    carrier = str(concept_carrier or DEFAULT_CONCEPT_CARRIER).strip()
    if not carrier:
        carrier = f"Close-up of {word}" if word else DEFAULT_CONCEPT_CARRIER

    base_emb = _extract_cond_tensor(positive_base)
    stem_emb = _extract_cond_tensor(positive_stem)

    if clip is not None:
        carrier_emb = _encode_text_with_clip(clip, carrier, f"concept:{word}")
        carrier_indices: List[int] = []
        try:
            carrier_toks = clip.tokenize(carrier)
            tok_entries = next(iter(carrier_toks.values()))[0]
            raw_ids = [int(t[0]) for t in tok_entries if isinstance(t, (list, tuple)) and isinstance(t[0], int)]
            sd_tok = getattr(getattr(clip, "tokenizer", None), "qwen3vl_32b", None)
            hf_tok = getattr(sd_tok, "tokenizer", None) if sd_tok is not None else None
            if hf_tok is not None and raw_ids:
                carrier_strs = [str(hf_tok.decode([tid])) for tid in raw_ids]
                carrier_indices = [i for i, s in enumerate(carrier_strs) if word and word in s.lower() and i > 0]
            if not carrier_indices and int(carrier_emb.shape[0]) > 0:
                carrier_indices = [max(0, int(carrier_emb.shape[0]) - 1)]
        except Exception:
            carrier_indices = [max(0, int(carrier_emb.shape[0]) - 1)]

        carrier_indices = [i for i in carrier_indices if 0 <= i < int(carrier_emb.shape[0])]
        if not carrier_indices:
            carrier_indices = [0]

        concept_vec_norm = F.normalize(carrier_emb[carrier_indices].float().mean(dim=0), dim=-1)

        try:
            bg_emb = _encode_text_with_clip(clip, DEFAULT_BG_CONTRAST_PROMPT, "concept_bg")
            bg_vec = bg_emb[1:].float().mean(dim=0) if int(bg_emb.shape[0]) > 1 else bg_emb[0].float()
            bg_vec_norm = F.normalize(bg_vec, dim=-1)
        except Exception:
            bg_vec_norm = torch.zeros_like(concept_vec_norm)

        semantic_indices: List[int] = []
        if base_emb is not None and int(base_emb.shape[0]) > 0 and int(base_emb.shape[-1]) == int(concept_vec_norm.shape[-1]):
            l_p = int(base_emb.shape[0])
            p_norm = F.normalize(base_emb, dim=-1)
            sims = (torch.matmul(p_norm, concept_vec_norm) - 0.85 * torch.matmul(p_norm, bg_vec_norm)).numpy()
            start_i = 5 if l_p > 10 else 0
            order = np.argsort(-sims[start_i:]) + start_i
            semantic_indices = sorted(int(i) for i in order[:5])
        return {
            "concept_word": word,
            "carrier_text": carrier,
            "carrier_emb_cpu": carrier_emb.contiguous(),
            "concept_carrier_indices": carrier_indices,
            "semantic_prompt_indices": semantic_indices,
        }

    # Graceful no-CLIP fallback: select top-5 divergent prompt token positions between base & stem
    semantic_indices = []
    if base_emb is not None and int(base_emb.shape[0]) > 0:
        l_b = int(base_emb.shape[0])
        if stem_emb is not None and int(stem_emb.shape[0]) > 0 and int(stem_emb.shape[-1]) == int(base_emb.shape[-1]):
            l_cmp = min(l_b, int(stem_emb.shape[0]))
            diff = (stem_emb[:l_cmp] - base_emb[:l_cmp]).norm(dim=-1).numpy()
            start_i = 5 if l_cmp > 10 else 0
            order = np.argsort(-diff[start_i:]) + start_i
            semantic_indices = sorted(int(i) for i in order[:5])
        else:
            semantic_indices = list(range(max(0, l_b - 5), l_b))
    return {
        "concept_word": word,
        "carrier_text": carrier,
        "carrier_emb_cpu": None,
        "concept_carrier_indices": [],
        "semantic_prompt_indices": semantic_indices,
    }


# =============================================================================
# 2. Container-Safe Pack / Unpack Helpers (NestedTensor + Flat Packed + 5D)
# =============================================================================

def _is_nested_container(obj: Any) -> bool:
    return bool(getattr(obj, "is_nested", False) and hasattr(obj, "unbind"))


def _pack_tensors(tensors: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, List[Tuple[int, ...]]]:
    shapes = [tuple(int(d) for d in t.shape) for t in tensors]
    if len(tensors) == 1:
        return tensors[0], shapes
    try:
        import comfy.utils as comfy_utils  # type: ignore

        packed, c_shapes = comfy_utils.pack_latents(list(tensors))
        return packed, [tuple(int(d) for d in s) for s in c_shapes]
    except Exception:
        b = int(tensors[0].shape[0])
        packed = torch.cat([t.reshape(b, 1, -1) for t in tensors], dim=-1)
        return packed, shapes


def _unpack_tensors(packed: Any, latent_shapes: Sequence[Tuple[int, ...]]) -> List[torch.Tensor]:
    if _is_nested_container(packed):
        return list(packed.unbind())
    if len(latent_shapes) <= 1:
        return [packed]
    try:
        import comfy.utils as comfy_utils  # type: ignore

        return list(comfy_utils.unpack_latents(packed, latent_shapes))
    except Exception:
        out: List[torch.Tensor] = []
        offset = 0
        for sh in latent_shapes:
            b = int(sh[0])
            n_el = 1
            for d in sh[1:]:
                n_el *= int(d)
            out.append(packed[:, :, offset : offset + n_el].reshape(sh))
            offset += n_el
        return out


def _repack_like(template: Any, parts: Sequence[torch.Tensor]) -> Any:
    if _is_nested_container(template):
        return type(template)(list(parts))
    if len(parts) == 1:
        return parts[0]
    packed, _ = _pack_tensors(parts)
    return packed


def _clone_latent_safe(obj: Any) -> Any:
    """Clone either a torch.Tensor or a NestedTensor/DuckNestedTensor without calling `.detach()` on it."""
    if _is_nested_container(obj):
        return type(obj)([t.clone() for t in obj.unbind()])
    return obj.clone()


# =============================================================================
# 3. Guider Mixin & Lazy ComfyUI CFGGuider Integration
# =============================================================================

class _FallbackGuiderBase:
    """Pure-CPU fallback base matching ComfyUI `CFGGuider` for zero-GPU unit tests."""

    def __init__(self, model_patcher: Any) -> None:
        self.model_patcher = model_patcher
        self.model_options = dict(getattr(model_patcher, "model_options", {}))
        self.original_conds: Dict[str, Any] = {}
        self.conds: Dict[str, Any] = {}
        self.cfg: float = 1.0
        self.inner_model: Any = getattr(model_patcher, "model", model_patcher)

    def inner_set_conds(self, conds: Dict[str, Any]) -> None:
        self.original_conds = dict(conds)

    def sample(
        self,
        noise: Any,
        latent_image: Any,
        sampler: Any,
        sigmas: torch.Tensor,
        denoise_mask: Any = None,
        callback: Optional[Callable[..., Any]] = None,
        disable_pbar: bool = False,
        seed: Optional[int] = None,
    ) -> Any:
        if sigmas.shape[-1] <= 1:
            return latent_image
        was_nested = _is_nested_container(latent_image)
        nested_cls = type(latent_image) if was_nested else None
        if was_nested:
            parts_l = latent_image.unbind()
            parts_n = noise.unbind() if _is_nested_container(noise) else [noise]
            x_flat, latent_shapes = _pack_tensors(parts_n)
            _l_flat, _ = _pack_tensors(parts_l)
            x = x_flat.to(dtype=torch.float32) * sigmas[0].to(dtype=torch.float32)
        else:
            latent_shapes = [tuple(int(d) for d in latent_image.shape)]
            x = noise.to(dtype=torch.float32) * sigmas[0].to(dtype=torch.float32)

        self.conds = dict(self.original_conds)
        total_steps = int(sigmas.shape[-1]) - 1
        sigmas_f32 = sigmas.to(device=x.device, dtype=torch.float32)

        for step in range(total_steps):
            sigma_hat = sigmas_f32[step]
            dt = sigmas_f32[step + 1] - sigma_hat
            ts = sigma_hat.reshape(1)
            denoised = self.predict_noise(x, ts, model_options=self.model_options, seed=seed)
            d = (x - denoised) / sigma_hat
            x = x + d * dt
            if callback is not None:
                if was_nested and nested_cls is not None:
                    x0_cb = nested_cls(_unpack_tensors(denoised, latent_shapes))
                    x_cb = nested_cls(_unpack_tensors(x, latent_shapes))
                else:
                    x0_cb, x_cb = denoised, x
                callback(step, x0_cb, x_cb, total_steps)

        if was_nested and nested_cls is not None:
            return nested_cls(_unpack_tensors(x, latent_shapes))
        return x


class _H3SelfGuidedGuiderMixin:
    """Exact 202121df 1-pass self-guided concept-mask + x0_hat_audio masked-velocity guider."""

    def _init_self_guided(
        self,
        *,
        positive_base: Any,
        positive_stem: Any,
        audio_vae: Any = None,
        clip: Any = None,
        concept_word: str = DEFAULT_CONCEPT_WORD,
        concept_carrier: str = DEFAULT_CONCEPT_CARRIER,
        mask_blocks: Sequence[int] = (16, 20, 24, 28, 32, 36, 40, 44),
        mask_start_step: int = 4,
        mask_end_step: int = 7,
        fork_step: int = 8,
        audio_probe_steps: Sequence[int] = (7, 8, 12),
        bg_percentile: float = 75.0,
        hi_percentile: float = 99.0,
        soft_lo: float = 0.30,
        soft_hi: float = 0.72,
        audio_band: str = "full",
        strength_start: float = 6.5,
        strength_end: float = 2.0,
        feather_floor: float = 0.08,
        enabled: bool = True,
        delta_clamp: float = DEFAULT_DELTA_CLAMP,
        aura_bloom_radius: float = 0.0,
        aura_bloom_audio_reactive: bool = True,
        aura_bloom_feather: float = 1.5,
        aura_bloom_strength: float = 0.75,
        prune_detached_ghosts: bool = False,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.audio_vae: Any = audio_vae
        self.clip: Any = clip
        self.concept_word: str = str(concept_word or DEFAULT_CONCEPT_WORD)
        self.concept_carrier: str = str(concept_carrier or DEFAULT_CONCEPT_CARRIER)
        self.mask_blocks: Tuple[int, ...] = tuple(sorted(set(int(b) for b in mask_blocks)))
        self.early_probe_blocks: Tuple[int, ...] = DEFAULT_EARLY_PROBE_BLOCKS
        self.mask_start_step: int = max(0, int(mask_start_step))
        self.mask_end_step: int = max(self.mask_start_step, int(mask_end_step))
        self.fork_step: int = max(1, int(fork_step))
        self.audio_probe_steps: Tuple[int, ...] = tuple(sorted(set(int(s) for s in audio_probe_steps)))
        self.bg_percentile: float = float(bg_percentile)
        self.hi_percentile: float = float(hi_percentile)
        self.soft_lo: float = float(soft_lo)
        self.soft_hi: float = float(soft_hi)
        self.audio_band: str = str(audio_band)
        self.strength_start: float = float(strength_start)
        self.strength_end: float = float(strength_end)
        self.feather_floor: float = max(0.0, float(feather_floor))
        self.delta_clamp: float = max(1e-3, float(delta_clamp))
        self.aura_bloom_radius: float = max(0.0, float(aura_bloom_radius))
        self.aura_bloom_audio_reactive: bool = bool(aura_bloom_audio_reactive)
        self.aura_bloom_feather: float = max(0.5, float(aura_bloom_feather))
        self.aura_bloom_strength: float = max(0.0, min(1.0, float(aura_bloom_strength)))
        self.prune_detached_ghosts: bool = bool(prune_detached_ghosts)

        self.x_base: Any = None
        self._runtime_state: Optional[Dict[str, Any]] = None
        self._active_hooks: List[Any] = []
        self._k_concept_by_block: Dict[int, torch.Tensor] = {}
        self.last_telemetry: Dict[str, Any] = {}

        if self.enabled:
            self.set_conds(positive_base, positive_stem)
            self._concept_bundle: Dict[str, Any] = prepare_concept_bundle(
                clip,
                concept_word=self.concept_word,
                concept_carrier=self.concept_carrier,
                positive_base=positive_base,
                positive_stem=positive_stem,
            )
        else:
            self.set_conds(positive_base, None)
            self._concept_bundle = {}

    def set_conds(self, positive_base: Any, positive_stem: Any = None) -> None:
        if positive_stem is None:
            self.inner_set_conds({"positive": positive_base})
        else:
            self.inner_set_conds({"positive": positive_base, "stem": positive_stem})

    def _get_diffusion_model(self) -> Any:
        mp = self.model_patcher
        if hasattr(mp, "get_model_object"):
            try:
                return mp.get_model_object("diffusion_model")
            except Exception:
                pass
        return getattr(getattr(mp, "model", None), "diffusion_model", None)

    def _get_audio_scale(self) -> float:
        mp = self.model_patcher
        ms = None
        if hasattr(mp, "get_model_object"):
            try:
                ms = mp.get_model_object("model_sampling")
            except Exception:
                ms = None
        if ms is None:
            ms = getattr(getattr(mp, "model", None), "model_sampling", None)
        if ms is None:
            return 1.0
        if hasattr(ms, "audio_scale"):
            return float(getattr(ms, "audio_scale"))
        shift_v = float(getattr(ms, "shift", 12.0))
        shift_a = float(getattr(ms, "audio_shift", 3.0))
        return shift_v / max(shift_a, 1e-6)

    def _eval_native(
        self,
        x_in: Any,
        timestep: Any,
        cond_key: str,
        model_options: Dict[str, Any],
        seed: Optional[int],
    ) -> Any:
        try:
            import comfy.samplers as comfy_samplers  # type: ignore

            if hasattr(self.inner_model, "apply_model"):
                return comfy_samplers.sampling_function(
                    self.inner_model,
                    x_in,
                    timestep,
                    None,
                    self.conds[cond_key],
                    1.0,
                    model_options=model_options,
                    seed=seed,
                )
        except Exception:
            pass
        # Fallback for lightweight CPU test models exposing callable `predict_branch` / `__call__`
        if hasattr(self.inner_model, "predict_branch"):
            return self.inner_model.predict_branch(
                x_in, timestep, cond_key=cond_key, cond=self.conds[cond_key], model_options=model_options, seed=seed
            )
        if callable(self.inner_model):
            return self.inner_model(x_in, timestep, cond=self.conds[cond_key], cond_key=cond_key)
        raise RuntimeError(f"Unsupported inner_model type {type(self.inner_model).__name__}")

    def _prepare_block_concept_keys(self, dm: Any, tapped_blocks: Sequence[int]) -> Dict[int, torch.Tensor]:
        carrier_emb = self._concept_bundle.get("carrier_emb_cpu")
        c_idx = self._concept_bundle.get("concept_carrier_indices") or []
        if carrier_emb is None or not c_idx or dm is None or not hasattr(dm, "blocks") or len(dm.blocks) == 0:
            return {}
        ref_bi = tapped_blocks[0]
        try:
            d_model = _infer_qkv_in_features(dm.blocks[ref_bi].attn, dm)
            first_p = next((p for p in dm.blocks[ref_bi].parameters() if not getattr(p, "is_meta", False)), None)
            dev = first_p.device if first_p is not None else torch.device("cpu")
            dtype = first_p.dtype if (first_p is not None and first_p.is_floating_point()) else torch.float32
            h_carrier = _project_text_to_model_space(dm, carrier_emb, d_model, dev, dtype, self.concept_word)
            out: Dict[int, torch.Tensor] = {}
            for bi in tapped_blocks:
                k_all, _ = _project_block_stem_kv(dm.blocks[bi], h_carrier, dev, dtype)
                out[bi] = k_all[:, :, c_idx, :].detach().cpu().contiguous()
            del h_carrier
            return out
        except Exception as exc:
            log.warning("[H3SelfGuidedGuider] Standalone concept key projection fallback (%s)", exc)
            return {}

    def _make_pre_hook(self, b_idx: int, state: Dict[str, Any]) -> Callable[..., None]:
        t_lat, h_p, w_p = state["grid_thw"]
        expected_vid_tokens = int(t_lat * h_p * w_p)
        sem_indices = list(self._concept_bundle.get("semantic_prompt_indices") or [])
        mask_blocks_set = set(self.mask_blocks)
        start_step = self.mask_start_step
        end_step = self.mask_end_step

        def _pre_hook(self_attn: Any, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]) -> None:
            cur_step = int(state["current_step"])
            if not (start_step <= cur_step <= end_step):
                return
            topts = hook_kwargs.get("transformer_options")
            if topts is None and len(hook_args) >= 3:
                topts = hook_args[2]
            if not isinstance(topts, Mapping):
                return
            layout = topts.get("minimax_h3_layout")
            if layout is None:
                return
            x_in = hook_args[0]
            xt = x_in[0] if isinstance(x_in, (list, tuple)) else x_in
            if not torch.is_tensor(xt) or xt.ndim != 2 or int(xt.shape[0]) != int(getattr(layout, "seq_len", -1)):
                return
            rope_freqs = hook_kwargs.get("rope_freqs")
            if rope_freqs is None and len(hook_args) >= 2:
                rope_freqs = hook_args[1]
            text_seg = next(((a, z) for a, z, k in layout.segments if k == "text"), None)
            vid_seg = next(((a, z) for a, z, k in layout.segments if k == "video"), None)
            if text_seg is None or vid_seg is None or (vid_seg[1] - vid_seg[0]) != expected_vid_tokens:
                return

            t0 = time.perf_counter()
            with torch.no_grad():
                q, k, _ = project_qkv_for_block(self_attn, xt, rope_freqs)
                q_v = q[:, :, vid_seg[0] : vid_seg[1], :]
                k_t = k[:, :, text_seg[0] : text_seg[1], :]
                k_con_cpu = self._k_concept_by_block.get(b_idx)
                if k_con_cpu is not None:
                    k_con = k_con_cpu.to(device=q_v.device, dtype=q_v.dtype)
                    sal_st = compute_standalone_concept_salience_from_qk(q_v, k_t, k_con, (t_lat, h_p, w_p)).cpu()
                    if b_idx in mask_blocks_set:
                        state["top8_st_sum"] += sal_st
                        state["top8_st_cnt"] += 1
                    else:
                        state["early_st_sum"] += sal_st
                        state["early_st_cnt"] += 1
                    del k_con, sal_st
                if b_idx in mask_blocks_set and sem_indices:
                    sal_sem = compute_xattn_entity_salience_from_qk(q_v, k_t, sem_indices, (t_lat, h_p, w_p)).cpu()
                    state["top8_sem_sum"] += sal_sem
                    state["top8_sem_cnt"] += 1
                    del sal_sem
                del q, k, q_v, k_t
            state["tap_time_ms"] += (time.perf_counter() - t0) * 1000.0

        return _pre_hook

    def _build_spatial_mask_from_state(self, state: Dict[str, Any]) -> np.ndarray:
        t_lat, h_p, w_p = state["grid_thw"]
        has_top8_st = int(state["top8_st_cnt"]) > 0
        has_early_st = int(state["early_st_cnt"]) > 0
        has_sem = int(state["top8_sem_cnt"]) > 0

        if not (has_top8_st or has_early_st or has_sem):
            state["fusion_weights"] = {"mode": "no_hooks_observed_fallback_zero"}
            return np.zeros((t_lat, h_p, w_p), dtype=np.float32)

        sm_kwargs = dict(
            bg_percentile=self.bg_percentile,
            hi_percentile=self.hi_percentile,
            soft_lo=self.soft_lo,
            soft_hi=self.soft_hi,
            feather_floor=self.feather_floor,
            keep_largest_cc=True,
        )

        m_stb: Optional[np.ndarray] = None
        shb: float = 0.0
        band_lbl: str = "none"
        if has_top8_st or has_early_st:
            raw_st8 = (state["top8_st_sum"] / max(1, state["top8_st_cnt"])).numpy() if has_top8_st else None
            raw_ste = (state["early_st_sum"] / max(1, state["early_st_cnt"])).numpy() if has_early_st else None
            if raw_st8 is not None and raw_ste is not None:
                m_st8, sh8 = smooth_and_normalize_salience_3d(raw_st8, **sm_kwargs)
                m_ste, she = smooth_and_normalize_salience_3d(raw_ste, **sm_kwargs)
                m_stb, shb, band_lbl = (m_ste, she, "early_probe") if she > sh8 else (m_st8, sh8, "mask_blocks")
            elif raw_st8 is not None:
                m_stb, shb = smooth_and_normalize_salience_3d(raw_st8, **sm_kwargs)
                band_lbl = "mask_blocks"
            else:
                assert raw_ste is not None
                m_stb, shb = smooth_and_normalize_salience_3d(raw_ste, **sm_kwargs)
                band_lbl = "early_probe"

        m_sem: Optional[np.ndarray] = None
        shs: float = 0.0
        if has_sem:
            raw_sem = (state["top8_sem_sum"] / max(1, state["top8_sem_cnt"])).numpy()
            m_sem, shs = smooth_and_normalize_salience_3d(raw_sem, **sm_kwargs)

        if m_stb is not None and m_sem is not None:
            w_st = max(0.0, shb) ** 2
            w_sm = max(0.0, shs) ** 2
            w_tot = max(w_st + w_sm, 1e-6)
            fused_in = (w_st / w_tot) * m_stb + (w_sm / w_tot) * m_sem
            m_fused, shf = smooth_and_normalize_salience_3d(fused_in, **sm_kwargs)
            state["fusion_weights"] = {
                "standalone_band": band_lbl,
                "sharp_st": shb,
                "sharp_sem": shs,
                "sharp_fused": shf,
                "w_st": round(w_st / w_tot, 4),
                "w_sem": round(w_sm / w_tot, 4),
                "active_frac": round(float((m_fused > 0.05).mean()), 4),
            }
            return m_fused
        if m_stb is not None:
            state["fusion_weights"] = {"standalone_band": band_lbl, "sharp_st": shb, "w_st": 1.0, "w_sem": 0.0}
            return m_stb
        assert m_sem is not None
        state["fusion_weights"] = {"standalone_band": "semantic_only", "sharp_sem": shs, "w_st": 0.0, "w_sem": 1.0}
        return m_sem

    def _update_masks_on_probe_step(self, step_k: int, x0: Any, state: Dict[str, Any]) -> None:
        if state["m_concept_lat"] is None:
            state["m_concept_lat"] = self._build_spatial_mask_from_state(state)

        t_lat, _h_p, _w_p = state["grid_thw"]
        h_lat, w_lat = state["latent_hw"]
        num_frames = int(state["num_frames"])

        if self.audio_vae is not None and len(state["latent_shapes"]) >= 2:
            if _is_nested_container(x0):
                z_a_raw = x0.unbind()[1]
            else:
                z_a_raw = _unpack_tensors(x0, state["latent_shapes"])[1]
            audio_scale = float(state["audio_scale"])
            x0_a = (z_a_raw.detach().float() / max(audio_scale, 1e-6)).contiguous()
            exact_samples = int(round((float(num_frames) / DEFAULT_FPS) * float(DEFAULT_AUDIO_SR)))
            aud_k, dec_ms = decode_audio_latent_reflect(
                x0_a, self.audio_vae, target_samples=exact_samples, pad_frames=4, default_sr=DEFAULT_AUDIO_SR
            )
            env_k = compute_soft_knee_audio_envelope(
                aud_k,
                num_frames=num_frames,
                fps=DEFAULT_FPS,
                audio_band=self.audio_band,
                noise_floor=self.feather_floor,
                ar_node=state["ar_node"],
            )
            env_k_lat = frame_envelope_to_video_latent_curve(env_k, t_lat, noise_floor=self.feather_floor)
            state["audio_decodes"].append({
                "step_k": int(step_k),
                "decode_ms": dec_ms,
                "peak_frame": int(np.argmax(env_k)) if env_k.size else 0,
                "mean_env": round(float(env_k.mean()), 4) if env_k.size else 0.0,
                "active_frames": int((env_k >= 0.30).sum()),
            })
        else:
            env_k_lat = np.ones(t_lat, dtype=np.float32)

        m_concept_eff_t, bloom_meta = apply_aura_bloom_to_mask_3d(
            state["m_concept_lat"],
            env_k_lat,
            radius=self.aura_bloom_radius,
            audio_reactive=self.aura_bloom_audio_reactive,
            feather=self.aura_bloom_feather,
            strength=self.aura_bloom_strength,
            prune_detached_ghosts=self.prune_detached_ghosts,
        )
        state["aura_bloom_meta"] = bloom_meta
        m_3d_k = (m_concept_eff_t.detach().cpu().numpy() * env_k_lat[:, None, None]).astype(np.float32)
        state["m_3d_patch"] = m_3d_k
        state["m_3d_video_latent"] = upsample_m3d_to_video_latent(m_3d_k, env_k_lat, h_lat, w_lat)

    def _compute_step_strength(self, k: int, total_steps: int) -> float:
        taper_start = min(max(0, total_steps - 1), max(self.fork_step, int(round(0.72 * float(total_steps)))))
        if k <= taper_start:
            return self.strength_start
        denom = float(max(1, (total_steps - 1) - taper_start))
        frac = min(1.0, max(0.0, float(k - taper_start) / denom))
        return self.strength_start + (self.strength_end - self.strength_start) * frac

    def predict_noise(
        self,
        x: Any,
        timestep: Any,
        model_options: Dict[str, Any] = {},
        seed: Optional[int] = None,
    ) -> Any:
        state = self._runtime_state
        if not self.enabled or state is None:
            return self._eval_native(x, timestep, "positive", model_options, seed)

        k = int(state["current_step"])
        m_3d_lat: Optional[torch.Tensor] = state.get("m_3d_video_latent")
        if k < self.fork_step or m_3d_lat is None or float(m_3d_lat.max().item()) <= 0.0:
            return self._eval_native(x, timestep, "positive", model_options, seed)

        sigmas_f32: torch.Tensor = state["sigmas_f32"]
        if k + 1 >= int(sigmas_f32.shape[0]):
            return self._eval_native(x, timestep, "positive", model_options, seed)

        target_dev = x.unbind()[0].device if _is_nested_container(x) else x.device
        sigmas_dev = sigmas_f32.to(device=target_dev, dtype=torch.float32)
        sigma_hat = sigmas_dev[k]
        dt_t = sigmas_dev[k + 1] - sigma_hat

        is_fork_step = self.x_base is None
        if is_fork_step:
            self.x_base = _clone_latent_safe(x)

        # 1. Native unpatched full-stem evaluation on current x_k
        denoised_stem_cur = self._eval_native(x, timestep, "stem", model_options, seed)

        # 2. Clean native unpatched base evaluation on self-contained x_base_k + local base on x_k
        denoised_base_clean = self._eval_native(self.x_base, timestep, "positive", model_options, seed)
        if is_fork_step:
            denoised_base_cur = denoised_base_clean
        else:
            denoised_base_cur = self._eval_native(x, timestep, "positive", model_options, seed)

        # Advance self-contained x_base via exact float32 Euler ops (bit-exact background/audio lock)
        d_base_clean = (self.x_base - denoised_base_clean) / sigma_hat
        self.x_base = self.x_base + d_base_clean * dt_t
        del d_base_clean

        # 3. Masked velocity residual lock strictly on the video slice; audio slice 100% bit-exact!
        latent_shapes = state["latent_shapes"]
        parts_stem = _unpack_tensors(denoised_stem_cur, latent_shapes)
        parts_base_cur = _unpack_tensors(denoised_base_cur, latent_shapes)
        parts_base_clean = _unpack_tensors(denoised_base_clean, latent_shapes)

        dv_stem_cur = parts_stem[0]
        dv_base_cur = parts_base_cur[0]
        dv_base_clean = parts_base_clean[0]

        w_k = self._compute_step_strength(k, int(state["total_steps"]))
        raw_delta_dv = dv_stem_cur - dv_base_cur
        delta_dv = raw_delta_dv.clamp(-self.delta_clamp, self.delta_clamp)
        m = m_3d_lat.to(device=dv_base_clean.device, dtype=dv_base_clean.dtype)
        dv_active = dv_base_cur + (w_k * m) * delta_dv
        if self.feather_floor > 0.0:
            edge_alpha = torch.clamp(m / float(self.feather_floor), 0.0, 1.0)
            dv_eff = torch.where(
                m == 0.0,
                dv_base_clean,
                (1.0 - edge_alpha) * dv_base_clean + edge_alpha * dv_active,
            )
        else:
            dv_eff = torch.where(m == 0.0, dv_base_clean, dv_active)

        out_parts: List[torch.Tensor] = [dv_eff] + list(parts_base_clean[1:])
        state["velocity_lock_steps"] += 1
        state["velocity_lock_max_dv_delta"] = max(
            float(state["velocity_lock_max_dv_delta"]),
            float(raw_delta_dv.abs().max().item()),
        )
        return _repack_like(denoised_base_clean, out_parts)

    def sample(
        self,
        noise: Any,
        latent_image: Any,
        sampler: Any,
        sigmas: torch.Tensor,
        denoise_mask: Any = None,
        callback: Optional[Callable[..., Any]] = None,
        disable_pbar: bool = False,
        seed: Optional[int] = None,
    ) -> Any:
        if not self.enabled or sigmas.shape[-1] <= 1:
            return super().sample(  # type: ignore[misc]
                noise, latent_image, sampler, sigmas, denoise_mask=denoise_mask,
                callback=callback, disable_pbar=disable_pbar, seed=seed,
            )

        if _is_nested_container(latent_image):
            latent_shapes = [tuple(int(d) for d in t.shape) for t in latent_image.unbind()]
        else:
            latent_shapes = [tuple(int(d) for d in latent_image.shape)]

        v_shape = latent_shapes[0]
        if len(v_shape) != 5:
            # Non-video latent: run native unpatched
            return super().sample(  # type: ignore[misc]
                noise, latent_image, sampler, sigmas, denoise_mask=denoise_mask,
                callback=callback, disable_pbar=disable_pbar, seed=seed,
            )

        t_lat, h_lat, w_lat = int(v_shape[2]), int(v_shape[3]), int(v_shape[4])
        h_p = max(1, h_lat // 2)
        w_p = max(1, w_lat // 2)
        grid_thw = (t_lat, h_p, w_p)
        num_frames = latent_t_to_frames(t_lat)
        total_steps = max(1, int(sigmas.shape[-1]) - 1)
        probe_steps = set(self.audio_probe_steps) | {max(0, self.fork_step - 1)}

        state: Dict[str, Any] = {
            "current_step": 0,
            "total_steps": total_steps,
            "latent_shapes": latent_shapes,
            "grid_thw": grid_thw,
            "latent_hw": (h_lat, w_lat),
            "num_frames": num_frames,
            "audio_scale": self._get_audio_scale(),
            "sigmas_f32": sigmas.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "top8_st_sum": torch.zeros(grid_thw, dtype=torch.float32),
            "top8_st_cnt": 0,
            "early_st_sum": torch.zeros(grid_thw, dtype=torch.float32),
            "early_st_cnt": 0,
            "top8_sem_sum": torch.zeros(grid_thw, dtype=torch.float32),
            "top8_sem_cnt": 0,
            "tap_time_ms": 0.0,
            "m_concept_lat": None,
            "m_3d_patch": None,
            "m_3d_video_latent": None,
            "fusion_weights": {},
            "aura_bloom_meta": {},
            "audio_decodes": [],
            "velocity_lock_steps": 0,
            "velocity_lock_max_dv_delta": 0.0,
            "ar_node": MAINodes_H3AudioReactiveDialMask(),
        }

        dm = self._get_diffusion_model()
        n_blocks = len(dm.blocks) if (dm is not None and hasattr(dm, "blocks")) else 0
        tapped_blocks = [
            bi for bi in sorted(set(self.mask_blocks) | set(self.early_probe_blocks)) if 0 <= bi < n_blocks
        ]

        self.x_base = None
        self._runtime_state = state
        self._active_hooks = []
        self._k_concept_by_block = {}

        try:
            if tapped_blocks:
                self._k_concept_by_block = self._prepare_block_concept_keys(dm, tapped_blocks)
                for bi in tapped_blocks:
                    attn_mod = getattr(dm.blocks[bi], "attn", None)
                    if attn_mod is not None and hasattr(attn_mod, "register_forward_pre_hook"):
                        h = attn_mod.register_forward_pre_hook(self._make_pre_hook(bi, state), with_kwargs=True)
                        self._active_hooks.append(h)

            def _wrapped_callback(step: int, x0: Any, x: Any, total: int) -> None:
                k = int(step)
                state["current_step"] = k + 1
                if k in probe_steps:
                    self._update_masks_on_probe_step(k, x0, state)
                if callback is not None:
                    callback(step, x0, x, total)

            return super().sample(  # type: ignore[misc]
                noise,
                latent_image,
                sampler,
                sigmas,
                denoise_mask=denoise_mask,
                callback=_wrapped_callback,
                disable_pbar=disable_pbar,
                seed=seed,
            )
        finally:
            for h in self._active_hooks:
                try:
                    h.remove()
                except Exception:
                    pass
            self._active_hooks.clear()
            self._k_concept_by_block.clear()
            bloom_meta = dict(state.get("aura_bloom_meta") or {})
            self.last_telemetry = {
                "concept_word": self.concept_word,
                "grid_thw": list(grid_thw),
                "num_frames": num_frames,
                "tap_time_ms": round(float(state["tap_time_ms"]), 2),
                "fusion_weights": dict(state["fusion_weights"]),
                "audio_decodes": list(state["audio_decodes"]),
                "velocity_lock_steps": int(state["velocity_lock_steps"]),
                "velocity_lock_max_dv_delta": round(float(state["velocity_lock_max_dv_delta"]), 5),
                "aura_bloom_radius": float(self.aura_bloom_radius),
                "aura_bloom_audio_reactive": bool(self.aura_bloom_audio_reactive),
                "aura_bloom_core_active_frac": float(bloom_meta.get("aura_bloom_core_active_frac", 0.0)),
                "aura_bloom_halo_active_frac": float(bloom_meta.get("aura_bloom_halo_active_frac", 0.0)),
                "aura_bloom_ghost_cells_pruned": int(bloom_meta.get("aura_bloom_ghost_cells_pruned", 0)),
                "hooks_active_after_cleanup": len(self._active_hooks),
                "concept_cache_len_after_cleanup": len(self._k_concept_by_block),
            }
            self.x_base = None
            self._runtime_state = None


_GUIDER_CLASS_CACHE: Dict[type, type] = {}


def _resolve_guider_class(model: Any) -> type:
    """Resolve ComfyUI `CFGGuider`-based class when running inside ComfyUI, else CPU fallback."""
    base_cls: type = _FallbackGuiderBase
    try:
        import comfy.model_patcher as comfy_mp  # type: ignore
        import comfy.samplers as comfy_samplers  # type: ignore

        if isinstance(model, comfy_mp.ModelPatcher):
            base_cls = comfy_samplers.CFGGuider
    except Exception:
        base_cls = _FallbackGuiderBase

    cached = _GUIDER_CLASS_CACHE.get(base_cls)
    if cached is not None:
        return cached

    class H3SelfGuidedAudioMaskedVelocityGuider(_H3SelfGuidedGuiderMixin, base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, model_patcher: Any, **kwargs: Any) -> None:
            base_cls.__init__(self, model_patcher)
            self._init_self_guided(**kwargs)

    _GUIDER_CLASS_CACHE[base_cls] = H3SelfGuidedAudioMaskedVelocityGuider
    return H3SelfGuidedAudioMaskedVelocityGuider


# =============================================================================
# 4. ComfyUI Node Registration
# =============================================================================

class MAINodes_H3SelfGuidedAudioMaskedVelocityGuider:
    """1-Pass Self-Guided Concept Mask + 37 ms `x0_hat_audio` + Full-Stem Masked Velocity Lock Guider."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Unpatched MiniMax-H3 model (Pure W4A8 Alpha or Stock INT8 ConvRot)."}),
                "positive_base": ("CONDITIONING", {"tooltip": "Base scene conditioning (drives steps 0..fork_step-1, background, and audio)."}),
                "positive_stem": ("CONDITIONING", {"tooltip": "Full-stem transformation conditioning (applied strictly inside M_3D = m_concept * e(t))."}),
                "concept_word": ("STRING", {
                    "default": DEFAULT_CONCEPT_WORD,
                    "multiline": False,
                    "tooltip": "Target concept word to localize via joint self-attention Q_video x K_text (e.g. 'face', 'sword', 'eyes').",
                }),
                "concept_carrier": ("STRING", {
                    "default": DEFAULT_CONCEPT_CARRIER,
                    "multiline": False,
                    "tooltip": "Short carrier phrase providing contextual embedding for concept_word.",
                }),
                "mask_blocks": ("STRING", {
                    "default": DEFAULT_MASK_BLOCKS,
                    "multiline": False,
                    "tooltip": "Comma-separated DiT block indices tapped read-only for Q_video x K_text concept salience.",
                }),
                "mask_start_step": ("INT", {"default": 4, "min": 0, "max": 100, "step": 1, "tooltip": "First denoising step to capture Q_video x K_text concept salience."}),
                "mask_end_step": ("INT", {"default": 7, "min": 0, "max": 100, "step": 1, "tooltip": "Last denoising step to capture Q_video x K_text concept salience."}),
                "fork_step": ("INT", {"default": 8, "min": 1, "max": 100, "step": 1, "tooltip": "Step at which masked full-stem velocity guidance begins (steps < fork_step stay 100% unpatched base)."}),
                "audio_probe_steps": ("STRING", {
                    "default": DEFAULT_AUDIO_PROBE_STEPS,
                    "multiline": False,
                    "tooltip": "Comma-separated steps to decode ~37 ms x0_hat_audio for the soft-knee audio envelope e(t).",
                }),
                "bg_percentile": ("FLOAT", {"default": 75.0, "min": 0.0, "max": 99.0, "step": 1.0, "tooltip": "Background suppression percentile for raw concept salience normalization."}),
                "hi_percentile": ("FLOAT", {"default": 99.0, "min": 50.0, "max": 100.0, "step": 0.5, "tooltip": "Peak saturation percentile for raw concept salience normalization."}),
                "soft_lo": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 0.95, "step": 0.02, "tooltip": "Lower soft-ramp cutoff for feathered concept mask."}),
                "soft_hi": ("FLOAT", {"default": 0.72, "min": 0.05, "max": 1.0, "step": 0.02, "tooltip": "Upper soft-ramp cutoff for feathered concept mask."}),
                "audio_band": (list(AUDIO_BANDS), {"default": "full", "tooltip": "Frequency band extracted from x0_hat_audio to drive e(t)."}),
                "strength_start": ("FLOAT", {"default": 6.5, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "CFG-equivalent masked velocity stem multiplier on semantic steps (fork_step..taper)."}),
                "strength_end": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "Tapered late-step stem multiplier preserving crisp facial/detail geometry."}),
                "feather_floor": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.50, "step": 0.01, "tooltip": "Noise-floor & soft boundary feather threshold (tokens below this snap to exact 0.0 base lock)."}),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Toggle False for a zero-overhead unguided baseline A/B at the same seed."}),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "MiniMax-H3 FP32 Audio VAE for ~37 ms mid-trajectory x0_hat_audio probes. If omitted, uses constant 1.0 temporal envelope."}),
                "clip": ("CLIP", {"tooltip": "Optional CLIP encoder for standalone Q_video x K_text(concept_word) projection. If omitted, falls back to base-vs-stem token divergence."}),
                "aura_bloom_radius": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 6.0, "step": 0.25, "tooltip": "Spatial aura/halo padding in latent patch cells around the detected concept mask (0.0 = tight face; 2.0-4.0 = ~64-128 px soft impact/aura halo at 720p while keeping outer room bit-locked 0.0)."}),
                "aura_bloom_audio_reactive": ("BOOLEAN", {"default": True, "tooltip": "When True (Audio-Breathing Aura), dynamically scales halo radius by audio envelope r(t) = aura_bloom_radius * e(t); when False, applies constant feathered aura padding across all frames."}),
                "aura_bloom_feather": ("FLOAT", {"default": 1.5, "min": 0.5, "max": 4.0, "step": 0.25, "tooltip": "Gaussian radial softness for the aura bloom ring (higher = smoother outer falloff)."}),
                "aura_bloom_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Relative intensity of the bloomed aura halo ring compared to the 1.0 core concept mask."}),
                "prune_detached_ghosts": ("BOOLEAN", {"default": False, "tooltip": "Optional 2D connected-component pruner removing small detached background ghost blobs (e.g. distant punching bags) while keeping the primary subject component."}),
            },
        }

    RETURN_TYPES = ("GUIDER",)
    RETURN_NAMES = ("guider",)
    FUNCTION = "build_guider"
    CATEGORY = CATEGORY_SELF_GUIDED

    def build_guider(
        self,
        model: Any,
        positive_base: Any,
        positive_stem: Any,
        concept_word: str = DEFAULT_CONCEPT_WORD,
        concept_carrier: str = DEFAULT_CONCEPT_CARRIER,
        mask_blocks: str = DEFAULT_MASK_BLOCKS,
        mask_start_step: int = 4,
        mask_end_step: int = 7,
        fork_step: int = 8,
        audio_probe_steps: str = DEFAULT_AUDIO_PROBE_STEPS,
        bg_percentile: float = 75.0,
        hi_percentile: float = 99.0,
        soft_lo: float = 0.30,
        soft_hi: float = 0.72,
        audio_band: str = "full",
        strength_start: float = 6.5,
        strength_end: float = 2.0,
        feather_floor: float = 0.08,
        enabled: bool = True,
        audio_vae: Any = None,
        clip: Any = None,
        aura_bloom_radius: float = 0.0,
        aura_bloom_audio_reactive: bool = True,
        aura_bloom_feather: float = 1.5,
        aura_bloom_strength: float = 0.75,
        prune_detached_ghosts: bool = False,
    ) -> Tuple[Any]:
        if audio_band not in AUDIO_BANDS:
            raise ValueError(f"Unsupported audio_band={audio_band!r}; expected one of {AUDIO_BANDS}")
        parsed_blocks = parse_int_csv(mask_blocks, field_name="mask_blocks", allow_empty=False)
        parsed_probes = parse_int_csv(audio_probe_steps, field_name="audio_probe_steps", allow_empty=True)
        if float(soft_hi) <= float(soft_lo):
            raise ValueError(f"soft_hi ({soft_hi}) must be > soft_lo ({soft_lo})")
        if float(hi_percentile) <= float(bg_percentile):
            raise ValueError(f"hi_percentile ({hi_percentile}) must be > bg_percentile ({bg_percentile})")

        guider_cls = _resolve_guider_class(model)
        guider = guider_cls(
            model,
            positive_base=positive_base,
            positive_stem=positive_stem,
            audio_vae=audio_vae,
            clip=clip,
            concept_word=concept_word,
            concept_carrier=concept_carrier,
            mask_blocks=parsed_blocks,
            mask_start_step=int(mask_start_step),
            mask_end_step=int(mask_end_step),
            fork_step=int(fork_step),
            audio_probe_steps=parsed_probes,
            bg_percentile=float(bg_percentile),
            hi_percentile=float(hi_percentile),
            soft_lo=float(soft_lo),
            soft_hi=float(soft_hi),
            audio_band=audio_band,
            strength_start=float(strength_start),
            strength_end=float(strength_end),
            feather_floor=float(feather_floor),
            enabled=bool(enabled),
            aura_bloom_radius=float(aura_bloom_radius),
            aura_bloom_audio_reactive=bool(aura_bloom_audio_reactive),
            aura_bloom_feather=float(aura_bloom_feather),
            aura_bloom_strength=float(aura_bloom_strength),
            prune_detached_ghosts=bool(prune_detached_ghosts),
        )
        return (guider,)


NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "MAINodes_H3SelfGuidedAudioMaskedVelocityGuider": MAINodes_H3SelfGuidedAudioMaskedVelocityGuider,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "MAINodes_H3SelfGuidedAudioMaskedVelocityGuider": "H3 1-Pass Self-Guided Audio-Reactive Guider",
}

__all__ = [
    "CATEGORY_SELF_GUIDED",
    "DEFAULT_AUDIO_PROBE_STEPS",
    "DEFAULT_CONCEPT_CARRIER",
    "DEFAULT_CONCEPT_WORD",
    "DEFAULT_MASK_BLOCKS",
    "MAINodes_H3SelfGuidedAudioMaskedVelocityGuider",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "apply_aura_bloom_to_mask_3d",
    "compute_soft_knee_audio_envelope",
    "compute_standalone_concept_salience_from_qk",
    "decode_audio_latent_reflect",
    "frame_envelope_to_video_latent_curve",
    "parse_int_csv",
    "prepare_concept_bundle",
    "smooth_and_normalize_salience_3d",
    "upsample_m3d_to_video_latent",
]
