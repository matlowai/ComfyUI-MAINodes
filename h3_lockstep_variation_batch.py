# SPDX-License-Identifier: GPL-3.0-or-later
"""Lockstep 1-Block Sparse-ROI Multi-Variation Batch Sampler + Phase-2 Active-Token FFN Packing for MiniMax-H3.

Wires three silicon-verified acceleration phases directly into the real shipped MiniMax-H3 DiT
`diffusion_model.blocks[i]` (`attn` + `mlp`) runtime with guaranteed `try / finally` restoration:

  1. Phase-1 DiffBranch Prefix-Fork + Optional Step-Stride:
     - Steps `0 .. fork_step - 1` execute Base ONCE, then fork `1..4` variations from `x_base`.
     - Optional `step_stride > 1` reuses Base-anchored `Δv` on strided post-fork steps.
  2. Phase-2 Active-Token FFN Packing (`T246`):
     - Packs ONLY active ROI (+halo) video tokens + variation text tokens through `blocks[i].mlp`
       (`fc1` / `fc2`), eliminating FFN compute on frozen background & audio tokens.
  3. Phase-3 Lockstep 1-Block `(K_bg, V_bg)` Sparse-Query Attention + 1-Block `Λ16` `w_i8` Reuse (`T322`/`T327`/`T329`):
     - Base (`k=0`) runs full block `i`, caches 1-block transient `(K_base, V_base)` (and on
       `AlphaV03CrystalLinear` `W4A8`, caches decoded 1-block `w_i8` via Design B).
     - All `K` variations (`1 <= K <= 4`) immediately run lockstep on block `i` with:
         * Fused active-token `qkv_proj` / `out_proj` / `mlp` GEMMs across all `K` variations,
         * Strictly isolated per-variation asymmetric Sparse-Query SDPA (`Q_act_v -> [K_bg, K_act_v]`)
           guaranteeing exact `0.0` cross-variation bleed,
         * Exact `0.0` outside-ROI video drift and exact `0.0` 4D stereo `(B, 32, 2, T_a)` audio lock.
     - Both 1-block `(K_base, V_base)` and 1-block `w_i8` are unconditionally freed after EVERY
       block `i` (`max_live_kv_blocks <= 1`, zero 50-block VRAM accumulation!).

100% CPU-safe on import (zero top-level `comfy.*` or CUDA initialization).
"""
from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .brick_dials_ops import adapt_spatial_temporal_mask_to_video_tokens
    from .h3_diff_branch_alpha import (
        DEFAULT_FFN_PACK_DENSE_THRESHOLD,
        compute_active_video_token_indices,
        dilate_mask_3d_spatial,
        packed_active_token_mlp,
    )
except ImportError:  # pragma: no cover - direct test import
    from brick_dials_ops import adapt_spatial_temporal_mask_to_video_tokens  # type: ignore[no-redef]
    from h3_diff_branch_alpha import (  # type: ignore[no-redef]
        DEFAULT_FFN_PACK_DENSE_THRESHOLD,
        compute_active_video_token_indices,
        dilate_mask_3d_spatial,
        packed_active_token_mlp,
    )

log = logging.getLogger("MAINodes.h3_lockstep_variation_batch")

CATEGORY_LOCKSTEP: str = "MAINodes/KVDeck Text Bricks"
VARIATION_STACK_SOCKET: str = "H3_VARIATION_STACK"
MAX_VARIATIONS: int = 4
DEFAULT_AUTO_MASK_BOX: str = "0.20,0.20,0.80,0.85"
MLP_CHUNK_TOKENS: int = 8192
SPARK_BLOCK_SIZE: int = 128
SPARK_KEEP_FRAC: float = 0.25
FORK_SCHEDULE_MODES: Tuple[str, ...] = ("step_index", "sigma_auto", "step_fraction")
SAMPLER_STEP_MODES: Tuple[str, ...] = ("euler_flow_match", "heun_2nd_order", "lcm_ancestral")
SEAM_MODES: Tuple[str, ...] = (
    "auto_clean",
    "auto_fast",
    "soft_feather",
    "strict_box",
)
LEGACY_SEAM_MODE_ALIASES: Dict[str, str] = {
    "differential_rewind_feather": "auto_clean",
    "smart_scout_feather": "auto_fast",
    "smooth_feather_only": "smooth_feather_only",
    "hard_box_legacy": "strict_box",
}
DEFAULT_SEAM_MODE: str = "auto_clean"
DEFAULT_BOUNDARY_CONTEXT_TOKENS: int = 1
DEFAULT_FEATHER_CELLS: float = 0.0
DEFAULT_SOFT_FEATHER_CELLS: float = 4.0
DEFAULT_DENSE_FALLBACK_THRESHOLD: float = 0.78
DEFAULT_ROI_FEATHER_CELLS: float = 0.0
DEFAULT_SCOUT_SENSITIVITY: float = 0.45
DEFAULT_SCOUT_MARGIN_CELLS: int = 2
DEFAULT_MAX_ENVELOPE_FRACTION: float = 0.62
DEFAULT_REWIND_MAX_COUNT: int = 1
REWIND_LEAK_CELLS_THRESHOLD: int = 4
REWIND_ENERGY_RATIO_THRESHOLD: float = 0.08


# =============================================================================
# 1. Container-Safe Helpers (ComfyUI NestedTensor + Flat/5D Latents)
# =============================================================================

def _is_nested_container(obj: Any) -> bool:
    return (not torch.is_tensor(obj)) and bool(
        getattr(obj, "is_nested", False) or (hasattr(obj, "unbind") and callable(obj.unbind))
    )


def _rebuild_nested(template: Any, parts: Sequence[torch.Tensor]) -> Any:
    cls = type(template)
    if hasattr(cls, "from_tensors") and callable(cls.from_tensors):
        return cls.from_tensors(list(parts))
    return cls(list(parts))


def _clone_latent_safe(obj: Any) -> Any:
    """Clone either a torch.Tensor or a ComfyUI NestedTensor without calling `.detach()` on the container."""
    if _is_nested_container(obj):
        return _rebuild_nested(obj, [p.clone() for p in obj.unbind()])
    return obj.clone()


def _latent_to_device_dtype(obj: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if _is_nested_container(obj):
        return _rebuild_nested(obj, [p.to(device=device, dtype=dtype) for p in obj.unbind()])
    return obj.to(device=device, dtype=dtype)


def _split_av_parts(obj: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor]]:
    if _is_nested_container(obj):
        parts = list(obj.unbind())
        vid = parts[0]
        aud = parts[1] if len(parts) > 1 else None
        return vid, aud, parts
    if isinstance(obj, (list, tuple)):
        parts = list(obj)
        vid = parts[0]
        aud = parts[1] if len(parts) > 1 else None
        return vid, aud, parts
    return obj, None, [obj]


def _euler_step_latent(x: Any, denoised: Any, sigma_hat: torch.Tensor, dt: torch.Tensor) -> Any:
    """Exact float32 Euler step supporting both Tensor and NestedTensor AV latents."""
    if _is_nested_container(x):
        x_parts = x.unbind()
        d_parts = denoised.unbind()
        out_parts: List[torch.Tensor] = []
        for xp, dp in zip(x_parts, d_parts):
            xf = xp.to(dtype=torch.float32)
            df = dp.to(dtype=torch.float32)
            sh = sigma_hat.to(device=xf.device, dtype=torch.float32)
            dt_d = dt.to(device=xf.device, dtype=torch.float32)
            vel = (xf - df) / sh.clamp(min=1e-8)
            out_parts.append((xf + vel * dt_d).to(dtype=xp.dtype))
        return _rebuild_nested(x, out_parts)
    xf = x.to(dtype=torch.float32)
    df = denoised.to(dtype=torch.float32)
    sh = sigma_hat.to(device=xf.device, dtype=torch.float32)
    dt_d = dt.to(device=xf.device, dtype=torch.float32)
    vel = (xf - df) / sh.clamp(min=1e-8)
    return (xf + vel * dt_d).to(dtype=x.dtype)


def _heun_step_latent(x: Any, v1: Any, v2: Any, dt: torch.Tensor) -> Any:
    """Exact float32 2nd-order Heun corrector step: `x_next = x + 0.5 * (v1 + v2) * dt`."""
    if _is_nested_container(x):
        out_parts: List[torch.Tensor] = []
        for xp, v1p, v2p in zip(x.unbind(), v1.unbind(), v2.unbind()):
            xf = xp.to(dtype=torch.float32)
            v_avg = 0.5 * (v1p.to(dtype=torch.float32) + v2p.to(dtype=torch.float32))
            dt_d = dt.to(device=xf.device, dtype=torch.float32)
            out_parts.append((xf + v_avg * dt_d).to(dtype=xp.dtype))
        return _rebuild_nested(x, out_parts)
    xf = x.to(dtype=torch.float32)
    v_avg = 0.5 * (v1.to(dtype=torch.float32) + v2.to(dtype=torch.float32))
    dt_d = dt.to(device=xf.device, dtype=torch.float32)
    return (xf + v_avg * dt_d).to(dtype=x.dtype)


def _lcm_ancestral_step_latent(x0_hat: Any, sigma_next_val: float, eps_step: Optional[Any]) -> Any:
    """Flow-matching LCM/distilled ancestral step: `(1 - sigma_next) * x0_hat + sigma_next * eps_step`."""
    s_next = float(sigma_next_val)
    if s_next <= 0.0 or eps_step is None:
        return x0_hat
    one_minus_s = 1.0 - s_next
    if _is_nested_container(x0_hat):
        out_parts: List[torch.Tensor] = []
        for x0p, ep in zip(x0_hat.unbind(), eps_step.unbind()):
            x0f = x0p.to(dtype=torch.float32)
            ef = ep.to(device=x0f.device, dtype=torch.float32)
            out_parts.append((one_minus_s * x0f + s_next * ef).to(dtype=x0p.dtype))
        return _rebuild_nested(x0_hat, out_parts)
    x0f = x0_hat.to(dtype=torch.float32)
    ef = eps_step.to(device=x0f.device, dtype=torch.float32)
    return (one_minus_s * x0f + s_next * ef).to(dtype=x0_hat.dtype)


def resolve_lockstep_fork_step(
    sigmas: Any,
    fork_step: int = 6,
    fork_schedule_mode: str = "step_index",
    fork_sigma: float = 0.88,
    fork_fraction: float = 0.25,
    *,
    has_variations: bool = True,
    shift: float = 1.0,
) -> Tuple[int, Dict[str, Any]]:
    """Resolve effective prefix-fork step across low-step (4-8), high-step (20-50), and shifted sigma schedules.

    When `fork_schedule_mode == "sigma_auto"` and `shift > 1.0`, each sigma is unshifted via
    `t_i = s_i / (shift - (shift - 1.0) * s_i)` before comparing against `fork_sigma` so the
    threshold is shift-invariant across `shift=1.0`, `shift=3.0`, and `shift=12.0` schedules.

    Returns `(fork_step_effective, meta)` where `meta` contains telemetry fields:
    `fork_schedule_mode`, `fork_step_requested`, `fork_step_effective`, `fork_sigma_effective`,
    `fork_unshifted_t_effective`, `schedule_shift_detected`, `fork_step_clamped`, and
    `schedule_sigmas_preview`.
    """
    mode = str(fork_schedule_mode or "step_index").strip().lower()
    if mode not in FORK_SCHEDULE_MODES:
        raise ValueError(f"Unsupported fork_schedule_mode {fork_schedule_mode!r}; expected one of {FORK_SCHEDULE_MODES}")

    eff_shift = float(shift)
    if (not math.isfinite(eff_shift)) or eff_shift <= 0.0:
        eff_shift = 1.0

    def _unshift_sigma(s_val: float) -> float:
        if eff_shift <= 1.0:
            return float(s_val)
        denom = eff_shift - (eff_shift - 1.0) * float(s_val)
        if abs(denom) < 1e-8:
            return float(s_val)
        return max(0.0, min(1.0, float(s_val) / denom))

    sigmas_f32 = (
        sigmas.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if torch.is_tensor(sigmas)
        else torch.as_tensor(sigmas, dtype=torch.float32).reshape(-1)
    )
    n_sig = int(sigmas_f32.shape[0])
    total_steps = max(0, n_sig - 1)
    req_fork = int(fork_step)

    if n_sig <= 10:
        sigmas_preview = [round(float(s), 4) for s in sigmas_f32.tolist()]
    else:
        sigmas_preview = [round(float(s), 4) for s in sigmas_f32[:5].tolist()] + [
            round(float(s), 4) for s in sigmas_f32[-3:].tolist()
        ]

    if total_steps <= 1:
        eff_fork = 0
        clamped = True
    else:
        lo = 1
        hi = max(1, total_steps - 2)
        if mode == "sigma_auto":
            target_sigma = float(fork_sigma)
            found: Optional[int] = None
            for i in range(lo, hi + 1):
                cmp_val = _unshift_sigma(float(sigmas_f32[i].item()))
                if cmp_val <= target_sigma:
                    found = i
                    break
            if found is not None:
                eff_fork = found
                clamped = _unshift_sigma(float(sigmas_f32[0].item())) <= target_sigma
            else:
                eff_fork = hi
                clamped = True
        elif mode == "step_fraction":
            raw_idx = int(round(float(total_steps) * float(fork_fraction)))
            eff_fork = max(lo, min(hi, raw_idx))
            clamped = eff_fork != raw_idx
        else:  # "step_index"
            if req_fork < 0:
                eff_fork = 0
                clamped = True
            elif has_variations and req_fork >= (total_steps - 1):
                eff_fork = hi
                clamped = True
            elif req_fork > total_steps:
                eff_fork = total_steps
                clamped = True
            else:
                eff_fork = req_fork
                clamped = False

    eff_sigma = float(sigmas_f32[eff_fork].item()) if (0 <= eff_fork < n_sig) else 0.0
    eff_t_unshifted = _unshift_sigma(eff_sigma)
    meta: Dict[str, Any] = {
        "fork_schedule_mode": mode,
        "fork_step_requested": req_fork,
        "fork_step_effective": int(eff_fork),
        "fork_sigma_effective": round(eff_sigma, 6),
        "fork_unshifted_t_effective": round(eff_t_unshifted, 6),
        "schedule_shift_detected": round(eff_shift, 4),
        "fork_step_clamped": bool(clamped),
        "schedule_sigmas_preview": sigmas_preview,
    }
    return int(eff_fork), meta


def _make_euclidean_disk_kernel(radius: float, device: torch.device) -> Optional[torch.Tensor]:
    """Exact 2D circular structuring element `1_{dy^2 + dx^2 < radius^2}` for fast support counting."""
    r_f = float(radius)
    if r_f <= 1.0:
        return None
    r_pad = int(math.ceil(r_f)) - 1
    if r_pad <= 0:
        return None
    coords = torch.arange(-r_pad, r_pad + 1, device=device, dtype=torch.float32)
    dy, dx = torch.meshgrid(coords, coords, indexing="ij")
    disk = ((dy * dy + dx * dx) < (r_f * r_f)).to(dtype=torch.float32)
    return disk.view(1, 1, 2 * r_pad + 1, 2 * r_pad + 1).contiguous()


def _feather_support_bool_thw(core_thw: torch.Tensor, feather_cells: float, disk_kernel: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact boolean mask of cells with `compute_feathered_roi_mask_5d(core, feather_cells) > 0.0`."""
    r_f = max(0.0, float(feather_cells))
    if r_f <= 1.0 or not bool(core_thw.any().item()):
        return core_thw
    k = disk_kernel if disk_kernel is not None else _make_euclidean_disk_kernel(r_f, core_thw.device)
    if k is None:
        return core_thw
    pad = int(k.shape[-1]) // 2
    x = core_thw.to(dtype=torch.float32).unsqueeze(1)  # [T, 1, H, W]
    dil = F.conv2d(x, k, padding=pad).squeeze(1) > 0.5
    return core_thw | dil


def snap_mask_to_dit_tokens_thw(
    mask_thw: torch.Tensor,
    patch_h: int = 2,
    patch_w: int = 2,
) -> torch.Tensor:
    """Snap a 3D `[T, H_lat, W_lat]` binary mask cleanly onto the `(patch_h, patch_w)` DiT token grid.

    Any `patch_h x patch_w` spatial patch containing `>= 1` active latent cell becomes cleanly
    `100%` (`4/4` for `2x2`) active so ZERO split half-tokens straddle a DiT patch boundary
    (`partial_dit_token_count == 0` and `active_support_fraction == active_token_frac`).
    Strictly monotonic (`snapped >= mask`) and idempotent.
    """
    is_bool = mask_thw.dtype == torch.bool
    m_bool = mask_thw if is_bool else (mask_thw > 0.0)
    ph, pw = max(1, int(patch_h)), max(1, int(patch_w))
    h_lat, w_lat = int(m_bool.shape[1]), int(m_bool.shape[2])
    if h_lat == 0 or w_lat == 0 or (ph == 1 and pw == 1) or not bool(m_bool.any().item()):
        return m_bool.clone() if is_bool else m_bool.to(dtype=mask_thw.dtype)
    pad_h = (ph - (h_lat % ph)) % ph
    pad_w = (pw - (w_lat % pw)) % pw
    m_f = m_bool.to(dtype=torch.float32).unsqueeze(1)  # [T, 1, H, W]
    if pad_h > 0 or pad_w > 0:
        m_f = F.pad(m_f, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    pooled = F.max_pool2d(m_f, kernel_size=(ph, pw), stride=(ph, pw))  # [T, 1, Hp, Wp]
    snapped = pooled.repeat_interleave(ph, dim=2).repeat_interleave(pw, dim=3)[:, 0, :h_lat, :w_lat] > 0.5
    return snapped if is_bool else snapped.to(dtype=mask_thw.dtype)


def count_partial_dit_tokens_thw(
    mask_thw: torch.Tensor,
    patch_h: int = 2,
    patch_w: int = 2,
) -> int:
    """Count `(t, hp, wp)` DiT tokens whose `patch_h x patch_w` latent patch is partially active (`0 < k < ph*pw`)."""
    m_bool = mask_thw if mask_thw.dtype == torch.bool else (mask_thw > 0.0)
    ph, pw = max(1, int(patch_h)), max(1, int(patch_w))
    t_len, h_lat, w_lat = int(m_bool.shape[0]), int(m_bool.shape[1]), int(m_bool.shape[2])
    if h_lat == 0 or w_lat == 0 or (ph == 1 and pw == 1):
        return 0
    pad_h = (ph - (h_lat % ph)) % ph
    pad_w = (pw - (w_lat % pw)) % pw
    m_i = m_bool.to(dtype=torch.int32)
    if pad_h > 0 or pad_w > 0:
        m_i = (
            F.pad(m_i.unsqueeze(1).to(dtype=torch.float32), (0, pad_w, 0, pad_h), mode="replicate")
            .squeeze(1)
            .to(dtype=torch.int32)
        )
    hp = int(m_i.shape[1]) // ph
    wp = int(m_i.shape[2]) // pw
    patch_sum = m_i.reshape(t_len, hp, ph, wp, pw).sum(dim=(2, 4))
    full_cells = ph * pw
    return int(((patch_sum > 0) & (patch_sum < full_cells)).sum().item())


def _effective_support_bool_thw(
    core_thw: torch.Tensor,
    feather_cells: float,
    disk_kernel: Optional[torch.Tensor] = None,
    *,
    snap_to_dit_tokens: bool = False,
    patch_h: int = 2,
    patch_w: int = 2,
) -> torch.Tensor:
    if float(feather_cells) > 0.0:
        return _feather_support_bool_thw(core_thw, feather_cells, disk_kernel)
    if snap_to_dit_tokens:
        return snap_mask_to_dit_tokens_thw(core_thw, patch_h=patch_h, patch_w=patch_w)
    return core_thw


def compute_feathered_roi_mask_5d(m_core_5d: torch.Tensor, feather_cells: float) -> torch.Tensor:
    """Compute exact `C¹` raised-cosine Euclidean Distance Transform (EDT) alpha field `[1, 1, T, H, W]`.

    - Inside core (`d == 0`): `α == 1.0` (preserves soft core values if provided).
    - Feather band (`0 < d < feather_cells`): `α = 0.5 * (1 + cos(π * d / feather_cells))`.
    - Outside (`d >= feather_cells`): bit-exact `0.000000`.

    Uses the 4-connected inner-boundary theorem (every nearest core cell to an exterior point
    lies on the 4-connected inner boundary of `core`) + padded bounding-box pruning for exact
    Euclidean distances in pure PyTorch with zero external dependencies.

    Strict bit-exact no-op when `feather_cells <= 0.0`.
    """
    r_f = max(0.0, float(feather_cells))
    if r_f <= 0.0:
        return m_core_5d
    t_len, h_lat, w_lat = int(m_core_5d.shape[2]), int(m_core_5d.shape[3]), int(m_core_5d.shape[4])
    if h_lat == 0 or w_lat == 0:
        return m_core_5d
    device = m_core_5d.device
    r_ceil = int(math.ceil(r_f))

    out = m_core_5d.clone().to(dtype=torch.float32)
    for ti in range(t_len):
        frame = out[0, 0, ti]
        core_mask = frame > 0.0
        if not bool(core_mask.any().item()) or bool(core_mask.all().item()):
            continue
        ext = ~core_mask
        has_ext_nbr = torch.zeros_like(core_mask)
        if h_lat > 1:
            has_ext_nbr[:-1, :] |= ext[1:, :]
            has_ext_nbr[1:, :] |= ext[:-1, :]
        if w_lat > 1:
            has_ext_nbr[:, :-1] |= ext[:, 1:]
            has_ext_nbr[:, 1:] |= ext[:, :-1]
        bnd_mask = core_mask & has_ext_nbr
        bnd_xy = torch.nonzero(bnd_mask, as_tuple=False).to(dtype=torch.float32)
        if bnd_xy.numel() == 0:
            continue

        y0 = max(0, int(bnd_xy[:, 0].min().item()) - r_ceil)
        y1 = min(h_lat, int(bnd_xy[:, 0].max().item()) + r_ceil + 1)
        x0 = max(0, int(bnd_xy[:, 1].min().item()) - r_ceil)
        x1 = min(w_lat, int(bnd_xy[:, 1].max().item()) + r_ceil + 1)

        ext_sub = ext[y0:y1, x0:x1]
        cand_rel = torch.nonzero(ext_sub, as_tuple=False).to(dtype=torch.float32)
        if cand_rel.numel() == 0:
            continue
        cand_xy = cand_rel.clone()
        cand_xy[:, 0] += float(y0)
        cand_xy[:, 1] += float(x0)

        n_cand = int(cand_xy.shape[0])
        min_dist = torch.empty((n_cand,), device=device, dtype=torch.float32)
        chunk = 2048
        for c0 in range(0, n_cand, chunk):
            c1 = min(n_cand, c0 + chunk)
            min_dist[c0:c1] = torch.cdist(cand_xy[c0:c1], bnd_xy, p=2.0).min(dim=1).values

        rim_vals = 0.5 * (1.0 + torch.cos(math.pi * (min_dist / r_f).clamp(0.0, 1.0)))
        rim_vals = torch.where(min_dist >= r_f, torch.zeros_like(rim_vals), rim_vals)
        sub_frame = frame[y0:y1, x0:x1]
        sub_frame[ext_sub] = rim_vals
    return out.to(dtype=m_core_5d.dtype)


def compute_alpha_max_grad(alpha_5d: torch.Tensor) -> float:
    """Maximum 1-cell finite-difference spatial gradient `max(|∂α/∂y|, |∂α/∂x|)` across `[1, 1, T, H, W]`."""
    a = alpha_5d.detach().to(dtype=torch.float32)
    max_g = 0.0
    if int(a.shape[-2]) > 1:
        max_g = max(max_g, float((a[..., 1:, :] - a[..., :-1, :]).abs().amax().item()))
    if int(a.shape[-1]) > 1:
        max_g = max(max_g, float((a[..., :, 1:] - a[..., :, :-1]).abs().amax().item()))
    return round(max_g, 6)


def _smooth_spatial_3x3_zero_preserving(field_thw: torch.Tensor) -> torch.Tensor:
    """Separable 3x3 binomial spatial denoiser that NEVER bleeds across exact-zero gaps."""
    t_len, h_lat, w_lat = int(field_thw.shape[0]), int(field_thw.shape[1]), int(field_thw.shape[2])
    if h_lat < 3 or w_lat < 3:
        return field_thw
    k1 = torch.tensor([0.25, 0.5, 0.25], device=field_thw.device, dtype=torch.float32)
    k2 = torch.outer(k1, k1).view(1, 1, 3, 3)
    x = F.pad(field_thw.unsqueeze(1), (1, 1, 1, 1), mode="replicate")
    blurred = F.conv2d(x, k2).squeeze(1)
    return torch.where(field_thw <= 1e-6, field_thw, blurred)


def _morph_open_3x3_preserving_roi(cand_raw: torch.Tensor, anchor_roi_thw: torch.Tensor) -> torch.Tensor:
    """2D 3x3 spatial morphological opening snapping 1-cell noise tendrils while preserving `anchor_roi_thw`."""
    h_lat, w_lat = int(cand_raw.shape[1]), int(cand_raw.shape[2])
    if h_lat < 3 or w_lat < 3:
        return cand_raw
    cand_eroded = ~(
        F.max_pool2d(
            (~cand_raw).to(dtype=torch.float32).unsqueeze(1),
            kernel_size=3,
            stride=1,
            padding=1,
        ).squeeze(1) > 0.5
    )
    cand_opened = (
        F.max_pool2d(
            cand_eroded.to(dtype=torch.float32).unsqueeze(1),
            kernel_size=3,
            stride=1,
            padding=1,
        ).squeeze(1) > 0.5
    )
    return anchor_roi_thw | (cand_opened & cand_raw)


def _geodesic_reconstruct_3d(anchor_thw: torch.Tensor, cand_thw: torch.Tensor) -> torch.Tensor:
    """Exact 3D 26-connected geodesic reconstruction of `cand_thw` anchored strictly to `anchor_thw`."""
    t_len, h_lat, w_lat = int(anchor_thw.shape[0]), int(anchor_thw.shape[1]), int(anchor_thw.shape[2])
    reached = anchor_thw.clone()
    if not bool((cand_thw & (~reached)).any().item()):
        return reached
    max_iters = t_len + h_lat + w_lat
    for _ in range(max_iters):
        dil_f = F.max_pool3d(
            reached.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat),
            kernel_size=3,
            stride=1,
            padding=1,
        ).view(t_len, h_lat, w_lat) > 0.5
        nxt = reached | (dil_f & cand_thw)
        if bool(torch.equal(nxt, reached)):
            break
        reached = nxt
    return reached


def _compute_base_motion_field_and_mask_thw(
    x0_hat_base_5d: torch.Tensor,
    user_roi_5d: torch.Tensor,
    *,
    sensitivity: float = DEFAULT_SCOUT_SENSITIVITY,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute background-subtracted 3D base motion energy `[T, H, W]`, ROI-connected silhouette mask,
    and reference energy scale from `x0_hat_base_5d` (`[B, C, T_lat, H_lat, W_lat]`)."""
    device = x0_hat_base_5d.device
    user_roi_thw = (
        (user_roi_5d[0, 0] > 0.0) if int(user_roi_5d.ndim) == 5 else (user_roi_5d > 0.0)
    ).to(device=device)
    t_len, h_lat, w_lat = int(user_roi_thw.shape[0]), int(user_roi_thw.shape[1]), int(user_roi_thw.shape[2])
    zeros_f = torch.zeros((t_len, h_lat, w_lat), device=device, dtype=torch.float32)
    zeros_b = torch.zeros((t_len, h_lat, w_lat), device=device, dtype=torch.bool)
    if t_len < 2 or h_lat == 0 or w_lat == 0 or not bool(user_roi_thw.any().item()):
        return zeros_f, zeros_b, 1.0

    x0_f = x0_hat_base_5d.detach().to(device=device, dtype=torch.float32)
    if t_len >= 3:
        ref_t = x0_f.median(dim=2, keepdim=True).values
    else:
        ref_t = x0_f.mean(dim=2, keepdim=True)
    dev_med = (x0_f - ref_t).norm(dim=1).mean(dim=0)  # [T, H, W]

    flux_diff = (x0_f[:, :, 1:] - x0_f[:, :, :-1]).norm(dim=1).mean(dim=0)  # [T-1, H, W]
    flux_thw = torch.empty((t_len, h_lat, w_lat), device=device, dtype=torch.float32)
    flux_thw[0] = flux_diff[0]
    flux_thw[-1] = flux_diff[-1]
    if t_len > 2:
        flux_thw[1:-1] = 0.5 * (flux_diff[:-1] + flux_diff[1:])

    motion_raw = dev_med + 0.25 * flux_thw
    motion_smooth = _smooth_spatial_3x3_zero_preserving(motion_raw)

    outside_user = ~user_roi_thw
    if bool(outside_user.any().item()):
        out_vals = motion_smooth[outside_user]
        bg_floor = float(torch.quantile(out_vals, 0.50).item())
        motion_excess = (motion_smooth - bg_floor).clamp(min=0.0)
        bg_p75_excess = float(torch.quantile(motion_excess[outside_user], 0.75).item())
    else:
        motion_excess = motion_smooth.clamp(min=0.0)
        bg_p75_excess = 0.0

    max_excess = float(motion_excess.amax().item())
    if max_excess <= 1e-5:
        return motion_excess, zeros_b, 1.0

    in_p90 = float(torch.quantile(motion_excess[user_roi_thw], 0.90).item())
    ref_scale = max(in_p90, 0.35 * max_excess)
    sens = max(0.0, min(1.0, float(sensitivity)))
    rel_thr = 0.50 - 0.38 * sens  # sens=0.45 -> ~0.329
    noise_gate = 4.0 * bg_p75_excess
    thr = max(rel_thr * ref_scale, noise_gate, 1e-4)

    hot_thw = motion_excess >= thr
    if not bool(hot_thw.any().item()):
        return motion_excess, zeros_b, max(ref_scale, 1e-5)

    cand_raw = user_roi_thw | hot_thw
    if bool((hot_thw & outside_user).any().item()):
        cand_thw = _morph_open_3x3_preserving_roi(cand_raw, user_roi_thw)
    else:
        cand_thw = cand_raw
    reached = _geodesic_reconstruct_3d(user_roi_thw, cand_thw)
    m_base_motion_thw = reached & hot_thw
    return motion_excess, m_base_motion_thw, max(ref_scale, 1e-5)


def extract_base_motion_silhouette_thw(
    x0_hat_base_5d: torch.Tensor,
    user_roi_5d: torch.Tensor,
    *,
    sensitivity: float = DEFAULT_SCOUT_SENSITIVITY,
) -> torch.Tensor:
    """Base Moving-Foreground 3D Silhouette Extractor (`M_base_motion_thw`).

    Extracts the exact 3D `(T_lat, H_lat, W_lat)` boolean footprint of every moving Base
    foreground limb connected to `user_roi_5d` from `x0_hat_base_5d` (`x_base - sigma * v_base`):
      1. Temporal deviation from the temporal median across `T_lat`: `||x0_hat - median_t(x0_hat)||_2`.
      2. Frame-to-frame temporal flux `||x0_hat[t+1] - x0_hat[t]||_2` so fast late-frame limb
         sweeps light up unmistakably.
      3. Gentle 3x3 zero-preserving binomial smoothing + background-floor & noise-tail subtraction.
      4. 3x3 spatial morphological opening (snapping 1-cell noise tendrils) + 3D 26-connected
         geodesic reconstruction anchored strictly to `user_roi_5d` (rejects disconnected background
         flickers while capturing every moving appendage connected to the subject!).
    """
    _, m_base_motion_thw, _ = _compute_base_motion_field_and_mask_thw(
        x0_hat_base_5d, user_roi_5d, sensitivity=sensitivity
    )
    return m_base_motion_thw


def _admit_wavefront_under_budget(
    cur_mask: torch.Tensor,
    cand_new: torch.Tensor,
    score_thw: torch.Tensor,
    *,
    eff_feather: float,
    disk_kernel: Optional[torch.Tensor],
    core_cap_cells: int,
    support_cap_cells: int,
    snap_to_dit_tokens: bool = False,
    patch_h: int = 2,
    patch_w: int = 2,
) -> Tuple[torch.Tensor, bool]:
    """Admit as many highest-score cells from `cand_new` as fit inside `(core_cap_cells, support_cap_cells)`."""
    t_len, h_lat, w_lat = int(cur_mask.shape[0]), int(cur_mask.shape[1]), int(cur_mask.shape[2])
    n_new = int(cand_new.sum().item())
    if n_new == 0:
        return cur_mask, False
    cur_cells = int(cur_mask.sum().item())
    if (cur_cells + n_new) <= core_cap_cells:
        proposed = cur_mask | cand_new
        prop_supp = int(
            _effective_support_bool_thw(
                proposed, eff_feather, disk_kernel, snap_to_dit_tokens=snap_to_dit_tokens, patch_h=patch_h, patch_w=patch_w
            ).sum().item()
        )
        if prop_supp <= support_cap_cells:
            return proposed, False

    cand_idx = torch.nonzero(cand_new.reshape(-1), as_tuple=False).reshape(-1)
    cand_scores = score_thw.reshape(-1).index_select(0, cand_idx)
    order = torch.argsort(cand_scores, descending=True)
    sorted_idx = cand_idx.index_select(0, order)
    hi = min(n_new, max(0, core_cap_cells - cur_cells))
    if hi <= 0:
        return cur_mask, True
    lo = 0
    best_mask = cur_mask
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = cur_mask.clone().reshape(-1)
        trial[sorted_idx[:mid]] = True
        trial_3d = trial.reshape(t_len, h_lat, w_lat)
        if (
            int(
                _effective_support_bool_thw(
                    trial_3d, eff_feather, disk_kernel, snap_to_dit_tokens=snap_to_dit_tokens, patch_h=patch_h, patch_w=patch_w
                ).sum().item()
            )
            <= support_cap_cells
        ):
            lo = mid
            best_mask = trial_3d
        else:
            hi = mid - 1
    return best_mask, True


def audit_differential_rim_leaks(
    *,
    user_roi_5d: torch.Tensor,
    cur_core_5d: torch.Tensor,
    cur_alpha_5d: torch.Tensor,
    x0_hat_base_5d: torch.Tensor,
    x0_hat_var_5d: torch.Tensor,
    v_base_5d: torch.Tensor,
    v_var_5d: torch.Tensor,
    sensitivity: float = DEFAULT_SCOUT_SENSITIVITY,
    leak_cells_threshold: int = REWIND_LEAK_CELLS_THRESHOLD,
    energy_ratio_threshold: float = REWIND_ENERGY_RATIO_THRESHOLD,
) -> Dict[str, Any]:
    """Zero-extra-forward-pass Tier-2 Crystallized Differential & Base-Motion Rim Audit (`k = k_check`).

    Inspects the rim violation zone (`α < 0.95`: feather band + 2-cell dilated outer border, plus
    any ROI-connected moving Base limb extending anywhere outside `α >= 0.95`):
      1. Extracts `M_base_motion_check` from full-frame `x0_hat_base_5d`.
      2. Computes normalized crystallized variant differential `D_check` from `||x0_var - x0_base||_2`
         and `||v_var - v_base||_2`.
      3. Applies 3x3 opening + 3D 26-connected geodesic reconstruction anchored to `user_roi_5d`.
      4. Measures `rewind_rim_leak_cells`, `seam_motion_diff_ratio`, and `rewind_recommended`.
    """
    device = cur_alpha_5d.device
    user_roi_thw = (user_roi_5d[0, 0] > 0.0).to(device=device)
    cur_core_thw = (cur_core_5d[0, 0] > 0.0).to(device=device)
    alpha_thw = cur_alpha_5d[0, 0].to(device=device, dtype=torch.float32)
    t_len, h_lat, w_lat = int(alpha_thw.shape[0]), int(alpha_thw.shape[1]), int(alpha_thw.shape[2])

    core_thw = (alpha_thw >= 0.95) | cur_core_thw
    active_supp_thw = alpha_thw > 0.0
    if h_lat >= 3 and w_lat >= 3 and bool(active_supp_thw.any().item()):
        outer_border_2 = (
            F.max_pool2d(active_supp_thw.to(dtype=torch.float32).unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1) > 0.5
        ) & (~active_supp_thw)
    else:
        outer_border_2 = torch.zeros_like(active_supp_thw)
    feather_band_thw = active_supp_thw & (~core_thw)
    rim_zone_thw = feather_band_thw | outer_border_2

    if not bool(core_thw.any().item()) or not bool((~core_thw).any().item()):
        zeros_b = torch.zeros((t_len, h_lat, w_lat), device=device, dtype=torch.bool)
        zeros_f = torch.zeros((t_len, h_lat, w_lat), device=device, dtype=torch.float32)
        return {
            "base_motion_mask_thw": zeros_b,
            "hot_d_check_thw": zeros_b,
            "connected_hot_thw": zeros_b,
            "leak_mask_thw": zeros_b,
            "combined_score_thw": zeros_f,
            "rim_leak_cells": 0,
            "seam_motion_diff_ratio": 0.0,
            "rewind_recommended": False,
        }

    # 1. Full-frame crystallized Base moving-foreground silhouette
    mot_excess, m_base_motion_thw, mot_ref = _compute_base_motion_field_and_mask_thw(
        x0_hat_base_5d, user_roi_5d, sensitivity=sensitivity
    )
    mot_norm = torch.where(
        m_base_motion_thw,
        (mot_excess / max(mot_ref, 1e-5)).clamp(0.0, 4.0),
        torch.zeros_like(mot_excess),
    )

    # 2. Crystallized variant differential D_check = normalized ||x0_var - x0_base||_2 + ||v_var - v_base||_2
    x0_b = x0_hat_base_5d.detach().to(device=device, dtype=torch.float32)
    x0_v = x0_hat_var_5d.detach().to(device=device, dtype=torch.float32)
    v_b = v_base_5d.detach().to(device=device, dtype=torch.float32)
    v_v = v_var_5d.detach().to(device=device, dtype=torch.float32)

    dx0_s = _smooth_spatial_3x3_zero_preserving((x0_v - x0_b).norm(dim=1).mean(dim=0))
    dv_s = _smooth_spatial_3x3_zero_preserving((v_v - v_b).norm(dim=1).mean(dim=0))

    p90_dx0 = float(torch.quantile(dx0_s[core_thw], 0.90).item())
    p90_dv = float(torch.quantile(dv_s[core_thw], 0.90).item())
    d_norm_parts: List[torch.Tensor] = []
    if p90_dx0 > 1e-5:
        d_norm_parts.append((dx0_s / p90_dx0).clamp(0.0, 4.0))
    if p90_dv > 1e-5:
        d_norm_parts.append((dv_s / p90_dv).clamp(0.0, 4.0))
    if d_norm_parts:
        d_check_norm = sum(d_norm_parts) / float(len(d_norm_parts))
    else:
        # Handle edge case where core diff is near 0 but an outside limb emerged cleanly
        dx0_max = float(dx0_s.amax().item())
        dv_max = float(dv_s.amax().item())
        if max(dx0_max, dv_max) > 1e-4:
            d_check_norm = torch.maximum(
                dx0_s / max(dx0_max, 1e-5),
                dv_s / max(dv_max, 1e-5),
            )
        else:
            d_check_norm = torch.zeros((t_len, h_lat, w_lat), device=device, dtype=torch.float32)

    sens = max(0.0, min(1.0, float(sensitivity)))
    d_thr = 0.55 - 0.35 * sens  # sens=0.45 -> ~0.3925 of core p90 differential
    hot_d_check_thw = (d_check_norm >= d_thr) & (active_supp_thw | outer_border_2)

    # 3. 3x3 spatial opening + 3D 26-connected geodesic reconstruction anchored to user_roi_thw
    combined_hot = m_base_motion_thw | hot_d_check_thw
    cand_raw = core_thw | combined_hot
    cand_opened = (
        _morph_open_3x3_preserving_roi(cand_raw, core_thw)
        if bool((combined_hot & (~core_thw)).any().item())
        else cand_raw
    )
    reached = _geodesic_reconstruct_3d(user_roi_thw, cand_opened)
    connected_hot_thw = reached & combined_hot
    leak_mask_thw = connected_hot_thw & (~core_thw)

    # 4. Rim leak cell count & crystallized rim-band vs core energy ratio
    rim_leak_cells = int(leak_mask_thw.sum().item())
    e_comb = torch.maximum(mot_norm, d_check_norm)
    core_energy_sum = float(e_comb[core_thw].sum().item())
    core_denom = max(core_energy_sum, 0.25 * float(core_thw.sum().item()), 1e-6)
    rim_leak_energy = float(e_comb[leak_mask_thw].sum().item()) if rim_leak_cells > 0 else 0.0
    seam_ratio = rim_leak_energy / core_denom

    rewind_rec = (rim_leak_cells >= int(leak_cells_threshold)) or (
        rim_leak_cells >= 2 and seam_ratio >= float(energy_ratio_threshold)
    )
    return {
        "base_motion_mask_thw": m_base_motion_thw,
        "hot_d_check_thw": hot_d_check_thw,
        "connected_hot_thw": connected_hot_thw,
        "leak_mask_thw": leak_mask_thw,
        "combined_score_thw": e_comb,
        "rim_leak_cells": rim_leak_cells,
        "seam_motion_diff_ratio": round(float(seam_ratio), 6),
        "rewind_recommended": bool(rewind_rec),
    }


def build_rewound_seam_free_alpha_5d(
    *,
    cur_core_5d: torch.Tensor,
    leak_mask_thw: torch.Tensor,
    score_thw: torch.Tensor,
    margin_cells: int = DEFAULT_SCOUT_MARGIN_CELLS,
    harmonization_margin_cells: int = 2,
    feather_cells: float = DEFAULT_FEATHER_CELLS,
    max_envelope_fraction: float = DEFAULT_MAX_ENVELOPE_FRACTION,
    snap_to_dit_tokens: Optional[bool] = None,
    patch_size: Tuple[int, int] = (2, 2),
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Build the expanded union core + optional `C¹` raised-cosine EDT alpha (or exact `2x2` DiT token-snapped
    binary core when `feather_cells == 0.0`) for a clean `x_fork` rewind.

    Guarantees:
      - `M_core_new >= M_core_old` (strictly monotonic; never shrinks existing core).
      - Admits `leak_mask_thw` + temporal continuity + `(margin_cells + harmonization_margin_cells)`
        static harmonization margin strictly capped under `max_envelope_fraction`.
      - When `feather_cells == 0.0` and `snap_to_dit_tokens` is enabled, snaps the sealed binary mask
        cleanly onto the `2x2` DiT token grid (`partial_dit_token_count == 0`).
    """
    device = cur_core_5d.device
    cur_core_thw = (cur_core_5d[0, 0] > 0.0).to(device=device)
    t_len, h_lat, w_lat = int(cur_core_thw.shape[0]), int(cur_core_thw.shape[1]), int(cur_core_thw.shape[2])
    total_cells = max(1, t_len * h_lat * w_lat)
    eff_feather = max(0.0, float(feather_cells))
    eff_margin = max(0, int(margin_cells)) + max(0, int(harmonization_margin_cells))
    cap_frac = max(0.0, min(1.0, float(max_envelope_fraction)))
    ph, pw = max(1, int(patch_size[0])), max(1, int(patch_size[1]))
    do_snap = (eff_feather == 0.0) if snap_to_dit_tokens is None else (bool(snap_to_dit_tokens) and eff_feather == 0.0)

    disk_kernel = _make_euclidean_disk_kernel(eff_feather, device)
    cur_supp = _effective_support_bool_thw(cur_core_thw, eff_feather, disk_kernel, snap_to_dit_tokens=do_snap, patch_h=ph, patch_w=pw)
    support_cap_cells = max(int(cur_supp.sum().item()), int(math.floor(cap_frac * float(total_cells))))
    core_cap_cells = max(int(cur_core_thw.sum().item()), int(math.floor(cap_frac * float(total_cells))))

    reached = cur_core_thw.clone()
    cap_hit = False

    # 1. Geodesic wavefront admission of leak cells under support budget
    target_union = cur_core_thw | leak_mask_thw.to(device=device)
    if bool((target_union & (~reached)).any().item()):
        max_iters = t_len + h_lat + w_lat
        for _ in range(max_iters):
            dil_f = F.max_pool3d(
                reached.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat),
                kernel_size=3,
                stride=1,
                padding=1,
            ).view(t_len, h_lat, w_lat) > 0.5
            wave = dil_f & target_union & (~reached)
            if not bool(wave.any().item()):
                # Include any remaining connected leak cells directly if reached via user_roi
                rem = target_union & (~reached)
                if not bool(rem.any().item()):
                    break
                wave = rem
            reached, hit = _admit_wavefront_under_budget(
                reached,
                wave,
                score_thw,
                eff_feather=eff_feather,
                disk_kernel=disk_kernel,
                core_cap_cells=core_cap_cells,
                support_cap_cells=support_cap_cells,
                snap_to_dit_tokens=do_snap,
                patch_h=ph,
                patch_w=pw,
            )
            if hit:
                cap_hit = True
                break

    newly_admitted = reached & (~cur_core_thw)

    # 2. Temporal continuity (1D temporal closing + ±1 frame union on newly admitted cells)
    if t_len >= 2 and not cap_hit and bool(newly_admitted.any().item()):
        r_f = reached.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat)
        t_dil = F.max_pool3d(r_f, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0)) > 0.5
        t_closed = (
            ~(F.max_pool3d((~t_dil).to(dtype=torch.float32), kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0)) > 0.5)
        ).view(t_len, h_lat, w_lat)
        n_dil = F.max_pool3d(
            newly_admitted.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat),
            kernel_size=(3, 1, 1),
            stride=1,
            padding=(1, 0, 0),
        ).view(t_len, h_lat, w_lat) > 0.5
        temp_add = (t_closed | n_dil) & (~reached)
        if bool(temp_add.any().item()):
            reached, hit = _admit_wavefront_under_budget(
                reached,
                temp_add,
                score_thw,
                eff_feather=eff_feather,
                disk_kernel=disk_kernel,
                core_cap_cells=core_cap_cells,
                support_cap_cells=support_cap_cells,
                snap_to_dit_tokens=do_snap,
                patch_h=ph,
                patch_w=pw,
            )
            if hit:
                cap_hit = True

    # 3. Static harmonization margin (`margin_cells + harmonization_margin_cells` hops around newly expanded leak zone)
    if eff_margin > 0 and not cap_hit and bool((reached & (~cur_core_thw)).any().item()):
        frontier = reached & (~cur_core_thw)
        for _ in range(eff_margin):
            f_2d = frontier.to(dtype=torch.float32).unsqueeze(1)
            m_dil = F.max_pool2d(f_2d, kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
            active_t = frontier.any(dim=(1, 2)).view(t_len, 1, 1)
            m_add = m_dil & active_t & (~reached)
            if not bool(m_add.any().item()):
                break
            proposed = reached | m_add
            if (
                int(proposed.sum().item()) <= core_cap_cells
                and int(
                    _effective_support_bool_thw(
                        proposed, eff_feather, disk_kernel, snap_to_dit_tokens=do_snap, patch_h=ph, patch_w=pw
                    ).sum().item()
                )
                <= support_cap_cells
            ):
                reached = proposed
                frontier = frontier | m_add
            else:
                reached, hit = _admit_wavefront_under_budget(
                    reached,
                    m_add,
                    score_thw,
                    eff_feather=eff_feather,
                    disk_kernel=disk_kernel,
                    core_cap_cells=core_cap_cells,
                    support_cap_cells=support_cap_cells,
                    snap_to_dit_tokens=do_snap,
                    patch_h=ph,
                    patch_w=pw,
                )
                break

    if do_snap:
        reached = snap_mask_to_dit_tokens_thw(reached, patch_h=ph, patch_w=pw)

    core_new_5d = reached.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat).contiguous()
    alpha_new_5d = compute_feathered_roi_mask_5d(core_new_5d, eff_feather)
    added_cells = int((reached & (~cur_core_thw)).sum().item())
    return core_new_5d, alpha_new_5d, {
        "rewind_added_cells": added_cells,
        "core_fraction": round(float((core_new_5d > 0.0).float().mean().item()), 6),
        "active_support_fraction": round(float((alpha_new_5d > 0.0).float().mean().item()), 6),
        "max_alpha_grad": compute_alpha_max_grad(alpha_new_5d),
        "partial_dit_token_count": count_partial_dit_tokens_thw(alpha_new_5d[0, 0], patch_h=ph, patch_w=pw),
    }


def build_scouted_seam_free_alpha_5d(
    user_roi_5d: torch.Tensor,
    dv_fork_5d: torch.Tensor,
    *,
    v_base_5d: Optional[torch.Tensor] = None,
    x0_hat_base_5d: Optional[torch.Tensor] = None,
    base_motion_mask_thw: Optional[torch.Tensor] = None,
    scout_sensitivity: float = DEFAULT_SCOUT_SENSITIVITY,
    margin_cells: int = DEFAULT_SCOUT_MARGIN_CELLS,
    feather_cells: float = DEFAULT_FEATHER_CELLS,
    max_envelope_fraction: float = DEFAULT_MAX_ENVELOPE_FRACTION,
    snap_to_dit_tokens: Optional[bool] = None,
    patch_size: Tuple[int, int] = (2, 2),
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """First-Principles Pre-Divergence Step-`fork_step` Velocity Scout + ROI-Connected 3D Geodesic Envelope.

    Executed ONCE at `k = fork_step` (when `x_var == x_base` identically, ZERO stale-state mismatch),
    and SEALED before `k = fork_step + 1` (zero late mid-trajectory cell admissions):

      1. Measures prompt-induced velocity divergence `Δv_fork = ||v_var - v_base||_2` across channels
         with zero-preserving 3x3 spatial denoising and background-floor subtraction.
      2. Incorporates localized foreground temporal motion energy from `x0_hat_base` / `v_base` across
         all `T_lat` frames so flapping limbs/props across time stay enclosed.
      3. Runs 3D `(t, y, x)` 26-connected geodesic reconstruction anchored strictly to `user_roi_5d`,
         capturing connected appendages (hats, staffs, flippers, aura) while REJECTING disconnected
         far-field background hallucinations (sky/mountain shifts).
      4. Applies temporal continuity (1D temporal closing + ±1 frame union on active user frames)
         + spatial safety margin (`margin_cells`) strictly capped by `max_envelope_fraction`.
      5. When `feather_cells == 0.0` (default `auto_clean` / `auto_fast`), snaps the sealed binary
         core cleanly onto the `2x2` DiT token grid (`partial_dit_token_count == 0`); when
         `feather_cells > 0.0`, computes a smooth `C¹` raised-cosine EDT alpha field `α(t, y, x) ∈ [0, 1]`.

    Returns `(sealed_core_5d, sealed_alpha_5d, scout_telemetry)`.
    """
    device = user_roi_5d.device
    user_roi_thw = user_roi_5d[0, 0] > 0.0  # [T, H, W]
    t_len, h_lat, w_lat = int(user_roi_thw.shape[0]), int(user_roi_thw.shape[1]), int(user_roi_thw.shape[2])
    total_cells = max(1, t_len * h_lat * w_lat)
    eff_feather = max(0.0, float(feather_cells))
    eff_margin = max(0, int(margin_cells))
    cap_frac = max(0.0, min(1.0, float(max_envelope_fraction)))
    sens = max(0.0, min(1.0, float(scout_sensitivity)))
    ph, pw = max(1, int(patch_size[0])), max(1, int(patch_size[1]))
    do_snap = (eff_feather == 0.0) if snap_to_dit_tokens is None else (bool(snap_to_dit_tokens) and eff_feather == 0.0)

    if not bool(user_roi_thw.any().item()) or h_lat == 0 or w_lat == 0:
        core_empty = user_roi_5d.to(dtype=torch.float32).clone()
        return core_empty, core_empty.clone(), {
            "scout_added_cells": 0,
            "scout_rejected_disconnected_cells": 0,
            "scout_cap_trimmed_cells": 0,
            "core_fraction": 0.0,
            "feather_fraction": 0.0,
            "active_support_fraction": 0.0,
            "max_alpha_grad": 0.0,
            "partial_dit_token_count": 0,
        }

    disk_kernel = _make_euclidean_disk_kernel(eff_feather, device)

    # 1. Spatially smoothed divergence magnitude + background-floor subtraction
    dv_mag = dv_fork_5d.detach().to(device=device, dtype=torch.float32).norm(dim=1).mean(dim=0)  # [T, H, W]
    dv_smooth = _smooth_spatial_3x3_zero_preserving(dv_mag)
    outside_user = ~user_roi_thw
    if bool(outside_user.any().item()):
        bg_floor = float(torch.quantile(dv_smooth[outside_user], 0.50).item())
    else:
        bg_floor = 0.0
    dv_excess = (dv_smooth - bg_floor).clamp(min=0.0)

    # 2. Adaptive threshold (relative to inside-ROI / peak excess divergence)
    max_excess = float(dv_excess.amax().item())
    inside_vals = dv_excess[user_roi_thw]
    p90_in = float(torch.quantile(inside_vals, 0.90).item())
    ref_scale = max(p90_in, 0.25 * max_excess)
    rel_thr = 0.55 - 0.45 * sens  # sens=0 -> 0.55 (tight), sens=0.5 -> 0.325 (balanced), sens=1.0 -> 0.10 (wide)
    thr = max(rel_thr * ref_scale, 1e-5)

    # 3. Optional foreground temporal motion energy boost from x0_hat_base / v_base across T_lat frames
    score_thw = dv_excess
    base_src = x0_hat_base_5d if x0_hat_base_5d is not None else v_base_5d
    if base_src is not None and t_len >= 2 and max_excess > 1e-5:
        b_f = base_src.detach().to(device=device, dtype=torch.float32)
        diff_t = (b_f[:, :, 1:] - b_f[:, :, :-1]).norm(dim=1).mean(dim=0)  # [T-1, H, W]
        mot_thw = torch.empty((t_len, h_lat, w_lat), device=device, dtype=torch.float32)
        mot_thw[0] = diff_t[0]
        mot_thw[-1] = diff_t[-1]
        if t_len > 2:
            mot_thw[1:-1] = 0.5 * (diff_t[:-1] + diff_t[1:])
        mot_thw = _smooth_spatial_3x3_zero_preserving(mot_thw)
        med = mot_thw.reshape(t_len, -1).median(dim=1).values.view(t_len, 1, 1)
        fg_mot = (mot_thw - med).clamp(min=0.0)
        fg_peak = float(fg_mot.amax().item())
        fg_p75 = float(torch.quantile(fg_mot.reshape(-1), 0.75).item())
        if fg_peak > 1e-4 and fg_peak > 2.0 * max(fg_p75, 1e-6):
            fg_p95 = max(float(torch.quantile(fg_mot.reshape(-1), 0.95).item()), 1e-6)
            fg_norm = (fg_mot / fg_p95).clamp(0.0, 2.0)
            score_thw = dv_excess + (0.25 * ref_scale) * fg_norm * (dv_excess >= 0.40 * thr).to(dtype=torch.float32)

    hot_thw = (score_thw >= thr) if max_excess > 1e-5 else torch.zeros_like(user_roi_thw)
    if base_motion_mask_thw is not None:
        bm_thw = base_motion_mask_thw.to(device=device, dtype=torch.bool)
        if bool(bm_thw.any().item()):
            hot_thw = hot_thw | bm_thw
            boost_val = max(float(ref_scale), float(thr), 1.0)
            score_thw = torch.where(bm_thw, torch.maximum(score_thw, torch.full_like(score_thw, boost_val)), score_thw)
    hot_outside = hot_thw & outside_user
    cand_raw = user_roi_thw | hot_thw
    if h_lat >= 3 and w_lat >= 3 and bool(hot_outside.any().item()):
        # Gentle 2D spatial 3x3 morphological opening (erode-1 then dilate-1) snaps 1-cell
        # hairline noise bridges before 3D geodesic reconstruction so distant background specks
        # cannot bridge into the subject component while solid appendages pass through intact.
        cand_thw = _morph_open_3x3_preserving_roi(cand_raw, user_roi_thw)
        if base_motion_mask_thw is not None:
            # base_motion_mask_thw is ALREADY morphologically opened & 3D ROI-connected!
            cand_thw = cand_thw | base_motion_mask_thw.to(device=device, dtype=torch.bool)
    else:
        cand_thw = cand_raw

    # 4. Exact 3D topological connectivity anchored strictly to user_roi_thw (separates connected vs disconnected!)
    full_reached = _geodesic_reconstruct_3d(user_roi_thw, cand_thw) if bool(hot_outside.any().item()) else user_roi_thw.clone()

    scout_rejected_disconnected = hot_outside & (~full_reached)
    rejected_disconnected_cells = int(scout_rejected_disconnected.sum().item())

    # 5. Geodesic growth within `max_envelope_fraction` support budget (never shrinks user_roi!)
    user_support = _effective_support_bool_thw(
        user_roi_thw, eff_feather, disk_kernel, snap_to_dit_tokens=do_snap, patch_h=ph, patch_w=pw
    )
    user_support_cells = int(user_support.sum().item())
    support_cap_cells = max(user_support_cells, int(math.floor(cap_frac * float(total_cells))))
    core_cap_cells = max(int(user_roi_thw.sum().item()), int(math.floor(cap_frac * float(total_cells))))

    def _admit_candidates_under_budget(cur_mask: torch.Tensor, cand_new: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        return _admit_wavefront_under_budget(
            cur_mask,
            cand_new,
            score_thw,
            eff_feather=eff_feather,
            disk_kernel=disk_kernel,
            core_cap_cells=core_cap_cells,
            support_cap_cells=support_cap_cells,
            snap_to_dit_tokens=do_snap,
            patch_h=ph,
            patch_w=pw,
        )

    reached = user_roi_thw.clone()
    cap_hit = False
    if bool((full_reached & outside_user).any().item()):
        max_iters = t_len + h_lat + w_lat
        for _ in range(max_iters):
            dil_f = F.max_pool3d(
                reached.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat),
                kernel_size=3,
                stride=1,
                padding=1,
            ).view(t_len, h_lat, w_lat) > 0.5
            wave = dil_f & full_reached & (~reached)
            if not bool(wave.any().item()):
                break
            reached, hit = _admit_candidates_under_budget(reached, wave)
            if hit:
                cap_hit = True
                break

    cap_trimmed_cells = int((full_reached & (~reached)).sum().item())

    # 6. Temporal continuity (1D temporal closing + ±1 frame union on user-active frames)
    if t_len >= 2 and not cap_hit:
        r_f = reached.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat)
        t_dil = F.max_pool3d(r_f, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0)) > 0.5
        t_closed = (
            ~(F.max_pool3d((~t_dil).to(dtype=torch.float32), kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0)) > 0.5)
        ).view(t_len, h_lat, w_lat)
        user_active_t = user_roi_thw.any(dim=(1, 2)).view(t_len, 1, 1)
        t_union = t_dil.view(t_len, h_lat, w_lat) & user_active_t
        temp_add = (t_closed | t_union) & (~reached)
        if bool(temp_add.any().item()):
            reached, hit = _admit_candidates_under_budget(reached, temp_add)
            if hit:
                cap_hit = True

    # 7. Spatial safety margin (`margin_cells` = `2 * boundary_context_tokens`) hop-by-hop under support budget
    if eff_margin > 0 and not cap_hit:
        for _ in range(eff_margin):
            r_2d = reached.to(dtype=torch.float32).unsqueeze(1)
            m_dil = F.max_pool2d(r_2d, kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
            # Only expand on frames that already have active core cells
            active_t = reached.any(dim=(1, 2)).view(t_len, 1, 1)
            m_add = m_dil & active_t & (~reached)
            if not bool(m_add.any().item()):
                break
            # Only accept whole safety-margin ring if it fits cleanly within support budget
            proposed = reached | m_add
            if (
                int(proposed.sum().item()) <= core_cap_cells
                and int(
                    _effective_support_bool_thw(
                        proposed, eff_feather, disk_kernel, snap_to_dit_tokens=do_snap, patch_h=ph, patch_w=pw
                    ).sum().item()
                )
                <= support_cap_cells
            ):
                reached = proposed
            else:
                break

    # 8. Seal core (exact `2x2` DiT token-grid snap when zero-feather, else `C¹` raised-cosine EDT alpha)
    if do_snap:
        reached = snap_mask_to_dit_tokens_thw(reached, patch_h=ph, patch_w=pw)

    core_5d = reached.to(dtype=torch.float32).view(1, 1, t_len, h_lat, w_lat).contiguous()
    alpha_5d = compute_feathered_roi_mask_5d(core_5d, eff_feather)

    core_frac = float((core_5d > 0.0).to(dtype=torch.float32).mean().item())
    active_supp_frac = float((alpha_5d > 0.0).to(dtype=torch.float32).mean().item())
    feather_frac = float(((alpha_5d > 0.0) & (core_5d == 0.0)).to(dtype=torch.float32).mean().item())
    added_cells = int((reached & outside_user).sum().item())

    return core_5d, alpha_5d, {
        "scout_added_cells": added_cells,
        "scout_rejected_disconnected_cells": rejected_disconnected_cells,
        "scout_cap_trimmed_cells": cap_trimmed_cells,
        "core_fraction": round(core_frac, 6),
        "feather_fraction": round(feather_frac, 6),
        "active_support_fraction": round(active_supp_frac, 6),
        "max_alpha_grad": compute_alpha_max_grad(alpha_5d),
        "partial_dit_token_count": count_partial_dit_tokens_thw(alpha_5d[0, 0], patch_h=ph, patch_w=pw),
    }


def elastic_auto_grow_step(
    m_core_5d: torch.Tensor,
    dv_vid_5d: torch.Tensor,
    *,
    edge_threshold: float = 0.30,
    max_active_frac: float = 0.45,
) -> Tuple[torch.Tensor, int, torch.Tensor]:
    """[DEPRECATED] Legacy mid-trajectory Edge-Pressure Elastic Auto-Grow helper.

    Superseded by First-Principles Pre-Divergence Step-`fork_step` Velocity Scout + `C¹` Raised-Cosine
    EDT Velocity Blending (`build_scouted_seam_free_alpha_5d`, `seam_mode='smart_scout_feather'`).
    Mid-trajectory mask growth is no longer executed inside `sample_batch` (zero late cold-cell
    admissions). Retained strictly for backward import compatibility.
    """
    active = m_core_5d[0, 0] > 0.0  # [T, H, W]
    t_len, h_lat, w_lat = int(active.shape[0]), int(active.shape[1]), int(active.shape[2])
    total_cells = max(1, t_len * h_lat * w_lat)
    cur_active = int(active.sum().item())
    max_cells = int(math.floor(max(0.0, min(1.0, float(max_active_frac))) * float(total_cells)))
    empty_added = torch.zeros_like(active)
    if cur_active == 0 or cur_active >= max_cells or h_lat == 0 or w_lat == 0:
        return m_core_5d, 0, empty_added

    dv_norm = dv_vid_5d.detach().to(device=m_core_5d.device, dtype=torch.float32).norm(dim=1).mean(dim=0)  # [T, H, W]
    inactive_f = (~active).float().unsqueeze(1)  # [T, 1, H, W]
    has_inactive_nbr = F.max_pool2d(inactive_f, kernel_size=3, stride=1, padding=1).squeeze(1) > 0.0
    inner_rim = active & has_inactive_nbr

    cand_all = torch.zeros_like(active)
    score_all = torch.zeros((t_len, h_lat, w_lat), device=m_core_5d.device, dtype=torch.float32)
    thr_ratio = max(0.0, float(edge_threshold))

    for ti in range(t_len):
        act_t = active[ti]
        if not bool(act_t.any().item()):
            continue
        vals_in = dv_norm[ti][act_t]
        p90_in = float(torch.quantile(vals_in, 0.90).item())
        thr = thr_ratio * max(p90_in, 1e-4)
        hot_rim_t = inner_rim[ti] & (dv_norm[ti] >= thr)
        if not bool(hot_rim_t.any().item()):
            continue
        hot_scores = torch.where(hot_rim_t, dv_norm[ti], torch.zeros_like(dv_norm[ti]))
        dilated_scores = F.max_pool2d(hot_scores.view(1, 1, h_lat, w_lat), kernel_size=3, stride=1, padding=1).view(h_lat, w_lat)
        dilated_mask = F.max_pool2d(hot_rim_t.float().view(1, 1, h_lat, w_lat), kernel_size=3, stride=1, padding=1).view(h_lat, w_lat) > 0.0
        cand_t = dilated_mask & (~act_t)
        cand_all[ti] = cand_t
        score_all[ti] = torch.where(cand_t, dilated_scores, torch.zeros_like(dilated_scores))

    n_cand = int(cand_all.sum().item())
    room = max(0, max_cells - cur_active)
    if n_cand == 0 or room == 0:
        return m_core_5d, 0, empty_added

    if n_cand <= room:
        newly_added = cand_all
    else:
        cand_flat_idx = torch.nonzero(cand_all.reshape(-1), as_tuple=False).reshape(-1)
        cand_scores = score_all.reshape(-1).index_select(0, cand_flat_idx)
        _, top_local = torch.topk(cand_scores, k=room, sorted=False)
        chosen_flat = cand_flat_idx.index_select(0, top_local)
        newly_added = torch.zeros_like(active).reshape(-1)
        newly_added[chosen_flat] = True
        newly_added = newly_added.reshape(t_len, h_lat, w_lat)

    n_added = int(newly_added.sum().item())
    if n_added == 0:
        return m_core_5d, 0, empty_added

    m_new = m_core_5d.clone()
    m_new[0, 0][newly_added] = 1.0
    return m_new, n_added, newly_added


def _generate_deterministic_noise(latent_samples: Any, seed: int) -> Any:
    """Generate deterministic Gaussian noise matching Tensor or NestedTensor AV latent shapes."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    if _is_nested_container(latent_samples):
        parts = [
            torch.randn(tuple(p.shape), generator=gen, dtype=torch.float32, device="cpu").to(dtype=p.dtype)
            for p in latent_samples.unbind()
        ]
        return _rebuild_nested(latent_samples, parts)
    return torch.randn(
        tuple(latent_samples.shape), generator=gen, dtype=torch.float32, device="cpu"
    ).to(dtype=latent_samples.dtype)


def _lcm_ancestral_step_noise(latent_samples: Any, seed: int, step_idx: int, device: torch.device) -> Any:
    """Strictly deterministic per-step `lcm_ancestral` noise keyed by `(seed, step_idx)` via a fresh Generator."""
    step_seed = (int(seed) + 1000003 * (int(step_idx) + 1)) & 0xFFFFFFFFFFFFFFFF
    return _latent_to_device_dtype(
        _generate_deterministic_noise(latent_samples, seed=step_seed),
        device,
        torch.float32,
    )


def parse_auto_mask_box(box_spec: str, h_lat: int, w_lat: int) -> torch.Tensor:
    """Parse normalized `'x0,y0,x1,y1'` box string into a 2D `[H_lat, W_lat]` float32 mask."""
    parts = [tok.strip() for tok in str(box_spec or DEFAULT_AUTO_MASK_BOX).replace(";", ",").split(",") if tok.strip()]
    if len(parts) != 4:
        raise ValueError(f"auto_mask_box must have 4 comma-separated floats 'x0,y0,x1,y1', got {box_spec!r}")
    x0, y0, x1, y1 = [float(p) for p in parts]
    x0 = max(0.0, min(1.0, x0))
    y0 = max(0.0, min(1.0, y0))
    x1 = max(x0, min(1.0, x1))
    y1 = max(y0, min(1.0, y1))
    mask = torch.zeros((int(h_lat), int(w_lat)), dtype=torch.float32)
    ix0 = max(0, min(int(w_lat) - 1, int(math.floor(x0 * w_lat))))
    ix1 = max(ix0 + 1, min(int(w_lat), int(math.ceil(x1 * w_lat))))
    iy0 = max(0, min(int(h_lat) - 1, int(math.floor(y0 * h_lat))))
    iy1 = max(iy0 + 1, min(int(h_lat), int(math.ceil(y1 * h_lat))))
    if x1 > x0 and y1 > y0:
        mask[iy0:iy1, ix0:ix1] = 1.0
    return mask


# =============================================================================
# 2. MiniMax-H3 Math Helpers (RoPE, AdaLN, Patchify, Spark-25% SDPA)
# =============================================================================

def _time_shift_sigma(sigma: torch.Tensor, from_shift: float, to_shift: float) -> torch.Tensor:
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def _pad_to_patch_size(video_x: torch.Tensor, patch_size: Tuple[int, int, int]) -> torch.Tensor:
    pt, ph, pw = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])
    t, h, w = int(video_x.shape[2]), int(video_x.shape[3]), int(video_x.shape[4])
    pad_t = (pt - (t % pt)) % pt
    pad_h = (ph - (h % ph)) % ph
    pad_w = (pw - (w % pw)) % pw
    if pad_t == 0 and pad_h == 0 and pad_w == 0:
        return video_x
    return F.pad(video_x, (0, pad_w, 0, pad_h, 0, pad_t), mode="replicate")


def _unpatchify_video(
    rows: torch.Tensor,
    t: int,
    h: int,
    w: int,
    c: int = 24,
    patch_size: Tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    pt, ph, pw = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def _unpack_audio(rows: torch.Tensor, ch: int = 2) -> torch.Tensor:
    t = int(rows.shape[0]) // int(ch)
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _rope_rotation_table(angles: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    half = int(angles.shape[-1]) // 2
    ang = angles[:, :half]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, int(angles.shape[0]), 1, half, 2, 2)
    return table.to(dtype)


def _apply_rope_split_half_eager(x: torch.Tensor, freqs_cis: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """Pure-PyTorch mirror of `comfy_kitchen.apply_rope_split_half1` for partial rotary dims."""
    if rot_dim <= 0 or rot_dim > int(x.shape[-1]):
        rot_dim = int(x.shape[-1])
    x_rot = x[..., :rot_dim]
    t = x_rot.to(freqs_cis.dtype) if torch.promote_types(x_rot.dtype, freqs_cis.dtype) != freqs_cis.dtype else x_rot
    diag = freqs_cis.diagonal(dim1=-2, dim2=-1).movedim(-1, -2)
    out = t.unflatten(-1, (2, -1)) * diag
    half = rot_dim // 2
    out[..., 0, :].addcmul_(t[..., half:], freqs_cis[..., 0, 1])
    out[..., 1, :].addcmul_(t[..., :half], freqs_cis[..., 1, 0])
    rotated = out.reshape(x_rot.shape).type_as(x)
    if rot_dim < int(x.shape[-1]):
        return torch.cat((rotated, x[..., rot_dim:]), dim=-1)
    return rotated


def _apply_qk_norm_and_rope(
    attn_mod: nn.Module,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    rope_freqs: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply exact MiniMax-H3 per-head `q_norm`/`k_norm` + split-half RoPE -> `[1, H, S, D_h]`."""
    heads = int(attn_mod.heads)
    head_dim = int(attn_mod.head_dim)
    s = int(q_flat.shape[0])

    if rope_freqs is not None and hasattr(attn_mod, "q_norm") and hasattr(attn_mod.q_norm, "weight") and attn_mod.q_norm.weight is not None:
        q = q_flat.reshape(1, s, heads, head_dim)
        k = k_flat.reshape(1, s, heads, head_dim)
        eps = float(getattr(attn_mod.q_norm, "eps", 1e-5))
        rot_dim = int(rope_freqs.shape[-3]) * 2
        qw = attn_mod.q_norm.weight
        kw = attn_mod.k_norm.weight
        try:
            import comfy.model_management as comfy_mm  # type: ignore
            import comfy.quant_ops as comfy_qops  # type: ignore

            qw_c = comfy_mm.cast_to(qw, device=q.device)
            kw_c = comfy_mm.cast_to(kw, device=k.device)
            q_out, k_out = comfy_qops.ck.rms_rope_split_half(
                q, k, rope_freqs, qw_c, kw_c, epsilon=eps, rot_dim=rot_dim
            )
            return q_out[0].transpose(0, 1).unsqueeze(0).contiguous(), k_out[0].transpose(0, 1).unsqueeze(0).contiguous()
        except Exception:
            qw_c = qw.to(device=q.device, dtype=q.dtype)
            kw_c = kw.to(device=k.device, dtype=k.dtype)
            q_n = F.rms_norm(q, (head_dim,), weight=qw_c, eps=eps)
            k_n = F.rms_norm(k, (head_dim,), weight=kw_c, eps=eps)
            q_r = _apply_rope_split_half_eager(q_n, rope_freqs, rot_dim)
            k_r = _apply_rope_split_half_eager(k_n, rope_freqs, rot_dim)
            return q_r[0].transpose(0, 1).unsqueeze(0).contiguous(), k_r[0].transpose(0, 1).unsqueeze(0).contiguous()

    q_3d = q_flat.reshape(s, heads, head_dim)
    k_3d = k_flat.reshape(s, heads, head_dim)
    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
        q_3d = attn_mod.q_norm(q_3d)
    if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
        k_3d = attn_mod.k_norm(k_3d)
    if rope_freqs is not None:
        rot_dim = int(rope_freqs.shape[-3]) * 2
        q_3d = _apply_rope_split_half_eager(q_3d.unsqueeze(0), rope_freqs, rot_dim)[0]
        k_3d = _apply_rope_split_half_eager(k_3d.unsqueeze(0), rope_freqs, rot_dim)[0]
    return q_3d.transpose(0, 1).unsqueeze(0).contiguous(), k_3d.transpose(0, 1).unsqueeze(0).contiguous()


def _mod_row(vecs: torch.Tensor, row: Any, dtype: torch.dtype) -> torch.Tensor:
    return vecs[row].to(dtype)


def _mod_scale_shift(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, segments: Sequence[Tuple[int, int, Any]]) -> torch.Tensor:
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, segments: Sequence[Tuple[int, int, Any]]) -> torch.Tensor:
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


def _build_per_token_mod_indices(
    seq_len: int,
    segments: Sequence[Tuple[int, int, Any]],
    device: torch.device,
) -> torch.Tensor:
    """Materialize `[seq_len]` LongTensor of AdaLN mod-row indices for fast active-token gather."""
    idx = torch.zeros((int(seq_len),), dtype=torch.long, device=device)
    for a, b, row in segments:
        if torch.is_tensor(row):
            idx[a:b] = row.to(device=device, dtype=torch.long)
        else:
            idx[a:b] = int(row)
    return idx


def _spark25_asymmetric_sdpa(
    q: torch.Tensor,
    k_bg: torch.Tensor,
    v_bg: torch.Tensor,
    k_act: torch.Tensor,
    v_act: torch.Tensor,
    *,
    keep_frac: float = SPARK_KEEP_FRAC,
    block_size: int = SPARK_BLOCK_SIZE,
) -> torch.Tensor:
    """Optional Spark-25% coarse-pooled top-K KV block selection for asymmetric Sparse-Query SDPA."""
    s_bg = int(k_bg.shape[2])
    n_blocks = s_bg // int(block_size)
    if n_blocks < 4:
        return F.scaled_dot_product_attention(q, torch.cat([k_bg, k_act], dim=2), torch.cat([v_bg, v_act], dim=2))
    _, h, _, d = q.shape
    s_blk = n_blocks * int(block_size)
    q_mean = q.mean(dim=2, keepdim=True)  # [1, H, 1, D]
    k_blk = k_bg[:, :, :s_blk, :].reshape(1, h, n_blocks, int(block_size), d).mean(dim=3)
    scores = torch.matmul(q_mean, k_blk.transpose(-1, -2)).squeeze(2)  # [1, H, NB]
    k_keep = max(1, int(round(n_blocks * float(keep_frac))))
    _, top_blks = torch.topk(scores.mean(dim=1).squeeze(0), k=k_keep, dim=0, sorted=False)
    top_blks, _ = torch.sort(top_blks)
    offsets = torch.arange(int(block_size), device=q.device, dtype=torch.long)
    sel_idx = (top_blks.unsqueeze(1) * int(block_size) + offsets.unsqueeze(0)).reshape(-1)
    if s_blk < s_bg:
        sel_idx = torch.cat([sel_idx, torch.arange(s_blk, s_bg, device=q.device, dtype=torch.long)], dim=0)
    k_sel = torch.cat([k_bg.index_select(2, sel_idx), k_act], dim=2)
    v_sel = torch.cat([v_bg.index_select(2, sel_idx), v_act], dim=2)
    return F.scaled_dot_product_attention(q, k_sel, v_sel)


def _run_native_sdpa(
    attn_mod: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    transformer_options: Dict[str, Any],
) -> torch.Tensor:
    """Run ComfyUI `optimized_attention` when on a real ComfyUI `Attention`, else PyTorch SDPA."""
    comfy_attn = getattr(attn_mod, "comfy_attention", None)
    if comfy_attn is not None:
        try:
            from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention  # type: ignore

            out = optimized_attention(
                AttentionTensorContainer(q),
                AttentionTensorContainer(k),
                AttentionTensorContainer(v),
                int(attn_mod.heads),
                preferred_attention=comfy_attn,
                mask=None,
                skip_reshape=True,
                transformer_options=transformer_options,
            )
            return out.squeeze(0)
        except Exception:
            pass
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(int(q.shape[2]), int(attn_mod.heads) * int(attn_mod.head_dim))


# =============================================================================
# 3. 1-Block `AlphaV03CrystalLinear` `w_i8` Reuse Guard (Design B, T329)
# =============================================================================

class _LockstepBlockWeightReuseGuard:
    """Enables 1-block `w_i8` reuse on `AlphaV03CrystalLinear` linears inside ONE DiT block,
    harvests exact reuse hit counts, and unconditionally frees cached `w_i8` on `__exit__`."""

    def __init__(self, block: nn.Module, enabled: bool) -> None:
        self.enabled: bool = bool(enabled)
        self._targets: List[Any] = []
        self._hits_before: List[int] = []
        self.reuse_hits_delta: int = 0
        if self.enabled:
            for mod in block.modules():
                if hasattr(mod, "set_lockstep_w_i8_reuse") and hasattr(mod, "clear_lockstep_w_i8_cache"):
                    self._targets.append(mod)

    def __enter__(self) -> "_LockstepBlockWeightReuseGuard":
        self._hits_before = []
        for mod in self._targets:
            self._hits_before.append(int(getattr(mod, "_lockstep_w_i8_reuse_hits", 0)))
            mod.set_lockstep_w_i8_reuse(True)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        total_delta = 0
        for mod, before in zip(self._targets, self._hits_before):
            after = int(getattr(mod, "_lockstep_w_i8_reuse_hits", 0))
            total_delta += max(0, after - before)
            try:
                mod.set_lockstep_w_i8_reuse(False)
                mod.clear_lockstep_w_i8_cache()
            except Exception:
                pass
        self.reuse_hits_delta = total_delta


# =============================================================================
# 4. Core Lockstep 1-Block H3 DiT Engine (Real `blocks[i]` Hooks + `try/finally`)
# =============================================================================

class H3LockstepBlockEngine:
    """Hooks real MiniMax-H3 `diffusion_model.blocks[i]` (`attn` + `mlp`) for Lockstep 1-Block
    Base + `K` Sparse-ROI Multi-Variation execution with guaranteed `try / finally` restoration."""

    def __init__(
        self,
        dm: nn.Module,
        *,
        dense_fallback_threshold: float = DEFAULT_DENSE_FALLBACK_THRESHOLD,
        reuse_lambda16_w_i8: bool = True,
        use_spark_kv_compress: bool = False,
    ) -> None:
        self.dm = dm
        self.dense_fallback_threshold = float(dense_fallback_threshold)
        self.reuse_lambda16_w_i8 = bool(reuse_lambda16_w_i8)
        self.use_spark_kv_compress = bool(use_spark_kv_compress)
        self.telemetry: Dict[str, Any] = {
            "ffn_packed_calls": 0,
            "ffn_packed_tokens_saved": 0,
            "sparse_roi_calls": 0,
            "dense_variation_calls": 0,
            "w_i8_reuses": 0,
            "max_live_kv_blocks": 0,
            "live_kv_blocks": 0,
            "kv_blocks_freed": 0,
            "blocks_restored": True,
        }

    def run_blocks_lockstep(
        self,
        *,
        h_base: torch.Tensor,
        h_vars: List[torch.Tensor],
        t_emb: torch.Tensor,
        mod_segments_base: Sequence[Tuple[int, int, Any]],
        mod_segments_vars: Sequence[Sequence[Tuple[int, int, Any]]],
        layout_base: Any,
        layouts_vars: Sequence[Any],
        rope_freqs_base: Optional[torch.Tensor],
        rope_freqs_vars: Sequence[Optional[torch.Tensor]],
        rope_freqs_act_vars: Sequence[Optional[torch.Tensor]],
        act_indices_vars: Sequence[torch.Tensor],
        bg_indices_base_vars: Sequence[torch.Tensor],
        text_len_base: int,
        text_lens_vars: Sequence[int],
        dense_fallback: bool,
        transformer_options: Dict[str, Any],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run all `dm.blocks[0..N-1]` lockstep with 1-block transient `(K_base, V_base)` & `w_i8` reuse."""
        blocks = self.dm.blocks
        device = h_base.device
        n_vars = len(h_vars)
        if n_vars == 0:
            return h_base, []

        # Precompute per-token AdaLN mod-row indices for active tokens of each variation
        mod_idx_act_vars: List[torch.Tensor] = []
        for v_i in range(n_vars):
            full_mod = _build_per_token_mod_indices(int(h_vars[v_i].shape[0]), mod_segments_vars[v_i], device)
            mod_idx_act_vars.append(full_mod.index_select(0, act_indices_vars[v_i]))
        act_lengths = [int(a.numel()) for a in act_indices_vars]

        # Optional ComfyUI model_prefetch support (streams 1 block at a time on --lowvram!)
        prefetch_mod = None
        prefetch_queue = None
        try:
            import comfy.model_prefetch as _mp  # type: ignore

            prefetch_mod = _mp
            prefetch_queue = _mp.make_prefetch_queue(list(blocks), device, transformer_options)
        except Exception:
            prefetch_mod = None
            prefetch_queue = None

        # Save original bound forwards on EVERY block so `finally:` guarantees 100% clean restoration
        saved_forwards: List[Tuple[nn.Module, Any, Any, Any]] = []
        kv_cache: Dict[str, Any] = {}
        mode_state: Dict[str, Any] = {"mode": "idle"}

        for bi, blk in enumerate(blocks):
            orig_blk_fwd = blk.forward
            orig_attn_fwd = blk.attn.forward
            orig_mlp_fwd = blk.mlp.forward
            saved_forwards.append((blk, orig_blk_fwd, orig_attn_fwd, orig_mlp_fwd))

            def _make_attn_wrapper(
                _blk_idx: int,
                _attn: nn.Module,
                _orig_attn: Callable[..., torch.Tensor],
            ) -> Callable[..., torch.Tensor]:
                def _lockstep_attn_forward(
                    x_in: Any,
                    rope_freqs: Any = None,
                    transformer_options: Dict[str, Any] = {},
                ) -> Any:
                    cur_mode = mode_state["mode"]
                    if cur_mode == "record_base":
                        s_len = int(x_in.shape[0])
                        inner = int(_attn.heads) * int(_attn.head_dim)
                        q_f, k_f, v_f = _attn.qkv_proj(x_in).split(inner, dim=-1)
                        v_4d = v_f.reshape(s_len, int(_attn.heads), int(_attn.head_dim)).transpose(0, 1).unsqueeze(0).contiguous()
                        q_4d, k_4d = _apply_qk_norm_and_rope(_attn, q_f, k_f, rope_freqs)
                        kv_cache["k_base"] = k_4d
                        kv_cache["v_base"] = v_4d
                        self.telemetry["live_kv_blocks"] = 1
                        self.telemetry["max_live_kv_blocks"] = max(int(self.telemetry["max_live_kv_blocks"]), 1)
                        attn_out = _run_native_sdpa(_attn, q_4d, k_4d, v_4d, transformer_options)
                        return _attn.out_proj(attn_out)

                    if cur_mode == "sparse_roi_variation":
                        # x_in is packed `[sum_v N_act_v, D]`; run ONE fused qkv_proj -> per-var isolated SDPA -> ONE fused out_proj!
                        k_base = kv_cache["k_base"]
                        v_base = kv_cache["v_base"]
                        inner = int(_attn.heads) * int(_attn.head_dim)
                        qkv_pack = _attn.qkv_proj(x_in)
                        q_p, k_p, v_p = qkv_pack.split(inner, dim=-1)
                        q_splits = torch.split(q_p, act_lengths, dim=0)
                        k_splits = torch.split(k_p, act_lengths, dim=0)
                        v_splits = torch.split(v_p, act_lengths, dim=0)

                        attn_outs: List[torch.Tensor] = []
                        for v_idx in range(n_vars):
                            n_act = act_lengths[v_idx]
                            if n_act == 0:
                                attn_outs.append(torch.empty((0, inner), device=x_in.device, dtype=x_in.dtype))
                                continue
                            q_v, k_v = _apply_qk_norm_and_rope(
                                _attn, q_splits[v_idx], k_splits[v_idx], rope_freqs_act_vars[v_idx]
                            )
                            v_v = (
                                v_splits[v_idx]
                                .reshape(n_act, int(_attn.heads), int(_attn.head_dim))
                                .transpose(0, 1)
                                .unsqueeze(0)
                                .contiguous()
                            )
                            bg_idx = bg_indices_base_vars[v_idx]
                            k_bg = k_base.index_select(2, bg_idx)
                            v_bg = v_base.index_select(2, bg_idx)
                            if self.use_spark_kv_compress:
                                a_v = _spark25_asymmetric_sdpa(q_v, k_bg, v_bg, k_v, v_v)
                                a_v = a_v.transpose(1, 2).reshape(n_act, inner)
                            else:
                                k_full = torch.cat([k_bg, k_v], dim=2)
                                v_full = torch.cat([v_bg, v_v], dim=2)
                                a_v = F.scaled_dot_product_attention(q_v, k_full, v_full)
                                a_v = a_v.transpose(1, 2).reshape(n_act, inner)
                                del k_full, v_full
                            del q_v, k_v, v_v, k_bg, v_bg
                            self.telemetry["sparse_roi_calls"] = int(self.telemetry["sparse_roi_calls"]) + 1
                            attn_outs.append(a_v)

                        attn_pack = torch.cat(attn_outs, dim=0)
                        del qkv_pack, q_p, k_p, v_p, q_splits, k_splits, v_splits, attn_outs
                        return _attn.out_proj(attn_pack)

                    return _orig_attn(x_in, rope_freqs=rope_freqs, transformer_options=transformer_options)

                return _lockstep_attn_forward

            def _make_mlp_wrapper(
                _orig_mlp: Callable[..., torch.Tensor],
            ) -> Callable[..., torch.Tensor]:
                def _lockstep_mlp_forward(x_in: torch.Tensor) -> torch.Tensor:
                    cur_mode = mode_state["mode"]
                    if cur_mode == "packed_ffn":
                        n_rows = int(x_in.shape[0])
                        if n_rows == 0:
                            return x_in.clone()
                        if n_rows <= MLP_CHUNK_TOKENS:
                            y_p = _orig_mlp(x_in)
                        else:
                            y_p = torch.empty_like(x_in)
                            for s0 in range(0, n_rows, MLP_CHUNK_TOKENS):
                                s1 = min(n_rows, s0 + MLP_CHUNK_TOKENS)
                                y_p[s0:s1] = _orig_mlp(x_in[s0:s1])
                        self.telemetry["ffn_packed_calls"] = int(self.telemetry["ffn_packed_calls"]) + n_vars
                        saved = sum(max(0, int(h_vars[vi].shape[0]) - act_lengths[vi]) for vi in range(n_vars))
                        self.telemetry["ffn_packed_tokens_saved"] = int(self.telemetry["ffn_packed_tokens_saved"]) + saved
                        return y_p
                    return _orig_mlp(x_in)

                return _lockstep_mlp_forward

            blk.attn.forward = _make_attn_wrapper(bi, blk.attn, orig_attn_fwd)  # type: ignore[method-assign]
            blk.mlp.forward = _make_mlp_wrapper(orig_mlp_fwd)  # type: ignore[method-assign]

        self.telemetry["blocks_restored"] = False
        try:
            for bi, blk in enumerate(blocks):
                if prefetch_mod is not None and prefetch_queue is not None:
                    prefetch_mod.prefetch_queue_pop(prefetch_queue, device, blk, malloc_scope="block")
                transformer_options["block_index"] = bi
                transformer_options["minimax_h3_layout"] = layout_base

                with _LockstepBlockWeightReuseGuard(blk, enabled=self.reuse_lambda16_w_i8) as w_guard:
                    try:
                        # ---------------------------------------------------------
                        # 1. Base Pass (k=0): full frame, records 1-block (K, V)
                        # ---------------------------------------------------------
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)

                        mode_state["mode"] = "record_base"
                        h1_base = _mod_scale_shift(blk.norm1(h_base), shift_msa, scale_msa, mod_segments_base)
                        attn_base = blk.attn(h1_base, rope_freqs=rope_freqs_base, transformer_options=transformer_options)
                        del h1_base
                        h_base = _mod_gate(h_base, gate_msa, attn_base, mod_segments_base)
                        del attn_base

                        h2_base = _mod_scale_shift(blk.norm2(h_base), shift_mlp, scale_mlp, mod_segments_base)
                        if int(h2_base.shape[0]) <= MLP_CHUNK_TOKENS:
                            mlp_base = blk.mlp(h2_base)
                            h_base = _mod_gate(h_base, gate_mlp, mlp_base, mod_segments_base)
                            del mlp_base, h2_base
                        else:
                            for hs in h2_base.tensor_split(2):
                                hs.copy_(blk.mlp(hs))
                            h_base = _mod_gate(h_base, gate_mlp, h2_base, mod_segments_base)
                            del h2_base

                        # ---------------------------------------------------------
                        # 2. Variations (v=1..K) on the SAME block `bi`
                        # ---------------------------------------------------------
                        if dense_fallback:
                            mode_state["mode"] = "dense_variation"
                            for v_i in range(n_vars):
                                transformer_options["minimax_h3_layout"] = layouts_vars[v_i]
                                hv = h_vars[v_i]
                                h1_v = _mod_scale_shift(blk.norm1(hv), shift_msa, scale_msa, mod_segments_vars[v_i])
                                a_v = blk.attn(h1_v, rope_freqs=rope_freqs_vars[v_i], transformer_options=transformer_options)
                                del h1_v
                                hv = _mod_gate(hv, gate_msa, a_v, mod_segments_vars[v_i])
                                del a_v
                                h2_v = _mod_scale_shift(blk.norm2(hv), shift_mlp, scale_mlp, mod_segments_vars[v_i])
                                if int(h2_v.shape[0]) <= MLP_CHUNK_TOKENS:
                                    m_v = blk.mlp(h2_v)
                                    hv = _mod_gate(hv, gate_mlp, m_v, mod_segments_vars[v_i])
                                    del m_v, h2_v
                                else:
                                    for hs in h2_v.tensor_split(2):
                                        hs.copy_(blk.mlp(hs))
                                    hv = _mod_gate(hv, gate_mlp, h2_v, mod_segments_vars[v_i])
                                    del h2_v
                                h_vars[v_i] = hv
                                self.telemetry["dense_variation_calls"] = int(self.telemetry["dense_variation_calls"]) + 1
                        else:
                            # Gather ONLY active ROI(+halo) + text tokens across all K variations
                            x_act_parts = [
                                h_vars[v_i].index_select(0, act_indices_vars[v_i]) for v_i in range(n_vars)
                            ]
                            x_act_pack = torch.cat(x_act_parts, dim=0)
                            mod_idx_pack = torch.cat(mod_idx_act_vars, dim=0)
                            del x_act_parts

                            if int(x_act_pack.shape[0]) > 0:
                                # AdaLN-1 on active tokens ONLY
                                h1_pack = blk.norm1(x_act_pack)
                                h1_pack = h1_pack * (1.0 + scale_msa[mod_idx_pack].to(h1_pack.dtype)) + shift_msa[mod_idx_pack].to(h1_pack.dtype)

                                # Phase-3 Asymmetric Sparse-Query Attention (hooked blk.attn)
                                mode_state["mode"] = "sparse_roi_variation"
                                attn_out_pack = blk.attn(h1_pack, rope_freqs=None, transformer_options=transformer_options)
                                del h1_pack
                                x_mid_pack = x_act_pack + gate_msa[mod_idx_pack].to(x_act_pack.dtype) * attn_out_pack
                                del attn_out_pack, x_act_pack

                                # AdaLN-2 + Phase-2 Active-Token FFN Packing (hooked blk.mlp)
                                h2_pack = blk.norm2(x_mid_pack)
                                h2_pack = h2_pack * (1.0 + scale_mlp[mod_idx_pack].to(h2_pack.dtype)) + shift_mlp[mod_idx_pack].to(h2_pack.dtype)
                                mode_state["mode"] = "packed_ffn"
                                mlp_out_pack = blk.mlp(h2_pack)
                                del h2_pack
                                y_act_pack = x_mid_pack + gate_mlp[mod_idx_pack].to(x_mid_pack.dtype) * mlp_out_pack
                                del x_mid_pack, mlp_out_pack
                                y_act_splits = torch.split(y_act_pack, act_lengths, dim=0)
                            else:
                                y_act_splits = [torch.empty((0, int(h_base.shape[-1])), device=device, dtype=h_base.dtype)] * n_vars

                            # Scatter updated active tokens onto exact Base copy (0.0 BG & audio drift!)
                            for v_i in range(n_vars):
                                s_v = int(h_vars[v_i].shape[0])
                                l_v = int(text_lens_vars[v_i])
                                h_out_v = torch.empty((s_v, int(h_base.shape[-1])), device=device, dtype=h_base.dtype)
                                if s_v > l_v:
                                    h_out_v[l_v:].copy_(h_base[text_len_base:])
                                if act_lengths[v_i] > 0:
                                    h_out_v.index_copy_(0, act_indices_vars[v_i], y_act_splits[v_i])
                                h_vars[v_i] = h_out_v
                            del y_act_splits
                    finally:
                        # Immediately discard 1-block (K_base, V_base) after block `bi` finishes!
                        if kv_cache:
                            kv_cache.clear()
                            self.telemetry["live_kv_blocks"] = 0
                            self.telemetry["kv_blocks_freed"] = int(self.telemetry["kv_blocks_freed"]) + 1
                self.telemetry["w_i8_reuses"] = int(self.telemetry["w_i8_reuses"]) + int(w_guard.reuse_hits_delta)

            if prefetch_mod is not None and prefetch_queue is not None:
                prefetch_mod.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
            return h_base, h_vars
        finally:
            # Unconditional restoration of every patched block/attn/mlp forward even on exception!
            kv_cache.clear()
            self.telemetry["live_kv_blocks"] = 0
            for blk, orig_blk_fwd, orig_attn_fwd, orig_mlp_fwd in saved_forwards:
                blk.forward = orig_blk_fwd  # type: ignore[method-assign]
                blk.attn.forward = orig_attn_fwd  # type: ignore[method-assign]
                blk.mlp.forward = orig_mlp_fwd  # type: ignore[method-assign]
            self.telemetry["blocks_restored"] = True


# =============================================================================
# 5. Full MiniMax-H3 Lockstep Multi-Variation Sampling Driver
# =============================================================================

def _extract_cond_context_and_payload(
    cond_entry: Any,
    dm: Any,
    device: torch.device,
    dtype: torch.dtype,
    *,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    audio_t: int,
    seed: int,
    audio_scale: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Extract `(context [1, L, hidden], minimax_payload)` from either ComfyUI processed cond or raw `[[t, meta]]`."""
    if isinstance(cond_entry, Mapping):
        mc = cond_entry.get("model_conds") or cond_entry
        c_cross = mc.get("c_crossattn")
        if hasattr(c_cross, "cond"):
            ctx = c_cross.cond
        elif torch.is_tensor(c_cross):
            ctx = c_cross
        else:
            raise ValueError("Conditioning missing c_crossattn tensor")
        mp = mc.get("minimax_payload")
        payload = dict(mp.cond if hasattr(mp, "cond") else (mp if isinstance(mp, Mapping) else {}))
    elif isinstance(cond_entry, (list, tuple)) and len(cond_entry) > 0:
        first = cond_entry[0]
        if isinstance(first, Mapping):
            return _extract_cond_context_and_payload(
                first, dm, device, dtype,
                latent_t=latent_t, lat_h=lat_h, lat_w=lat_w, audio_t=audio_t,
                seed=seed, audio_scale=audio_scale,
            )
        ctx = first[0] if isinstance(first, (list, tuple)) else first
        meta = first[1] if (isinstance(first, (list, tuple)) and len(first) > 1 and isinstance(first[1], Mapping)) else {}
        payload = dict(meta.get("minimax_payload") or {})
        if "minimax_token_tags" in meta and "text_token_tags" not in payload:
            payload["text_token_tags"] = meta["minimax_token_tags"]
        if "minimax_keyframes" in meta and "keyframes" not in payload:
            payload["keyframes"] = meta["minimax_keyframes"]
        if "minimax_refs" in meta and "refs" not in payload:
            payload["refs"] = meta["minimax_refs"]
    elif torch.is_tensor(cond_entry):
        ctx = cond_entry
        payload = {}
    else:
        raise ValueError(f"Unsupported conditioning container: {type(cond_entry).__name__}")

    if ctx.ndim == 2:
        ctx = ctx.unsqueeze(0)
    ctx = ctx.to(device=device, dtype=dtype)
    if hasattr(dm, "preprocess_text_embeds") and int(ctx.shape[-1]) != int(getattr(dm, "hidden_size", ctx.shape[-1])):
        ctx = dm.preprocess_text_embeds(ctx)
    if ("keyframes" in payload or "refs" in payload) and "cond_video_latents" not in payload:
        kfs = payload.get("keyframes") or []
        rfs = payload.get("refs") or []
        payload["cond_video_latents"] = [kf["latent"] for kf in kfs if kf.get("latent") is not None] + [
            r["latent"] for r in rfs if "latent" in r
        ]
        payload["cond_audio_latents"] = [kf["audio_latent"] for kf in kfs if kf.get("audio_latent") is not None] + [
            r["audio_latent"] for r in rfs if "audio_latent" in r
        ]
    payload.setdefault("seed", int(seed))
    payload.setdefault("audio_scale", float(audio_scale))
    return ctx, payload


def _build_layout_for_dm(
    dm: Any,
    text_len: int,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    audio_t: int,
    payload: Dict[str, Any],
) -> Any:
    """Build or reuse a MiniMax-H3 `PackedLayout` matching `(text_len, latent_t, lat_h, lat_w, audio_t)`."""
    layout = payload.get("layout")
    sig = (int(text_len), int(latent_t), int(lat_h), int(lat_w), int(audio_t))
    if layout is not None and getattr(layout, "signature", None) == sig:
        return layout
    if hasattr(dm, "build_layout") and callable(dm.build_layout):
        return dm.build_layout(text_len, latent_t, lat_h, lat_w, audio_t, payload=payload)
    try:
        from comfy.ldm.minimax.model import PackedLayout  # type: ignore

        return PackedLayout(
            text_len, latent_t, lat_h, lat_w, audio_t,
            keyframes=payload.get("keyframes"),
            refs=payload.get("refs"),
        )
    except Exception:
        # Lightweight pure-CPU layout fallback matching exact MiniMaxH3 `[text | audio | video]` order
        n_vid = int(latent_t) * (int(lat_h) // 2) * (int(lat_w) // 2)
        n_aud = int(audio_t) * 2
        segs: List[Tuple[int, int, str]] = [(0, int(text_len), "text")]
        off = int(text_len)
        if n_aud > 0:
            segs.append((off, off + n_aud, "audio"))
            off += n_aud
        segs.append((off, off + n_vid, "video"))
        off += n_vid
        pos = torch.zeros((off, 3), dtype=torch.float64)
        pos[:, 0] = torch.arange(off, dtype=torch.float64)

        class _SimpleLayout:
            pass

        ly = _SimpleLayout()
        ly.seq_len = off  # type: ignore[attr-defined]
        ly.segments = segs  # type: ignore[attr-defined]
        ly.position_ids = pos  # type: ignore[attr-defined]
        ly.img_update = torch.ones((n_vid,), dtype=torch.bool)  # type: ignore[attr-defined]
        ly.audio_update = torch.ones((n_aud,), dtype=torch.bool)  # type: ignore[attr-defined]
        ly.signature = sig  # type: ignore[attr-defined]
        return ly


def _build_mod_segments(
    layout: Any,
    t_row: Mapping[float, int],
    seg_t: Mapping[str, float],
    text_tags: Optional[torch.Tensor],
) -> List[Tuple[int, int, Any]]:
    seg_tag = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}
    out: List[Tuple[int, int, Any]] = []
    for a, b, kind in layout.segments:
        row_base = int(t_row[seg_t[kind]]) * 3
        if kind == "text" and text_tags is not None:
            tags = text_tags.view(-1).tolist()
            run_start = 0
            n = b - a
            for i in range(1, n + 1):
                if i == n or tags[i] != tags[run_start]:
                    out.append((a + run_start, a + i, row_base + int(tags[run_start])))
                    run_start = i
        else:
            out.append((a, b, row_base + seg_tag.get(kind, 0)))
    return out


def _get_diffusion_model(model_patcher: Any) -> Any:
    if hasattr(model_patcher, "get_model_object"):
        try:
            dm = model_patcher.get_model_object("diffusion_model")
            if dm is not None:
                return dm
        except Exception:
            pass
    return getattr(getattr(model_patcher, "model", model_patcher), "diffusion_model", None)


def _get_inner_model(model_patcher: Any) -> Any:
    return getattr(model_patcher, "model", model_patcher)


def _get_audio_scale(model_patcher: Any, has_audio: bool) -> float:
    if not has_audio:
        return 1.0
    inner = _get_inner_model(model_patcher)
    if hasattr(inner, "audio_scale") and callable(inner.audio_scale):
        try:
            val = float(inner.audio_scale())
            if val > 0.0:
                return val
        except Exception:
            pass
    ms = getattr(inner, "model_sampling", None)
    if ms is not None and hasattr(ms, "audio_scale"):
        return float(getattr(ms, "audio_scale"))
    dm = _get_diffusion_model(model_patcher)
    if dm is not None and hasattr(dm, "sigma_shift_video") and hasattr(dm, "sigma_shift_audio"):
        return float(dm.sigma_shift_video) / max(float(dm.sigma_shift_audio), 1e-6)
    return 1.0


def _infer_compute_dtype(inner_model: Any, dm: Any, fallback: torch.dtype = torch.float32) -> torch.dtype:
    if hasattr(inner_model, "get_dtype_inference") and callable(inner_model.get_dtype_inference):
        try:
            dt_inf = inner_model.get_dtype_inference()
            if isinstance(dt_inf, torch.dtype) and dt_inf.is_floating_point:
                return dt_inf
        except Exception:
            pass
    dt = getattr(dm, "dtype", None)
    if isinstance(dt, torch.dtype) and dt.is_floating_point:
        return dt
    if hasattr(dm, "blocks") and len(dm.blocks) > 0:
        n1 = getattr(dm.blocks[0], "norm1", None)
        w1 = getattr(n1, "weight", None)
        if torch.is_tensor(w1) and w1.is_floating_point() and not getattr(w1, "is_meta", False):
            return w1.dtype
    for p in dm.parameters():
        if p.is_floating_point() and not getattr(p, "is_meta", False):
            return p.dtype
    return fallback


@torch.no_grad()
def run_h3_lockstep_single_step(
    dm: nn.Module,
    engine: H3LockstepBlockEngine,
    *,
    x_base: Any,
    x_vars: Sequence[Any],
    sigma_val: float,
    ctx_base: torch.Tensor,
    payload_base: Dict[str, Any],
    ctx_vars: Sequence[torch.Tensor],
    payload_vars: Sequence[Dict[str, Any]],
    halo_vid_idx_list: Sequence[torch.Tensor],
    halo_active_frac: float,
    transformer_options: Dict[str, Any],
) -> Tuple[Any, List[Any]]:
    """Execute ONE denoising step lockstep across Base + `K` variations through real `dm.blocks[i]`.

    Returns `(v_base, [v_var_0, ..., v_var_{K-1}])` in the exact same latent container type as `x_base`.
    """
    vid_base_raw, aud_base_raw, _ = _split_av_parts(x_base)
    has_audio = aud_base_raw is not None
    device = vid_base_raw.device
    compute_dtype = ctx_base.dtype
    patch_size = tuple(getattr(dm, "patch_size", (1, 2, 2)))
    orig_t, orig_h, orig_w = int(vid_base_raw.shape[2]), int(vid_base_raw.shape[3]), int(vid_base_raw.shape[4])

    # Exact MiniMax-H3 audio schedule carry scaling (mirrors comfy/ldm/minimax/model.py lines 683-692)
    scale = float(payload_base.get("audio_scale", 1.0)) if has_audio else 1.0
    shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", getattr(dm, "sigma_shift_video", 12.0)))
    shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", getattr(dm, "sigma_shift_audio", 3.0)))
    ts_v = torch.tensor(float(sigma_val) * 1000.0, device=device, dtype=torch.float32)
    sigma_v = (ts_v / 1000.0).clamp(min=1e-6)
    sigma_a = _time_shift_sigma(sigma_v, shift_v, shift_a)
    carry = (sigma_a / sigma_v).to(dtype=aud_base_raw.dtype) if (has_audio and scale != 1.0) else None

    vid_base_pad = _pad_to_patch_size(vid_base_raw, patch_size)
    aud_base_in = (aud_base_raw * carry) if (has_audio and carry is not None) else aud_base_raw
    latent_t, lat_h, lat_w = int(vid_base_pad.shape[2]), int(vid_base_pad.shape[3]), int(vid_base_pad.shape[4])
    audio_t = int(aud_base_in.shape[-1]) if has_audio else 0

    # Layouts for Base + each variation (supports arbitrary differing text prompt lengths!)
    text_len_base = int(ctx_base.shape[1])
    layout_base = _build_layout_for_dm(dm, text_len_base, latent_t, lat_h, lat_w, audio_t, payload_base)
    layouts_vars: List[Any] = []
    text_lens_vars: List[int] = []
    for ctx_v, pl_v in zip(ctx_vars, payload_vars):
        lv = int(ctx_v.shape[1])
        text_lens_vars.append(lv)
        layouts_vars.append(_build_layout_for_dm(dm, lv, latent_t, lat_h, lat_w, audio_t, pl_v))

    # Timesteps & AdaLN modulation segments
    t_v = float(1.0 - sigma_v.item())
    t_a = float(1.0 - sigma_a.item())
    vis_aug = float(payload_base.get("visual_cond_noise_aug", 0.999))
    aud_aug = float(payload_base.get("audio_cond_noise_aug", 1.0))
    seg_t = {
        "text": t_v, "video": t_v, "audio": t_a,
        "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
        "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug),
    }
    unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout_base.segments})
    t_row = {tv: idx for idx, tv in enumerate(unique_t)}
    mod_segments_base = _build_mod_segments(layout_base, t_row, seg_t, payload_base.get("text_token_tags"))
    mod_segments_vars = [
        _build_mod_segments(ly_v, t_row, seg_t, pl_v.get("text_token_tags"))
        for ly_v, pl_v in zip(layouts_vars, payload_vars)
    ]

    # Embed & pack Base + K variations
    topts = dict(transformer_options)
    topts["minimax_h3_layout"] = layout_base
    h_base = dm._embed_and_pack(vid_base_pad, aud_base_in, ctx_base, layout_base, payload_base, topts)
    h_vars: List[torch.Tensor] = []
    for xv, ctx_v, ly_v, pl_v in zip(x_vars, ctx_vars, layouts_vars, payload_vars):
        vid_v_raw, aud_v_raw, _ = _split_av_parts(xv)
        vid_v_pad = _pad_to_patch_size(vid_v_raw, patch_size)
        aud_v_in = (aud_v_raw * carry) if (has_audio and aud_v_raw is not None and carry is not None) else aud_v_raw
        topts["minimax_h3_layout"] = ly_v
        h_vars.append(dm._embed_and_pack(vid_v_pad, aud_v_in, ctx_v, ly_v, pl_v, topts))

    t_emb = dm._time_embedding(unique_t, device, compute_dtype)

    # RoPE tables (exact coordinate alignment: Variation ROI video tokens inherit Base's exact video RoPE coords!)
    has_rope = hasattr(dm, "rope_freqs") and callable(dm.rope_freqs) and hasattr(dm, "rope")
    if has_rope:
        rope_freqs_base: Optional[torch.Tensor] = _rope_rotation_table(dm.rope_freqs(layout_base.position_ids, device), h_base.dtype)
    else:
        rope_freqs_base = None

    va_0, vb_0, _ = next(s for s in layout_base.segments if s[2] == "video")
    n_vid_tokens = vb_0 - va_0

    act_indices_vars: List[torch.Tensor] = []
    bg_indices_base_vars: List[torch.Tensor] = []
    rope_freqs_vars: List[Optional[torch.Tensor]] = []
    rope_freqs_act_vars: List[Optional[torch.Tensor]] = []

    for v_i, (ly_v, l_v, halo_vid_rel) in enumerate(zip(layouts_vars, text_lens_vars, halo_vid_idx_list)):
        va_v, vb_v, _ = next(s for s in ly_v.segments if s[2] == "video")
        roi_rel = halo_vid_rel.to(device=device, dtype=torch.long)
        # Active indices in variation `v`: [text_v (0..l_v), roi_halo_video (va_v + roi_rel)]
        txt_idx_v = torch.arange(0, l_v, device=device, dtype=torch.long)
        act_vid_v = va_v + roi_rel
        act_idx_v = torch.cat([txt_idx_v, act_vid_v], dim=0)
        act_indices_vars.append(act_idx_v)

        # Background indices in Base: ALL non-text tokens EXCEPT roi_halo_video (includes cond/ref + audio + BG video!)
        bg_mask_base = torch.ones((int(layout_base.seq_len),), dtype=torch.bool, device=device)
        bg_mask_base[:text_len_base] = False
        if roi_rel.numel() > 0:
            bg_mask_base[va_0 + roi_rel] = False
        bg_idx_base = torch.nonzero(bg_mask_base, as_tuple=False).reshape(-1)
        bg_indices_base_vars.append(bg_idx_base)

        if has_rope and rope_freqs_base is not None:
            r_v_full = _rope_rotation_table(dm.rope_freqs(ly_v.position_ids, device), h_base.dtype)
            rope_freqs_vars.append(r_v_full)
            r_txt_v = r_v_full[:, :l_v]
            if roi_rel.numel() > 0:
                r_vid_v = rope_freqs_base.index_select(1, va_0 + roi_rel)
                rope_freqs_act_vars.append(torch.cat([r_txt_v, r_vid_v], dim=1))
            else:
                rope_freqs_act_vars.append(r_txt_v)
        else:
            rope_freqs_vars.append(None)
            rope_freqs_act_vars.append(None)

    dense_fallback = float(halo_active_frac) > float(engine.dense_fallback_threshold)

    # Execute all `dm.blocks[i]` lockstep!
    h_base_out, h_vars_out = engine.run_blocks_lockstep(
        h_base=h_base,
        h_vars=h_vars,
        t_emb=t_emb,
        mod_segments_base=mod_segments_base,
        mod_segments_vars=mod_segments_vars,
        layout_base=layout_base,
        layouts_vars=layouts_vars,
        rope_freqs_base=rope_freqs_base,
        rope_freqs_vars=rope_freqs_vars,
        rope_freqs_act_vars=rope_freqs_act_vars,
        act_indices_vars=act_indices_vars,
        bg_indices_base_vars=bg_indices_base_vars,
        text_len_base=text_len_base,
        text_lens_vars=text_lens_vars,
        dense_fallback=dense_fallback,
        transformer_options=topts,
    )

    # FinalLayer projection -> exact MiniMax-H3 velocity sign (`-video_out`, `-audio_out`) & audio carry
    def _project_final(h_seq: torch.Tensor, layout_cur: Any, aud_src: Optional[torch.Tensor]) -> Any:
        va, vb, _ = next(s for s in layout_cur.segments if s[2] == "video")
        vid_seg = (va, vb, t_row[seg_t["video"]])
        latents_dim = int(getattr(dm, "latents_dim", vid_base_raw.shape[1]))
        pdd_steps = int(getattr(dm.final_layer, "pdd_steps", 1))
        sample_sigmas = topts.get("sample_sigmas")
        if has_audio:
            aa, ab, _ = next(s for s in layout_cur.segments if s[2] == "audio")
            aud_seg = (aa, ab, t_row[seg_t["audio"]])
            grids = (
                [_time_shift_sigma(torch.tensor(k / pdd_steps), 1.0, shift_v).item() for k in range(pdd_steps, -1, -1)],
                [_time_shift_sigma(torch.tensor(k / pdd_steps), 1.0, shift_a).item() for k in range(pdd_steps, -1, -1)],
            )
            v_rows, a_rows = dm.final_layer(h_seq, t_emb, vid_seg, aud_seg, sigma_v, sample_sigmas, grids)
            vid_out = _unpatchify_video(v_rows, latent_t, lat_h // patch_size[1], lat_w // patch_size[2], latents_dim, patch_size)
            vid_out = -vid_out[:, :, :orig_t, :orig_h, :orig_w].to(dtype=vid_base_raw.dtype)
            aud_out = -_unpack_audio(a_rows).to(dtype=aud_base_raw.dtype)
            if scale != 1.0 and aud_src is not None and carry is not None:
                aud_out = (1.0 - scale) * (aud_src * carry) + (1.0 + (scale - 1.0) * sigma_a).to(aud_out.dtype) * aud_out
            if _is_nested_container(x_base):
                return _rebuild_nested(x_base, [vid_out, aud_out])
            return [vid_out, aud_out]
        grids_v = ([_time_shift_sigma(torch.tensor(k / pdd_steps), 1.0, shift_v).item() for k in range(pdd_steps, -1, -1)],)
        (v_rows,) = dm.final_layer(h_seq, t_emb, vid_seg, None, sigma_v, sample_sigmas, grids_v)
        vid_out = _unpatchify_video(v_rows, latent_t, lat_h // patch_size[1], lat_w // patch_size[2], latents_dim, patch_size)
        return -vid_out[:, :, :orig_t, :orig_h, :orig_w].to(dtype=vid_base_raw.dtype)

    v_base_out = _project_final(h_base_out, layout_base, aud_base_raw)
    v_vars_out = [
        _project_final(hv_out, ly_v, _split_av_parts(xv)[1])
        for hv_out, ly_v, xv in zip(h_vars_out, layouts_vars, x_vars)
    ]
    return v_base_out, v_vars_out


def _eval_base_single_step(
    model_patcher: Any,
    dm: Any,
    x_in: Any,
    sigma_val: float,
    ctx_base: torch.Tensor,
    payload_base: Dict[str, Any],
    transformer_options: Dict[str, Any],
) -> Any:
    """Single Base step for pre-fork steps `0..fork_step-1` and strided-skip steps."""
    vid_raw, aud_raw, _ = _split_av_parts(x_in)
    device = vid_raw.device
    ts = torch.tensor([float(sigma_val) * 1000.0], device=device, dtype=torch.float32)
    topts = dict(transformer_options)
    if aud_raw is not None:
        out = dm(
            [vid_raw, aud_raw],
            ts,
            ctx_base,
            transformer_options=topts,
            minimax_payload=payload_base,
        )
        if _is_nested_container(x_in):
            return _rebuild_nested(x_in, [out[0], out[1]])
        return out
    return dm(
        vid_raw,
        ts,
        ctx_base,
        transformer_options=topts,
        minimax_payload=payload_base,
    )


def _compute_agreement_aware_alpha(
    m_f: torch.Tensor,
    delta_f: torch.Tensor,
) -> torch.Tensor:
    """Agreement-Aware Anti-Ghosting Feather Modulation inside `0 < α < 1`.

    - Where `v_var` and `v_base` agree (`||Δv||_2 <= 0.25 * core_ref`, static background snow):
      keeps the exact silky `C¹` raised-cosine `α_eff == α`.
    - Where `v_var` and `v_base` strongly disagree inside the feather band (stray moving limb edge):
      smoothly sharpens `α_eff` away from 50/50 double-exposure via a `C¹`-continuous curve
      centered at `c = 0.25` (pushing `α >= 0.35` smoothly toward `1.0` and pulling `α < 0.15`
      softly toward `0.0` — never a binary cliff!).
    - Preserves exact `0.000000` everywhere `α == 0.0` and exact `1.0` everywhere `α >= 1.0`.
    """
    feather_mask = (m_f > 0.0) & (m_f < 1.0)
    if not bool(feather_mask.any().item()):
        return m_f
    d_vel = delta_f.norm(dim=1, keepdim=True)  # [B, 1, T, H, W]
    if int(d_vel.shape[0]) > 1:
        d_vel = d_vel.mean(dim=0, keepdim=True)
    core_mask = m_f >= 0.95
    if not bool(core_mask.any().item()):
        return m_f
    core_vals = d_vel[core_mask]
    core_med = float(torch.median(core_vals).item())
    core_mean = float(core_vals.mean().item())
    core_ref = max(core_med, 0.25 * core_mean)
    if core_ref <= 1e-6:
        return m_f

    rel_d = d_vel / core_ref
    # Smoothstep disagreement weight: 0.0 when rel_d <= 0.25 (agreeing snow), 1.0 when rel_d >= 1.0
    u_dis = ((rel_d - 0.25) / 0.75).clamp(0.0, 1.0)
    w_dis = u_dis * u_dis * (3.0 - 2.0 * u_dis)

    # C1-continuous anti-ghosting curve S(α) anchored at c = 0.25, p = 2.5 (S'(0)=0, S'(c-)=S'(c+)=2.5, S'(1)=0)
    c = 0.25
    a_clamped = m_f.clamp(0.0, 1.0)
    t_lo = (a_clamped / c).clamp(0.0, 1.0)
    s_lo = c * torch.pow(t_lo, 2.5)
    t_hi = ((1.0 - a_clamped) / (1.0 - c)).clamp(0.0, 1.0)
    s_hi = 1.0 - (1.0 - c) * torch.pow(t_hi, 2.5)
    s_alpha = torch.where(a_clamped <= c, s_lo, s_hi)

    a_eff = a_clamped + w_dis * (s_alpha - a_clamped)
    return torch.where(m_f == 0.0, torch.zeros_like(m_f), torch.where(m_f >= 1.0, m_f, a_eff))


def _apply_variation_velocity_lock(
    v_base: Any,
    v_var: Any,
    roi_mask_5d: torch.Tensor,
    *,
    strength: float = 1.0,
    lock_audio_to_base: bool = True,
    anti_ghost_feather: bool = False,
) -> Tuple[Any, torch.Tensor]:
    """Apply ODE-smooth `C¹` velocity blending `v_blend = α * v_var + (1 - α) * v_base` on video
    (bit-exact `v_base` where `α == 0.0`) and optional bit-exact `0.0` 4D stereo audio lock.

    When `anti_ghost_feather=True` (`seam_mode == 'differential_rewind_feather'`), applies
    agreement-aware anti-ghosting modulation inside `0 < α < 1` so agreeing background snow keeps
    exact `C¹` cosine `α` while strongly disagreeing stray limb edges commit cleanly away from 0.5.
    """
    vb_vid, vb_aud, _ = _split_av_parts(v_base)
    vv_vid, vv_aud, _ = _split_av_parts(v_var)
    m_f = roi_mask_5d.to(device=vb_vid.device, dtype=torch.float32)
    vb_f = vb_vid.to(dtype=torch.float32)
    vv_f = vv_vid.to(dtype=torch.float32)
    delta_f = vv_f - vb_f
    delta_vid = delta_f.to(dtype=vb_vid.dtype)
    m_eff = _compute_agreement_aware_alpha(m_f, delta_f) if anti_ghost_feather else m_f
    st = float(strength)
    if st == 1.0:
        blend = (m_eff * vv_f + (1.0 - m_eff) * vb_f).to(dtype=vb_vid.dtype)
        v_eff_vid = torch.where(m_f == 0.0, vb_vid, torch.where(m_f >= 1.0, vv_vid, blend))
    else:
        blend = (vb_f + (st * m_eff) * delta_f).to(dtype=vb_vid.dtype)
        v_eff_vid = torch.where(m_f == 0.0, vb_vid, blend)
    if vb_aud is not None:
        v_eff_aud = vb_aud.clone() if lock_audio_to_base else vv_aud
        if _is_nested_container(v_base):
            return _rebuild_nested(v_base, [v_eff_vid, v_eff_aud]), delta_vid
        return [v_eff_vid, v_eff_aud], delta_vid
    return v_eff_vid, delta_vid


def _velocity_to_denoised(x: Any, v_pred: Any, sigma_val: float) -> Any:
    """MiniMax-H3 `CONST` flow conversion: `x0_hat = x - v * sigma`."""
    if _is_nested_container(x):
        return _rebuild_nested(
            x,
            [
                (xp.float() - vp.float() * float(sigma_val)).to(dtype=xp.dtype)
                for xp, vp in zip(x.unbind(), v_pred.unbind())
            ],
        )
    return (x.float() - v_pred.float() * float(sigma_val)).to(dtype=x.dtype)


# =============================================================================
# 6. ComfyUI Nodes: `MAINodes_H3VariationPromptStack` & `MAINodes_H3LockstepVariationBatchSampler`
# =============================================================================

class MAINodes_H3VariationPromptStack:
    """Bundles 1..4 variation prompts (with labels, per-variation strengths, and optional masks)
    into a single `H3_VARIATION_STACK` wire for `MAINodes_H3LockstepVariationBatchSampler`."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "var1_label": ("STRING", {"default": "Variation 1", "multiline": False}),
                "var1_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "var2_label": ("STRING", {"default": "Variation 2", "multiline": False}),
                "var2_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "var3_label": ("STRING", {"default": "Variation 3", "multiline": False}),
                "var3_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "var4_label": ("STRING", {"default": "Variation 4", "multiline": False}),
                "var4_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
            },
            "optional": {
                "positive_var_1": ("CONDITIONING", {"tooltip": "Variation 1 conditioning (optional)."}),
                "positive_var_2": ("CONDITIONING", {"tooltip": "Variation 2 conditioning (optional)."}),
                "positive_var_3": ("CONDITIONING", {"tooltip": "Variation 3 conditioning (optional)."}),
                "positive_var_4": ("CONDITIONING", {"tooltip": "Variation 4 conditioning (optional)."}),
                "mask_var_1": ("MASK", {"tooltip": "Optional per-variation ROI mask override for Variation 1."}),
                "mask_var_2": ("MASK", {"tooltip": "Optional per-variation ROI mask override for Variation 2."}),
                "mask_var_3": ("MASK", {"tooltip": "Optional per-variation ROI mask override for Variation 3."}),
                "mask_var_4": ("MASK", {"tooltip": "Optional per-variation ROI mask override for Variation 4."}),
            },
        }

    RETURN_TYPES = (VARIATION_STACK_SOCKET, "STRING")
    RETURN_NAMES = ("variation_stack", "summary_json")
    FUNCTION = "build_stack"
    CATEGORY = CATEGORY_LOCKSTEP

    def build_stack(
        self,
        var1_label: str = "Variation 1",
        var1_strength: float = 1.0,
        var2_label: str = "Variation 2",
        var2_strength: float = 1.0,
        var3_label: str = "Variation 3",
        var3_strength: float = 1.0,
        var4_label: str = "Variation 4",
        var4_strength: float = 1.0,
        positive_var_1: Any = None,
        positive_var_2: Any = None,
        positive_var_3: Any = None,
        positive_var_4: Any = None,
        mask_var_1: Optional[torch.Tensor] = None,
        mask_var_2: Optional[torch.Tensor] = None,
        mask_var_3: Optional[torch.Tensor] = None,
        mask_var_4: Optional[torch.Tensor] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        entries: List[Dict[str, Any]] = []
        raw = [
            (var1_label, float(var1_strength), positive_var_1, mask_var_1),
            (var2_label, float(var2_strength), positive_var_2, mask_var_2),
            (var3_label, float(var3_strength), positive_var_3, mask_var_3),
            (var4_label, float(var4_strength), positive_var_4, mask_var_4),
        ]
        for idx, (lbl, st, cond, msk) in enumerate(raw, start=1):
            if cond is not None:
                entries.append({
                    "slot": idx,
                    "label": str(lbl or f"Variation {idx}"),
                    "strength": float(st),
                    "conditioning": cond,
                    "roi_mask": msk,
                })
        summary = {
            "schema": "mainodes.h3.variation_prompt_stack/1",
            "count": len(entries),
            "variations": [
                {"slot": e["slot"], "label": e["label"], "strength": e["strength"], "has_custom_mask": e["roi_mask"] is not None}
                for e in entries
            ],
        }
        return (entries, json.dumps(summary, separators=(",", ":"), ensure_ascii=False))


class MAINodes_H3LockstepVariationBatchSampler:
    """Lockstep 1-Block Sparse-ROI Multi-Variation Batch Sampler (`T246` + `T322` + `T327` + `T329`).

    Samples Base + `1..4` variations simultaneously from 1 MiniMax-H3 model (`Stock INT8 ConvRot`,
    `Alpha v0.5b/v0.4 Λ16`, or `BF16`), hooking `diffusion_model.blocks[i]` (`attn` + `mlp`)
    with 1-block transient `(K_bg, V_bg)` + optional 1-block `Λ16` `w_i8` reuse, Phase-2 Active-Token
    FFN Packing, and exact `0.0` outside-ROI background & 4D stereo audio lock.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax-H3 model (Stock INT8 ConvRot, Alpha Λ16 Pure W4A8, or BF16)."}),
                "positive_base": ("CONDITIONING", {"tooltip": "Base scene prompt (drives steps 0..fork_step-1, background K/V, and 4D stereo audio)."}),
                "latent_image": ("LATENT", {"tooltip": "Initial MiniMax-H3 AV latent (NestedTensor [video_5d, audio_4d] or 5D video)."}),
                "sigmas": ("SIGMAS", {"tooltip": "Sigma schedule from BasicScheduler (e.g. simple, 25 steps)."}),
                "seed": ("INT", {"default": 242731, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": False, "tooltip": "Shared noise seed across Base and all 1..4 variations."}),
                "fork_step": ("INT", {"default": 6, "min": 0, "max": 200, "tooltip": "Phase-1 DiffBranch prefix-fork step (steps < fork_step run Base ONCE)."}),
                "step_stride": ("INT", {"default": 1, "min": 1, "max": 6, "tooltip": "Post-fork step stride (1 = every step lockstep; 2 = Base-anchored Δv reuse on alternate steps)."}),
                "halo_hops": ("INT", {"default": 1, "min": 0, "max": 2, "tooltip": "Spatial 3x3 dilation hops for sparse attention/FFN halo (final velocity lock crops strictly back to un-dilated ROI!)."}),
                "dense_fallback_threshold": ("FLOAT", {"default": DEFAULT_DENSE_FALLBACK_THRESHOLD, "min": 0.05, "max": 1.0, "step": 0.02, "tooltip": "Fallback cleanly to dense block forward when active ROI+halo token fraction exceeds this threshold (default 0.78; sparse packed FFN + sparse-Q attention stays faster than dense up to ~75% active tokens)."}),
                "reuse_lambda16_w_i8": ("BOOLEAN", {"default": True, "tooltip": "Design B (T329): decode 1-block Λ16 w_i8 ONCE on Base and reuse across all variations before discarding."}),
                "use_spark_kv_compress": ("BOOLEAN", {"default": False, "tooltip": "Optional Spark-25% coarse-pooled top-K background KV compression for asymmetric Sparse-Query SDPA."}),
                "lock_audio_to_base": ("BOOLEAN", {"default": True, "tooltip": "Guarantee exact 0.0 4D stereo (B,32,2,T_a) audio lock to Base across all variations."}),
                "variation_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "Global multiplier on variation velocity inside ROI (multiplies per-variation stack strength)."}),
                "auto_mask_box": ("STRING", {"default": DEFAULT_AUTO_MASK_BOX, "multiline": False, "tooltip": "Fallback normalized ROI box 'x0,y0,x1,y1' used ONLY when roi_mask is not connected."}),
            },
            "optional": {
                "roi_mask": ("MASK", {"tooltip": "Optional 2D [H, W] or 3D [F_pix, H, W] SAM2/SAM3 ROI mask (outside mask stays exact 0.0 locked to Base)."}),
                "variation_stack": (VARIATION_STACK_SOCKET, {"tooltip": "Optional 1..4 variation stack from MAINodes_H3VariationPromptStack."}),
                "positive_var_1": ("CONDITIONING", {"tooltip": "Optional direct Variation 1 prompt (if not using variation_stack)."}),
                "positive_var_2": ("CONDITIONING", {"tooltip": "Optional direct Variation 2 prompt."}),
                "positive_var_3": ("CONDITIONING", {"tooltip": "Optional direct Variation 3 prompt."}),
                "positive_var_4": ("CONDITIONING", {"tooltip": "Optional direct Variation 4 prompt."}),
                "negative": ("CONDITIONING", {"tooltip": "Optional negative conditioning (used when cfg > 1.0)."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 20.0, "step": 0.5, "tooltip": "CFG scale (1.0 = native MiniMax-H3 single-branch; >1.0 with negative enables CFG)."}),
                "fork_schedule_mode": (["step_index", "sigma_auto", "step_fraction"], {"default": "step_index", "tooltip": "How to pick the prefix-fork step: step_index (explicit fork_step, auto-clamped safely on short schedules), sigma_auto (pick first step crossing fork_sigma — schedule-invariant across 4-step AnyFlow, 8-step Pika, 20-step Base H3, shifted sigmas), or step_fraction."}),
                "fork_sigma": ("FLOAT", {"default": 0.88, "min": 0.05, "max": 0.999, "step": 0.01, "tooltip": "Target noise sigma for fork_schedule_mode='sigma_auto' (0.88 lands ~step 2 on 8-step Pika and ~step 5-6 on 20-step Base H3)."}),
                "fork_fraction": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.85, "step": 0.05, "tooltip": "Fraction of total steps run as shared Base prefix for fork_schedule_mode='step_fraction'."}),
                "sampler_step_mode": (["euler_flow_match", "heun_2nd_order", "lcm_ancestral"], {"default": "euler_flow_match", "tooltip": "Flow-matching / low-step ODE step integrator: euler_flow_match (default), heun_2nd_order (2nd-order predictor-corrector for low-step schedules), or lcm_ancestral (x0-re-noising for LCM/distilled schedules)."}),
                "seam_mode": (list(SEAM_MODES), {"default": DEFAULT_SEAM_MODE, "tooltip": "ROI boundary solver: auto_clean (DEFAULT: zero-feather 2x2 DiT token-snapped envelope + clean boundary context + Base 3D motion silhouette + automatic mid-step rewind if limbs move wide, 0 extra steps on calm shots), auto_fast (same scout & Base-motion envelope with zero rewind), soft_feather (same auto-clean envelope + C1 smooth velocity feather for heavy glow/light-cast edges), or strict_box (rigid user ROI box, zero expansion, fastest raw throughput)."}),
                "boundary_context_tokens": ("INT", {"default": DEFAULT_BOUNDARY_CONTEXT_TOKENS, "min": 0, "max": 4, "step": 1, "tooltip": "Clean static background context ring around the subject in DiT tokens (1 DiT token = 32 px = 2 latent cells). Gives H3 self-attention clean background context without visible seams."}),
                "feather_cells": ("FLOAT", {"default": DEFAULT_FEATHER_CELLS, "min": 0.0, "max": 12.0, "step": 0.5, "tooltip": "Optional C1 smooth velocity feather width in latent cells (default 0.0 = Zero Feather with exact 2x2 DiT token snapping; soft_feather mode auto-defaults 0.0 to 4.0 cells for heavy glow/light-cast edges)."}),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT", "LATENT", "LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("base_latent", "var1_latent", "var2_latent", "var3_latent", "var4_latent", "telemetry_json")
    FUNCTION = "sample_batch"
    CATEGORY = CATEGORY_LOCKSTEP

    @torch.no_grad()
    def sample_batch(
        self,
        model: Any,
        positive_base: Any,
        latent_image: Dict[str, Any],
        sigmas: torch.Tensor,
        seed: int = 242731,
        fork_step: int = 6,
        step_stride: int = 1,
        halo_hops: int = 1,
        dense_fallback_threshold: float = DEFAULT_DENSE_FALLBACK_THRESHOLD,
        reuse_lambda16_w_i8: bool = True,
        use_spark_kv_compress: bool = False,
        lock_audio_to_base: bool = True,
        variation_strength: float = 1.0,
        auto_mask_box: str = DEFAULT_AUTO_MASK_BOX,
        roi_mask: Optional[torch.Tensor] = None,
        variation_stack: Optional[Sequence[Mapping[str, Any]]] = None,
        positive_var_1: Any = None,
        positive_var_2: Any = None,
        positive_var_3: Any = None,
        positive_var_4: Any = None,
        negative: Any = None,
        cfg: float = 1.0,
        fork_schedule_mode: str = "step_index",
        fork_sigma: float = 0.88,
        fork_fraction: float = 0.25,
        sampler_step_mode: str = "euler_flow_match",
        seam_mode: str = DEFAULT_SEAM_MODE,
        boundary_context_tokens: int = DEFAULT_BOUNDARY_CONTEXT_TOKENS,
        feather_cells: float = DEFAULT_FEATHER_CELLS,
        *,
        roi_feather_cells: Optional[float] = None,
        elastic_auto_grow: bool = False,
        elastic_max_active_frac: Optional[float] = None,
        elastic_edge_threshold: Optional[float] = None,
        scout_sensitivity: Optional[float] = None,
        scout_margin_cells: Optional[int] = None,
        max_envelope_fraction: Optional[float] = None,
        rewind_max_count: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], str]:
        t_start = time.perf_counter()

        # 1. Collect active variations (1..4) from variation_stack and/or direct sockets
        var_specs: List[Dict[str, Any]] = []
        if variation_stack:
            for item in variation_stack:
                if item.get("conditioning") is not None and len(var_specs) < MAX_VARIATIONS:
                    var_specs.append({
                        "label": str(item.get("label") or f"Variation {len(var_specs) + 1}"),
                        "strength": float(item.get("strength", 1.0)) * float(variation_strength),
                        "conditioning": item["conditioning"],
                        "roi_mask": item.get("roi_mask"),
                    })
        for idx, cond in enumerate((positive_var_1, positive_var_2, positive_var_3, positive_var_4), start=1):
            if cond is not None and len(var_specs) < MAX_VARIATIONS:
                var_specs.append({
                    "label": f"Variation {idx}",
                    "strength": float(variation_strength),
                    "conditioning": cond,
                    "roi_mask": None,
                })
        n_vars = len(var_specs)

        if not isinstance(latent_image, Mapping) or "samples" not in latent_image:
            raise ValueError("latent_image must be a ComfyUI LATENT dict containing 'samples'")
        raw_samples = latent_image["samples"]

        # Load model onto active device if running inside ComfyUI ModelPatcher
        load_device = getattr(model, "load_device", None)
        try:
            import comfy.model_management as comfy_mm  # type: ignore

            if hasattr(model, "model") and hasattr(model, "load_device"):
                comfy_mm.load_models_gpu([model])
        except Exception:
            pass

        dm = _get_diffusion_model(model)
        if dm is None or not hasattr(dm, "blocks"):
            raise RuntimeError("MAINodes_H3LockstepVariationBatchSampler requires a MiniMax-H3 model with diffusion_model.blocks")
        inner_model = _get_inner_model(model)

        if load_device is None:
            first_p = next((p for p in dm.parameters() if not getattr(p, "is_meta", False)), None)
            load_device = first_p.device if first_p is not None else torch.device("cpu")
        load_device = torch.device(load_device)
        compute_dtype = _infer_compute_dtype(inner_model, dm, fallback=torch.float32)

        if load_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(load_device)

        # Prepare initial latent & noise matching ComfyUI `MiniMaxH3` contract
        vid0_cpu, aud0_cpu, _ = _split_av_parts(raw_samples)
        has_audio = aud0_cpu is not None
        audio_scale = _get_audio_scale(model, has_audio)
        latent_shapes = [tuple(int(d) for d in p.shape) for p in _split_av_parts(raw_samples)[2]]
        if hasattr(inner_model, "latent_shapes"):
            inner_model.latent_shapes = latent_shapes

        step_mode = str(sampler_step_mode or "euler_flow_match").strip().lower()
        if step_mode not in SAMPLER_STEP_MODES:
            raise ValueError(f"Unsupported sampler_step_mode {sampler_step_mode!r}; expected one of {SAMPLER_STEP_MODES}")

        req_seam_mode = str(seam_mode or DEFAULT_SEAM_MODE).strip().lower()
        if req_seam_mode in SEAM_MODES:
            mapped_seam_mode = req_seam_mode
        elif req_seam_mode in LEGACY_SEAM_MODE_ALIASES:
            mapped_seam_mode = LEGACY_SEAM_MODE_ALIASES[req_seam_mode]
        else:
            raise ValueError(f"Unsupported seam_mode {seam_mode!r}; expected one of {SEAM_MODES}")

        _ = elastic_edge_threshold  # legacy programmatic kwarg accepted silently
        elastic_routed_to_scout = bool(elastic_auto_grow) and (mapped_seam_mode != "auto_fast")
        eff_seam_mode = "auto_fast" if bool(elastic_auto_grow) else mapped_seam_mode
        eff_max_env_frac = float(DEFAULT_MAX_ENVELOPE_FRACTION if max_envelope_fraction is None else max_envelope_fraction)
        if bool(elastic_auto_grow):
            eff_max_env_frac = min(eff_max_env_frac, float(0.45 if elastic_max_active_frac is None else elastic_max_active_frac))
        eff_max_env_frac = max(0.05, min(1.0, eff_max_env_frac))
        eff_scout_sensitivity = max(0.0, min(1.0, float(DEFAULT_SCOUT_SENSITIVITY if scout_sensitivity is None else scout_sensitivity)))
        eff_boundary_ctx_tokens = max(0, int(boundary_context_tokens))
        eff_scout_margin = (
            max(0, int(scout_margin_cells))
            if scout_margin_cells is not None
            else (0 if eff_seam_mode == "strict_box" else 2 * eff_boundary_ctx_tokens)
        )

        raw_feather = float(roi_feather_cells) if roi_feather_cells is not None else float(feather_cells)
        if eff_seam_mode == "strict_box":
            eff_feather_cells = 0.0
        elif eff_seam_mode in ("soft_feather", "smooth_feather_only"):
            eff_feather_cells = DEFAULT_SOFT_FEATHER_CELLS if raw_feather <= 0.0 else max(0.0, raw_feather)
        elif req_seam_mode in ("differential_rewind_feather", "smart_scout_feather") and roi_feather_cells is None and float(feather_cells) == 0.0:
            eff_feather_cells = DEFAULT_SOFT_FEATHER_CELLS
        else:
            eff_feather_cells = max(0.0, raw_feather)

        is_scout_mode = eff_seam_mode in ("auto_clean", "auto_fast", "soft_feather")
        is_audit_mode = eff_seam_mode in ("auto_clean", "auto_fast", "soft_feather")
        is_base_motion_scout = eff_seam_mode in ("auto_clean", "auto_fast", "soft_feather")
        if eff_seam_mode in ("auto_fast", "strict_box", "smooth_feather_only"):
            eff_rewind_max_count = 0
        else:
            eff_rewind_max_count = max(0, min(2, int(DEFAULT_REWIND_MAX_COUNT if rewind_max_count is None else rewind_max_count)))
        use_anti_ghost_feather = (eff_feather_cells > 0.0) and (eff_seam_mode in ("auto_clean", "auto_fast", "soft_feather"))
        snap_to_dit_tokens = (eff_feather_cells == 0.0) and (eff_seam_mode != "strict_box")

        noise_cpu = _generate_deterministic_noise(raw_samples, seed=int(seed))
        sigmas_f32 = sigmas.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        total_steps = max(0, int(sigmas_f32.shape[0]) - 1)
        ms_obj = getattr(inner_model, "model_sampling", None)
        schedule_shift = float(getattr(ms_obj, "shift", 1.0)) if ms_obj is not None else 1.0
        eff_fork, fork_meta = resolve_lockstep_fork_step(
            sigmas_f32,
            fork_step=int(fork_step),
            fork_schedule_mode=str(fork_schedule_mode),
            fork_sigma=float(fork_sigma),
            fork_fraction=float(fork_fraction),
            has_variations=(n_vars > 0),
            shift=schedule_shift,
        )
        eff_stride = max(1, int(step_stride))

        x_init_lat = _latent_to_device_dtype(raw_samples, load_device, torch.float32)
        if hasattr(inner_model, "process_latent_in"):
            has_nonzero = (
                any(torch.count_nonzero(p) > 0 for p in x_init_lat.unbind())
                if _is_nested_container(x_init_lat)
                else (torch.count_nonzero(x_init_lat) > 0)
            )
            if has_nonzero:
                x_init_lat = inner_model.process_latent_in(x_init_lat)

        noise_dev = _latent_to_device_dtype(noise_cpu, load_device, torch.float32)
        if total_steps == 0:
            x_base = x_init_lat
        else:
            s0 = float(sigmas_f32[0].item())
            if _is_nested_container(noise_dev):
                x_base = _rebuild_nested(
                    noise_dev,
                    [s0 * np_ + (1.0 - s0) * lp_ for np_, lp_ in zip(noise_dev.unbind(), x_init_lat.unbind())],
                )
            else:
                x_base = s0 * noise_dev + (1.0 - s0) * x_init_lat

        # Build ROI latent masks (`[1, 1, T_lat, H_lat, W_lat]` for exact velocity lock) and patch-grid indices
        patch_size = tuple(getattr(dm, "patch_size", (1, 2, 2)))
        orig_t, orig_h, orig_w = int(vid0_cpu.shape[2]), int(vid0_cpu.shape[3]), int(vid0_cpu.shape[4])
        pad_h = orig_h + ((patch_size[1] - (orig_h % patch_size[1])) % patch_size[1])
        pad_w = orig_w + ((patch_size[2] - (orig_w % patch_size[2])) % patch_size[2])
        h_patch = max(1, pad_h // int(patch_size[1]))
        w_patch = max(1, pad_w // int(patch_size[2]))
        n_vid_patch = orig_t * h_patch * w_patch

        default_mask = roi_mask if roi_mask is not None else parse_auto_mask_box(auto_mask_box, orig_h, orig_w)
        roi_core_masks_5d: List[torch.Tensor] = []
        roi_masks_5d: List[torch.Tensor] = []
        halo_vid_idx_list: List[torch.Tensor] = []
        roi_fracs: List[float] = []
        halo_fracs: List[float] = []

        # When C1 feathering is >= 2.0 latent cells (soft_feather / explicit feather_cells >= 2.0),
        # the feather band already acts as a smooth multi-token attention/FFN halo around the core,
        # so suppress outer halo dilation past the α > 0.0 feather rim (zero double-padding!).
        effective_halo_hops = 0 if (eff_seam_mode != "strict_box" and eff_feather_cells >= 2.0) else int(halo_hops)
        dit_patch_hw = (int(patch_size[1]), int(patch_size[2]))

        user_roi_masks_5d: List[torch.Tensor] = []
        for spec in var_specs:
            m_src = spec["roi_mask"] if spec["roi_mask"] is not None else default_mask
            # 1. Exact latent-resolution mask `[1, 1, orig_t, orig_h, orig_w]` for bit-exact velocity lock
            m_lat_flat = adapt_spatial_temporal_mask_to_video_tokens(
                m_src, n_vid=orig_t * orig_h * orig_w, lt=orig_t, latent_h=orig_h, latent_w=orig_w
            ).to(device=load_device, dtype=torch.float32)
            m_user_5d = m_lat_flat.reshape(1, 1, orig_t, orig_h, orig_w).contiguous()
            user_roi_masks_5d.append(m_user_5d)
            if snap_to_dit_tokens:
                m_core_5d = (
                    snap_mask_to_dit_tokens_thw(m_user_5d[0, 0] > 0.0, patch_h=dit_patch_hw[0], patch_w=dit_patch_hw[1])
                    .to(dtype=torch.float32)
                    .view(1, 1, orig_t, orig_h, orig_w)
                    .contiguous()
                )
            else:
                m_core_5d = m_user_5d.clone()
            roi_core_masks_5d.append(m_core_5d)
            m_lat_5d = compute_feathered_roi_mask_5d(m_core_5d, eff_feather_cells)
            roi_masks_5d.append(m_lat_5d)

            # 2. Patch-grid mask + optional spatial halo hops for sparse attention/FFN
            m_for_patch = m_lat_5d[0, 0] if (eff_feather_cells > 0.0 or snap_to_dit_tokens) else m_src
            roi_thw, halo_thw, roi_idx, halo_idx = compute_active_video_token_indices(
                m_for_patch, orig_t, h_patch, w_patch, halo_hops=effective_halo_hops, threshold=0.0, device=load_device
            )
            halo_vid_idx_list.append(halo_idx)
            roi_fracs.append(float(roi_idx.numel()) / float(max(1, n_vid_patch)))
            halo_fracs.append(float(halo_idx.numel()) / float(max(1, n_vid_patch)))

        mean_roi_frac = (sum(roi_fracs) / len(roi_fracs)) if roi_fracs else 0.0
        max_halo_frac = max(halo_fracs) if halo_fracs else 0.0
        initial_core_frac = (
            sum(float((m > 0.0).float().mean().item()) for m in user_roi_masks_5d) / len(user_roi_masks_5d)
            if user_roi_masks_5d
            else 0.0
        )
        scout_added_cells_total = 0
        scout_rejected_disconnected_total = 0
        scout_cap_trimmed_total = 0
        base_motion_cells_k_fork = 0
        scout_step_ran = False
        mask_sealed = not is_scout_mode
        mask_sealed_at_step: Optional[int] = (eff_fork if (n_vars > 0 and mask_sealed) else None)
        late_step_mask_mutations = 0
        full_scout_vid_idx: Optional[torch.Tensor] = (
            torch.arange(n_vid_patch, device=load_device, dtype=torch.long)
            if (is_scout_mode and n_vars > 0)
            else None
        )

        # Tier-2 Crystallized Differential Audit checkpoint `k_check`
        rewind_check_step: Optional[int] = None
        audit_step_idx: Optional[int] = None
        if is_audit_mode and n_vars > 0 and (total_steps - eff_fork) >= 3:
            k_cand = min(total_steps - 2, eff_fork + 2)
            if k_cand <= (eff_fork + 1):
                k_cand = min(total_steps - 1, eff_fork + 2)
            if (eff_fork + 1) < k_cand < total_steps:
                rewind_check_step = int(k_cand)
                audit_step_idx = int(k_cand - 1)

        rewind_triggered = False
        rewind_recommended = False
        rewind_count = 0
        rewind_rim_leak_cells = 0
        rewind_added_cells_total = 0
        rewind_replay_steps = 0
        seam_motion_diff_ratio = 0.0
        audit_passes_run = 0
        x_fork_base: Optional[Any] = None
        fork_cpu_rng_state: Optional[torch.Tensor] = None
        fork_cuda_rng_state: Optional[torch.Tensor] = None

        # Extract & preprocess text embeddings ONCE for Base + K variations (+ optional negative)
        audio_t = int(aud0_cpu.shape[-1]) if has_audio else 0
        ctx_base, payload_base = _extract_cond_context_and_payload(
            positive_base, dm, load_device, compute_dtype,
            latent_t=orig_t, lat_h=pad_h, lat_w=pad_w, audio_t=audio_t,
            seed=int(seed), audio_scale=audio_scale,
        )
        ctx_vars: List[torch.Tensor] = []
        payload_vars: List[Dict[str, Any]] = []
        for spec in var_specs:
            cv, pv = _extract_cond_context_and_payload(
                spec["conditioning"], dm, load_device, compute_dtype,
                latent_t=orig_t, lat_h=pad_h, lat_w=pad_w, audio_t=audio_t,
                seed=int(seed), audio_scale=audio_scale,
            )
            ctx_vars.append(cv)
            payload_vars.append(pv)

        use_cfg = (float(cfg) > 1.0) and (negative is not None)
        ctx_neg: Optional[torch.Tensor] = None
        payload_neg: Optional[Dict[str, Any]] = None
        if use_cfg:
            ctx_neg, payload_neg = _extract_cond_context_and_payload(
                negative, dm, load_device, compute_dtype,
                latent_t=orig_t, lat_h=pad_h, lat_w=pad_w, audio_t=audio_t,
                seed=int(seed), audio_scale=audio_scale,
            )

        base_topts = dict(getattr(model, "model_options", {}).get("transformer_options", {}))
        base_topts["sample_sigmas"] = sigmas_f32.to(device=load_device)

        engine = H3LockstepBlockEngine(
            dm,
            dense_fallback_threshold=float(dense_fallback_threshold),
            reuse_lambda16_w_i8=bool(reuse_lambda16_w_i8),
            use_spark_kv_compress=bool(use_spark_kv_compress),
        )

        x_vars: List[Any] = []
        last_delta_vids: List[Optional[torch.Tensor]] = [None] * n_vars
        lockstep_steps = 0
        strided_skip_steps = 0
        prefork_steps = 0

        def _reconstruct_strided_vars(v_b: Any) -> List[Any]:
            vb_vid, vb_aud, _ = _split_av_parts(v_b)
            vb_f = vb_vid.to(dtype=torch.float32)
            out_v: List[Any] = []
            for vi in range(n_vars):
                d_cached = last_delta_vids[vi]
                assert d_cached is not None
                m_f = roi_masks_5d[vi].to(device=vb_vid.device, dtype=torch.float32)
                d_f = d_cached.to(device=vb_vid.device, dtype=torch.float32)
                m_eff = _compute_agreement_aware_alpha(m_f, d_f) if use_anti_ghost_feather else m_f
                blend = (vb_f + (float(var_specs[vi]["strength"]) * m_eff) * d_f).to(dtype=vb_vid.dtype)
                v_eff_vid = torch.where(m_f == 0.0, vb_vid, blend)
                if vb_aud is not None and _is_nested_container(v_b):
                    out_v.append(_rebuild_nested(v_b, [v_eff_vid, vb_aud.clone()]))
                elif vb_aud is not None:
                    out_v.append([v_eff_vid, vb_aud.clone()])
                else:
                    out_v.append(v_eff_vid)
            return out_v

        step = 0
        while step < total_steps:
            sigma_hat = sigmas_f32[step]
            sigma_next = sigmas_f32[step + 1]
            dt = sigma_next - sigma_hat
            sigma_val = float(sigma_hat.item())
            sigma_next_val = float(sigma_next.item())
            if sigma_val <= 0.0:
                step += 1
                continue

            if n_vars == 0 or step < eff_fork:
                # Pre-fork (or Base-only): run Base ONCE
                v_base = _eval_base_single_step(model, dm, x_base, sigma_val, ctx_base, payload_base, base_topts)
                if use_cfg and ctx_neg is not None and payload_neg is not None:
                    v_neg = _eval_base_single_step(model, dm, x_base, sigma_val, ctx_neg, payload_neg, base_topts)
                    v_base = _cfg_combine_latent(v_neg, v_base, float(cfg))
                x0_base = _velocity_to_denoised(x_base, v_base, sigma_val)
                if step_mode == "heun_2nd_order" and sigma_next_val > 0.0:
                    x_base_pred = _euler_step_latent(x_base, x0_base, sigma_hat, dt)
                    v_base_2 = _eval_base_single_step(model, dm, x_base_pred, sigma_next_val, ctx_base, payload_base, base_topts)
                    if use_cfg and ctx_neg is not None and payload_neg is not None:
                        v_neg_2 = _eval_base_single_step(model, dm, x_base_pred, sigma_next_val, ctx_neg, payload_neg, base_topts)
                        v_base_2 = _cfg_combine_latent(v_neg_2, v_base_2, float(cfg))
                    x_base = _heun_step_latent(x_base, v_base, v_base_2, dt)
                elif step_mode == "lcm_ancestral":
                    eps_step = (
                        _lcm_ancestral_step_noise(raw_samples, int(seed), step, load_device)
                        if sigma_next_val > 0.0
                        else None
                    )
                    x_base = _lcm_ancestral_step_latent(x0_base, sigma_next_val, eps_step)
                else:
                    x_base = _euler_step_latent(x_base, x0_base, sigma_hat, dt)
                prefork_steps += 1
                step += 1
                continue

            if not x_vars:
                # Fork all K variations cleanly from x_base at `eff_fork` (snapshot `x_fork_base` + RNG state for bit-exact rewind!)
                if is_audit_mode and eff_rewind_max_count > 0 and x_fork_base is None:
                    x_fork_base = _clone_latent_safe(x_base)
                    fork_cpu_rng_state = torch.get_rng_state().clone()
                    if load_device.type == "cuda" and torch.cuda.is_available():
                        fork_cuda_rng_state = torch.cuda.get_rng_state(load_device).clone()
                x_vars = [_clone_latent_safe(x_base) for _ in range(n_vars)]

            need_audit_this_step = (
                is_audit_mode
                and (audit_step_idx is not None)
                and (step == audit_step_idx)
                and (
                    (audit_passes_run == 0)
                    or (rewind_count < eff_rewind_max_count and audit_passes_run == rewind_count)
                )
            )

            should_compute_lockstep = (
                eff_stride <= 1
                or step == eff_fork
                or step == (total_steps - 1)
                or (need_audit_this_step and eff_rewind_max_count > 0)
                or (((step - eff_fork) % eff_stride) == 0)
                or any(d is None for d in last_delta_vids)
            )

            if should_compute_lockstep:
                run_scout_now = (
                    is_scout_mode
                    and (not mask_sealed)
                    and step == eff_fork
                    and full_scout_vid_idx is not None
                )
                step_halo_idx_list = [full_scout_vid_idx] * n_vars if run_scout_now else halo_vid_idx_list
                step_halo_frac = 1.0 if run_scout_now else max_halo_frac

                v_base, v_vars_raw = run_h3_lockstep_single_step(
                    dm,
                    engine,
                    x_base=x_base,
                    x_vars=x_vars,
                    sigma_val=sigma_val,
                    ctx_base=ctx_base,
                    payload_base=payload_base,
                    ctx_vars=ctx_vars,
                    payload_vars=payload_vars,
                    halo_vid_idx_list=step_halo_idx_list,
                    halo_active_frac=step_halo_frac,
                    transformer_options=base_topts,
                )
                if use_cfg and ctx_neg is not None and payload_neg is not None:
                    v_neg = _eval_base_single_step(model, dm, x_base, sigma_val, ctx_neg, payload_neg, base_topts)
                    v_base = _cfg_combine_latent(v_neg, v_base, float(cfg))
                    v_vars_raw = [_cfg_combine_latent(v_neg, vv, float(cfg)) for vv in v_vars_raw]

                # Tier-1 Pre-Divergence Step-`fork_step` Velocity Scout (+ Base Moving-Foreground 3D Silhouette!)
                if run_scout_now:
                    vb_vid_scout, _, _ = _split_av_parts(v_base)
                    x0_base_scout_vid, _, _ = _split_av_parts(_velocity_to_denoised(x_base, v_base, sigma_val))
                    for vi in range(n_vars):
                        vv_vid_scout, _, _ = _split_av_parts(v_vars_raw[vi])
                        dv_fork_vi = vv_vid_scout.to(dtype=torch.float32) - vb_vid_scout.to(dtype=torch.float32)
                        bm_mask_vi: Optional[torch.Tensor] = None
                        if is_base_motion_scout:
                            bm_mask_vi = extract_base_motion_silhouette_thw(
                                x0_base_scout_vid,
                                user_roi_masks_5d[vi],
                                sensitivity=eff_scout_sensitivity,
                            )
                            base_motion_cells_k_fork += int(bm_mask_vi.sum().item())
                        sealed_core, sealed_alpha, s_info = build_scouted_seam_free_alpha_5d(
                            user_roi_masks_5d[vi],
                            dv_fork_vi,
                            v_base_5d=vb_vid_scout,
                            x0_hat_base_5d=x0_base_scout_vid,
                            base_motion_mask_thw=bm_mask_vi,
                            scout_sensitivity=eff_scout_sensitivity,
                            margin_cells=eff_scout_margin,
                            feather_cells=eff_feather_cells,
                            max_envelope_fraction=eff_max_env_frac,
                            snap_to_dit_tokens=snap_to_dit_tokens,
                            patch_size=dit_patch_hw,
                        )
                        roi_core_masks_5d[vi] = sealed_core
                        roi_masks_5d[vi] = sealed_alpha
                        _, _, roi_idx_new, halo_idx_new = compute_active_video_token_indices(
                            sealed_alpha[0, 0],
                            orig_t,
                            h_patch,
                            w_patch,
                            halo_hops=effective_halo_hops,
                            threshold=0.0,
                            device=load_device,
                        )
                        halo_vid_idx_list[vi] = halo_idx_new
                        roi_fracs[vi] = float(roi_idx_new.numel()) / float(max(1, n_vid_patch))
                        halo_fracs[vi] = float(halo_idx_new.numel()) / float(max(1, n_vid_patch))
                        scout_added_cells_total += int(s_info["scout_added_cells"])
                        scout_rejected_disconnected_total += int(s_info["scout_rejected_disconnected_cells"])
                        scout_cap_trimmed_total += int(s_info["scout_cap_trimmed_cells"])
                    mean_roi_frac = (sum(roi_fracs) / len(roi_fracs)) if roi_fracs else 0.0
                    max_halo_frac = max(halo_fracs) if halo_fracs else 0.0
                    scout_step_ran = True
                    mask_sealed = True
                    mask_sealed_at_step = int(step)

                lockstep_steps += 1

                # Tier-2 Crystallized Differential Rim Audit at `step == k_check - 1` (ZERO extra forward pass!)
                if need_audit_this_step:
                    audit_passes_run += 1
                    vb_aud_vid, _, _ = _split_av_parts(v_base)
                    x0_base_aud_vid, _, _ = _split_av_parts(_velocity_to_denoised(x_base, v_base, sigma_val))
                    pass_leak_cells = 0
                    pass_max_ratio = 0.0
                    pass_recommended = False
                    audit_results: List[Dict[str, Any]] = []
                    for vi in range(n_vars):
                        vv_aud_vid, _, _ = _split_av_parts(v_vars_raw[vi])
                        x0_var_aud_vid, _, _ = _split_av_parts(_velocity_to_denoised(x_vars[vi], v_vars_raw[vi], sigma_val))
                        aud_vi = audit_differential_rim_leaks(
                            user_roi_5d=user_roi_masks_5d[vi],
                            cur_core_5d=roi_core_masks_5d[vi],
                            cur_alpha_5d=roi_masks_5d[vi],
                            x0_hat_base_5d=x0_base_aud_vid,
                            x0_hat_var_5d=x0_var_aud_vid,
                            v_base_5d=vb_aud_vid,
                            v_var_5d=vv_aud_vid,
                            sensitivity=eff_scout_sensitivity,
                        )
                        audit_results.append(aud_vi)
                        pass_leak_cells += int(aud_vi["rim_leak_cells"])
                        pass_max_ratio = max(pass_max_ratio, float(aud_vi["seam_motion_diff_ratio"]))
                        if bool(aud_vi["rewind_recommended"]):
                            pass_recommended = True

                    if audit_passes_run == 1:
                        rewind_rim_leak_cells = int(pass_leak_cells)
                        seam_motion_diff_ratio = round(float(pass_max_ratio), 6)
                        rewind_recommended = bool(pass_recommended)
                    elif pass_recommended:
                        rewind_rim_leak_cells = max(rewind_rim_leak_cells, int(pass_leak_cells))
                        seam_motion_diff_ratio = round(max(seam_motion_diff_ratio, float(pass_max_ratio)), 6)
                        rewind_recommended = True

                    if pass_recommended and rewind_count < eff_rewind_max_count and x_fork_base is not None:
                        step_added_cells = 0
                        new_cores: List[torch.Tensor] = list(roi_core_masks_5d)
                        new_alphas: List[torch.Tensor] = list(roi_masks_5d)
                        for vi, aud_vi in enumerate(audit_results):
                            if not bool(aud_vi["rewind_recommended"]):
                                continue
                            c_new, a_new, r_info = build_rewound_seam_free_alpha_5d(
                                cur_core_5d=roi_core_masks_5d[vi],
                                leak_mask_thw=aud_vi["leak_mask_thw"],
                                score_thw=aud_vi["combined_score_thw"],
                                margin_cells=eff_scout_margin,
                                harmonization_margin_cells=2,
                                feather_cells=eff_feather_cells,
                                max_envelope_fraction=eff_max_env_frac,
                                snap_to_dit_tokens=snap_to_dit_tokens,
                                patch_size=dit_patch_hw,
                            )
                            added_vi = int(r_info["rewind_added_cells"])
                            if added_vi > 0:
                                new_cores[vi] = c_new
                                new_alphas[vi] = a_new
                                step_added_cells += added_vi

                        if step_added_cells > 0:
                            for vi in range(n_vars):
                                roi_core_masks_5d[vi] = new_cores[vi]
                                roi_masks_5d[vi] = new_alphas[vi]
                                _, _, roi_idx_new, halo_idx_new = compute_active_video_token_indices(
                                    new_alphas[vi][0, 0],
                                    orig_t,
                                    h_patch,
                                    w_patch,
                                    halo_hops=effective_halo_hops,
                                    threshold=0.0,
                                    device=load_device,
                                )
                                halo_vid_idx_list[vi] = halo_idx_new
                                roi_fracs[vi] = float(roi_idx_new.numel()) / float(max(1, n_vid_patch))
                                halo_fracs[vi] = float(halo_idx_new.numel()) / float(max(1, n_vid_patch))
                            mean_roi_frac = (sum(roi_fracs) / len(roi_fracs)) if roi_fracs else 0.0
                            max_halo_frac = max(halo_fracs) if halo_fracs else 0.0

                            # CLEAN REWIND TO `x_fork` (`k = eff_fork`) + EXACT RNG RESTORE -> bit-exact Base vs K=0!
                            x_base = _clone_latent_safe(x_fork_base)
                            x_vars = [_clone_latent_safe(x_fork_base) for _ in range(n_vars)]
                            if fork_cpu_rng_state is not None:
                                torch.set_rng_state(fork_cpu_rng_state.clone())
                            if fork_cuda_rng_state is not None and load_device.type == "cuda" and torch.cuda.is_available():
                                torch.cuda.set_rng_state(fork_cuda_rng_state.clone(), load_device)
                            last_delta_vids = [None] * n_vars
                            rewind_added_cells_total += int(step_added_cells)
                            rewind_replay_steps += int(step - eff_fork + 1)
                            rewind_count += 1
                            rewind_triggered = True
                            mask_sealed = True
                            mask_sealed_at_step = int(eff_fork)
                            step = int(eff_fork)
                            continue

                v_vars_eff: List[Any] = []
                for vi in range(n_vars):
                    v_eff, delta_vid = _apply_variation_velocity_lock(
                        v_base,
                        v_vars_raw[vi],
                        roi_masks_5d[vi],
                        strength=float(var_specs[vi]["strength"]),
                        lock_audio_to_base=bool(lock_audio_to_base),
                        anti_ghost_feather=use_anti_ghost_feather,
                    )
                    last_delta_vids[vi] = delta_vid.detach()
                    v_vars_eff.append(v_eff)
            else:
                # Strided step: compute Base ONCE and reconstruct variations via cached Δv inside ROI
                v_base = _eval_base_single_step(model, dm, x_base, sigma_val, ctx_base, payload_base, base_topts)
                if use_cfg and ctx_neg is not None and payload_neg is not None:
                    v_neg = _eval_base_single_step(model, dm, x_base, sigma_val, ctx_neg, payload_neg, base_topts)
                    v_base = _cfg_combine_latent(v_neg, v_base, float(cfg))
                v_vars_eff = _reconstruct_strided_vars(v_base)
                strided_skip_steps += 1

            # Advance Base + all K variations with the selected flow-matching step integrator
            x0_base = _velocity_to_denoised(x_base, v_base, sigma_val)
            if step_mode == "heun_2nd_order" and sigma_next_val > 0.0:
                x_base_pred = _euler_step_latent(x_base, x0_base, sigma_hat, dt)
                x_vars_pred = [
                    _euler_step_latent(x_vars[vi], _velocity_to_denoised(x_vars[vi], v_vars_eff[vi], sigma_val), sigma_hat, dt)
                    for vi in range(n_vars)
                ]
                if should_compute_lockstep:
                    v_base_2, v_vars_raw_2 = run_h3_lockstep_single_step(
                        dm,
                        engine,
                        x_base=x_base_pred,
                        x_vars=x_vars_pred,
                        sigma_val=sigma_next_val,
                        ctx_base=ctx_base,
                        payload_base=payload_base,
                        ctx_vars=ctx_vars,
                        payload_vars=payload_vars,
                        halo_vid_idx_list=halo_vid_idx_list,
                        halo_active_frac=max_halo_frac,
                        transformer_options=base_topts,
                    )
                    if use_cfg and ctx_neg is not None and payload_neg is not None:
                        v_neg_2 = _eval_base_single_step(model, dm, x_base_pred, sigma_next_val, ctx_neg, payload_neg, base_topts)
                        v_base_2 = _cfg_combine_latent(v_neg_2, v_base_2, float(cfg))
                        v_vars_raw_2 = [_cfg_combine_latent(v_neg_2, vv, float(cfg)) for vv in v_vars_raw_2]
                    v_vars_eff_2: List[Any] = []
                    for vi in range(n_vars):
                        v_eff_2, _ = _apply_variation_velocity_lock(
                            v_base_2,
                            v_vars_raw_2[vi],
                            roi_masks_5d[vi],
                            strength=float(var_specs[vi]["strength"]),
                            lock_audio_to_base=bool(lock_audio_to_base),
                            anti_ghost_feather=use_anti_ghost_feather,
                        )
                        v_vars_eff_2.append(v_eff_2)
                else:
                    v_base_2 = _eval_base_single_step(model, dm, x_base_pred, sigma_next_val, ctx_base, payload_base, base_topts)
                    if use_cfg and ctx_neg is not None and payload_neg is not None:
                        v_neg_2 = _eval_base_single_step(model, dm, x_base_pred, sigma_next_val, ctx_neg, payload_neg, base_topts)
                        v_base_2 = _cfg_combine_latent(v_neg_2, v_base_2, float(cfg))
                    v_vars_eff_2 = _reconstruct_strided_vars(v_base_2)
                x_base = _heun_step_latent(x_base, v_base, v_base_2, dt)
                for vi in range(n_vars):
                    x_vars[vi] = _heun_step_latent(x_vars[vi], v_vars_eff[vi], v_vars_eff_2[vi], dt)
            elif step_mode == "lcm_ancestral":
                # Share one deterministic eps_step across Base and all K variations -> exact 0.0 outside-ROI & audio lock!
                eps_step = (
                    _lcm_ancestral_step_noise(raw_samples, int(seed), step, load_device)
                    if sigma_next_val > 0.0
                    else None
                )
                x_base = _lcm_ancestral_step_latent(x0_base, sigma_next_val, eps_step)
                for vi in range(n_vars):
                    x0_v = _velocity_to_denoised(x_vars[vi], v_vars_eff[vi], sigma_val)
                    x_vars[vi] = _lcm_ancestral_step_latent(x0_v, sigma_next_val, eps_step)
            else:
                x_base = _euler_step_latent(x_base, x0_base, sigma_hat, dt)
                for vi in range(n_vars):
                    x0_v = _velocity_to_denoised(x_vars[vi], v_vars_eff[vi], sigma_val)
                    x_vars[vi] = _euler_step_latent(x_vars[vi], x0_v, sigma_hat, dt)

            # Invariant: α(t, y, x) is strictly SEALED from `k = eff_fork` across the full final trajectory!
            step += 1

        # If fork_step >= total_steps (no post-fork steps ran), materialize x_vars as exact copies of x_base
        if n_vars > 0 and not x_vars:
            x_vars = [_clone_latent_safe(x_base) for _ in range(n_vars)]

        # Apply `process_latent_out` (undoes audio_scale cleanly in ComfyUI!)
        def _finalize_latent(lat_obj: Any) -> Any:
            out_obj = lat_obj
            if hasattr(inner_model, "process_latent_out"):
                out_obj = inner_model.process_latent_out(out_obj)
            try:
                import comfy.model_management as comfy_mm  # type: ignore

                out_obj = _latent_to_device_dtype(out_obj, comfy_mm.intermediate_device(), torch.float32)
            except Exception:
                out_obj = _latent_to_device_dtype(out_obj, torch.device("cpu"), torch.float32)
            return out_obj

        final_base = _finalize_latent(x_base)
        final_vars = [_finalize_latent(xv) for xv in x_vars]

        # Measure exact outside-ROI background drift, 4D stereo audio drift, and inside-ROI divergence!
        fb_vid, fb_aud, _ = _split_av_parts(final_base)
        outside_bg_max_abs = 0.0
        audio_max_abs = 0.0
        var_roi_mean_diffs: List[float] = []
        for vi, fv in enumerate(final_vars):
            fv_vid, fv_aud, _ = _split_av_parts(fv)
            m_cpu = roi_masks_5d[vi].to(device=fb_vid.device)
            outside_mask = (m_cpu == 0.0).expand_as(fb_vid)
            inside_mask = (m_cpu > 0.0).expand_as(fb_vid)
            diff_v = (fv_vid - fb_vid).abs()
            if bool(outside_mask.any().item()):
                outside_bg_max_abs = max(outside_bg_max_abs, float(diff_v[outside_mask].max().item()))
            if bool(inside_mask.any().item()):
                var_roi_mean_diffs.append(round(float(diff_v[inside_mask].mean().item()), 6))
            else:
                var_roi_mean_diffs.append(0.0)
            if fb_aud is not None and fv_aud is not None:
                audio_max_abs = max(audio_max_abs, float((fv_aud - fb_aud).abs().max().item()))

        peak_vram_gib = 0.0
        if load_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(load_device)
            peak_vram_gib = round(float(torch.cuda.max_memory_allocated(load_device)) / float(1024 ** 3), 4)

        wall_s = round(time.perf_counter() - t_start, 4)

        def _wrap_latent(samples_obj: Any) -> Dict[str, Any]:
            d = dict(latent_image)
            d.pop("downscale_ratio_spacial", None)
            d.pop("downscale_ratio_temporal", None)
            d["samples"] = samples_obj
            return d

        base_out = _wrap_latent(final_base)
        var_outs: List[Dict[str, Any]] = [_wrap_latent(fv) for fv in final_vars]
        while len(var_outs) < MAX_VARIATIONS:
            var_outs.append(base_out)

        core_fraction = (
            sum(float((m > 0.0).float().mean().item()) for m in roi_core_masks_5d) / len(roi_core_masks_5d)
            if roi_core_masks_5d
            else 0.0
        )
        active_support_fraction = (
            sum(float((m > 0.0).float().mean().item()) for m in roi_masks_5d) / len(roi_masks_5d)
            if roi_masks_5d
            else 0.0
        )
        feather_fraction = (
            sum(
                float(((a > 0.0) & (c == 0.0)).float().mean().item())
                for c, a in zip(roi_core_masks_5d, roi_masks_5d)
            )
            / len(roi_masks_5d)
            if roi_masks_5d
            else 0.0
        )
        max_alpha_grad = (
            max(compute_alpha_max_grad(a) for a in roi_masks_5d)
            if roi_masks_5d
            else 0.0
        )
        partial_dit_token_count = (
            sum(
                count_partial_dit_tokens_thw(a[0, 0], patch_h=dit_patch_hw[0], patch_w=dit_patch_hw[1])
                for a in roi_masks_5d
            )
            if roi_masks_5d
            else 0
        )

        telemetry = {
            "schema": "mainodes.h3.lockstep_variation_batch/1",
            "wall_s": wall_s,
            "peak_vram_gib": peak_vram_gib,
            "num_variations": n_vars,
            "variation_labels": [s["label"] for s in var_specs],
            "total_steps": total_steps,
            "fork_step": eff_fork,
            "fork_schedule_mode": fork_meta["fork_schedule_mode"],
            "fork_step_requested": fork_meta["fork_step_requested"],
            "fork_step_effective": fork_meta["fork_step_effective"],
            "fork_sigma_effective": fork_meta["fork_sigma_effective"],
            "fork_unshifted_t_effective": fork_meta["fork_unshifted_t_effective"],
            "schedule_shift_detected": fork_meta["schedule_shift_detected"],
            "fork_step_clamped": fork_meta["fork_step_clamped"],
            "sampler_step_mode": step_mode,
            "schedule_sigmas_preview": fork_meta["schedule_sigmas_preview"],
            "seam_mode": eff_seam_mode,
            "seam_mode_requested": req_seam_mode,
            "boundary_context_tokens": int(eff_boundary_ctx_tokens),
            "feather_cells": eff_feather_cells,
            "roi_feather_cells": eff_feather_cells,
            "dit_token_snapped": bool(snap_to_dit_tokens),
            "partial_dit_token_count": int(partial_dit_token_count),
            "scout_sensitivity": eff_scout_sensitivity,
            "scout_margin_cells": eff_scout_margin,
            "max_envelope_fraction": eff_max_env_frac,
            "scout_step_ran": bool(scout_step_ran),
            "scout_added_cells": int(scout_added_cells_total),
            "scout_rejected_disconnected_cells": int(scout_rejected_disconnected_total),
            "scout_cap_trimmed_cells": int(scout_cap_trimmed_total),
            "base_motion_cells_k_fork": int(base_motion_cells_k_fork),
            "rewind_max_count": int(eff_rewind_max_count),
            "rewind_check_step": rewind_check_step,
            "seam_motion_diff_ratio": round(float(seam_motion_diff_ratio), 6),
            "rewind_rim_leak_cells": int(rewind_rim_leak_cells),
            "rewind_recommended": bool(rewind_recommended),
            "rewind_triggered": bool(rewind_triggered),
            "rewind_count": int(rewind_count),
            "rewind_added_cells": int(rewind_added_cells_total),
            "rewind_replay_steps": int(rewind_replay_steps),
            "core_fraction": round(core_fraction, 6),
            "feather_fraction": round(feather_fraction, 6),
            "active_support_fraction": round(active_support_fraction, 6),
            "max_alpha_grad": max_alpha_grad,
            "mask_sealed_at_step": mask_sealed_at_step,
            "late_step_mask_mutations": int(late_step_mask_mutations),
            "elastic_auto_grow": bool(elastic_auto_grow),
            "elastic_auto_grow_routed_to_scout": bool(elastic_routed_to_scout),
            "elastic_cells_grown": int(scout_added_cells_total) if bool(elastic_auto_grow) else 0,
            "elastic_steps_grown": (1 if (bool(elastic_auto_grow) and scout_added_cells_total > 0) else 0),
            "elastic_initial_active_frac": round(initial_core_frac, 6),
            "elastic_final_active_frac": round(core_fraction, 6),
            "step_stride": eff_stride,
            "prefork_steps": prefork_steps,
            "lockstep_steps": lockstep_steps,
            "strided_skip_steps": strided_skip_steps,
            "active_token_frac": round(mean_roi_frac, 6),
            "halo_active_token_frac": round(max_halo_frac, 6),
            "halo_hops": int(halo_hops),
            "effective_halo_hops": int(effective_halo_hops),
            "dense_fallback_threshold": float(dense_fallback_threshold),
            "dense_fallback_triggered": bool(max_halo_frac > float(dense_fallback_threshold)),
            "ffn_packed_calls": int(engine.telemetry["ffn_packed_calls"]),
            "ffn_packed_tokens_saved": int(engine.telemetry["ffn_packed_tokens_saved"]),
            "sparse_roi_calls": int(engine.telemetry["sparse_roi_calls"]),
            "dense_variation_calls": int(engine.telemetry["dense_variation_calls"]),
            "w_i8_reuses": int(engine.telemetry["w_i8_reuses"]),
            "max_live_kv_blocks": int(engine.telemetry["max_live_kv_blocks"]),
            "live_kv_blocks_after": int(engine.telemetry["live_kv_blocks"]),
            "kv_blocks_freed": int(engine.telemetry["kv_blocks_freed"]),
            "outside_bg_max_abs_err": outside_bg_max_abs,
            "audio_max_abs_err": audio_max_abs,
            "variation_roi_mean_abs_diff": var_roi_mean_diffs,
            "blocks_restored": bool(engine.telemetry["blocks_restored"]),
            "used_auto_mask_box": roi_mask is None and all(s["roi_mask"] is None for s in var_specs),
        }
        return (
            base_out,
            var_outs[0],
            var_outs[1],
            var_outs[2],
            var_outs[3],
            json.dumps(telemetry, separators=(",", ":"), ensure_ascii=False),
        )


def _cfg_combine_latent(v_uncond: Any, v_cond: Any, cfg: float) -> Any:
    if _is_nested_container(v_cond):
        return _rebuild_nested(
            v_cond,
            [u + float(cfg) * (c - u) for u, c in zip(v_uncond.unbind(), v_cond.unbind())],
        )
    if isinstance(v_cond, (list, tuple)):
        return [u + float(cfg) * (c - u) for u, c in zip(v_uncond, v_cond)]
    return v_uncond + float(cfg) * (v_cond - v_uncond)


NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "MAINodes_H3VariationPromptStack": MAINodes_H3VariationPromptStack,
    "MAINodes_H3LockstepVariationBatchSampler": MAINodes_H3LockstepVariationBatchSampler,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "MAINodes_H3VariationPromptStack": "H3 Variation Prompt Stack (1-4)",
    "MAINodes_H3LockstepVariationBatchSampler": "H3 Lockstep Sparse-ROI Variation Batch Sampler",
}

__all__ = [
    "CATEGORY_LOCKSTEP",
    "DEFAULT_AUTO_MASK_BOX",
    "DEFAULT_BOUNDARY_CONTEXT_TOKENS",
    "DEFAULT_DENSE_FALLBACK_THRESHOLD",
    "DEFAULT_FEATHER_CELLS",
    "DEFAULT_MAX_ENVELOPE_FRACTION",
    "DEFAULT_REWIND_MAX_COUNT",
    "DEFAULT_ROI_FEATHER_CELLS",
    "DEFAULT_SCOUT_MARGIN_CELLS",
    "DEFAULT_SCOUT_SENSITIVITY",
    "DEFAULT_SEAM_MODE",
    "DEFAULT_SOFT_FEATHER_CELLS",
    "FORK_SCHEDULE_MODES",
    "H3LockstepBlockEngine",
    "LEGACY_SEAM_MODE_ALIASES",
    "MAINodes_H3LockstepVariationBatchSampler",
    "MAINodes_H3VariationPromptStack",
    "MAX_VARIATIONS",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "REWIND_ENERGY_RATIO_THRESHOLD",
    "REWIND_LEAK_CELLS_THRESHOLD",
    "SAMPLER_STEP_MODES",
    "SEAM_MODES",
    "VARIATION_STACK_SOCKET",
    "audit_differential_rim_leaks",
    "build_rewound_seam_free_alpha_5d",
    "build_scouted_seam_free_alpha_5d",
    "compute_alpha_max_grad",
    "compute_feathered_roi_mask_5d",
    "count_partial_dit_tokens_thw",
    "elastic_auto_grow_step",
    "extract_base_motion_silhouette_thw",
    "parse_auto_mask_box",
    "resolve_lockstep_fork_step",
    "run_h3_lockstep_single_step",
    "snap_mask_to_dit_tokens_thw",
]
