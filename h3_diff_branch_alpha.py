# SPDX-License-Identifier: GPL-3.0-or-later
"""Alpha: Same-Seed Multi-Branch Diff-TeaCache + Prefix-Fork + Active-Mask Outside-Lock.

Standalone zero-risk node `MAINodes_H3DiffBranchCache` ("H3 Same-Seed Diff-Branch Cache (Alpha)"):
  - `bypass` (or `enabled=False`): strict object identity (`out_model is model`), 0 clones.
  - `record_base`: chains `set_model_unet_function_wrapper`, caches per-branch `v_base[(branch, step)]`
    (CPU FP16/BF16 when `offload_to_cpu=True`) and optional `x_fork` at `fork_step >= 0`.
  - `replay_diff_branch`: Base-Anchored Diff-TeaCache (`v_out = v_base + Δv_cached`) on strided steps,
    optional 2D/3D SAM2/SAM3 `active_mask` outside-lock (exact 0.0 drift vs Base), and Phase-2
    Active-Token Delta Packing telemetry (`active_token_fraction`, `active_mask_indices_ready`).
"""
from __future__ import annotations

import json
import math
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    from .brick_dials_ops import adapt_spatial_temporal_mask_to_video_tokens
except ImportError:  # pragma: no cover - direct test import
    from brick_dials_ops import adapt_spatial_temporal_mask_to_video_tokens

CATEGORY_DIFF_BRANCH: str = "MAINodes/KVDeck Text Bricks"
DIFF_BRANCH_CACHE_SOCKET: str = "H3_DIFF_BRANCH_CACHE"
DIFF_BRANCH_MODES: Tuple[str, ...] = ("bypass", "record_base", "replay_diff_branch")
DEFAULT_FFN_PACK_DENSE_THRESHOLD: float = 0.60


def _canonical_branch_kind(cond_or_uncond: Any) -> str:
    if cond_or_uncond is None:
        return "positive"
    if isinstance(cond_or_uncond, str):
        return cond_or_uncond
    if isinstance(cond_or_uncond, int):
        return "positive" if cond_or_uncond == 0 else ("negative" if cond_or_uncond == 1 else f"branch_{cond_or_uncond}")
    if isinstance(cond_or_uncond, (list, tuple)) and cond_or_uncond:
        if len(cond_or_uncond) == 1:
            v = int(cond_or_uncond[0])
            return "positive" if v == 0 else ("negative" if v == 1 else f"branch_{v}")
        return "branch_" + "_".join(str(int(v)) for v in cond_or_uncond)
    return "positive"


def _extract_sigma(timestep: Any) -> Optional[float]:
    if timestep is None:
        return None
    if torch.is_tensor(timestep):
        return float(timestep.detach().reshape(-1)[0].item()) if timestep.numel() > 0 else None
    try:
        return float(timestep)
    except (TypeError, ValueError):
        return None


def _is_nested_tensor(obj: Any) -> bool:
    return (not torch.is_tensor(obj)) and hasattr(obj, "unbind") and callable(obj.unbind)


def _is_tensor_or_nested(obj: Any) -> bool:
    return torch.is_tensor(obj) or _is_nested_tensor(obj)


def _rebuild_nested(orig_nt: Any, parts: Sequence[torch.Tensor]) -> Any:
    cls = type(orig_nt)
    if hasattr(cls, "from_tensors") and callable(cls.from_tensors):
        return cls.from_tensors(list(parts))
    return cls(list(parts))


def _pack_for_storage(t: Any, offload_to_cpu: bool) -> Any:
    if _is_nested_tensor(t):
        return tuple(_pack_for_storage(p, offload_to_cpu) for p in t.unbind())
    out = t.detach()
    if offload_to_cpu:
        dt = out.dtype if out.dtype in (torch.float16, torch.bfloat16) else torch.float16
        return out.to(device="cpu", dtype=dt, non_blocking=False).contiguous()
    return out.clone()


def _unpack_to_like(stored: Any, ref: Any) -> Any:
    if isinstance(stored, tuple) and _is_nested_tensor(ref):
        ref_parts = list(ref.unbind())
        if len(stored) != len(ref_parts):
            return None
        return _rebuild_nested(ref, [s.to(device=r.device, dtype=r.dtype) for s, r in zip(stored, ref_parts)])
    if torch.is_tensor(stored) and torch.is_tensor(ref):
        return stored.to(device=ref.device, dtype=ref.dtype)
    return None


def _shapes_match(a: Any, b: Any) -> bool:
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape == b.shape
    pa = list(a.unbind()) if _is_nested_tensor(a) else (list(a) if isinstance(a, tuple) else None)
    pb = list(b.unbind()) if _is_nested_tensor(b) else (list(b) if isinstance(b, tuple) else None)
    return pa is not None and pb is not None and len(pa) == len(pb) and all(x.shape == y.shape for x, y in zip(pa, pb))


def dilate_mask_3d_spatial(mask_thw: torch.Tensor, hops: int = 1) -> torch.Tensor:
    """Dilate a 3D `(T, H, W)` boolean mask by `hops` spatial 3x3 max-pool iterations."""
    if mask_thw.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) mask, got shape {tuple(mask_thw.shape)}")
    cur = mask_thw.bool()
    n_hops = max(0, int(hops))
    if n_hops == 0 or not bool(cur.any().item()):
        return cur
    x = cur.unsqueeze(1).to(dtype=torch.float32)
    for _ in range(n_hops):
        x = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
    return (x.squeeze(1) > 0.5).to(dtype=torch.bool)


def compute_active_video_token_indices(
    active_mask: torch.Tensor,
    lt: int,
    h_patch: int,
    w_patch: int,
    *,
    halo_hops: int = 0,
    threshold: float = 0.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map 2D/3D/4D ComfyUI `MASK` onto MiniMax-H3 patch-grid video tokens `[T_lat, H_p, W_p]`.

    Returns `(roi_bool_thw, halo_bool_thw, roi_vid_idx, halo_vid_idx)` where `roi_vid_idx` and
    `halo_vid_idx` are 1D `int64` flat video token indices in `[0, lt * h_patch * w_patch)`.
    """
    n_vid = int(lt) * int(h_patch) * int(w_patch)
    flat = adapt_spatial_temporal_mask_to_video_tokens(
        active_mask, n_vid=n_vid, lt=int(lt), latent_h=int(h_patch), latent_w=int(w_patch),
    ).to(dtype=torch.float32)
    roi_thw = (flat > float(threshold)).reshape(int(lt), int(h_patch), int(w_patch))
    halo_thw = dilate_mask_3d_spatial(roi_thw, hops=int(halo_hops))
    if device is not None:
        roi_thw = roi_thw.to(device=device)
        halo_thw = halo_thw.to(device=device)
    roi_vid_idx = torch.nonzero(roi_thw.reshape(-1), as_tuple=False).reshape(-1).to(dtype=torch.long)
    halo_vid_idx = torch.nonzero(halo_thw.reshape(-1), as_tuple=False).reshape(-1).to(dtype=torch.long)
    return roi_thw, halo_thw, roi_vid_idx, halo_vid_idx


def packed_active_token_mlp(
    mlp_module: Any,
    h: torch.Tensor,
    active_idx: torch.Tensor,
    y_base: Optional[torch.Tensor] = None,
    *,
    dense_fallback_threshold: float = DEFAULT_FFN_PACK_DENSE_THRESHOLD,
    stats: Optional[Dict[str, Any]] = None,
    mlp_chunk_tokens: int = 8192,
) -> Tuple[torch.Tensor, bool]:
    """Phase-2 Active-Token FFN Packing (`T246`): run `mlp_module` ONLY on `active_idx` rows.

    Returns `(output, used_packed)`. Automatically falls back to dense `mlp_module(h)` when
    `active_idx.numel() / h.shape[0] > dense_fallback_threshold` so full-frame edits incur
    zero gather/scatter overhead. When `y_base` is supplied, outside-active rows are bit-exact
    copies of `y_base` (`max_abs_err == 0.0`).
    """
    total_tokens = int(h.shape[0])
    n_act = int(active_idx.numel())
    if total_tokens == 0:
        return h.clone(), False
    if n_act == 0:
        if stats is not None:
            stats["ffn_packed_calls"] = int(stats.get("ffn_packed_calls", 0)) + 1
            stats["ffn_packed_tokens_saved"] = int(stats.get("ffn_packed_tokens_saved", 0)) + total_tokens
        return (y_base.clone() if y_base is not None else torch.zeros_like(h)), True

    active_frac = float(n_act) / float(total_tokens)
    if n_act >= total_tokens or active_frac > float(dense_fallback_threshold):
        if total_tokens <= mlp_chunk_tokens:
            return mlp_module(h), False
        out_dense = torch.empty_like(h)
        for s0 in range(0, total_tokens, mlp_chunk_tokens):
            s1 = min(total_tokens, s0 + mlp_chunk_tokens)
            out_dense[s0:s1] = mlp_module(h[s0:s1])
        return out_dense, False

    h_act = h.index_select(0, active_idx)
    if n_act <= mlp_chunk_tokens:
        y_act = mlp_module(h_act)
    else:
        y_act = torch.empty_like(h_act)
        for s0 in range(0, n_act, mlp_chunk_tokens):
            s1 = min(n_act, s0 + mlp_chunk_tokens)
            y_act[s0:s1] = mlp_module(h_act[s0:s1])
    out = y_base.clone() if y_base is not None else torch.zeros_like(h)
    out.index_copy_(0, active_idx, y_act)
    if stats is not None:
        stats["ffn_packed_calls"] = int(stats.get("ffn_packed_calls", 0)) + 1
        stats["ffn_packed_tokens_saved"] = int(stats.get("ffn_packed_tokens_saved", 0)) + (total_tokens - n_act)
    return out, True


class H3BaseBranchCache:
    """Thread-safe container for Base branch predictions `v_base` and optional `x_fork`."""

    def __init__(self, *, offload_to_cpu: bool = True, fork_step: int = -1) -> None:
        self._lock = threading.RLock()
        self.offload_to_cpu: bool = bool(offload_to_cpu)
        self.fork_step: int = int(fork_step)
        self.v_base: Dict[Tuple[str, int], Any] = {}
        self.sigmas: Dict[int, float] = {}
        self.step_count: int = 0
        self.x_fork: Optional[Any] = None
        self.x_fork_step: Optional[int] = None
        self.x_fork_sigma: Optional[float] = None
        self.stats: Dict[str, Any] = {
            "recorded_entries": 0, "replay_total_calls": 0, "replay_computed_calls": 0,
            "replay_skipped_calls": 0, "replay_fallback_calls": 0, "active_token_fraction": None,
            "active_mask_indices_ready": False, "active_mask_latent_shape": None,
            "active_token_count": None, "total_video_tokens": None,
            "ffn_packed_calls": 0, "ffn_packed_tokens_saved": 0,
        }

    def store_base(self, branch_kind: str, step_idx: int, v_pred: Any, *, sigma: Optional[float] = None) -> None:
        packed = _pack_for_storage(v_pred, self.offload_to_cpu)
        with self._lock:
            self.v_base[(str(branch_kind), int(step_idx))] = packed
            if sigma is not None:
                self.sigmas[int(step_idx)] = float(sigma)
            self.step_count = max(self.step_count, int(step_idx) + 1)
            self.stats["recorded_entries"] = len(self.v_base)

    def get_base(
        self, branch_kind: str, step_idx: int, *, device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None, like: Any = None,
    ) -> Optional[Any]:
        with self._lock:
            t = self.v_base.get((str(branch_kind), int(step_idx)))
        if t is None:
            return None
        if like is not None:
            return _unpack_to_like(t, like)
        if isinstance(t, tuple):
            return tuple(p.to(device=device, dtype=dtype) for p in t)
        return t.to(device=device, dtype=dtype)

    def store_fork_latent(self, step_idx: int, x_in: Any, *, sigma: Optional[float] = None) -> None:
        packed = _pack_for_storage(x_in, self.offload_to_cpu)
        with self._lock:
            if self.x_fork is None:
                self.x_fork = packed
                self.x_fork_step = int(step_idx)
                self.x_fork_sigma = float(sigma) if sigma is not None else None

    def has_entries(self) -> bool:
        with self._lock:
            return bool(self.v_base)

    def update_stats(self, **kwargs: Any) -> None:
        with self._lock:
            self.stats.update(kwargs)

    def bump_stat(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self.stats[key] = int(self.stats.get(key, 0)) + int(delta)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "offload_to_cpu": self.offload_to_cpu, "fork_step": self.fork_step,
                "has_x_fork": self.x_fork is not None, "x_fork_step": self.x_fork_step,
                "x_fork_sigma": self.x_fork_sigma, "step_count": self.step_count,
                "branches": sorted({b for b, _ in self.v_base}), "entries": len(self.v_base),
                "stats": dict(self.stats),
            }


def _should_compute_step(step_idx: int, *, stride: int, warmup_steps: int, tail_steps: int, total_steps: int) -> bool:
    if stride <= 1 or step_idx < warmup_steps or (tail_steps > 0 and step_idx >= (total_steps - tail_steps)):
        return True
    return ((step_idx - warmup_steps) % stride) == 0


def _apply_active_mask_lock(
    v_base: Any,
    v_pred: Any,
    active_mask: torch.Tensor,
    mask_cache: Dict[Tuple[int, ...], torch.Tensor],
    base_cache: H3BaseBranchCache,
    c_dict: Optional[Dict[str, Any]] = None,
) -> Any:
    if _is_nested_tensor(v_base) and _is_nested_tensor(v_pred):
        b_parts = v_base.unbind()
        p_parts = v_pred.unbind()
        # In multimodal AV NestedTensors (5D video + 4D stereo H3 audio), mask strictly 5D video
        # and pass 4D stereo audio untouched; fall back to 4D only for image-only batches.
        target_ndims = (5,) if any(bp.ndim == 5 for bp in b_parts) else (4,)
        out_parts = [
            _apply_active_mask_lock(bp, pp, active_mask, mask_cache, base_cache) if bp.ndim in target_ndims else pp
            for bp, pp in zip(b_parts, p_parts)
        ]
        return _rebuild_nested(v_pred, out_parts)
    shape = tuple(v_base.shape)
    if len(shape) == 3 and shape[1] == 1 and isinstance(c_dict, dict):
        latent_shapes = c_dict.get("latent_shapes")
        if isinstance(latent_shapes, (list, tuple)) and latent_shapes:
            b_sz, total_elems = int(shape[0]), int(shape[2])
            parsed = [tuple(int(d) for d in s) for s in latent_shapes if isinstance(s, (list, tuple)) and len(s) >= 2]
            if len(parsed) == len(latent_shapes) and any(len(s) in (4, 5) for s in parsed):
                target_ndims = (5,) if any(len(s) == 5 for s in parsed) else (4,)
                elem_counts = [math.prod(s[1:]) for s in parsed]
                if sum(elem_counts) <= total_elems:
                    out_slices = []
                    offset = 0
                    for s, n_el in zip(parsed, elem_counts):
                        sl_b = v_base[:, :, offset : offset + n_el]
                        sl_p = v_pred[:, :, offset : offset + n_el]
                        if len(s) in target_ndims:
                            locked = _apply_active_mask_lock(
                                sl_b.reshape((b_sz, *s[1:])),
                                sl_p.reshape((b_sz, *s[1:])),
                                active_mask, mask_cache, base_cache,
                            )
                            out_slices.append(locked.reshape((b_sz, 1, n_el)))
                        else:
                            out_slices.append(sl_p)
                        offset += n_el
                    if offset < total_elems:
                        out_slices.append(v_pred[:, :, offset:])
                    return torch.cat(out_slices, dim=-1)
    if len(shape) == 5:
        _, _, lt, lh, lw = shape
        key, view_shape = (lt, lh, lw), (1, 1, lt, lh, lw)
    elif len(shape) == 4:
        _, _, lh, lw = shape
        lt, key, view_shape = 1, (1, lh, lw), (1, 1, lh, lw)
    else:
        raise ValueError(f"active_mask requires 4D/5D latent, got shape {shape}")

    m_cpu = mask_cache.get(key)
    if m_cpu is None:
        flat = adapt_spatial_temporal_mask_to_video_tokens(
            active_mask, n_vid=lt * lh * lw, lt=lt, latent_h=lh, latent_w=lw,
        ).to(dtype=torch.float32)
        m_cpu = flat.reshape(view_shape)
        mask_cache[key] = m_cpu
        active_cnt, total_cnt = int((flat > 0.0).sum().item()), int(flat.numel())
        base_cache.update_stats(
            active_token_fraction=(float(active_cnt) / float(total_cnt)) if total_cnt > 0 else 0.0,
            active_mask_indices_ready=True, active_mask_latent_shape=list(key),
            active_token_count=active_cnt, total_video_tokens=total_cnt,
        )
    m = m_cpu.to(device=v_base.device, dtype=v_base.dtype)
    return torch.where(m == 0.0, v_base, v_base + m * (v_pred - v_base))


def _call_underlying(prev_wrapper: Any, apply_model: Any, params: Dict[str, Any]) -> Any:
    return prev_wrapper(apply_model, params) if prev_wrapper is not None else apply_model(params["input"], params["timestep"], **params["c"])


def _build_record_wrapper(prev_wrapper: Any, cache: H3BaseBranchCache) -> Any:
    lock = threading.Lock()
    step_by_branch: Dict[str, int] = {}

    def _wrapper(apply_model: Any, params: Dict[str, Any]) -> Any:
        branch = _canonical_branch_kind(params.get("cond_or_uncond"))
        sigma = _extract_sigma(params.get("timestep"))
        with lock:
            step_idx = step_by_branch.get(branch, 0)
            step_by_branch[branch] = step_idx + 1
        x_in = params.get("input")
        if cache.fork_step >= 0 and step_idx == cache.fork_step and _is_tensor_or_nested(x_in):
            cache.store_fork_latent(step_idx, x_in, sigma=sigma)
        v_out = _call_underlying(prev_wrapper, apply_model, params)
        if _is_tensor_or_nested(v_out):
            cache.store_base(branch, step_idx, v_out, sigma=sigma)
        return v_out

    return _wrapper


def _build_replay_wrapper(
    prev_wrapper: Any,
    base_cache: H3BaseBranchCache,
    *,
    stride: int,
    warmup_steps: int,
    tail_steps: int,
    delta_ema: float,
    offload_to_cpu: bool,
    total_steps: int,
    active_mask: Optional[torch.Tensor],
) -> Any:
    lock = threading.Lock()
    step_by_branch: Dict[str, int] = {}
    last_delta: Dict[str, Any] = {}
    mask_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _wrapper(apply_model: Any, params: Dict[str, Any]) -> Any:
        branch = _canonical_branch_kind(params.get("cond_or_uncond"))
        with lock:
            step_idx = step_by_branch.get(branch, 0)
            step_by_branch[branch] = step_idx + 1
            cached_delta_raw = last_delta.get(branch)

        base_cache.bump_stat("replay_total_calls", 1)
        x_in = params.get("input")
        compute = _should_compute_step(
            step_idx, stride=stride, warmup_steps=warmup_steps, tail_steps=tail_steps, total_steps=total_steps,
        )

        if not compute and _is_tensor_or_nested(x_in) and cached_delta_raw is not None:
            v_base = base_cache.get_base(branch, step_idx, like=x_in)
            if v_base is not None and _shapes_match(v_base, cached_delta_raw):
                if _is_nested_tensor(v_base):
                    d_nt = _unpack_to_like(cached_delta_raw, v_base)
                    v_recon = _rebuild_nested(v_base, [b + d for b, d in zip(v_base.unbind(), d_nt.unbind())])
                else:
                    v_recon = v_base + cached_delta_raw.to(device=v_base.device, dtype=v_base.dtype)
                if active_mask is not None:
                    v_recon = _apply_active_mask_lock(
                        v_base, v_recon, active_mask, mask_cache, base_cache, c_dict=params.get("c"),
                    )
                base_cache.bump_stat("replay_skipped_calls", 1)
                return v_recon
            base_cache.bump_stat("replay_fallback_calls", 1)
        elif not compute:
            base_cache.bump_stat("replay_fallback_calls", 1)

        base_cache.bump_stat("replay_computed_calls", 1)
        v_pred = _call_underlying(prev_wrapper, apply_model, params)
        if not _is_tensor_or_nested(v_pred):
            return v_pred

        v_base = base_cache.get_base(branch, step_idx, like=v_pred)
        if v_base is not None and _shapes_match(v_base, v_pred):
            if _is_nested_tensor(v_pred):
                raw_parts = [(p - b).detach() for p, b in zip(v_pred.unbind(), v_base.unbind())]
                if isinstance(cached_delta_raw, tuple) and _shapes_match(cached_delta_raw, v_pred) and delta_ema < 1.0:
                    new_parts = [
                        delta_ema * rp + (1.0 - delta_ema) * cp.to(device=rp.device, dtype=rp.dtype)
                        for rp, cp in zip(raw_parts, cached_delta_raw)
                    ]
                else:
                    new_parts = raw_parts
                packed_delta = tuple(_pack_for_storage(p, offload_to_cpu) for p in new_parts)
            else:
                raw_delta = (v_pred - v_base).detach()
                if torch.is_tensor(cached_delta_raw) and cached_delta_raw.shape == raw_delta.shape and delta_ema < 1.0:
                    prev_d = cached_delta_raw.to(device=raw_delta.device, dtype=raw_delta.dtype)
                    new_delta = delta_ema * raw_delta + (1.0 - delta_ema) * prev_d
                else:
                    new_delta = raw_delta
                packed_delta = _pack_for_storage(new_delta, offload_to_cpu)
            with lock:
                last_delta[branch] = packed_delta
            if active_mask is not None:
                return _apply_active_mask_lock(
                    v_base, v_pred, active_mask, mask_cache, base_cache, c_dict=params.get("c"),
                )
        return v_pred

    return _wrapper


class MAINodes_H3DiffBranchCache:
    """Alpha node for Same-Seed Multi-Branch Diff-TeaCache + Prefix-Fork + Active-Mask Lock."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Upstream model. Bypass returns this exact object by identity."}),
                "mode": (list(DIFF_BRANCH_MODES), {"default": "bypass"}),
                "enabled": ("BOOLEAN", {"default": True}),
                "stride": ("INT", {"default": 2, "min": 1, "max": 6}),
                "warmup_steps": ("INT", {"default": 4, "min": 0, "max": 50}),
                "tail_steps": ("INT", {"default": 2, "min": 0, "max": 50}),
                "delta_ema": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "fork_step": ("INT", {"default": -1, "min": -1, "max": 200}),
                "offload_to_cpu": ("BOOLEAN", {"default": True}),
                "total_steps_hint": ("INT", {"default": 25, "min": 1, "max": 200}),
            },
            "optional": {
                "base_cache": (DIFF_BRANCH_CACHE_SOCKET, {"tooltip": "Recorded H3BaseBranchCache for replay_diff_branch."}),
                "active_mask": ("MASK", {"tooltip": "Optional 2D/3D/4D SAM2/SAM3 mask; outside mask is locked 0.0 vs Base."}),
            },
        }

    RETURN_TYPES = ("MODEL", DIFF_BRANCH_CACHE_SOCKET, "STRING")
    RETURN_NAMES = ("model", "base_cache", "receipt")
    FUNCTION = "apply"
    CATEGORY = CATEGORY_DIFF_BRANCH

    def apply(
        self, model: Any, mode: str = "bypass", enabled: bool = True, stride: int = 2, warmup_steps: int = 4,
        tail_steps: int = 2, delta_ema: float = 1.0, fork_step: int = -1, offload_to_cpu: bool = True,
        total_steps_hint: int = 25, base_cache: Optional[H3BaseBranchCache] = None,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Any, Optional[H3BaseBranchCache], str]:
        if mode not in DIFF_BRANCH_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {DIFF_BRANCH_MODES}")

        if (not enabled) or mode == "bypass":
            receipt = {"schema": "mainodes.h3.diff_branch_alpha/1", "mode": "bypass", "enabled": bool(enabled), "bypassed": True}
            return (model, base_cache, json.dumps(receipt, separators=(",", ":"), ensure_ascii=False))

        if mode == "record_base":
            cache = H3BaseBranchCache(offload_to_cpu=offload_to_cpu, fork_step=fork_step)
            patched = model.clone()
            prev = patched.model_options.get("model_function_wrapper")
            patched.set_model_unet_function_wrapper(_build_record_wrapper(prev, cache))
            receipt = {
                "schema": "mainodes.h3.diff_branch_alpha/1", "mode": "record_base", "enabled": True,
                "offload_to_cpu": bool(offload_to_cpu), "fork_step": int(fork_step),
                "chained_previous_wrapper": prev is not None,
            }
            return (patched, cache, json.dumps(receipt, separators=(",", ":"), ensure_ascii=False))

        if base_cache is None or not isinstance(base_cache, H3BaseBranchCache) or not base_cache.has_entries():
            raise ValueError("replay_diff_branch requires a non-empty H3BaseBranchCache recorded by record_base")
        if int(stride) < 1 or int(warmup_steps) < 0 or int(tail_steps) < 0 or int(total_steps_hint) < 1:
            raise ValueError("Invalid schedule parameters for replay_diff_branch")
        if not (0.0 <= float(delta_ema) <= 1.0):
            raise ValueError(f"delta_ema must be in [0.0, 1.0], got {delta_ema!r}")

        eff_total = base_cache.step_count if base_cache.step_count > 0 else int(total_steps_hint)
        patched = model.clone()
        prev = patched.model_options.get("model_function_wrapper")
        patched.set_model_unet_function_wrapper(
            _build_replay_wrapper(
                prev, base_cache, stride=int(stride), warmup_steps=int(warmup_steps), tail_steps=int(tail_steps),
                delta_ema=float(delta_ema), offload_to_cpu=bool(offload_to_cpu),
                total_steps=int(eff_total), active_mask=active_mask,
            )
        )
        receipt = {
            "schema": "mainodes.h3.diff_branch_alpha/1", "mode": "replay_diff_branch", "enabled": True,
            "stride": int(stride), "warmup_steps": int(warmup_steps), "tail_steps": int(tail_steps),
            "delta_ema": float(delta_ema), "offload_to_cpu": bool(offload_to_cpu), "total_steps": int(eff_total),
            "has_active_mask": active_mask is not None, "active_mask_indices_ready": active_mask is not None,
            "chained_previous_wrapper": prev is not None, "base_cache": base_cache.summary(),
        }
        return (patched, base_cache, json.dumps(receipt, separators=(",", ":"), ensure_ascii=False))


NODE_CLASS_MAPPINGS: Dict[str, Any] = {"MAINodes_H3DiffBranchCache": MAINodes_H3DiffBranchCache}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {"MAINodes_H3DiffBranchCache": "H3 Same-Seed Diff-Branch Cache (Alpha)"}
