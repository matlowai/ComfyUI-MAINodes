"""ComfyUI-MAINodes — MiniMax-H3 Acceleration Suite (LiteCa, Spark/Sol/INT8 Attention, AnyFlow 2.0 & Presets).

Zero core ComfyUI edits, zero external package requirements beyond standard ComfyUI + PyTorch,
and safetensors-only weight loading (no pickle / torch.load). Every intervention installs
reversibly onto `model.clone()` and chains cleanly with Dial Rack, BasinDialRack, and Motion Lab.

Included V3 Nodes (5 total):
  1. `H3LiteCa`         — Pure-PyTorch LiteCa-TS feature cache (rank-3 AdaLN SVD + Taylor order-1 +
                          final-layer TTC JVP calibration) native to ComfyUI's `MiniMaxH3Model`
                          (pruned `adaln_t_table` & unpruned `time_embedder`, FL2VA & Ref2VA,
                          CFG=1 & CFG>1, full VRAM & low-VRAM offloaded).
  2. `H3SparkAttn`      — Reversible `optimized_attention_override` supporting Spark-Attn (with the
                          verified `[video | prefix]` `video_start=0` reorder fix + audio/prefix
                          pinning), Sol-Attn, and Dense Comfy-Kitchen INT8, with optional dense
                          warmup steps and automatic TokenRefiner protection.
  3. `H3AnyFlow2LoRA`   — Safetensors-only AnyFlow 2.0 4-step LoRA loader (handles diffusers
                          `[value; gate]` -> ComfyUI `[gate; value]` swap on `mlp.fc1`, Q/K/V
                          fusion on `attn.qkv_proj`, and per-call scoped triangular horizon
                          `BasisHead` on `final_layer` without permanent global class mutation).
  4. `H3AnyFlow2Sigmas` — Exact AnyFlow 2.0 shifted 4-step sigma schedule (`t2va` / `ref2va`).
  5. `H3AccelPreset`    — One-stop preset switcher for ComfyUI Web UI playground workflows covering
                          Base Dense, LiteCa (20st/30st/Fast), Comfy-Kitchen INT8, Spark-Attn
                          (Fidelity / +20% Dense Warmup / +LiteCa Stack), Sol-Attn, Pika H3 Flex
                          6-step LCM, and AnyFlow 2.0 4-step (T2VA / T2VA+Spark / Ref2VA).

Method attributions:
  - LiteCa low-rank AdaLN feature caching + TTC: Mian-Heng Shan (samynhn/LiteCa, arXiv:2612.06318, Apache-2.0)
  - AnyFlow 2.0 triangular horizon-basis distillation: NVIDIA Research (NVlabs/AnyFlow)
"""
from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import dataclass, field
import logging
import math
import re
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

import comfy.ldm.minimax.model as mm_core
import comfy.lora
import comfy.model_management as mm
import comfy.patcher_extension
import comfy.samplers
import folder_paths
import nodes
from comfy.ldm.minimax.model import time_shift_sigma
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

log = logging.getLogger("MAINodes.h3_accel")

# ==============================================================================
#  SHARED CONSTANTS & STEP UTILITIES
# ==============================================================================

PIKA_SIGMAS = (1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0)
ANYFLOW2_NUM_HORIZON_BASIS = 128
ANYFLOW2_SHIFT_VIDEO = 12.0
ANYFLOW2_SHIFT_AUDIO = 3.0
ANYFLOW2_FINAL_STEP_SCALE = {"t2va": 0.5, "ref2va": 0.6}

_LC_MODALITIES = 3
_LC_TTC_SAMPLES = 256
_LC_BOUNDS = (-5.0, 5.0)
_LC_RIDGE = 0.1
_LC_CHECK_ROWS = 32
_LC_CHECK_WARN_REL = 0.15

_LC_TIMELINE_BY_KIND = {
    "text": "video",
    "video": "video",
    "cond": "video_cond",
    "ref_img": "video_cond",
    "audio": "audio",
    "cond_audio": "audio_cond",
    "ref_audio": "audio_cond",
}


def _outside_malloc_graph():
    """Pause ComfyUI's CUDA malloc graph while allocating persistent cache tensors."""
    try:
        import comfy.model_prefetch as _mp
        if hasattr(_mp, "pause_malloc_graph"):
            return _mp.pause_malloc_graph()
    except ImportError:
        pass
    return contextlib.nullcontext()


def _resolve_step_index(transformer_options: dict, sigma_val: float | None = None) -> tuple[int, int]:
    """Return `(step_idx, total_steps)` from `transformer_options`, or `(-1, 0)` if unavailable."""
    ss = transformer_options.get("sample_sigmas")
    if not isinstance(ss, torch.Tensor) or ss.numel() < 2:
        return -1, 0
    if sigma_val is None:
        sig = transformer_options.get("sigmas")
        if isinstance(sig, torch.Tensor) and sig.numel() > 0:
            sigma_val = float(sig.flatten()[0].item())
        else:
            return -1, int(ss.numel() - 1)
    n_steps = int(ss.numel() - 1)
    idx = int((ss[:-1].float() - float(sigma_val)).abs().argmin().item())
    return idx, n_steps


def _resolve_continuous_position(sample_sigmas: torch.Tensor, sigma_val: float) -> tuple[float, int, int]:
    """Map `sigma_val` onto continuous schedule position `[0.0, n_steps]` plus `(step_idx, n_steps)`.

    Snaps float32 `timestep / 1000.0` rounding jitter cleanly onto exact integer schedule knots so
    high-shift (`shift=12.0`) schedules never drift by `1e-4` into the previous step index, while
    still interpolating smoothly in `sigma` for genuine midpoint / Heun / SDE sub-step evaluations.
    """
    ss = sample_sigmas.detach().float().cpu().tolist()
    n_steps = len(ss) - 1
    if n_steps < 1:
        return -1.0, -1, 0
    s = float(sigma_val)
    if s >= ss[0] - 1e-6:
        return 0.0, 0, n_steps
    if s <= ss[-1] + 1e-6:
        return float(n_steps), n_steps - 1, n_steps

    # First check exact-knot proximity (guards against float32 sigma*1000/1000 rounding at shift=12.0).
    best_k = min(range(len(ss)), key=lambda k: abs(ss[k] - s))
    adj_spans = []
    if best_k > 0:
        adj_spans.append(abs(ss[best_k - 1] - ss[best_k]))
    if best_k < n_steps:
        adj_spans.append(abs(ss[best_k] - ss[best_k + 1]))
    local_span = min(adj_spans) if adj_spans else 1.0
    if abs(ss[best_k] - s) <= max(2e-6, 1e-3 * local_span):
        return float(best_k), min(n_steps - 1, best_k), n_steps

    for i in range(n_steps):
        hi, lo = ss[i], ss[i + 1]
        if hi >= s >= lo:
            span = hi - lo
            frac = 0.0 if span <= 1e-12 else (hi - s) / span
            pos = float(i) + frac
            if abs(pos - round(pos)) < 1e-3:
                k = int(round(pos))
                return float(k), min(n_steps - 1, k), n_steps
            return pos, min(n_steps - 1, int(math.floor(pos))), n_steps
    idx = int((sample_sigmas[:-1].float() - s).abs().argmin().item())
    return float(idx), idx, n_steps


def _mod_segments_to_tag_runs(mod_segments: list[tuple[int, int, Any]]) -> list[tuple[int, int, int]]:
    """Collapse `mod_segments` into contiguous `(start, stop, modality_tag)` spans (`0=vis, 1=txt, 2=aud`)."""
    runs: list[tuple[int, int, int]] = []
    for a, b, row in mod_segments:
        if isinstance(row, torch.Tensor):
            tags = (row.view(-1) % _LC_MODALITIES).tolist()
            run_s = 0
            for idx in range(1, len(tags) + 1):
                if idx == len(tags) or tags[idx] != tags[run_s]:
                    tag = int(tags[run_s])
                    if runs and runs[-1][1] == a + run_s and runs[-1][2] == tag:
                        runs[-1] = (runs[-1][0], a + idx, tag)
                    else:
                        runs.append((a + run_s, a + idx, tag))
                    run_s = idx
        else:
            tag = int(row) % _LC_MODALITIES
            if runs and runs[-1][1] == a and runs[-1][2] == tag:
                runs[-1] = (runs[-1][0], b, tag)
            else:
                runs.append((a, b, tag))
    return runs


def _mod_segments_to_t_indices(mod_segments: list[tuple[int, int, Any]], seq_len: int, device: torch.device) -> torch.Tensor:
    """Extract per-token `FinalLayer` timestep index (`mod_row // 3`) as `[seq_len]` LongTensor."""
    out = torch.empty(seq_len, dtype=torch.long, device=device)
    for a, b, row in mod_segments:
        if isinstance(row, torch.Tensor):
            out[a:b] = torch.div(row.to(device=device, dtype=torch.long).view(-1), _LC_MODALITIES, rounding_mode="floor")
        else:
            out[a:b] = int(row) // _LC_MODALITIES
    return out


# ==============================================================================
#  1. PURE-PYTORCH LITECA ENGINE FOR COMFYUI MINIMAX-H3
# ==============================================================================

LITECA_SPEED_RUNS: dict[str, tuple[int, int]] = {
    "quality": (1, 25),
    "balanced": (2, 16),
    "fast": (3, 10),
}
LITECA_SHORT_RUNS: dict[str, tuple[tuple[int, int], ...]] = {
    "quality": (),
    "balanced": ((20, 1),),
    "fast": ((20, 1),),
}
LITECA_WARMUP_SHARE = 0.15
_LC_PACK_CHUNK_ROWS = 16384

LITECA_PRESETS: dict[str, dict[str, Any]] = {
    "auto_balanced_v2 (Hermite O2 + Per-Stream TTC + Turbo Guard)": dict(
        enabled=True, speed_mode="balanced", warmup_steps=8, refresh_interval=5, max_order=2,
        gate_rank=3, use_ttc=True, forecaster="hermite", per_stream_ttc=True, anchor_last=True,
    ),
    "auto_quality_v2 (Hermite O2 + Per-Stream TTC, ~1.7x)": dict(
        enabled=True, speed_mode="quality", warmup_steps=8, refresh_interval=3, max_order=2,
        gate_rank=3, use_ttc=True, forecaster="hermite", per_stream_ttc=True, anchor_last=True,
    ),
    "auto_fast_v2 (Hermite O2 + Per-Stream TTC, ~2.3-3.3x)": dict(
        enabled=True, speed_mode="fast", warmup_steps=6, refresh_interval=4, max_order=2,
        gate_rank=3, use_ttc=True, forecaster="hermite", per_stream_ttc=True, anchor_last=True,
    ),
    "paper_hermite_v2 (FE8/N5/O2 Hermite + Per-Stream TTC, ~2.0x)": dict(
        enabled=True, speed_mode="custom", warmup_steps=8, refresh_interval=5, max_order=2,
        gate_rank=3, use_ttc=True, forecaster="hermite", per_stream_ttc=True, anchor_last=False,
    ),
    "cgtaylor_hq_v2 (Dynamic Block-0 Probe + Per-Stream TTC)": dict(
        enabled=True, speed_mode="custom", warmup_steps=6, refresh_interval=5, max_order=1,
        gate_rank=3, use_ttc=True, forecaster="hermite", per_stream_ttc=True, anchor_last=True,
        schedule_mode="cgtaylor", dynamic_threshold=0.035,
    ),
    "paper_balanced (FE8/N5/O1 + TTC, ~1.9-2.3x)": dict(
        enabled=True, speed_mode="custom", warmup_steps=8, refresh_interval=5, max_order=1,
        gate_rank=3, use_ttc=True, forecaster="taylor", per_stream_ttc=False, anchor_last=False,
    ),
    "fast (FE6/N4/O1 + TTC, ~2.15x)": dict(
        enabled=True, speed_mode="custom", warmup_steps=6, refresh_interval=4, max_order=1,
        gate_rank=3, use_ttc=True, forecaster="taylor", per_stream_ttc=False, anchor_last=False,
    ),
    "high_fidelity (FE10/N4/O1 + TTC, ~1.6x)": dict(
        enabled=True, speed_mode="custom", warmup_steps=10, refresh_interval=4, max_order=1,
        gate_rank=3, use_ttc=True, forecaster="taylor", per_stream_ttc=False, anchor_last=False,
    ),
    "custom": dict(enabled=True),
    "off": dict(enabled=False),
}


def liteca_is_anchor(step: int, warmup_steps: int, refresh_interval: int, *, total_steps: int = 0, anchor_last: bool = False) -> bool:
    """Fixed warmup + periodic refresh schedule (with optional forced final-step anchor)."""
    if anchor_last and total_steps > 1 and step == total_steps - 1:
        return True
    return step < warmup_steps or (step - warmup_steps + 1) % refresh_interval == 0


def liteca_planned_schedule(total_steps: int, speed_mode: str, max_order: int) -> tuple[set[int], int, int, int]:
    """Step-count-aware LiteCa schedule with Turbo short-run guard (<20 steps: max 1 cached in a row + last anchor).

    Returns `(anchors, warmup_steps, refresh_interval, effective_max_order)`.
    """
    if speed_mode not in LITECA_SPEED_RUNS:
        raise ValueError(f"Unknown LiteCa speed_mode: {speed_mode!r}")
    total = max(1, int(total_steps))
    shortest, per = LITECA_SPEED_RUNS[speed_mode]
    cached = max(shortest, total // per)
    for below, most in LITECA_SHORT_RUNS[speed_mode]:
        if total < below:
            cached = min(cached, most)
            break
    # On short Turbo runs (<16 steps), cap forecast order to 1 so warmup stays 2 steps (FF.F.F.F = 1.60x on 8st).
    eff_order = min(int(max_order), 1) if total < 16 else int(max_order)
    interval = cached + 1
    warmup = max(eff_order + 1, int(round(total * LITECA_WARMUP_SHARE)))
    anchors = {
        s for s in range(total)
        if liteca_is_anchor(s, warmup, interval, total_steps=total, anchor_last=True)
    }
    return anchors, warmup, interval, eff_order


def liteca_plan_schedule(
    total_steps: int,
    warmup_steps: int,
    refresh_interval: int,
    max_order: int,
    *,
    anchor_last: bool = False,
    speed_mode: str = "custom",
) -> tuple[set[int], set[int], set[int]]:
    """Compute `(anchors, capture_steps, fit_steps)` for a fixed or step-count-planned schedule.

    Skips bank capture & TTC fitting on early warmup anchors that would be evicted from the rolling
    `max_order + 1` window before any cached step or TTC fit ever reads them (identical cached-step
    predictions, less warmup hook/memory overhead).
    """
    if speed_mode in LITECA_SPEED_RUNS:
        anchor_set, _, _, eff_order = liteca_planned_schedule(total_steps, speed_mode, max_order)
        anchors = sorted(anchor_set)
    else:
        eff_order = int(max_order)
        anchors = [
            s for s in range(total_steps)
            if liteca_is_anchor(s, warmup_steps, refresh_interval, total_steps=total_steps, anchor_last=anchor_last)
        ]
    keep = max(1, eff_order + 1)
    capture: set[int] = set()
    fits: set[int] = set()
    fitted: int | None = None
    for idx, step in enumerate(anchors):
        if idx > 0 and step - anchors[idx - 1] >= 1:
            fitted = idx
        after = anchors[idx + 1] if idx + 1 < len(anchors) else total_steps
        if after - step <= 1:
            continue
        capture.update(range(max(0, idx - keep + 1), idx + 1))
        if fitted is not None:
            fits.add(fitted)
            capture.update(range(max(0, fitted - keep), fitted + 1))
    return set(anchors), {anchors[i] for i in capture}, {anchors[i] for i in fits}


@torch.no_grad()
def pooled_gate_basis(
    groups: tuple[torch.Tensor, ...],
    rank: int,
    *,
    return_means: bool = False,
):
    """Shared rank-K centered temporal SVD across modality/timeline gate tables `[T, 2*L, hidden]`.

    Uses a tiny `[T, T]` FP64 Gram matrix so eigendecomposition takes < 2 ms even for 50-block H3.
    Returns `(coordinates [T, rank], weights_per_group)` (or `(coords, weights, means)` when `return_means=True`).
    """
    steps = groups[0].shape[0]
    device = groups[0].device
    means = tuple(g.float().mean(dim=0, keepdim=True) for g in groups)
    if rank <= 0:
        empty_c = torch.empty((steps, 0), dtype=torch.float32, device=device)
        empty_w = tuple(torch.empty((0, *g.shape[1:]), dtype=torch.float32, device=device) for g in groups)
        return (empty_c, empty_w, means) if return_means else (empty_c, empty_w)
    centered = tuple((g.float() - m).flatten(1).double() for g, m in zip(groups, means))
    gram = sum(c @ c.T for c in centered)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    live = min(rank, int(eigvals.shape[0]))
    chosen = eigvals[-live:].flip(0).clamp_min(0.0)
    temporal = eigvecs[:, -live:].flip(1)

    # Zero out numerically dead directions (e.g. constant conditioning timelines).
    max_ev = float(chosen.max().item()) if chosen.numel() > 0 else 0.0
    alive = chosen > (torch.finfo(torch.float64).eps * max(1, steps) * max_ev)
    singular = torch.where(alive, chosen.sqrt(), torch.zeros_like(chosen))

    # Deterministic sign convention on largest-magnitude entry per basis column.
    pivots = temporal.abs().argmax(dim=0)
    signs = temporal[pivots, torch.arange(live, device=device)].sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    temporal = temporal * signs[None, :]

    denom = torch.where(alive, singular, torch.full_like(singular, float("inf")))
    weights = tuple(
        ((temporal.T @ c) / denom[:, None]).reshape(live, *src.shape[1:]).float()
        for c, src in zip(centered, groups)
    )
    coordinates = (temporal * singular[None, :]).float()
    if live < rank:
        pad_k = rank - live
        coordinates = F.pad(coordinates, (0, pad_k))
        weights = tuple(
            torch.cat((w, w.new_zeros((pad_k, *w.shape[1:]))), dim=0)
            for w in weights
        )
    return (coordinates, weights, means) if return_means else (coordinates, weights)


@torch.no_grad()
def _project_gate_point(
    point_groups: tuple[torch.Tensor, ...],
    weights: tuple[torch.Tensor, ...],
    means: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Project an extra gate point (e.g. `sigma=0` endpoint) onto an existing gate basis."""
    rank = int(weights[0].shape[0])
    total = torch.zeros(rank, dtype=torch.float64, device=weights[0].device)
    if rank == 0:
        return total.float()
    for gate, weight, mean in zip(point_groups, weights, means):
        total = total + weight.flatten(1).double() @ (gate.float() - mean.squeeze(0)).flatten().double()
    return total.float()


def _taylor_weights(
    steps: tuple[float, ...],
    query_pos: float,
    max_order: int,
    warmup_steps: int,
) -> list[float]:
    """Compute scalar linear combination weights for divided-difference Taylor extrapolation."""
    n = len(steps)
    if n == 0:
        return []
    if abs(query_pos - steps[-1]) < 1e-9 or n == 1:
        return [0.0] * (n - 1) + [1.0]
    current = list(torch.eye(n, dtype=torch.float64).unbind(0))
    cur_steps = steps
    derivs = [current[-1]]
    for degree in range(1, min(max_order, n - 1) + 1):
        if steps[-degree] < float(warmup_steps - 1) - 1e-6:
            break
        current = [
            (right - left) / float(b - a)
            for left, right, a, b in zip(current, current[1:], cur_steps, cur_steps[1:])
        ]
        cur_steps = cur_steps[1:]
        derivs.append(current[-1])
    lag = float(query_pos - steps[-1])
    out = derivs[0].clone()
    for degree, deriv in enumerate(derivs[1:], 1):
        out.add_(deriv, alpha=float(lag**degree) / float(math.factorial(degree)))
    return [float(v) for v in out.tolist()]


def _hermite_weights(
    steps: tuple[float, ...],
    query_pos: float,
    max_order: int,
    warmup_steps: int,
    *,
    scale: float = 0.5,
) -> list[float]:
    """HiCache / Hermite polynomial extrapolation weights over retained anchor positions."""
    n = len(steps)
    if n == 0:
        return []
    if abs(query_pos - steps[-1]) < 1e-9 or n == 1:
        return [0.0] * (n - 1) + [1.0]
    current = list(torch.eye(n, dtype=torch.float64).unbind(0))
    cur_steps = steps
    derivs = [current[-1]]
    for degree in range(1, min(max_order, n - 1) + 1):
        if steps[-degree] < float(warmup_steps - 1) - 1e-6:
            break
        current = [
            (right - left) / float(b - a)
            for left, right, a, b in zip(current, current[1:], cur_steps, cur_steps[1:])
        ]
        cur_steps = cur_steps[1:]
        derivs.append(current[-1])
    x = float(query_pos - steps[-1]) * float(scale)
    h_prev, h_cur = 1.0, 2.0 * x
    out = derivs[0].clone()
    for degree, deriv in enumerate(derivs[1:], 1):
        if degree > 1:
            h_prev, h_cur = h_cur, 2.0 * x * h_cur - 2.0 * float(degree - 1) * h_prev
        out.add_(deriv, alpha=h_cur / float(math.factorial(degree)))
    return [float(v) for v in out.tolist()]


def _ema_weights(n: int, alpha: float = 0.5) -> list[float]:
    if n <= 0:
        return []
    if n == 1:
        return [1.0]
    a = max(0.0, min(1.0, float(alpha)))
    return [(1.0 - a) ** (n - 1)] + [a * ((1.0 - a) ** (n - 1 - i)) for i in range(1, n)]


class _PackedCacheTensor:
    """Per-group (group_size=64) symmetric INT8 feature cache with FP16 scales (~1.94x smaller than BF16).

    MiniMax-H3 hidden states carry heavy-tailed channel outliers; 1 scale per 3072-dim token row
    crushes non-outlier channels (-3.8 dB video PSNR, -15.7 dB audio SI-SNR in 720p ComfyUI tests).
    Grouping every 64 channels isolates outliers while retaining ~2x memory compression.
    """

    GROUP_SIZE = 64

    def __init__(self, values: torch.Tensor, scales: torch.Tensor, group_size: int):
        self.values = values
        self.scales = scales
        self.group_size = int(group_size)

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def shape(self):
        return self.values.shape

    @classmethod
    @torch.no_grad()
    def pack(cls, tensor: torch.Tensor, target_device: torch.device) -> "_PackedCacheTensor":
        rows = tensor.detach().reshape(-1, tensor.shape[-1])
        n_rows, hidden = rows.shape
        g = cls.GROUP_SIZE if (hidden % cls.GROUP_SIZE == 0) else hidden
        n_groups = hidden // g
        values = torch.empty((n_rows, hidden), dtype=torch.int8, device=target_device)
        scales = torch.empty((n_rows, n_groups, 1), dtype=torch.bfloat16, device=target_device)
        for lo in range(0, n_rows, _LC_PACK_CHUNK_ROWS):
            hi = min(n_rows, lo + _LC_PACK_CHUNK_ROWS)
            part = rows[lo:hi].float().view(hi - lo, n_groups, g)
            sc = part.abs().amax(dim=-1, keepdim=True).div_(127.0).clamp_min_(1e-30)
            q = part.div_(sc).round_().clamp_(-127, 127).to(torch.int8).view(hi - lo, hidden)
            values[lo:hi] = q.to(target_device, non_blocking=False)
            scales[lo:hi] = sc.to(dtype=torch.bfloat16, device=target_device, non_blocking=False)
        return cls(values.view(tensor.shape), scales, g)

    @torch.no_grad()
    def add_scaled_into_(self, dst: torch.Tensor, alpha: float) -> None:
        if alpha == 0.0:
            return
        dev = dst.device
        n_rows, hidden = int(dst.shape[0]), int(dst.shape[-1])
        g = self.group_size
        n_groups = hidden // g
        for lo in range(0, n_rows, _LC_PACK_CHUNK_ROWS):
            hi = min(n_rows, lo + _LC_PACK_CHUNK_ROWS)
            v_part = self.values[lo:hi].to(dev, non_blocking=True).float().view(hi - lo, n_groups, g)
            s_part = self.scales[lo:hi].to(device=dev, dtype=torch.float32, non_blocking=True)
            v_part.mul_(s_part)
            dst[lo:hi].add_(v_part.view(hi - lo, hidden), alpha=alpha)

    def to_cpu_(self) -> "_PackedCacheTensor":
        if self.values.device.type != "cpu":
            self.values = self.values.detach().to("cpu", non_blocking=False)
            self.scales = self.scales.detach().to("cpu", non_blocking=False)
        return self


def _add_cached_into_(dst: torch.Tensor, cached: torch.Tensor | _PackedCacheTensor, alpha: float) -> None:
    """Accumulate `alpha * cached` into FP32 GPU `dst` in bounded row chunks (handles CPU RAM & INT8)."""
    if alpha == 0.0:
        return
    if isinstance(cached, _PackedCacheTensor):
        cached.add_scaled_into_(dst, alpha)
        return
    dev = dst.device
    if cached.device == dev:
        dst.add_(cached.to(dtype=torch.float32), alpha=alpha)
        return
    n_rows = int(dst.shape[0])
    for lo in range(0, n_rows, _LC_PACK_CHUNK_ROWS):
        hi = min(n_rows, lo + _LC_PACK_CHUNK_ROWS)
        dst[lo:hi].add_(cached[lo:hi].to(device=dev, dtype=torch.float32, non_blocking=True), alpha=alpha)


def _taylor_forecast(
    values: Sequence[torch.Tensor],
    steps: tuple[float, ...],
    query_step: float,
    max_order: int,
    warmup_steps: int,
) -> torch.Tensor:
    """Divided-difference Taylor extrapolation in FP32 matching LiteCa's TaylorForecaster."""
    ws = _taylor_weights(tuple(float(s) for s in steps), float(query_step), max_order, warmup_steps)
    out = torch.zeros_like(values[-1], dtype=torch.float32)
    for w, val in zip(ws, values):
        if w != 0.0:
            out.add_(val.float(), alpha=w)
    return out


@torch.no_grad()
def solve_box_ridge(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    *,
    bounds: tuple[float, float] = _LC_BOUNDS,
    ridge: float = _LC_RIDGE,
    max_iterations: int = 2000,
    tolerance: float = 1e-10,
) -> tuple[float, ...]:
    """Box-constrained ridge quadratic solver in CPU FP64 (coordinate descent with KKT check)."""
    low, high = float(bounds[0]), float(bounds[1])
    count = int(rhs.numel())
    if count == 0:
        return ()
    g_mat = gram.detach().to(device="cpu", dtype=torch.float64)
    r_vec = rhs.detach().to(device="cpu", dtype=torch.float64)
    if not (torch.isfinite(g_mat).all() and torch.isfinite(r_vec).all()):
        return (1.0,) * count
    g_mat = 0.5 * (g_mat + g_mat.T)
    shift = float(ridge) * float(g_mat.trace()) / float(count) + 1e-30
    mat = g_mat + shift * torch.eye(count, dtype=torch.float64)
    try:
        unconstrained = torch.linalg.solve(mat, r_vec)
    except RuntimeError:
        unconstrained = torch.linalg.lstsq(mat, r_vec[:, None]).solution[:, 0]
    point = unconstrained.clamp(low, high)
    if not torch.isfinite(point).all():
        point = torch.zeros(count, dtype=torch.float64).clamp(low, high)

    def _rel_kkt(pt: torch.Tensor) -> float:
        grad = mat @ pt - r_vec
        viol = torch.where(pt <= low, grad.clamp_max(0.0), grad)
        viol = torch.where(pt >= high, grad.clamp_min(0.0), viol)
        return float(viol.abs().max()) / max(float(r_vec.abs().max()), 1e-30)

    residual = _rel_kkt(point)
    it = 0
    while residual > tolerance and it < max_iterations:
        for i in range(count):
            diag = float(mat[i, i])
            partial_rhs = float(r_vec[i] - mat[i] @ point + mat[i, i] * point[i])
            if diag > 0.0:
                point[i] = min(high, max(low, partial_rhs / diag))
            else:
                point[i] = high if partial_rhs > 0.0 else (low if partial_rhs < 0.0 else min(high, max(low, 0.0)))
        it += 1
        residual = _rel_kkt(point)
    return tuple(float(v) for v in point)


@dataclass
class _LiteCaNode:
    position: float
    alpha: torch.Tensor
    residual: torch.Tensor | _PackedCacheTensor
    banks: tuple[torch.Tensor | _PackedCacheTensor, ...]

    @property
    def step(self) -> int:
        return int(round(self.position))

    def to_cpu_(self) -> None:
        if isinstance(self.residual, _PackedCacheTensor):
            self.residual.to_cpu_()
        elif self.residual.device.type != "cpu":
            self.residual = self.residual.detach().to("cpu", non_blocking=False)
        new_banks = []
        for b in self.banks:
            if isinstance(b, _PackedCacheTensor):
                new_banks.append(b.to_cpu_())
            elif b.device.type != "cpu":
                new_banks.append(b.detach().to("cpu", non_blocking=False))
            else:
                new_banks.append(b)
        self.banks = tuple(new_banks)


@dataclass
class _LiteCaProposal:
    branch_key: tuple
    node: _LiteCaNode
    gram: torch.Tensor | None = None
    rhs: torch.Tensor | None = None
    gram_a: torch.Tensor | None = None
    rhs_a: torch.Tensor | None = None


class _LiteCaBranchState:
    """Anchor history and per-stream TTC coefficients for one CFG branch (e.g. cond or uncond)."""

    def __init__(self, max_order: int, gate_rank: int):
        self.history: deque[_LiteCaNode] = deque(maxlen=max(1, max_order + 1))
        self.coefficients: tuple[float, ...] = (1.0,) * gate_rank
        self.audio_coefficients: tuple[float, ...] | None = None
        self.last_position: float = -1.0

    @property
    def last_step(self) -> int:
        return int(round(self.last_position)) if self.last_position >= 0.0 else -1

    def reset(self, gate_rank: int) -> None:
        self.history.clear()
        self.coefficients = (1.0,) * gate_rank
        self.audio_coefficients = None
        self.last_position = -1.0


def _sample_row_indices(start: int, stop: int, max_samples: int = _LC_TTC_SAMPLES, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    n = stop - start
    if n <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    count = min(n, max_samples)
    offsets = torch.linspace(0, n - 1, count, device=device).long()
    return offsets + start


def _kind_for_pos(layout: Any, start: int) -> str:
    for a, b, kind in layout.segments:
        if a <= start < b:
            return str(kind)
    return "video"


def _mask_row_levels(dm: nn.Module, kind: str, layout: Any, fwd_kwargs: dict) -> torch.Tensor | None:
    """Return per-row mask values in `[0, 1]` when a video/audio denoise mask is partial, else `None`."""
    if getattr(dm, "audio_latents_dim", None) is None:
        return None
    if kind == "video" and fwd_kwargs.get("denoise_mask") is not None:
        _, latent_t, lat_h, lat_w, _ = layout.signature
        return mm_core.mask_row_values(fwd_kwargs["denoise_mask"][0, 0].to(torch.float32), latent_t, lat_h, lat_w)
    if kind == "audio" and fwd_kwargs.get("audio_denoise_mask") is not None:
        values = fwd_kwargs["audio_denoise_mask"][0, 0].to(torch.float32).reshape(-1)
        return None if bool((values >= 1.0 - 1e-3).all()) else values
    return None


def _build_h3_timeline_classes(
    dm: nn.Module,
    layout: Any,
    mod_segments: list[tuple[int, int, Any]],
    fwd_kwargs: dict,
) -> tuple[tuple[tuple[Any, int], ...], list[tuple[int, int, Any]]]:
    """Classify every packed token span by `(timeline, modality_tag)`.

    Properly distinguishes denoising `video`/`audio` from pinned `video_cond` (`cond`/`ref_img` at
    `max(t_v, visual_cond_noise_aug)`), pinned `audio_cond` (`cond_audio`/`ref_audio` at `max(t_a,
    audio_cond_noise_aug)`), mixed `text_token_tags`, and per-row `denoise_mask`/`audio_denoise_mask`
    levels.
    """
    classes: list[tuple[Any, int]] = []
    class_idx: dict[tuple[Any, int], int] = {}
    ranges: list[tuple[int, int, Any]] = []

    def _get_cls(timeline: Any, tag: int) -> int:
        key = (timeline, int(tag))
        idx = class_idx.get(key)
        if idx is None:
            idx = len(classes)
            class_idx[key] = idx
            classes.append(key)
        return idx

    for a, b, row in mod_segments:
        kind = _kind_for_pos(layout, a)
        levels = _mask_row_levels(dm, kind, layout, fwd_kwargs) if kind in ("video", "audio") else None
        if levels is None:
            if isinstance(row, torch.Tensor):
                # Fallback if row is per-token tensor without an active denoise_mask
                tags = (row.view(-1) % _LC_MODALITIES).tolist()
                tl = _LC_TIMELINE_BY_KIND.get(kind, "video")
                run_s = 0
                for i in range(1, len(tags) + 1):
                    if i == len(tags) or tags[i] != tags[run_s]:
                        cid = _get_cls(tl, tags[run_s])
                        ranges.append((a + run_s, a + i, cid))
                        run_s = i
            else:
                tag = int(row) % _LC_MODALITIES if kind == "text" else int(mm_core.SEG_TAG.get(kind, int(row) % _LC_MODALITIES))
                tl = _LC_TIMELINE_BY_KIND.get(kind, "video")
                cid = _get_cls(tl, tag)
                if ranges and isinstance(ranges[-1][2], int) and ranges[-1][1] == a and ranges[-1][2] == cid:
                    ranges[-1] = (ranges[-1][0], b, cid)
                else:
                    ranges.append((a, b, cid))
            continue

        tag = int(mm_core.SEG_TAG[kind])
        unique = levels.unique()
        ids = [_get_cls((kind + "_mask", round(float(v), 6)), tag) for v in unique.tolist()]
        if len(ids) == 1:
            ranges.append((a, b, ids[0]))
        else:
            table = torch.tensor(ids, dtype=torch.long, device=levels.device)
            ranges.append((a, b, table[torch.searchsorted(unique, levels)]))

    return tuple(classes), ranges


def _eval_h3_timeline_t(
    timeline: Any,
    sigma: float,
    *,
    has_audio: bool,
    shift_v: float,
    shift_a: float,
    vis_cond_aug: float,
    aud_cond_aug: float,
) -> float:
    """Exact MiniMax-H3 timestep `t in [0, 1]` for a timeline at video noise level `sigma`."""
    level = max(float(sigma), 1e-6) if has_audio else max(float(sigma), 0.0)
    t_v = max(0.0, min(1.0, 1.0 - level))
    if not has_audio:
        return max(t_v, vis_cond_aug) if timeline == "video_cond" else t_v
    s_a = float(time_shift_sigma(torch.tensor(level, dtype=torch.float32), shift_v, shift_a).item())
    t_a = max(0.0, min(1.0, 1.0 - s_a))
    if timeline == "video":
        return t_v
    if timeline == "audio":
        return t_a
    if timeline == "video_cond":
        return max(t_v, vis_cond_aug)
    if timeline == "audio_cond":
        return max(t_a, aud_cond_aug)
    kind, mask_val = timeline
    if kind == "video_mask":
        return min(max(0.0, 1.0 - float(mask_val) * level), max(t_v, vis_cond_aug))
    return min(max(0.0, 1.0 - float(mask_val) * (1.0 - t_a)), max(t_a, aud_cond_aug))


@torch.no_grad()
def _final_layer_jvp(
    dm: nn.Module,
    t_emb: torch.Tensor,
    mod_segments: list[tuple[int, int, Any]],
    layout: Any,
    full_hidden: torch.Tensor,
    direction: torch.Tensor,
    *,
    sigma_v: float,
    sample_sigmas: torch.Tensor | None,
    shift_v: float,
    shift_a: float,
    stream: str = "both",
) -> torch.Tensor | None:
    """Exact analytical JVP of MiniMax-H3 `FinalLayer` via `final_layer.forward(...)`.

    Passes the exact RMSNorm tangent `unit` (and zero baseline `rest`) through `final_layer.forward`
    and rescales by `rms(unit)`: because `RMSNorm(unit) == unit / rms(unit)`, this cancels shifts
    and linear biases identically while automatically respecting dynamic LoRAs on `video_out` /
    `audio_out`, PDD multi-step heads (`pdd_steps > 1`), and audio-free `H3-Image` checkpoints.
    `stream` selects `"both"`, `"video"`, or `"audio"` for per-stream TTC calibration.
    """
    fl = getattr(dm, "final_layer", None)
    if fl is None:
        return None
    has_audio = getattr(dm, "audio_latents_dim", None) is not None and getattr(fl, "audio_out", None) is not None
    if stream == "video":
        wanted: tuple[str, ...] = ("video",)
    elif stream == "audio":
        if not has_audio:
            return None
        wanted = ("audio",)
    else:
        wanted = ("video", "audio") if has_audio else ("video",)

    targets: list[tuple[str, int, int]] = []
    for kind in wanted:
        segs = [(a, b) for a, b, nm in layout.segments if nm == kind]
        if segs:
            a, b = segs[-1]
            if b > a:
                targets.append((kind, a, b))
    if not targets:
        return None

    device = full_hidden.device
    row_t_idx = _mod_segments_to_t_indices(mod_segments, int(full_hidden.shape[0]), device)

    sampled_rows: list[torch.Tensor] = []
    counts: list[int] = []
    seg_labels: dict[str, torch.Tensor] = {}
    for kind, a, b in targets:
        rows = _sample_row_indices(a, b, _LC_TTC_SAMPLES, device=device)
        sampled_rows.append(rows)
        counts.append(int(rows.numel()))
        seg_labels[kind] = row_t_idx.index_select(0, rows)

    all_rows = torch.cat(sampled_rows, dim=0)
    h = full_hidden.index_select(0, all_rows).float()
    v = direction.index_select(0, all_rows).float()
    eps = float(fl.norm.eps)
    spread = torch.sqrt((h * h).mean(dim=-1, keepdim=True) + eps)
    normal = h / spread
    change = (v - normal * (normal * v).mean(dim=-1, keepdim=True)) / spread
    size = torch.sqrt((change * change).mean(dim=-1, keepdim=True) + eps)

    # Evaluate through final_layer.forward in model dtype (cast inputs cleanly to match t_emb/norm).
    eval_dtype = full_hidden.dtype
    u_in = change.to(eval_dtype)
    z_in = torch.zeros_like(u_in)

    def _run_head(x_rows: torch.Tensor) -> list[torch.Tensor]:
        if not has_audio:
            pdd_sig = getattr(dm, "pdd_sigmas", mm_core.pdd_grid(fl.pdd_steps, shift_v))
            seg = (0, counts[0], seg_labels["video"])
            return list(fl(x_rows, t_emb, seg, None, sigma_v, sample_sigmas, (pdd_sig,)))
        n_pdd = int(getattr(fl, "pdd_steps", 1))
        grids = (mm_core.pdd_grid(n_pdd, shift_v), mm_core.pdd_grid(n_pdd, shift_a))
        kinds = [k for k, _, _ in targets]
        if kinds == ["video"]:
            return list(fl(x_rows, t_emb, (0, counts[0], seg_labels["video"]), None, sigma_v, sample_sigmas, grids[:1]))
        if kinds == ["audio"]:
            padded = torch.cat((x_rows[:1], x_rows), dim=0)
            out = fl(padded, t_emb, (0, 1, seg_labels["audio"][:1]), (1, 1 + counts[0], seg_labels["audio"]),
                     sigma_v, sample_sigmas, grids)
            return [out[1]]
        return list(
            fl(
                x_rows, t_emb,
                (0, counts[0], seg_labels["video"]),
                (counts[0], counts[0] + counts[1], seg_labels["audio"]),
                sigma_v, sample_sigmas, grids,
            )
        )

    moved = _run_head(u_in)
    rest = _run_head(z_in)
    flat: list[torch.Tensor] = []
    offset = 0
    for part_m, part_r, cnt in zip(moved, rest, counts):
        sc = size[offset : offset + cnt]
        flat.append(((part_m.float() - part_r.float()) * sc).flatten())
        offset += cnt
    return torch.cat(flat, dim=0)


class _LiteCaEngine:
    """Session-scoped LiteCa controller attached to a cloned ComfyUI `ModelPatcher`."""

    def __init__(
        self,
        *,
        warmup_steps: int,
        refresh_interval: int,
        max_order: int,
        gate_rank: int,
        use_ttc: bool,
        offload_history: bool,
        skip_dead_warmup: bool = True,
        speed_mode: str = "custom",
        forecaster: str = "taylor",
        hermite_scale: float = 0.5,
        per_stream_ttc: bool = False,
        anchor_last: bool = False,
        cache_precision: str = "model",
        schedule_mode: str = "fixed",
        dynamic_threshold: float = 0.035,
    ):
        self.warmup_steps = int(warmup_steps)
        self.refresh_interval = int(refresh_interval)
        self.max_order = int(max_order)
        self.gate_rank = int(gate_rank)
        self.use_ttc = bool(use_ttc)
        self.offload_history = bool(offload_history)
        self.skip_dead_warmup = bool(skip_dead_warmup)
        self.speed_mode = str(speed_mode)
        self.forecaster = str(forecaster)
        self.hermite_scale = float(hermite_scale)
        self.per_stream_ttc = bool(per_stream_ttc)
        self.anchor_last = bool(anchor_last)
        self.cache_precision = str(cache_precision)
        self.schedule_mode = str(schedule_mode)
        self.dynamic_threshold = float(dynamic_threshold)

        # Effective per-run schedule values (resolved dynamically from n_steps when speed_mode != "custom")
        self._eff_warmup: int = self.warmup_steps
        self._eff_interval: int = self.refresh_interval
        self._eff_max_order: int = self.max_order
        self._eff_anchors: set[int] | None = None

        self._basis_cache_key: tuple | None = None
        self._coordinates: torch.Tensor | None = None  # [T+1, K] (includes sigma[-1] endpoint)
        self._weights: tuple[torch.Tensor, ...] | None = None  # n_classes x [K, 2*L, hidden]
        self._gate_tables: tuple[torch.Tensor, ...] | None = None  # n_classes x [T, 2*L, hidden] (for Step-0 integrity check)
        self._branches: dict[tuple, _LiteCaBranchState] = {}
        self._pending: list[_LiteCaProposal] = []
        self._layout_sig: tuple | None = None
        self._last_layout: Any = None
        self._plan_key: tuple | None = None
        self._plan_capture: set[int] | None = None
        self._plan_fits: set[int] | None = None
        self._integrity_checked: bool = False
        self._auto_offloaded: bool = False
        self._dyn_state: dict[Any, Any] = {}
        self.stats: dict[str, Any] = {
            "anchor_steps": 0, "cached_steps": 0, "ttc_fits": 0, "runs": 0,
            "skipped_warmup_captures": 0, "anchor_list": [],
        }

    def reset_run(self) -> None:
        self._branches.clear()
        self._pending.clear()
        self._layout_sig = None
        self._last_layout = None
        self._plan_key = None
        self._plan_capture = None
        self._plan_fits = None
        self._eff_anchors = None
        self._eff_warmup = self.warmup_steps
        self._eff_interval = self.refresh_interval
        self._eff_max_order = self.max_order
        self._integrity_checked = False
        self._dyn_state.clear()
        self.stats["anchor_list"] = []

    def release_cache(self) -> None:
        self.reset_run()
        self._basis_cache_key = None
        self._coordinates = None
        self._weights = None
        self._gate_tables = None

    def _ensure_plan(self, total_steps: int) -> tuple[set[int], set[int]]:
        key = (
            total_steps, self.warmup_steps, self.refresh_interval, self.max_order,
            self.skip_dead_warmup, self.anchor_last, self.speed_mode,
        )
        if self._plan_key != key or self._plan_capture is None or self._plan_fits is None:
            if self.speed_mode in LITECA_SPEED_RUNS:
                anchors, eff_wu, eff_ri, eff_ord = liteca_planned_schedule(total_steps, self.speed_mode, self.max_order)
                self._eff_warmup = eff_wu
                self._eff_interval = eff_ri
                self._eff_max_order = eff_ord
            else:
                self._eff_warmup = self.warmup_steps
                self._eff_interval = self.refresh_interval
                self._eff_max_order = self.max_order
                anchors = {
                    s for s in range(total_steps)
                    if liteca_is_anchor(s, self.warmup_steps, self.refresh_interval, total_steps=total_steps, anchor_last=self.anchor_last)
                }
            _, cap, fits = liteca_plan_schedule(
                total_steps, self._eff_warmup, self._eff_interval, self._eff_max_order,
                anchor_last=(self.anchor_last or self.speed_mode in LITECA_SPEED_RUNS),
                speed_mode=self.speed_mode,
            )
            if not self.skip_dead_warmup:
                cap = set(anchors)
                fits = set(anchors)
            self._eff_anchors = anchors
            self._plan_key = key
            self._plan_capture = cap
            self._plan_fits = fits
        return self._plan_capture, self._plan_fits

    def is_scheduled_anchor(self, step_idx: int, total_steps: int) -> bool:
        self._ensure_plan(total_steps)
        assert self._eff_anchors is not None
        return step_idx in self._eff_anchors

    def alpha_at(self, position: float) -> torch.Tensor:
        """Interpolate `[K]` gate coordinates at continuous schedule position `[0, T]`."""
        coords = self._coordinates
        assert coords is not None
        if coords.shape[1] == 0:
            return coords[0]
        last = int(coords.shape[0]) - 1
        pos = max(0.0, min(float(last), float(position)))
        lo = int(math.floor(pos))
        hi = min(last, lo + 1)
        frac = pos - float(lo)
        if frac <= 1e-9 or lo == hi:
            return coords[lo]
        return coords[lo] * (1.0 - frac) + coords[hi] * frac

    def _spill_history_to_cpu(self) -> None:
        """Auto-OOM fallback: move all stored anchor nodes to CPU RAM and keep future nodes there."""
        self.offload_history = True
        self._auto_offloaded = True
        for br in self._branches.values():
            for nd in br.history:
                nd.to_cpu_()
        for prop in self._pending:
            prop.node.to_cpu_()
        mm.soft_empty_cache()
        log.info("[H3LiteCa] VRAM tight during anchor allocation — spilled cached anchor history to CPU RAM automatically.")

    @torch.no_grad()
    def ensure_basis(
        self,
        dm: nn.Module,
        classes: tuple[tuple[Any, int], ...],
        sample_sigmas: torch.Tensor,
        shift_v: float,
        shift_a: float,
        vis_cond_aug: float,
        aud_cond_aug: float,
        device: torch.device,
        dtype: torch.dtype,
        transformer_options: dict,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        sigmas_all = sample_sigmas.detach().float().cpu().tolist()
        key = (
            tuple(round(float(x), 7) for x in sigmas_all),
            classes,
            round(float(shift_v), 5),
            round(float(shift_a), 5),
            round(float(vis_cond_aug), 5),
            round(float(aud_cond_aug), 5),
            self.gate_rank,
            id(dm),
            str(device),
            str(dtype),
        )
        if self._basis_cache_key == key and self._coordinates is not None and self._weights is not None:
            return self._coordinates, self._weights

        has_audio = getattr(dm, "audio_latents_dim", None) is not None
        timelines = list(dict.fromkeys(tl for tl, _ in classes))
        n_pts = len(sigmas_all)  # T + 1 (includes sigma[-1] endpoint)
        n_steps = max(1, n_pts - 1)
        n_mod = 2 * len(dm.blocks)

        prev_prefetch = transformer_options.get("prefetch_dynamic_vbars")
        if prev_prefetch:
            transformer_options["prefetch_dynamic_vbars"] = False
        try:
            with _outside_malloc_graph():
                tables = [
                    torch.empty((n_pts, n_mod, dm.hidden_size), dtype=torch.float32, device=device)
                    for _ in classes
                ]
                times = [
                    _eval_h3_timeline_t(
                        tl, s,
                        has_audio=has_audio,
                        shift_v=shift_v,
                        shift_a=shift_a,
                        vis_cond_aug=vis_cond_aug,
                        aud_cond_aug=aud_cond_aug,
                    )
                    for tl in timelines
                    for s in sigmas_all
                ]
                emb = dm._time_embedding(times, device, dtype)
                tl_index = {tl: i for i, tl in enumerate(timelines)}
                for b_idx, block in enumerate(dm.blocks):
                    chunks = block.adaln_proj(emb)
                    for tbl, (tl, tag) in zip(tables, classes):
                        base = tl_index[tl] * n_pts
                        rows = torch.arange(base, base + n_pts, device=device) * _LC_MODALITIES + int(tag)
                        tbl[:, 2 * b_idx] = chunks[2].index_select(0, rows).float()
                        tbl[:, 2 * b_idx + 1] = chunks[5].index_select(0, rows).float()

                grid = tuple(tbl[:-1] for tbl in tables)
                last_pt = tuple(tbl[-1] for tbl in tables)
                coords_grid, weights, means = pooled_gate_basis(grid, self.gate_rank, return_means=True)
                coord_end = _project_gate_point(last_pt, weights, means)
                coords_full = torch.cat((coords_grid, coord_end.unsqueeze(0)), dim=0)

                self._basis_cache_key = key
                self._coordinates = coords_full.to(device=device, dtype=torch.float32)
                self._weights = tuple(w.to(device=device, dtype=dtype).contiguous() for w in weights)
                # Keep one-step gate slice only if integrity check hasn't run yet
                self._gate_tables = tuple(tbl[:n_steps].detach() for tbl in tables) if not self._integrity_checked else None
        finally:
            if prev_prefetch is not None:
                transformer_options["prefetch_dynamic_vbars"] = prev_prefetch
            else:
                transformer_options.pop("prefetch_dynamic_vbars", None)

        return self._coordinates, self._weights

    def get_branch(self, branch_key: tuple) -> _LiteCaBranchState:
        st = self._branches.get(branch_key)
        if st is None:
            st = _LiteCaBranchState(self.max_order, self.gate_rank)
            self._branches[branch_key] = st
        return st

    def _predict_base_and_directions(
        self,
        branch: _LiteCaBranchState,
        position: float,
        alpha_q: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        nodes_hist = tuple(branch.history)
        positions = tuple(n.position for n in nodes_hist)
        if self.forecaster == "hermite":
            ws = _hermite_weights(
                positions, position, self._eff_max_order, self._eff_warmup, scale=self.hermite_scale,
            )
        elif self.forecaster == "ema":
            ws = _ema_weights(len(nodes_hist), alpha=0.5)
        else:
            ws = _taylor_weights(positions, position, self._eff_max_order, self._eff_warmup)
        base_res = torch.zeros_like(h_in, dtype=torch.float32)
        directions = [torch.zeros_like(h_in, dtype=torch.float32) for _ in range(self.gate_rank)]
        for w, nd in zip(ws, nodes_hist):
            if w == 0.0:
                continue
            _add_cached_into_(base_res, nd.residual, w)
            for k in range(self.gate_rank):
                scale = w * (float(alpha_q[k].item()) - float(nd.alpha[k].item()))
                if scale != 0.0:
                    _add_cached_into_(directions[k], nd.banks[k], scale)
        return base_res, tuple(directions)

    @torch.no_grad()
    def predict_skip(self, branch: _LiteCaBranchState, position: float, alpha_q: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
        with _outside_malloc_graph():
            base_res, directions = self._predict_base_and_directions(branch, position, alpha_q, h_in)
            a_span: tuple[int, int] | None = None
            if self.per_stream_ttc and branch.audio_coefficients is not None and self._last_layout is not None:
                a_segs = [(a, b) for a, b, nm in self._last_layout.segments if nm == "audio"]
                if a_segs and a_segs[-1][1] > a_segs[-1][0]:
                    a_span = (int(a_segs[-1][0]), int(a_segs[-1][1]))
            if a_span is not None:
                aa, ab = a_span
                a_res = base_res[aa:ab].clone()
                for coeff, direction in zip(branch.coefficients, directions):
                    if coeff != 0.0:
                        base_res.add_(direction, alpha=float(coeff))
                for coeff, direction in zip(branch.audio_coefficients, directions):
                    if coeff != 0.0:
                        a_res.add_(direction[aa:ab], alpha=float(coeff))
                base_res[aa:ab] = a_res
                return h_in + base_res.to(h_in.dtype)
            for coeff, direction in zip(branch.coefficients, directions):
                if coeff != 0.0:
                    base_res.add_(direction, alpha=float(coeff))
            return h_in + base_res.to(h_in.dtype)

    @torch.no_grad()
    def stage_anchor(
        self,
        branch_key: tuple,
        branch: _LiteCaBranchState,
        dm: nn.Module,
        position: float,
        alpha_q: torch.Tensor,
        h_in: torch.Tensor,
        full_hidden: torch.Tensor,
        banks: tuple[torch.Tensor, ...],
        t_emb: torch.Tensor,
        mod_segments: list[tuple[int, int, Any]],
        layout: Any,
        *,
        do_fit: bool,
        sigma_v: float,
        sample_sigmas: torch.Tensor | None,
        shift_v: float,
        shift_a: float,
    ) -> None:
        self._last_layout = layout
        step_int = int(round(position))
        if not self.stats["anchor_list"] or self.stats["anchor_list"][-1] != step_int:
            self.stats["anchor_list"].append(step_int)
        with _outside_malloc_graph():
            residual = (full_hidden - h_in).to(h_in.dtype)
            gram = None
            rhs = None
            gram_a = None
            rhs_a = None

            if (
                do_fit
                and self.use_ttc
                and self.gate_rank > 0
                and len(branch.history) > 0
                and (position - branch.history[-1].position) >= 1.0 - 1e-6
            ):
                base_res, directions = self._predict_base_and_directions(branch, position, alpha_q, h_in)
                displacement = full_hidden.float() - (h_in.float() + base_res)
                primary_stream = "video" if self.per_stream_ttc else "both"
                target = _final_layer_jvp(
                    dm, t_emb, mod_segments, layout, full_hidden, displacement,
                    sigma_v=sigma_v, sample_sigmas=sample_sigmas, shift_v=shift_v, shift_a=shift_a,
                    stream=primary_stream,
                )
                if target is not None and torch.isfinite(target).all():
                    cols = [
                        _final_layer_jvp(
                            dm, t_emb, mod_segments, layout, full_hidden, d,
                            sigma_v=sigma_v, sample_sigmas=sample_sigmas, shift_v=shift_v, shift_a=shift_a,
                            stream=primary_stream,
                        )
                        for d in directions
                    ]
                    if all(c is not None and torch.isfinite(c).all() for c in cols):
                        mat = torch.stack([c.float() for c in cols], dim=0)
                        gram = (mat @ mat.T).double().cpu()
                        rhs = (mat @ target.float()).double().cpu()

                if self.per_stream_ttc:
                    target_a = _final_layer_jvp(
                        dm, t_emb, mod_segments, layout, full_hidden, displacement,
                        sigma_v=sigma_v, sample_sigmas=sample_sigmas, shift_v=shift_v, shift_a=shift_a,
                        stream="audio",
                    )
                    if target_a is not None and torch.isfinite(target_a).all():
                        cols_a = [
                            _final_layer_jvp(
                                dm, t_emb, mod_segments, layout, full_hidden, d,
                                sigma_v=sigma_v, sample_sigmas=sample_sigmas, shift_v=shift_v, shift_a=shift_a,
                                stream="audio",
                            )
                            for d in directions
                        ]
                        if all(c is not None and torch.isfinite(c).all() for c in cols_a):
                            mat_a = torch.stack([c.float() for c in cols_a], dim=0)
                            gram_a = (mat_a @ mat_a.T).double().cpu()
                            rhs_a = (mat_a @ target_a.float()).double().cpu()

            target_dev = torch.device("cpu") if self.offload_history else residual.device
            if self.cache_precision == "int8":
                stored_res: torch.Tensor | _PackedCacheTensor = _PackedCacheTensor.pack(residual, target_dev)
                stored_banks: tuple[torch.Tensor | _PackedCacheTensor, ...] = tuple(
                    _PackedCacheTensor.pack(b, target_dev) for b in banks
                )
            elif self.offload_history:
                stored_res = residual.detach().to("cpu", non_blocking=False)
                stored_banks = tuple(b.detach().to("cpu", non_blocking=False) for b in banks)
            else:
                stored_res = residual.detach()
                stored_banks = tuple(b.detach() for b in banks)

            node = _LiteCaNode(position, alpha_q.detach().cpu(), stored_res, stored_banks)
            self._pending.append(
                _LiteCaProposal(branch_key=branch_key, node=node, gram=gram, rhs=rhs, gram_a=gram_a, rhs_a=rhs_a)
            )

    @torch.no_grad()
    def flush_pending(self) -> None:
        """Solve joint TTC system(s) across all CFG branches of the finished step, then commit history."""
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        fitted = [p for p in pending if p.gram is not None and p.rhs is not None]
        if fitted:
            gram = sum(p.gram for p in fitted)
            rhs = sum(p.rhs for p in fitted)
            coeffs = solve_box_ridge(gram, rhs, bounds=_LC_BOUNDS, ridge=_LC_RIDGE)
            for p in pending:
                br = self.get_branch(p.branch_key)
                br.coefficients = coeffs
            self.stats["ttc_fits"] += 1

        fitted_a = [p for p in pending if p.gram_a is not None and p.rhs_a is not None]
        if fitted_a:
            gram_a = sum(p.gram_a for p in fitted_a)
            rhs_a = sum(p.rhs_a for p in fitted_a)
            coeffs_a = solve_box_ridge(gram_a, rhs_a, bounds=_LC_BOUNDS, ridge=_LC_RIDGE)
            for p in pending:
                br = self.get_branch(p.branch_key)
                br.audio_coefficients = coeffs_a

        for p in pending:
            br = self.get_branch(p.branch_key)
            if br.history and abs(br.history[-1].position - p.node.position) < 1e-6:
                br.history[-1] = p.node
            else:
                br.history.append(p.node)
            br.last_position = p.node.position


def apply_h3_liteca(
    model,
    *,
    warmup_steps: int = 8,
    refresh_interval: int = 5,
    max_order: int = 1,
    gate_rank: int = 3,
    use_ttc: bool = True,
    offload_history: bool = False,
    enabled: bool = True,
    skip_dead_warmup: bool = True,
    speed_mode: str = "custom",
    forecaster: str = "taylor",
    hermite_scale: float = 0.5,
    per_stream_ttc: bool = False,
    anchor_last: bool = False,
    cache_precision: str = "model",
    schedule_mode: str = "fixed",
    dynamic_threshold: float = 0.035,
):
    """Install native LiteCa feature caching onto a cloned ComfyUI MiniMax-H3 `ModelPatcher`."""
    if not enabled:
        return model

    dm = model.get_model_object("diffusion_model")
    if not hasattr(dm, "blocks") or not hasattr(dm, "_time_embedding"):
        raise ValueError("H3LiteCa expects a ComfyUI MiniMax-H3 diffusion model")

    engine = _LiteCaEngine(
        warmup_steps=warmup_steps,
        refresh_interval=refresh_interval,
        max_order=max_order,
        gate_rank=gate_rank,
        use_ttc=use_ttc,
        offload_history=offload_history,
        skip_dead_warmup=skip_dead_warmup,
        speed_mode=speed_mode,
        forecaster=forecaster,
        hermite_scale=hermite_scale,
        per_stream_ttc=per_stream_ttc,
        anchor_last=anchor_last,
        cache_precision=cache_precision,
        schedule_mode=schedule_mode,
        dynamic_threshold=dynamic_threshold,
    )
    m = model.clone()
    to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
    to["mainodes_liteca_engine"] = engine

    # Sampler wrapper: guarantees clean per-run reset and zero lingering GPU cache VRAM after sampling.
    def _sampler_wrapper(executor, *args, **kwargs):
        engine.reset_run()
        engine.stats["runs"] += 1
        try:
            return executor(*args, **kwargs)
        finally:
            engine.flush_pending()
            log.info(
                "[H3LiteCa] run complete: anchor=%d cached=%d ttc_fits=%d skipped_warmup=%d auto_ram=%s "
                "(mode=%s fc=%s pstream=%s prec=%s FE=%d N=%d O=%d K=%d anchors=%s)",
                engine.stats["anchor_steps"],
                engine.stats["cached_steps"],
                engine.stats["ttc_fits"],
                engine.stats["skipped_warmup_captures"],
                engine._auto_offloaded,
                engine.schedule_mode if engine.schedule_mode != "fixed" else engine.speed_mode,
                engine.forecaster,
                engine.per_stream_ttc,
                engine.cache_precision,
                engine._eff_warmup,
                engine._eff_interval,
                engine._eff_max_order,
                engine.gate_rank,
                engine.stats["anchor_list"],
            )
            engine.release_cache()

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, "mainodes_h3_liteca_sampler", _sampler_wrapper)

    # Flush joint CFG TTC proposals at the end of every calc_cond_batch step!
    def _cond_batch_wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        engine.flush_pending()
        return out

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, "mainodes_h3_liteca_cond", _cond_batch_wrapper)

    # Diffusion-model wrapper: decides anchor vs cached step, skips `_run_blocks` cleanly on cached steps
    # (bypassing RoPE table, prefetch queue, and all 50 block loops!), and coordinates multi-timeline basis.
    def _diffusion_wrapper(executor, x, timestep, context, transformer_options={}, *args, **kwargs):
        dm_inst = executor.class_obj
        t_opts = transformer_options
        sample_sigmas = t_opts.get("sample_sigmas")
        if not isinstance(sample_sigmas, torch.Tensor) or sample_sigmas.numel() < 2:
            return executor(x, timestep, context, t_opts, *args, **kwargs)

        sigma_v = float(timestep.flatten()[0].item()) / 1000.0
        pos, step_idx, n_steps = _resolve_continuous_position(sample_sigmas, sigma_v)
        if step_idx < 0 or n_steps < 3:
            return executor(x, timestep, context, t_opts, *args, **kwargs)

        if engine.schedule_mode == "fixed":
            engine._ensure_plan(n_steps)
            if n_steps <= engine._eff_warmup:
                return executor(x, timestep, context, t_opts, *args, **kwargs)
        elif n_steps <= engine.warmup_steps:
            return executor(x, timestep, context, t_opts, *args, **kwargs)

        branch_key = tuple(t_opts.get("cond_or_uncond", (0,)))
        # Flush pending proposals from previous step or if the same branch repeats (e.g. direct dm() calls).
        if engine._pending and (
            abs(engine._pending[0].node.position - pos) > 1e-6
            or any(p.branch_key == branch_key for p in engine._pending)
        ):
            engine.flush_pending()

        if step_idx == 0 and pos <= 1e-6 and branch_key in engine._branches and engine._branches[branch_key].last_position >= 0.0:
            engine.reset_run()
            if engine.schedule_mode == "fixed":
                engine._ensure_plan(n_steps)

        branch = engine.get_branch(branch_key)
        shift_v = float(t_opts.get("minimax_h3_sigma_shift_video", getattr(dm_inst, "sigma_shift_video", 12.0)))
        shift_a = float(t_opts.get("minimax_h3_sigma_shift_audio", getattr(dm_inst, "sigma_shift_audio", 3.0)))
        payload = kwargs.get("minimax_payload") or {}
        vis_cond_aug = float(payload.get("visual_cond_noise_aug", mm_core.VISUAL_COND_TIMESTEP))
        aud_cond_aug = float(payload.get("audio_cond_noise_aug", mm_core.AUDIO_COND_TIMESTEP))

        # Dynamic CGTaylor block-0 probe schedule (synchronized across CFG branches & prefetch-safe).
        if engine.schedule_mode == "cgtaylor":
            step_dec = engine._dyn_state.setdefault("_step_decision", {})
            ds = engine._dyn_state.setdefault(branch_key, {})
            force_full = (
                (step_idx < engine.warmup_steps)
                or (engine.anchor_last and step_idx == n_steps - 1)
                or (len(branch.history) == 0)
                or (engine._coordinates is None)
                or (pos <= branch.last_position + 1e-6)
            )
            orig_run_blocks = dm_inst._run_blocks

            def _cgtaylor_run_blocks(h, t_emb, mod_segments, layout, to_inner):
                device = h.device
                if force_full:
                    def _b0_ref(_mod, _inp, out):
                        with _outside_malloc_graph(), torch.no_grad():
                            f0 = out.detach()
                            if ds.get("latest") is not None and step_idx > ds.get("last_ref", -1):
                                ds["deriv"] = (f0 - ds["latest"]) / float(step_idx - ds["last_ref"])
                            ds["latest"] = f0.clone()
                            ds["last_ref"] = step_idx
                    hnd = dm_inst.blocks[0].register_forward_hook(_b0_ref)
                    try:
                        return orig_run_blocks(h, t_emb, mod_segments, layout, to_inner)
                    finally:
                        hnd.remove()

                if step_idx in step_dec:
                    do_skip = bool(step_dec[step_idx])
                else:
                    with _outside_malloc_graph(), torch.no_grad():
                        rope_freqs = mm_core.rope_rotation_table(dm_inst.rope_freqs(layout.position_ids, device), h.dtype)
                        try:
                            import comfy.model_prefetch as _mp
                            pq = _mp.make_prefetch_queue([dm_inst.blocks[0]], device, to_inner)
                            _mp.prefetch_queue_pop(pq, device, dm_inst.blocks[0], malloc_scope="block")
                        except Exception:
                            _mp = None
                            pq = None
                        to_probe = dict(to_inner)
                        to_probe["block_index"] = 0
                        h_b0 = dm_inst.blocks[0](h.clone(), t_emb, mod_segments, rope_freqs, transformer_options=to_probe)
                        if _mp is not None:
                            _mp.prefetch_queue_pop(pq, device, None, malloc_scope="block")
                        latest = ds.get("latest")
                        deriv = ds.get("deriv")
                        if latest is None:
                            do_skip = False
                        else:
                            pred = latest if deriv is None else (latest + deriv * float(step_idx - ds["last_ref"]))
                            err = float(((pred - h_b0).abs().mean() / h_b0.abs().mean().clamp_min(1e-12)).item())
                            if err < float(engine.dynamic_threshold):
                                do_skip = True
                            else:
                                do_skip = False
                                ds["deriv"] = (h_b0 - latest) / float(step_idx - ds["last_ref"])
                                ds["latest"] = h_b0.detach().clone()
                                ds["last_ref"] = step_idx
                        step_dec[step_idx] = do_skip

                if do_skip:
                    engine.stats["cached_steps"] += 1
                    alpha_q = engine.alpha_at(pos)
                    return engine.predict_skip(branch, pos, alpha_q, h)

                engine.stats["anchor_steps"] += 1
                to_inner["_mainodes_liteca_step"] = {
                    "engine": engine, "dm": dm_inst, "branch_key": branch_key, "branch": branch,
                    "pos": pos, "step_idx": step_idx, "sample_sigmas": sample_sigmas, "sigma_v": sigma_v,
                    "shift_v": shift_v, "shift_a": shift_a, "vis_cond_aug": vis_cond_aug, "aud_cond_aug": aud_cond_aug,
                    "fwd_kwargs": kwargs, "record_history": True, "do_fit": True,
                    "h_in": None, "banks": None, "weights": None, "alpha_q": None, "class_ranges": None,
                    "check_rows": None, "check_cls": None, "check_sum": None,
                }
                try:
                    return orig_run_blocks(h, t_emb, mod_segments, layout, to_inner)
                finally:
                    to_inner.pop("_mainodes_liteca_step", None)

            prev_ctx = t_opts.get("_mainodes_liteca_step")
            if force_full:
                engine.stats["anchor_steps"] += 1
                need_cap = (step_idx >= max(0, engine.warmup_steps - engine._eff_max_order - 2)) or (step_idx == n_steps - 1)
                if need_cap:
                    t_opts["_mainodes_liteca_step"] = {
                        "engine": engine, "dm": dm_inst, "branch_key": branch_key, "branch": branch,
                        "pos": pos, "step_idx": step_idx, "sample_sigmas": sample_sigmas, "sigma_v": sigma_v,
                        "shift_v": shift_v, "shift_a": shift_a, "vis_cond_aug": vis_cond_aug, "aud_cond_aug": aud_cond_aug,
                        "fwd_kwargs": kwargs, "record_history": True, "do_fit": (step_idx >= engine.warmup_steps - 1),
                        "h_in": None, "banks": None, "weights": None, "alpha_q": None, "class_ranges": None,
                        "check_rows": None, "check_cls": None, "check_sum": None,
                    }
                else:
                    engine.stats["skipped_warmup_captures"] += 1
                    branch.last_position = pos
            dm_inst._run_blocks = _cgtaylor_run_blocks
            try:
                return executor(x, timestep, context, t_opts, *args, **kwargs)
            finally:
                dm_inst._run_blocks = orig_run_blocks
                if prev_ctx is None:
                    t_opts.pop("_mainodes_liteca_step", None)
                else:
                    t_opts["_mainodes_liteca_step"] = prev_ctx

        # Decide anchor vs cached: never skip without history or on repeated/non-monotonic step evals.
        scheduled_anchor = engine.is_scheduled_anchor(step_idx, n_steps)
        can_skip = (not scheduled_anchor) and len(branch.history) > 0 and (pos > branch.last_position + 1e-6) and (engine._coordinates is not None)

        if can_skip:
            engine.stats["cached_steps"] += 1
            alpha_q = engine.alpha_at(pos)
            orig_run_blocks = dm_inst._run_blocks

            def _skip_run_blocks(h, t_emb, mod_segments, layout, to_inner):
                if engine._layout_sig is not None and layout.signature != engine._layout_sig:
                    return orig_run_blocks(h, t_emb, mod_segments, layout, to_inner)
                return engine.predict_skip(branch, pos, alpha_q, h)

            dm_inst._run_blocks = _skip_run_blocks
            try:
                return executor(x, timestep, context, t_opts, *args, **kwargs)
            finally:
                dm_inst._run_blocks = orig_run_blocks

        # Anchor step: check whether `plan()` needs bank capture / TTC fit on this warmup anchor.
        engine.stats["anchor_steps"] += 1
        cap_steps, fit_steps = engine._ensure_plan(n_steps)
        need_capture = (pos > branch.last_position + 1e-6) and ((not scheduled_anchor) or (step_idx in cap_steps))
        do_fit = need_capture and ((not scheduled_anchor) or (step_idx in fit_steps))
        if not need_capture:
            if pos > branch.last_position + 1e-6:
                engine.stats["skipped_warmup_captures"] += 1
                branch.last_position = pos
            return executor(x, timestep, context, t_opts, *args, **kwargs)

        step_state: dict[str, Any] = {
            "engine": engine,
            "dm": dm_inst,
            "branch_key": branch_key,
            "branch": branch,
            "pos": pos,
            "step_idx": step_idx,
            "sample_sigmas": sample_sigmas,
            "sigma_v": sigma_v,
            "shift_v": shift_v,
            "shift_a": shift_a,
            "vis_cond_aug": vis_cond_aug,
            "aud_cond_aug": aud_cond_aug,
            "fwd_kwargs": kwargs,
            "record_history": True,
            "do_fit": do_fit,
            "h_in": None,
            "banks": None,
            "weights": None,
            "alpha_q": None,
            "class_ranges": None,
            "check_rows": None,
            "check_cls": None,
            "check_sum": None,
        }
        prev_ctx = t_opts.get("_mainodes_liteca_step")
        t_opts["_mainodes_liteca_step"] = step_state
        try:
            return executor(x, timestep, context, t_opts, *args, **kwargs)
        finally:
            if prev_ctx is None:
                t_opts.pop("_mainodes_liteca_step", None)
            else:
                t_opts["_mainodes_liteca_step"] = prev_ctx

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "mainodes_h3_liteca_dm", _diffusion_wrapper)

    # Install composable double_block patches to capture attn & mlp outputs (including chunked MLP!) on anchor steps.
    num_blocks = len(dm.blocks)
    pr = dict(to.get("patches_replace", {}))
    dit = dict(pr.get("dit", {}))
    pr["dit"] = dit
    to["patches_replace"] = pr

    for block_idx in range(num_blocks):
        key = ("double_block", block_idx)
        prev_patch = dit.get(key)

        def _make_block_patch(b_idx: int, n_blk: int, prev_fn: Callable | None):
            def _block_patch(block_args: dict, extra_options: dict) -> dict:
                t_opts = block_args["transformer_options"]
                st = t_opts.get("_mainodes_liteca_step")

                def _run_underlying():
                    if prev_fn is not None:
                        return prev_fn(block_args, extra_options)
                    return extra_options["original_block"](block_args)

                if st is None or not st["record_history"]:
                    return _run_underlying()

                h_cur = block_args["img"]
                eng: _LiteCaEngine = st["engine"]
                dm_inst = st["dm"]
                layout = block_args["layout"]

                if b_idx == 0:
                    if eng._layout_sig is not None and layout.signature != eng._layout_sig:
                        eng.reset_run()
                        st["branch"] = eng.get_branch(st["branch_key"])
                    eng._layout_sig = layout.signature

                    classes, class_ranges = _build_h3_timeline_classes(
                        dm_inst, layout, block_args["mod_segments"], st["fwd_kwargs"],
                    )
                    _, weights = eng.ensure_basis(
                        dm_inst, classes, st["sample_sigmas"],
                        st["shift_v"], st["shift_a"], st["vis_cond_aug"], st["aud_cond_aug"],
                        h_cur.device, h_cur.dtype, t_opts,
                    )
                    st["weights"] = weights
                    st["alpha_q"] = eng.alpha_at(st["pos"])
                    st["class_ranges"] = class_ranges

                    with _outside_malloc_graph(), torch.no_grad():
                        def _alloc_banks():
                            st["h_in"] = h_cur.detach().clone()
                            if eng.gate_rank > 0:
                                st["banks"] = tuple(torch.zeros_like(st["h_in"]) for _ in range(eng.gate_rank))
                            else:
                                st["banks"] = ()

                        try:
                            _alloc_banks()
                        except torch.OutOfMemoryError:
                            st["h_in"] = None
                            st["banks"] = None
                            eng._spill_history_to_cpu()
                            _alloc_banks()

                        # Step-0 / first-capture residual integrity check (warns if downstream patch modifies blocks)
                        if (
                            not eng._integrity_checked
                            and eng._gate_tables is not None
                            and abs(st["pos"] - round(st["pos"])) < 1e-6
                            and eng.gate_rank > 0
                        ):
                            seq_n = int(h_cur.shape[0])
                            c_rows = torch.linspace(0, seq_n - 1, min(seq_n, _LC_CHECK_ROWS)).long()
                            c_cls = torch.zeros(c_rows.numel(), dtype=torch.long)
                            for ra, rb, owner in class_ranges:
                                inside = (c_rows >= ra) & (c_rows < rb)
                                if not bool(inside.any()):
                                    continue
                                if isinstance(owner, torch.Tensor):
                                    c_cls[inside] = owner.cpu()[c_rows[inside] - ra]
                                else:
                                    c_cls[inside] = int(owner)
                            st["check_rows"] = c_rows.to(h_cur.device)
                            st["check_cls"] = c_cls.to(h_cur.device)
                            st["check_sum"] = torch.zeros((int(c_rows.numel()), int(h_cur.shape[-1])), dtype=torch.float32, device=h_cur.device)

                handles = []
                if eng.gate_rank > 0 and st["banks"] is not None:
                    blk = dm_inst.blocks[b_idx]
                    class_ranges = st["class_ranges"]
                    banks = st["banks"]
                    w_all = st["weights"]
                    attn_slot = 2 * b_idx
                    mlp_slot = 2 * b_idx + 1
                    mlp_cursor = [0]
                    check_rows = st["check_rows"]
                    check_cls = st["check_cls"]
                    check_sum = st["check_sum"]
                    check_step = int(round(st["pos"])) if check_rows is not None else -1
                    gate_tables = eng._gate_tables if check_rows is not None else None

                    @torch.no_grad()
                    def _accumulate_slice(out_slice: torch.Tensor, offset: int, slot: int) -> None:
                        out_slice = out_slice.detach()
                        n_rows = int(out_slice.shape[0])
                        end = offset + n_rows
                        for a, b, owner in class_ranges:
                            lo = max(a, offset)
                            hi = min(b, end)
                            if hi <= lo:
                                continue
                            seg_out = out_slice[lo - offset : hi - offset]
                            if isinstance(owner, torch.Tensor):
                                row_c = owner[lo - a : hi - a].to(seg_out.device)
                                # Stack class weight vectors for this slot: [n_cls, K, H]
                                w_slot = torch.stack([w[:, slot] for w in w_all], dim=0).to(seg_out.dtype)
                                for k in range(eng.gate_rank):
                                    banks[k][lo:hi].addcmul_(seg_out, w_slot[row_c, k])
                            else:
                                w_cls = w_all[int(owner)]
                                for k in range(eng.gate_rank):
                                    banks[k][lo:hi].addcmul_(seg_out, w_cls[k, slot].to(seg_out.dtype))

                        if check_rows is not None and gate_tables is not None:
                            inside = (check_rows >= offset) & (check_rows < end)
                            if bool(inside.any()):
                                idx_rel = check_rows[inside] - offset
                                cls_in = check_cls[inside]
                                g_slot = torch.stack([gt[check_step, slot] for gt in gate_tables], dim=0)
                                check_sum[inside] += out_slice.index_select(0, idx_rel).float() * g_slot.index_select(0, cls_in)

                    attn_cursor = [0]

                    def _attn_hook(_mod, _inp, out):
                        offset = attn_cursor[0]
                        attn_cursor[0] = offset + int(out.shape[0])
                        _accumulate_slice(out, offset, attn_slot)

                    def _mlp_hook(_mod, _inp, out):
                        offset = mlp_cursor[0]
                        mlp_cursor[0] = offset + int(out.shape[0])
                        _accumulate_slice(out, offset, mlp_slot)

                    # Hook `blk.attn.out_proj` (when present) instead of `blk.attn` so external
                    # `args["attention"]` block patches (e.g. sol_attn_chunked / WAS H3 Sparse Attention)
                    # that call `attn.out_proj(out)` directly are still captured cleanly!
                    attn_target = getattr(blk.attn, "out_proj", blk.attn)
                    handles.append(attn_target.register_forward_hook(_attn_hook))
                    handles.append(blk.mlp.register_forward_hook(_mlp_hook))

                try:
                    out_dict = _run_underlying()
                finally:
                    for hd in handles:
                        hd.remove()

                if b_idx == n_blk - 1 and st["h_in"] is not None:
                    h_out_det = out_dict["img"].detach()
                    if st["check_rows"] is not None and st["check_sum"] is not None:
                        with torch.no_grad():
                            actual = (h_out_det.index_select(0, st["check_rows"]).float()
                                      - st["h_in"].index_select(0, st["check_rows"]).float())
                            denom = float(actual.norm().item())
                            rel_err = float((st["check_sum"] - actual).norm().item()) / denom if denom > 0.0 else 0.0
                        eng._integrity_checked = True
                        eng._gate_tables = None
                        if rel_err > _LC_CHECK_WARN_REL:
                            log.warning(
                                "[H3LiteCa] Block-output integrity check drifted by %.1f%% — another patch/LoRA may "
                                "modify blocks after H3LiteCa. Place H3LiteCa LAST on the model (after LoRAs & dials).",
                                rel_err * 100.0,
                            )

                    eng.stage_anchor(
                        st["branch_key"],
                        st["branch"],
                        dm_inst,
                        st["pos"],
                        st["alpha_q"],
                        st["h_in"],
                        h_out_det,
                        st["banks"] or (),
                        block_args["t_emb"].detach(),
                        block_args["mod_segments"],
                        layout,
                        do_fit=st["do_fit"],
                        sigma_v=st["sigma_v"],
                        sample_sigmas=st["sample_sigmas"],
                        shift_v=st["shift_v"],
                        shift_a=st["shift_a"],
                    )
                    st["h_in"] = None
                    st["banks"] = None

                return out_dict

            return _block_patch

        dit[key] = _make_block_patch(block_idx, num_blocks, prev_patch)

    return m


# ==============================================================================
#  2. SPARK / SOL / COMFY-KITCHEN INT8 ATTENTION OVERRIDE FOR MINIMAX-H3
# ==============================================================================

SPARK_SENSITIVE_DENSE_LAYERS = "39-42, 49"
SPARK_CAREFUL_DENSE_LAYERS = "0-1, 37-43, 49"


def parse_dense_layers(spec: str) -> frozenset[int]:
    """Parse layer spec like `'39-42, 49'` or `'0-1, 37-43, 49'` into a frozenset of dense block indices."""
    out: set[int] = set()
    text = (spec or "").strip().lower()
    if not text or text in ("none", "off"):
        return frozenset()
    for token in re.split(r"[,;\s]+", text):
        token = token.strip()
        if not token:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", token)
        if not m:
            continue
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) is not None else a
        lo, hi = (a, b) if a <= b else (b, a)
        out.update(range(lo, hi + 1))
    return frozenset(out)


SPARK_ATTN_MODES: dict[str, dict[str, Any]] = {
    "spark_safe_v2 (k=0.20, dense 39-42/49 + 20% warmup)": dict(
        kind="spark", topk_ratio=0.20, tau=1.0, reweight=True, tail_granularity="query",
        dense_layers=SPARK_SENSITIVE_DENSE_LAYERS, dense_warmup_percent=0.20, pin_all_cond_queries=True,
    ),
    "spark_careful_v2 (k=0.20, dense 0-1/37-43/49 + 20% warmup)": dict(
        kind="spark", topk_ratio=0.20, tau=1.0, reweight=True, tail_granularity="query",
        dense_layers=SPARK_CAREFUL_DENSE_LAYERS, dense_warmup_percent=0.20, pin_all_cond_queries=True,
    ),
    "spark_fidelity (k=0.20, reweight)": dict(
        kind="spark", topk_ratio=0.20, tau=1.0, reweight=True, tail_granularity="query",
        dense_layers=SPARK_SENSITIVE_DENSE_LAYERS, dense_warmup_percent=0.0, pin_all_cond_queries=True,
    ),
    "spark_speed (k=0.10, reweight)": dict(
        kind="spark", topk_ratio=0.10, tau=1.0, reweight=True, tail_granularity="query",
        dense_layers=SPARK_SENSITIVE_DENSE_LAYERS, dense_warmup_percent=0.0, pin_all_cond_queries=True,
    ),
    "sol_balanced (tau=1.0)": dict(
        kind="sol", topk_ratio=0.0, tau=1.0, reweight=True, tail_granularity="block",
        dense_layers=SPARK_SENSITIVE_DENSE_LAYERS, dense_warmup_percent=0.0, pin_all_cond_queries=True,
    ),
    "sol_fast (tau=1.3)": dict(
        kind="sol", topk_ratio=0.0, tau=1.3, reweight=True, tail_granularity="block",
        dense_layers=SPARK_SENSITIVE_DENSE_LAYERS, dense_warmup_percent=0.0, pin_all_cond_queries=True,
    ),
    "comfy_kitchen_int8 (dense)": dict(
        kind="int8", topk_ratio=1.0, tau=1.0, reweight=True, tail_granularity="query",
        dense_layers="", dense_warmup_percent=0.0, pin_all_cond_queries=True,
    ),
    "custom_spark": dict(kind="spark"),
    "off": dict(kind="off"),
}


def _resolve_attn_backends():
    """Lazily locate `spark_h3_kitchen` and/or ComfyUI's built-in `comfy_kitchen`."""
    spark_mod = None
    kitchen_mod = None
    try:
        import spark_h3_kitchen as _shk
        spark_mod = _shk
    except ImportError:
        pass
    try:
        import comfy_kitchen as _ck
        kitchen_mod = _ck
    except ImportError:
        pass
    return spark_mod, kitchen_mod


def _extract_h3_spans(layout, seq_len: int) -> tuple[int, int, int, int, bool]:
    """Return `(v_start, v_stop, a_start, a_stop, has_audio)` from `PackedLayout`."""
    v_seg = next((s for s in layout.segments if s[2] == "video"), None)
    a_seg = next((s for s in layout.segments if s[2] == "audio"), None)
    if v_seg is None:
        return 0, seq_len, 0, 0, False
    v_start, v_stop = int(v_seg[0]), int(v_seg[1])
    if a_seg is not None:
        return v_start, v_stop, int(a_seg[0]), int(a_seg[1]), True
    return v_start, v_stop, 0, 0, False


def _reorder_video_first(x: torch.Tensor, v_start: int, v_stop: int) -> torch.Tensor:
    """Move target video `[v_start:v_stop]` to `[0:v_tokens]` for `spark_attn(video_start=0)`."""
    s = x.shape[1]
    if v_start == 0 and v_stop == s:
        return x.contiguous()
    if v_stop == s:
        return torch.cat((x[:, v_start:], x[:, :v_start]), dim=1).contiguous()
    return torch.cat((x[:, v_start:v_stop], x[:, :v_start], x[:, v_stop:]), dim=1).contiguous()


def _unreorder_video_first(x: torch.Tensor, v_start: int, v_stop: int, orig_s: int) -> torch.Tensor:
    """Inverse of `_reorder_video_first`."""
    v_tokens = v_stop - v_start
    if v_start == 0 and v_stop == orig_s:
        return x
    if v_stop == orig_s:
        return torch.cat((x[:, v_tokens:], x[:, :v_tokens]), dim=1)
    prefix_end = v_tokens + v_start
    return torch.cat((x[:, v_tokens:prefix_end], x[:, :v_tokens], x[:, prefix_end:]), dim=1)


def apply_h3_spark_attn(
    model,
    *,
    kind: str = "spark",
    topk_ratio: float = 0.20,
    tau: float = 1.0,
    reweight: bool = True,
    tail_granularity: str = "query",
    protect_audio: bool = True,
    dense_warmup_steps: int = 0,
    min_tokens: int = 4096,
    dense_layers: str = SPARK_SENSITIVE_DENSE_LAYERS,
    dense_warmup_percent: float = 0.0,
    pin_all_cond_queries: bool = True,
):
    """Install reversible Spark / Sol / Comfy-Kitchen INT8 attention override on `model.clone()`.

    By default keeps H3's sensitive layers (`39-42, 49`) dense so video quality and LiteCa's
    Block-49 -> FinalLayer TTC calibration stay clean, and pins all conditioning rows
    (`text | cond | ref_img | audio`) as both exact keys and dense queries.
    """
    if kind == "off":
        return model
    if kind not in ("spark", "sol", "int8"):
        raise ValueError(f"Unknown H3SparkAttn kind: {kind!r}")

    spark_mod, kitchen_mod = _resolve_attn_backends()
    if kind == "int8" and kitchen_mod is None and spark_mod is None:
        raise RuntimeError("H3SparkAttn int8 mode requires comfy_kitchen or spark_h3_kitchen")
    if kind in ("spark", "sol") and spark_mod is None and kitchen_mod is None:
        raise RuntimeError("H3SparkAttn requires spark_h3_kitchen or comfy_kitchen")

    dense_layer_set = parse_dense_layers(dense_layers) if kind != "int8" else frozenset()
    m = model.clone()
    to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
    previous = to.get("optimized_attention_override")
    stats = {"accel_calls": 0, "dense_calls": 0, "backend": None}
    to["mainodes_h3_attn_stats"] = stats

    def _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs):
        stats["dense_calls"] += 1
        if previous is not None:
            return previous(
                func, q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        return func(
            q, k, v, heads,
            mask=mask, attn_precision=attn_precision,
            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
            **kwargs,
        )

    def _run_override(
        func, q, k, v, heads,
        mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs,
    ):
        t_opts = kwargs.get("transformer_options") or {}
        layout = t_opts.get("minimax_h3_layout")

        # Keep masked calls, non-CUDA calls, TokenRefiner, sensitive layers, and short sequences strictly dense.
        if mask is not None or q.device.type != "cuda":
            return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)

        block_idx = t_opts.get("block_index")
        if dense_layer_set and isinstance(block_idx, int) and block_idx in dense_layer_set:
            return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)

        if skip_reshape:
            b, h_cnt, s, d = q.shape
        else:
            b, s, hd = q.shape
            h_cnt = heads
            d = hd // heads

        if s < min_tokens or (layout is not None and s != int(layout.seq_len)):
            return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)

        if dense_warmup_steps > 0 or dense_warmup_percent > 0.0:
            step_idx, n_steps = _resolve_step_index(t_opts)
            eff_warmup = (
                int(dense_warmup_steps)
                if dense_warmup_steps > 0
                else (int(round(n_steps * float(dense_warmup_percent))) if n_steps > 0 else 0)
            )
            if 0 <= step_idx < eff_warmup:
                return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)

        scale = kwargs.get("scale", None)

        if kind == "int8":
            if skip_reshape:
                q_bhsd, k_bhsd, v_bhsd = q.contiguous(), k.contiguous(), v.contiguous()
            else:
                q_bhsd = q.view(b, s, h_cnt, d).transpose(1, 2).contiguous()
                k_bhsd = k.view(b, k.shape[1], h_cnt, d).transpose(1, 2).contiguous()
                v_bhsd = v.view(b, v.shape[1], h_cnt, d).transpose(1, 2).contiguous()
            int8_fn = getattr(kitchen_mod, "int8_attention", None) or getattr(spark_mod, "int8_attention", None)
            if int8_fn is None:
                return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)
            stats["backend"] = "int8_attention"
            out = int8_fn(q_bhsd, k_bhsd, v_bhsd, scale=scale)
            stats["accel_calls"] += 1
            if skip_output_reshape:
                return out
            return out.transpose(1, 2).reshape(b, s, h_cnt * d)

        # Sparse modes (Spark-Attn / Sol-Attn) operate in BSHD layout.
        if skip_reshape:
            q_bshd = q.transpose(1, 2).contiguous()
            k_bshd = k.transpose(1, 2).contiguous()
            v_bshd = v.transpose(1, 2).contiguous()
        else:
            q_bshd = q.view(b, s, h_cnt, d).contiguous()
            k_bshd = k.view(b, k.shape[1], h_cnt, d).contiguous()
            v_bshd = v.view(b, v.shape[1], h_cnt, d).contiguous()

        if layout is not None:
            v_start, v_stop, a_start, a_stop, has_audio = _extract_h3_spans(layout, s)
        else:
            v_start, v_stop, a_start, a_stop, has_audio = 0, s, 0, 0, False
        v_tokens = v_stop - v_start

        if kind == "spark" and spark_mod is not None and hasattr(spark_mod, "spark_attn"):
            # Verified fix: spark_h3_kitchen.spark_attn indexes incorrectly when video_start > 0.
            # Reorder to [video | prefix] with video_start=0 and pin prefix + audio at the tail.
            stats["backend"] = "spark_h3_kitchen.spark_attn"
            ntb = (s + 63) // 64
            if v_start > 0 or v_stop < s:
                q_re = _reorder_video_first(q_bshd, v_start, v_stop)
                k_re = _reorder_video_first(k_bshd, v_start, v_stop)
                v_re = _reorder_video_first(v_bshd, v_start, v_stop)
                tail_sb = [v_tokens // 64, ntb] if protect_audio else [0, 0]
                if protect_audio and pin_all_cond_queries:
                    # Pin ALL conditioning queries (text + ref_img + cond + audio), matching exact_kv_and_rows!
                    tail_sq = list(tail_sb)
                elif protect_audio and has_audio:
                    aud_lo = (v_tokens + a_start) // 64
                    aud_hi = min(ntb, (v_tokens + a_stop + 63) // 64)
                    tail_sq = [aud_lo, aud_hi] if aud_hi > aud_lo else [0, 0]
                else:
                    tail_sq = [0, 0]
                out_re = spark_mod.spark_attn(
                    q_re, k_re, v_re,
                    video_tokens=v_tokens,
                    video_start=0,
                    topk_ratio=float(topk_ratio),
                    scale=scale,
                    tail_granularity=str(tail_granularity),
                    reweight=bool(reweight),
                    sink_blocks=tail_sb,
                    sink_q=tail_sq,
                )
                out_bshd = _unreorder_video_first(out_re, v_start, v_stop, s)
            else:
                out_bshd = spark_mod.spark_attn(
                    q_bshd, k_bshd, v_bshd,
                    video_tokens=v_tokens,
                    video_start=0,
                    topk_ratio=float(topk_ratio),
                    scale=scale,
                    tail_granularity=str(tail_granularity),
                    reweight=bool(reweight),
                    sink_blocks=[0, 0],
                    sink_q=[0, 0],
                )
        else:
            # Sol-Attn (or comfy_kitchen.sol_attn with spark topk_ratio when spark_h3_kitchen is absent).
            v_blk = (v_start + 63) // 64
            a_blk = a_start // 64
            sink_blocks = [0, v_blk] if (protect_audio and v_blk > 0) else [0, 0]
            if protect_audio and pin_all_cond_queries and v_blk > 0:
                sink_q = [0, v_blk]
            elif protect_audio and has_audio and v_blk > a_blk:
                sink_q = [a_blk, v_blk]
            else:
                sink_q = [0, 0]
            sol_fn = getattr(spark_mod, "sol_attn", None) or getattr(kitchen_mod, "sol_attn", None)
            if sol_fn is None:
                return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)
            sol_kwargs: dict[str, Any] = dict(
                tau=float(tau),
                scale=scale,
                tail=True,
                sink_blocks=sink_blocks,
                sink_q=sink_q,
            )
            if kind == "spark":
                sol_kwargs["topk_ratio"] = float(topk_ratio)
                stats["backend"] = "comfy_kitchen.sol_attn(spark)"
            else:
                if sol_fn is getattr(spark_mod, "sol_attn", None):
                    sol_kwargs["tail_granularity"] = "block"
                    stats["backend"] = "spark_h3_kitchen.sol_attn"
                else:
                    stats["backend"] = "comfy_kitchen.sol_attn"
            out_bshd = sol_fn(q_bshd, k_bshd, v_bshd, **sol_kwargs)

        stats["accel_calls"] += 1
        if skip_output_reshape:
            return out_bshd.transpose(1, 2)
        return out_bshd.reshape(b, s, h_cnt * d)

    # Name sparse overrides with 'sparse' so H3AttentionMeasure detects them as non-dense,
    # while dense INT8 remains compatible with dense log-measure overrides.
    if kind == "int8":
        def _h3_int8_dense_attn_override(func, q, k, v, heads, **kwargs):
            return _run_override(func, q, k, v, heads, **kwargs)
        override_fn = _h3_int8_dense_attn_override
    else:
        def _h3_sparse_attn_override(func, q, k, v, heads, **kwargs):
            return _run_override(func, q, k, v, heads, **kwargs)
        override_fn = _h3_sparse_attn_override

    to["optimized_attention_override"] = override_fn

    def _log_sampler_wrapper(executor, *args, **kwargs):
        stats["accel_calls"] = 0
        stats["dense_calls"] = 0
        try:
            return executor(*args, **kwargs)
        finally:
            log.info(
                "[H3SparkAttn] mode=%s backend=%s accel_calls=%d dense_calls=%d protect_audio=%s "
                "pin_all_cond=%s warmup=%d warmup_pct=%.2f dense_layers=%s",
                kind, stats["backend"], stats["accel_calls"], stats["dense_calls"],
                protect_audio, pin_all_cond_queries, dense_warmup_steps, dense_warmup_percent,
                dense_layers or "none",
            )

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, "mainodes_h3_spark_attn_log", _log_sampler_wrapper)
    return m


# ==============================================================================
#  3. SAFETENSORS-ONLY ANYFLOW 2.0 BASIS HEAD, LORA MAPPER & SIGMA SCHEDULE
# ==============================================================================

_AF2_BLOCK_RE = re.compile(r"^(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.+)$")
_AF2_LORA_A_RE = re.compile(r"\.lora_A\.(?:[A-Za-z0-9_]+\.)?weight$")


def anyflow2_raw_time(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    """Invert shifted sigma back to the base raw-time coordinate in [0, 1]."""
    return sigma / (shift - (shift - 1.0) * sigma)


def anyflow2_sigmas(
    steps: int = 4,
    shift: float = ANYFLOW2_SHIFT_VIDEO,
    final_step_size_scale: float = 0.5,
) -> torch.Tensor:
    """AnyFlow 2.0 shifted step grid with shortened final step."""
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    if final_step_size_scale != 1.0 and steps > 1:
        t[:-1] = 1.0 - torch.arange(steps, dtype=torch.float64) / (steps - 1 + final_step_size_scale)
    return (shift * t / (1.0 + (shift - 1.0) * t)).float()


def anyflow2_basis_coefficients(
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    shift: float,
    count: int = ANYFLOW2_NUM_HORIZON_BASIS,
) -> torch.Tensor:
    """Integrate triangular horizon basis functions over `[sigma, sigma_next]` in shift coordinates."""
    start = 1.0 - anyflow2_raw_time(sigma.double(), shift)
    end = 1.0 - anyflow2_raw_time(sigma_next.double(), shift)
    start, end = torch.broadcast_tensors(start, end)
    start, end = start.clamp(0.0, 1.0), end.clamp(0.0, 1.0)
    if count == 1:
        return torch.ones(*start.shape, 1, dtype=torch.float32, device=start.device)

    centers = torch.linspace(0.0, 1.0, count, dtype=start.dtype, device=start.device)
    spacing = 1.0 / (count - 1)
    point = (1.0 - (start[..., None] - centers).abs() / spacing).clamp_min(0.0)
    k = shift - 1.0

    def _integrate(left: torch.Tensor, right: torch.Tensor, slope: float, value: torch.Tensor) -> torch.Tensor:
        length = (right - left).clamp_min(0.0)
        zl = 1.0 + k * (1.0 - left)
        zr = zl - k * length
        mass = shift * length / (zl * zr)
        beta = k * length / zl
        small = beta.abs() < 1e-3
        safe = torch.where(small, torch.full_like(beta, 0.5), beta)
        frac = (safe + (1.0 - safe) * torch.log1p(-safe)) / safe.square()
        frac = torch.where(small, 0.5 + beta / 6.0 + beta.square() / 12.0 + beta.pow(3) / 20.0, frac)
        return mass * (value + slope * length * frac)

    left = torch.maximum(start[..., None], centers - spacing)
    right = torch.minimum(end[..., None], centers)
    rising = _integrate(left, right, 1.0 / spacing, 1.0 + (left - centers) / spacing)

    left = torch.maximum(start[..., None], centers)
    right = torch.minimum(end[..., None], centers + spacing)
    falling = _integrate(left, right, -1.0 / spacing, 1.0 - (left - centers) / spacing)

    delta = shift * (end - start) / ((1.0 + k * (1.0 - start)) * (1.0 + k * (1.0 - end)))
    avg = (rising + falling) / torch.where(delta == 0.0, torch.ones_like(delta), delta)[..., None]
    return torch.where(((end - start).abs() < 1e-6)[..., None], point, avg).float()


class AnyFlow2BasisHead:
    """Contracts the 128-basis horizon LoRA bank onto H3's video & audio output heads per step."""

    def __init__(self, heads: dict[str, tuple[torch.Tensor, torch.Tensor]], strength: float = 1.0):
        self.heads = heads
        self.strength = float(strength)

    @staticmethod
    def interval(sigma: torch.Tensor, sample_sigmas: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if sample_sigmas is None or sample_sigmas.numel() < 2:
            return sigma, sigma
        ss = sample_sigmas.to(sigma.device)
        idx = int((ss - sigma).abs().argmin().item())
        return sigma, ss[min(idx + 1, int(ss.shape[0]) - 1)]

    def apply(
        self,
        stream: str,
        h: torch.Tensor,
        base_out: torch.Tensor,
        sigma: torch.Tensor | float,
        sample_sigmas: torch.Tensor | None,
        *,
        shift_video: float = ANYFLOW2_SHIFT_VIDEO,
        shift_audio: float = ANYFLOW2_SHIFT_AUDIO,
    ) -> torch.Tensor:
        a, b = self.heads[stream]
        sig_t = torch.as_tensor(sigma, dtype=torch.float32, device=h.device).reshape(())
        lo_v, hi_v = self.interval(sig_t, sample_sigmas)
        if stream == "video":
            coeff = anyflow2_basis_coefficients(lo_v, hi_v, shift_video)
        else:
            raw_lo = anyflow2_raw_time(lo_v.double(), shift_video)
            raw_hi = anyflow2_raw_time(hi_v.double(), shift_video)
            lo_a = shift_audio * raw_lo / (1.0 + (shift_audio - 1.0) * raw_lo)
            hi_a = shift_audio * raw_hi / (1.0 + (shift_audio - 1.0) * raw_hi)
            coeff = anyflow2_basis_coefficients(lo_a, hi_a, shift_audio)

        out_features = int(base_out.shape[-1])
        b_mat = b.to(device=h.device, dtype=h.dtype).reshape(-1, out_features, b.shape[-1])
        a_mat = a.to(device=h.device, dtype=h.dtype)
        c = coeff.reshape(-1).to(device=h.device, dtype=b_mat.dtype)
        if c.shape[0] != b_mat.shape[0]:
            raise ValueError(f"AnyFlow2BasisHead: head holds {b_mat.shape[0]} bases, got {c.shape[0]} coefficients")
        b_eff = torch.einsum("n,nor->or", c, b_mat)
        scale = float(coeff.sum().item())
        return base_out * scale + self.strength * F.linear(F.linear(h, a_mat), b_eff)


def _strip_af2_key(key: str) -> str:
    k = key.removeprefix("ema.").removeprefix("base_model.model.")
    return _AF2_LORA_A_RE.sub("", k)


def map_anyflow2_lora_state_dict(
    lora_sd: dict[str, torch.Tensor], inner: int, ffn: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Convert AnyFlow 2.0 H3 safetensors state dict into ComfyUI LoRA entries, key_map, and BasisHead pair."""
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for key, val in lora_sd.items():
        if _AF2_LORA_A_RE.search(key):
            a_map[_strip_af2_key(key)] = val
        elif ".lora_B." in key:
            b_map[_strip_af2_key(key.replace("lora_B", "lora_A"))] = val

    entries: dict[str, torch.Tensor] = {}
    key_map: dict[str, Any] = {}
    heads: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for base, a in a_map.items():
        if base not in b_map:
            raise ValueError(f"AnyFlow 2.0 LoRA missing matching lora_B for {base}")
        b = b_map[base]

        if base in ("proj_out.basis_proj", "audio_proj_out.basis_proj"):
            heads["video" if base.startswith("proj_out") else "audio"] = (a, b)
            continue

        match = _AF2_BLOCK_RE.match(base)
        if match is None:
            raise ValueError(f"Unexpected AnyFlow 2.0 key: {base}")
        prefix, idx, module = match.groups()
        root = "diffusion_model." + ("blocks" if prefix == "transformer_blocks" else "token_refiner.blocks") + f".{idx}"

        if module in ("attn.to_q", "attn.to_k", "attn.to_v"):
            third = "qkv".index(module[-1])
            entries[base + ".lora_A.weight"] = a
            entries[base + ".lora_B.weight"] = b
            key_map[base] = (f"{root}.attn.qkv_proj.weight", (0, third * inner, inner))
        elif module == "ff.net.0.proj":
            # Diffusers stores [value; gate]; ComfyUI MiniMax-H3 MLP expects [gate; value].
            half = b.shape[0] // 2
            if half != ffn:
                raise ValueError(f"AnyFlow 2.0 fc1 half-width {half} != model ffn {ffn}")
            for part, rows, start in (("value", b[:half], ffn), ("gate", b[half:], 0)):
                entries[f"{base}.{part}.lora_A.weight"] = a
                entries[f"{base}.{part}.lora_B.weight"] = rows
                key_map[f"{base}.{part}"] = (f"{root}.mlp.fc1.weight", (0, start, ffn))
        elif module in ("attn.to_out.0", "ff.net.2"):
            entries[base + ".lora_A.weight"] = a
            entries[base + ".lora_B.weight"] = b
            key_map[base] = f"{root}." + ("attn.out_proj.weight" if module == "attn.to_out.0" else "mlp.fc2.weight")
        else:
            raise ValueError(f"Unmapped AnyFlow 2.0 module: {module}")

    if set(heads) != {"video", "audio"}:
        raise ValueError(f"AnyFlow 2.0 H3 LoRA must include both video and audio basis heads; found {sorted(heads)}")
    return entries, key_map, heads


def apply_h3_anyflow2_lora(model, lora_path: str, strength: float = 1.0):
    """Load an AnyFlow 2.0 `.safetensors` LoRA + per-call scoped BasisHead onto `model.clone()`."""
    if not str(lora_path).lower().endswith(".safetensors"):
        raise ValueError(
            f"AnyFlow 2.0 LoRA must be a .safetensors file (got {lora_path!r}). "
            "MAINodes loads safetensors only (no pickle/torch.load). "
            "Convert the released .pt file once by saving raw['ema'] via safetensors.torch.save_file."
        )
    lora_sd = safetensors_load_file(lora_path, device="cpu")
    dm = model.get_model_object("diffusion_model")
    if not hasattr(dm, "blocks") or not hasattr(dm, "final_layer"):
        raise ValueError("H3AnyFlow2LoRA expects a ComfyUI MiniMax-H3 diffusion model")

    inner = int(dm.blocks[0].attn.out_proj.weight.shape[1])
    ffn = int(dm.blocks[0].mlp.fc2.weight.shape[1])
    entries, key_map, heads = map_anyflow2_lora_state_dict(lora_sd, inner, ffn)
    patches = comfy.lora.load_lora(entries, key_map)

    m = model.clone()
    loaded = set(m.add_patches(patches, float(strength)))
    missed = set(patches) - loaded
    if missed:
        raise ValueError(f"AnyFlow 2.0 LoRA had {len(missed)} unmapped weights on this model")

    head = AnyFlow2BasisHead(heads, strength=float(strength))
    to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
    to["mainodes_anyflow2_head"] = head

    # Per-call scoped FinalLayer wrapper: active ONLY during this patched model's forward call,
    # restored in finally: so unpatched models never suffer global class mutation.
    def _anyflow2_dm_wrapper(executor, x, timestep, context, transformer_options={}, *args, **kwargs):
        dm_inst = executor.class_obj
        active_head: AnyFlow2BasisHead | None = (transformer_options or {}).get("mainodes_anyflow2_head")
        if active_head is None:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)

        shift_v = float((transformer_options or {}).get("minimax_h3_sigma_shift_video", ANYFLOW2_SHIFT_VIDEO))
        shift_a = float((transformer_options or {}).get("minimax_h3_sigma_shift_audio", ANYFLOW2_SHIFT_AUDIO))
        fl = dm_inst.final_layer
        orig_fl_forward = fl.forward

        def _scoped_final_forward(h_final, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
            if getattr(fl, "pdd_steps", 1) != 1:
                raise ValueError(f"AnyFlow 2.0 expects a plain 1-head H3 checkpoint, got pdd_steps={fl.pdd_steps}")
            shift, scale = fl.adaln_proj(t_emb)
            out = []
            for stream, proj, seg in (("video", fl.video_out, video_seg), ("audio", fl.audio_out, audio_seg)):
                if proj is None:
                    continue
                h_mod = fl._modulate(h_final, shift, scale, seg)
                out.append(
                    active_head.apply(
                        stream, h_mod, proj(h_mod), sigma, sample_sigmas,
                        shift_video=shift_v, shift_audio=shift_a,
                    )
                )
            return out

        fl.forward = _scoped_final_forward
        try:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        finally:
            fl.forward = orig_fl_forward

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "mainodes_h3_anyflow2_head", _anyflow2_dm_wrapper)
    log.info("[H3AnyFlow2LoRA] patched %d weight tensors + scoped 128-basis horizon head (strength=%.2f)", len(patches), strength)
    return m


# ==============================================================================
#  4. UNIFIED ACCELERATION PRESET REGISTRY (WEB UI PLAYGROUND)
# ==============================================================================

ACCEL_PRESETS: dict[str, dict[str, Any]] = {
    "v2 Optimized Stack: Base 20st + Hermite/PerStream LiteCa + Safe Spark (39-42,49 dense)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none",
        liteca="auto_balanced_v2 (Hermite O2 + Per-Stream TTC + Turbo Guard)",
        attn="spark_safe_v2 (k=0.20, dense 39-42/49 + 20% warmup)",
        dense_warmup=0,
        note="Hermite O=2 + per-stream video/audio TTC + Spark k=0.20 with layers 39-42,49 & all-cond pinned dense + 20% dense warmup.",
    ),
    "v2 Quality: Base 20st + Hermite/PerStream LiteCa (Zero Sparse, ~1.9-2.2x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none",
        liteca="paper_hermite_v2 (FE8/N5/O2 Hermite + Per-Stream TTC, ~2.0x)",
        attn="off",
        dense_warmup=0,
        note="BF16 attention + Hermite O=2 + independent video/audio TTC (+0.65 dB vid & +1.13 dB aud over Taylor O=1).",
    ),
    "v2 CGTaylor HQ: Base 20st Dynamic Probe + Per-Stream TTC (Top Audio Fidelity)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none",
        liteca="cgtaylor_hq_v2 (Dynamic Block-0 Probe + Per-Stream TTC)",
        attn="off",
        dense_warmup=0,
        note="Dynamic block-0 Taylor-error probe auto-places anchors with dense tail for maximum audio & motion fidelity.",
    ),
    "v2 Turbo 8-step + Short-Run LiteCa (FF.F.F.F) + Safe Spark (~4.5x+)": dict(
        sampler="euler", steps=8, schedule="simple", cfg=1.0,
        lora_mode="pika",
        liteca="auto_balanced_v2 (Hermite O2 + Per-Stream TTC + Turbo Guard)",
        attn="spark_safe_v2 (k=0.20, dense 39-42/49 + 20% warmup)",
        dense_warmup=0,
        note="Select an 8-step Turbo LoRA in pika_lora: FF.F.F.F short-run guard (max 1 cached in a row + last anchor) + Safe Spark.",
    ),
    "v2 Turbo 8-step + Short-Run LiteCa Only (FF.F.F.F, Zero Sparse)": dict(
        sampler="euler", steps=8, schedule="simple", cfg=1.0,
        lora_mode="pika",
        liteca="auto_balanced_v2 (Hermite O2 + Per-Stream TTC + Turbo Guard)",
        attn="off",
        dense_warmup=0,
        note="Select an 8-step Turbo LoRA in pika_lora: FF.F.F.F short-run guard (5/8 full steps) + Per-Stream TTC.",
    ),
    "v2 Turbo 8-step Dense (Quality Baseline)": dict(
        sampler="euler", steps=8, schedule="simple", cfg=1.0,
        lora_mode="pika",
        liteca="off",
        attn="off",
        dense_warmup=0,
        note="Select an 8-step Turbo LoRA in pika_lora: 8 full dense Euler steps (no caching or sparse attention).",
    ),
    "Base 20-step Dense (Quality Reference)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="off", attn="off", dense_warmup=0,
        note="Stock 20-step Euler dense reference (0 speedup, maximum baseline fidelity).",
    ),
    "Base 20-step + LiteCa Balanced (FE8/N5/O1 + TTC, ~1.94x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="paper_balanced (FE8/N5/O1 + TTC, ~1.9-2.3x)", attn="off", dense_warmup=0,
        note="10 anchor + 10 cached steps, 0.00 dB audio SNR shift, ~26.8 dB PSNR vs 20st dense.",
    ),
    "Base 30-step + LiteCa Paper (FE8/N5/O1 + TTC, ~2.30x)": dict(
        sampler="euler", steps=30, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="paper_balanced (FE8/N5/O1 + TTC, ~1.9-2.3x)", attn="off", dense_warmup=0,
        note="Paper schedule: 12 anchor + 18 cached steps, ~2.30x faster, ~27.6 dB PSNR vs 30st dense.",
    ),
    "Base 20-step + LiteCa Fast (FE6/N4/O1 + TTC, ~2.15x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="fast (FE6/N4/O1 + TTC, ~2.15x)", attn="off", dense_warmup=0,
        note="Faster LiteCa schedule (FE6/N4/O1): 9 anchor + 11 cached steps.",
    ),
    "Base 20-step + Comfy-Kitchen INT8 Dense (~1.25x, Lossless)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="off", attn="comfy_kitchen_int8 (dense)", dense_warmup=0,
        note="Exact dense INT8 attention: ~1.25x faster, ~34.4 dB PSNR, 0.00 dB audio shift.",
    ),
    "Base 20-step + Spark-Attn Fidelity (k=0.20 + Audio Pin, ~1.44x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="off", attn="spark_fidelity (k=0.20, reweight)", dense_warmup=0,
        note="Spark top-20% sparse video attention with [video|prefix] fix, layers 39-42,49 dense & conditioning pin.",
    ),
    "Base 20-step + Spark-Attn Fidelity + 20% Dense Warmup (~1.35x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="off", attn="spark_safe_v2 (k=0.20, dense 39-42/49 + 20% warmup)", dense_warmup=4,
        note="First 4 steps dense for sharp global structure, then Safe Spark k=0.20 (layers 39-42,49 dense).",
    ),
    "Base 20-step + LiteCa Balanced + Spark-Attn (~2.7x Stack)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="paper_hermite_v2 (FE8/N5/O2 Hermite + Per-Stream TTC, ~2.0x)",
        attn="spark_safe_v2 (k=0.20, dense 39-42/49 + 20% warmup)", dense_warmup=4,
        note="Upgraded orthogonal stack: Hermite/Per-Stream LiteCa + Safe Spark (39-42,49 dense + 4 dense warmup).",
    ),
    "Base 20-step + Sol-Attn (tau=1.0 + Audio Pin, ~1.60x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="off", attn="sol_balanced (tau=1.0)", dense_warmup=0,
        note="Sol-Attn adaptive threshold tau=1.0 with dense audio/prefix pinning and sensitive layers dense.",
    ),
    "Pika H3 Flex (6-step LCM, ~3.4x)": dict(
        sampler="lcm", steps=6, schedule="pika_6", cfg=1.0,
        lora_mode="pika", liteca="off", attn="off", dense_warmup=0,
        note="Requires Pika H3 Flex LoRA in pika_lora. 6-step LCM exact knots.",
    ),
    "AnyFlow 2.0 T2VA / FL2VA (4-step Euler, ~4.9x)": dict(
        sampler="euler", steps=4, schedule="anyflow2_t2va", cfg=1.0,
        lora_mode="anyflow2", liteca="off", attn="off", dense_warmup=0,
        note="Requires AnyFlow 2.0 T2VA .safetensors LoRA in anyflow2_lora. 4-step Euler + BasisHead.",
    ),
    "AnyFlow 2.0 T2VA + Spark-Attn Fidelity (4-step Euler, ~6.7x)": dict(
        sampler="euler", steps=4, schedule="anyflow2_t2va", cfg=1.0,
        lora_mode="anyflow2", liteca="off", attn="spark_fidelity (k=0.20, reweight)", dense_warmup=0,
        note="Fastest verified 720p recipe (~6.7x vs 20st dense): AnyFlow 2.0 4-step + Safe Spark k=0.20.",
    ),
    "AnyFlow 2.0 Ref2VA (4-step Euler, ~4.9x)": dict(
        sampler="euler", steps=4, schedule="anyflow2_ref2va", cfg=1.0,
        lora_mode="anyflow2", liteca="off", attn="off", dense_warmup=0,
        note="Requires AnyFlow 2.0 Ref2VA .safetensors LoRA + Ref2VA checkpoint. 4-step Euler.",
    ),
}


def _resample_knots(points: Sequence[float], steps: int) -> torch.Tensor:
    if steps == len(points) - 1:
        return torch.tensor(points, dtype=torch.float32)
    n = len(points) - 1
    out = []
    for k in range(steps + 1):
        x = k * n / float(steps)
        i = min(int(x), n - 1)
        out.append(points[i] + (points[i + 1] - points[i]) * (x - i))
    return torch.tensor(out, dtype=torch.float32)


def _safetensors_lora_options(include_none: bool = False) -> list[str]:
    all_loras = list(folder_paths.get_filename_list("loras"))
    safe = [f for f in all_loras if f.lower().endswith(".safetensors")]
    options = safe if safe else all_loras
    return (["none"] + options) if include_none else (options or ["none"])


# ==============================================================================
#  5. COMFYUI V3 NODE DEFINITIONS
# ==============================================================================

class H3LiteCa(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3LiteCa",
            display_name="H3 LiteCa Feature Cache",
            category="MAINodes/Accel",
            description=(
                "Training-free LiteCa feature caching for MiniMax-H3 (rank-3 AdaLN SVD + Hermite/Taylor "
                "extrapolation + independent per-stream Video/Audio FinalLayer TTC + short-run Turbo guard). "
                "Works on pruned & unpruned H3 models, FL2VA & Ref2VA, 8-step Turbos & 20-30st base, CFG=1 & CFG>1."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "preset",
                    options=list(LITECA_PRESETS.keys()),
                    default="auto_balanced_v2 (Hermite O2 + Per-Stream TTC + Turbo Guard)",
                    tooltip="Choose a verified LiteCa schedule (auto_* adapts to 8-12st Turbos & 20-50st base) or 'custom'.",
                ),
                io.Int.Input(
                    "warmup_steps", default=8, min=1, max=64,
                    tooltip="Custom only: initial full-compute warmup steps (FE). Paper default: 8.",
                ),
                io.Int.Input(
                    "refresh_interval", default=5, min=1, max=32,
                    tooltip="Custom only: full-compute anchor interval (N) after warmup. Paper default: 5.",
                ),
                io.Int.Input(
                    "max_order", default=2, min=0, max=3,
                    tooltip="Custom only: extrapolation order (0=reuse, 1=linear, 2=Hermite/Taylor curve).",
                ),
                io.Int.Input(
                    "gate_rank", default=3, min=0, max=8,
                    tooltip="Custom only: rank of low-rank AdaLN gate basis (K). Paper default: 3.",
                ),
                io.Boolean.Input(
                    "use_ttc", default=True,
                    tooltip="Custom only: enable Test-Time Calibration via sampled FinalLayer JVP.",
                ),
                io.Boolean.Input(
                    "offload_history", default=False,
                    tooltip="Store anchor history nodes in CPU RAM instead of VRAM (helpful on 16-24 GB cards).",
                ),
                io.Combo.Input(
                    "forecaster",
                    options=["hermite", "taylor", "ema"],
                    default="hermite",
                    optional=True,
                    advanced=True,
                    tooltip="Custom only: extrapolation basis ('hermite' O=2 adds +0.67 dB PSNR on H3 vs 'taylor').",
                ),
                io.Boolean.Input(
                    "per_stream_ttc",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Custom only: fit independent Video (shift=12) and Audio (shift=3) TTC weights (+1.43 dB Audio SI-SNR).",
                ),
                io.Boolean.Input(
                    "anchor_last",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Custom only: always run the final step in full (eliminates short-run Turbo noise & ghosting).",
                ),
                io.Combo.Input(
                    "cache_precision",
                    options=["model", "int8"],
                    default="model",
                    optional=True,
                    advanced=True,
                    tooltip="'model' keeps BF16 caches; 'int8' packs per-row INT8 + FP32 scale (2x smaller cache).",
                ),
                io.Combo.Input(
                    "schedule_mode",
                    options=["fixed", "cgtaylor"],
                    default="fixed",
                    optional=True,
                    advanced=True,
                    tooltip="Custom only: 'fixed' schedule or 'cgtaylor' dynamic block-0 drift probe.",
                ),
                io.Float.Input(
                    "dynamic_threshold",
                    default=0.035,
                    min=0.005,
                    max=1.0,
                    step=0.005,
                    optional=True,
                    advanced=True,
                    tooltip="CGTaylor drift threshold (lower = more anchors & higher fidelity; 0.035 = HQ audio).",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        preset: str,
        warmup_steps: int,
        refresh_interval: int,
        max_order: int,
        gate_rank: int,
        use_ttc: bool,
        offload_history: bool,
        forecaster: str = "hermite",
        per_stream_ttc: bool = True,
        anchor_last: bool = True,
        cache_precision: str = "model",
        schedule_mode: str = "fixed",
        dynamic_threshold: float = 0.035,
    ) -> io.NodeOutput:
        cfg = LITECA_PRESETS.get(preset, LITECA_PRESETS["custom"])
        if not cfg.get("enabled", True):
            return io.NodeOutput(model)
        m = apply_h3_liteca(
            model,
            warmup_steps=int(cfg.get("warmup_steps", warmup_steps)),
            refresh_interval=int(cfg.get("refresh_interval", refresh_interval)),
            max_order=int(cfg.get("max_order", max_order)),
            gate_rank=int(cfg.get("gate_rank", gate_rank)),
            use_ttc=bool(cfg.get("use_ttc", use_ttc)),
            offload_history=bool(offload_history),
            enabled=True,
            speed_mode=str(cfg.get("speed_mode", "custom")),
            forecaster=str(cfg.get("forecaster", forecaster)),
            per_stream_ttc=bool(cfg.get("per_stream_ttc", per_stream_ttc)),
            anchor_last=bool(cfg.get("anchor_last", anchor_last)),
            cache_precision=str(cache_precision),
            schedule_mode=str(cfg.get("schedule_mode", schedule_mode)),
            dynamic_threshold=float(cfg.get("dynamic_threshold", dynamic_threshold)),
        )
        return io.NodeOutput(m)


class H3SparkAttn(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3SparkAttn",
            display_name="H3 Spark / Sol / INT8 Attention",
            category="MAINodes/Accel",
            description=(
                "Reversible attention accelerator for MiniMax-H3 supporting Spark-Attn (with the "
                "verified [video | prefix] video_start=0 reorder fix, sensitive layers 39-42/49 kept dense, "
                "all-conditioning exact keys + dense queries, and 20% dense warmup), Sol-Attn, and Dense INT8. "
                "Stacks cleanly with H3LiteCa and Turbos."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode",
                    options=list(SPARK_ATTN_MODES.keys()),
                    default="spark_safe_v2 (k=0.20, dense 39-42/49 + 20% warmup)",
                    tooltip="Attention acceleration preset or 'custom_spark' to dial parameters manually.",
                ),
                io.Float.Input(
                    "topk_ratio", default=0.20, min=0.02, max=1.0, step=0.01,
                    tooltip="Custom Spark only: fraction of video key blocks kept (0.20=fidelity, 0.10=speed).",
                ),
                io.Float.Input(
                    "tau", default=1.0, min=0.1, max=5.0, step=0.05,
                    tooltip="Sol-Attn threshold (used when mode is sol_balanced / sol_fast).",
                ),
                io.Boolean.Input(
                    "reweight", default=True,
                    tooltip="Custom Spark only: reweight kept block attention mass (recommended True).",
                ),
                io.Combo.Input(
                    "tail_granularity", options=["query", "block"], default="query",
                    tooltip="Custom Spark only: tail block granularity ('query' is highest fidelity).",
                ),
                io.Boolean.Input(
                    "protect_audio", default=True,
                    tooltip="Pin [text | cond | ref | audio] keys and conditioning queries as dense sinks.",
                ),
                io.Int.Input(
                    "dense_warmup_steps", default=0, min=0, max=30,
                    tooltip="Keep first N steps dense (>0 overrides dense_warmup_percent; 0 uses preset percent).",
                ),
                io.Int.Input(
                    "min_tokens", default=4096, min=64, max=65536,
                    tooltip="Sequences shorter than this (including TokenRefiner) always run dense.",
                ),
                io.String.Input(
                    "dense_layers",
                    default=SPARK_SENSITIVE_DENSE_LAYERS,
                    optional=True,
                    advanced=True,
                    tooltip="Custom/override: layers kept dense ('39-42, 49' protects video & LiteCa FinalLayer TTC; '0-1, 37-43, 49' careful; '' all sparse).",
                ),
                io.Float.Input(
                    "dense_warmup_percent",
                    default=0.20,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    advanced=True,
                    tooltip="Custom only (when dense_warmup_steps=0): fraction of leading steps kept dense (0.20 = 20%).",
                ),
                io.Boolean.Input(
                    "pin_all_cond_queries",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="When protect_audio=True, keep ALL conditioning queries (text + ref_img + audio) dense, not just audio.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        mode: str,
        topk_ratio: float,
        tau: float,
        reweight: bool,
        tail_granularity: str,
        protect_audio: bool,
        dense_warmup_steps: int,
        min_tokens: int,
        dense_layers: str = SPARK_SENSITIVE_DENSE_LAYERS,
        dense_warmup_percent: float = 0.20,
        pin_all_cond_queries: bool = True,
    ) -> io.NodeOutput:
        cfg = SPARK_ATTN_MODES.get(mode, SPARK_ATTN_MODES["off"])
        kind = cfg["kind"]
        if kind == "off":
            return io.NodeOutput(model)
        m = apply_h3_spark_attn(
            model,
            kind=kind,
            topk_ratio=float(cfg.get("topk_ratio", topk_ratio)),
            tau=float(cfg.get("tau", tau)),
            reweight=bool(cfg.get("reweight", reweight)),
            tail_granularity=str(cfg.get("tail_granularity", tail_granularity)),
            protect_audio=bool(protect_audio),
            dense_warmup_steps=int(dense_warmup_steps),
            min_tokens=int(min_tokens),
            dense_layers=str(cfg.get("dense_layers", dense_layers)),
            dense_warmup_percent=float(cfg.get("dense_warmup_percent", dense_warmup_percent)),
            pin_all_cond_queries=bool(cfg.get("pin_all_cond_queries", pin_all_cond_queries)),
        )
        return io.NodeOutput(m)


class H3AnyFlow2LoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3AnyFlow2LoRA",
            display_name="H3 AnyFlow 2.0 LoRA (Safetensors)",
            category="MAINodes/Accel",
            description=(
                "Loads a .safetensors AnyFlow 2.0 4-step H3 LoRA onto ComfyUI's MiniMax-H3, "
                "handling the diffusers [value; gate] -> ComfyUI [gate; value] swap and scoping the "
                "128-basis horizon head strictly to this model without permanent global class patches."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "lora_name",
                    options=_safetensors_lora_options(include_none=False),
                    tooltip="Safetensors AnyFlow 2.0 H3 LoRA (T2VA or Ref2VA 4-step).",
                ),
                io.Float.Input("strength", default=1.0, min=-4.0, max=4.0, step=0.05),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, lora_name: str, strength: float) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        m = apply_h3_anyflow2_lora(model, path, strength=float(strength))
        return io.NodeOutput(m)


class H3AnyFlow2Sigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3AnyFlow2Sigmas",
            display_name="H3 AnyFlow 2.0 Sigmas",
            category="MAINodes/Accel",
            description="Generates the exact AnyFlow 2.0 shifted 4-step sigma schedule (t2va or ref2va).",
            inputs=[
                io.Combo.Input(
                    "mode",
                    options=["t2va", "ref2va"],
                    default="t2va",
                    tooltip="t2va uses final_step_size_scale=0.5; ref2va uses 0.6.",
                ),
                io.Int.Input("steps", default=4, min=1, max=50),
                io.Float.Input("shift_video", default=ANYFLOW2_SHIFT_VIDEO, min=0.01, max=100.0, step=0.01),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, mode: str, steps: int, shift_video: float) -> io.NodeOutput:
        sig = anyflow2_sigmas(
            steps=int(steps),
            shift=float(shift_video),
            final_step_size_scale=ANYFLOW2_FINAL_STEP_SCALE[mode],
        )
        return io.NodeOutput(sig)


class H3AccelPreset(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        lora_opts = _safetensors_lora_options(include_none=True)
        return io.Schema(
            node_id="H3AccelPreset",
            display_name="H3 Acceleration Preset",
            category="MAINodes/Accel",
            description=(
                "One-stop preset switcher for comparing MiniMax-H3 acceleration recipes in ComfyUI: "
                "Base 20st Dense, LiteCa (20st/30st/Fast), Dense INT8, Spark-Attn (Fidelity / +Warmup / "
                "+LiteCa Stack), Sol-Attn, Pika H3 Flex 6-step LCM, and AnyFlow 2.0 4-step "
                "(T2VA / T2VA+Spark / Ref2VA). Outputs patched MODEL, SAMPLER, SIGMAS, cfg, and info."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "preset",
                    options=list(ACCEL_PRESETS.keys()),
                    default="v2 Optimized Stack: Base 20st + Hermite/PerStream LiteCa + Safe Spark (39-42,49 dense)",
                    tooltip="Pick any verified H3 acceleration preset.",
                ),
                io.Combo.Input(
                    "pika_lora",
                    options=lora_opts,
                    default="none",
                    tooltip="Used only when a Pika H3 Flex preset is selected.",
                ),
                io.Combo.Input(
                    "anyflow2_lora",
                    options=lora_opts,
                    default="none",
                    tooltip="Used only when an AnyFlow 2.0 preset is selected (.safetensors only).",
                ),
                io.Float.Input("lora_strength", default=1.0, min=-4.0, max=4.0, step=0.05),
                io.Int.Input(
                    "steps_override", default=0, min=0, max=200,
                    tooltip="0 = use the preset's verified step count; >0 overrides steps.",
                ),
                io.Float.Input(
                    "cfg_override", default=-1.0, min=-1.0, max=30.0, step=0.1,
                    tooltip="-1.0 = use the preset default CFG (1.0); >=0 overrides CFG.",
                ),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01),
            ],
            outputs=[
                io.Model.Output(),
                io.Sampler.Output(),
                io.Sigmas.Output(display_name="sigmas"),
                io.Float.Output(display_name="cfg"),
                io.String.Output(display_name="preset_info"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        preset: str,
        pika_lora: str,
        anyflow2_lora: str,
        lora_strength: float,
        steps_override: int,
        cfg_override: float,
        shift_video: float,
        shift_audio: float,
    ) -> io.NodeOutput:
        spec = ACCEL_PRESETS[preset]
        steps = int(steps_override) if int(steps_override) > 0 else int(spec["steps"])
        cfg = float(cfg_override) if float(cfg_override) >= 0.0 else float(spec["cfg"])
        sampler_name = str(spec["sampler"])

        # 1. Apply video/audio flow shifts cleanly.
        m = MiniMaxH3SigmaShift.execute(
            model=model, shift_video=float(shift_video), shift_audio=float(shift_audio),
        ).result[0]

        # 2. Apply LoRA if preset requires one.
        lora_mode = spec["lora_mode"]
        if lora_mode == "pika":
            if not pika_lora or pika_lora == "none":
                raise ValueError(f"Preset {preset!r} requires a Pika H3 Flex LoRA selected in 'pika_lora'.")
            m = nodes.LoraLoaderModelOnly().load_lora_model_only(m, pika_lora, float(lora_strength))[0]
        elif lora_mode == "anyflow2":
            if not anyflow2_lora or anyflow2_lora == "none":
                raise ValueError(
                    f"Preset {preset!r} requires a .safetensors AnyFlow 2.0 LoRA selected in 'anyflow2_lora'."
                )
            path = folder_paths.get_full_path_or_raise("loras", anyflow2_lora)
            m = apply_h3_anyflow2_lora(m, path, strength=float(lora_strength))

        # 3. Apply attention accelerator (Spark / Sol / Comfy-Kitchen INT8) if requested.
        attn_mode = spec["attn"]
        if attn_mode != "off":
            acfg = SPARK_ATTN_MODES[attn_mode]
            m = apply_h3_spark_attn(
                m,
                kind=acfg["kind"],
                topk_ratio=float(acfg.get("topk_ratio", 0.20)),
                tau=float(acfg.get("tau", 1.0)),
                reweight=bool(acfg.get("reweight", True)),
                tail_granularity=str(acfg.get("tail_granularity", "query")),
                protect_audio=True,
                dense_warmup_steps=int(spec.get("dense_warmup", 0)),
                dense_layers=str(acfg.get("dense_layers", SPARK_SENSITIVE_DENSE_LAYERS)),
                dense_warmup_percent=float(acfg.get("dense_warmup_percent", 0.0)),
                pin_all_cond_queries=bool(acfg.get("pin_all_cond_queries", True)),
            )

        # 4. Apply LiteCa feature cache if requested (chains cleanly on top of Spark/Sol/INT8!).
        liteca_mode = spec["liteca"]
        if liteca_mode != "off":
            lcfg = LITECA_PRESETS[liteca_mode]
            m = apply_h3_liteca(
                m,
                warmup_steps=int(lcfg.get("warmup_steps", 8)),
                refresh_interval=int(lcfg.get("refresh_interval", 5)),
                max_order=int(lcfg.get("max_order", 1)),
                gate_rank=int(lcfg.get("gate_rank", 3)),
                use_ttc=bool(lcfg.get("use_ttc", True)),
                offload_history=False,
                enabled=True,
                speed_mode=str(lcfg.get("speed_mode", "custom")),
                forecaster=str(lcfg.get("forecaster", "taylor")),
                per_stream_ttc=bool(lcfg.get("per_stream_ttc", False)),
                anchor_last=bool(lcfg.get("anchor_last", False)),
                schedule_mode=str(lcfg.get("schedule_mode", "fixed")),
                dynamic_threshold=float(lcfg.get("dynamic_threshold", 0.035)),
            )

        # 5. Build exact sigma schedule.
        sched = spec["schedule"]
        if sched == "pika_6":
            sigmas = _resample_knots(PIKA_SIGMAS, steps)
        elif sched == "anyflow2_t2va":
            sigmas = anyflow2_sigmas(steps, float(shift_video), ANYFLOW2_FINAL_STEP_SCALE["t2va"])
        elif sched == "anyflow2_ref2va":
            sigmas = anyflow2_sigmas(steps, float(shift_video), ANYFLOW2_FINAL_STEP_SCALE["ref2va"])
        else:
            sigmas = comfy.samplers.calculate_sigmas(
                m.get_model_object("model_sampling"), sched, steps
            ).cpu()

        sampler = comfy.samplers.sampler_object(sampler_name)
        info = (
            f"{preset} | sampler={sampler_name} steps={steps} cfg={cfg:g} "
            f"shift={shift_video:g}/{shift_audio:g} | {spec['note']}"
        )
        return io.NodeOutput(m, sampler, sigmas, cfg, info)


NODE_CLASS_MAPPINGS = {
    "H3LiteCa": H3LiteCa,
    "H3SparkAttn": H3SparkAttn,
    "H3AnyFlow2LoRA": H3AnyFlow2LoRA,
    "H3AnyFlow2Sigmas": H3AnyFlow2Sigmas,
    "H3AccelPreset": H3AccelPreset,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3LiteCa": "H3 LiteCa Feature Cache",
    "H3SparkAttn": "H3 Spark / Sol / INT8 Attention",
    "H3AnyFlow2LoRA": "H3 AnyFlow 2.0 LoRA (Safetensors)",
    "H3AnyFlow2Sigmas": "H3 AnyFlow 2.0 Sigmas",
    "H3AccelPreset": "H3 Acceleration Preset",
}
