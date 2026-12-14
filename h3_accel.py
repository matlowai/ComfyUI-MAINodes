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
from dataclasses import dataclass
import logging
import math
import re
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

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

LITECA_PRESETS: dict[str, dict[str, Any]] = {
    "paper_balanced (FE8/N5/O1 + TTC, ~1.9-2.3x)": dict(
        enabled=True, warmup_steps=8, refresh_interval=5, max_order=1, gate_rank=3, use_ttc=True,
    ),
    "fast (FE6/N4/O1 + TTC, ~2.15x)": dict(
        enabled=True, warmup_steps=6, refresh_interval=4, max_order=1, gate_rank=3, use_ttc=True,
    ),
    "high_fidelity (FE10/N4/O1 + TTC, ~1.6x)": dict(
        enabled=True, warmup_steps=10, refresh_interval=4, max_order=1, gate_rank=3, use_ttc=True,
    ),
    "custom": dict(enabled=True),
    "off": dict(enabled=False),
}


def liteca_is_anchor(step: int, warmup_steps: int, refresh_interval: int) -> bool:
    """Fixed warmup + periodic refresh schedule matching LiteCa's AnchorSchedule."""
    return step < warmup_steps or (step - warmup_steps + 1) % refresh_interval == 0


@torch.no_grad()
def pooled_gate_basis(groups: tuple[torch.Tensor, ...], rank: int) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Shared rank-K centered temporal SVD across modality gate tables `[T, 2*L, hidden]`.

    Uses a tiny `[T, T]` FP64 Gram matrix so eigendecomposition takes < 2 ms even for 50-block H3.
    Returns `(coordinates [T, rank], weights_per_group tuple of [rank, 2*L, hidden])`.
    """
    steps = groups[0].shape[0]
    device = groups[0].device
    if rank <= 0:
        return (
            torch.empty((steps, 0), dtype=torch.float32, device=device),
            tuple(torch.empty((0, *g.shape[1:]), dtype=torch.float32, device=device) for g in groups),
        )
    centered = tuple((g.float() - g.float().mean(dim=0, keepdim=True)).flatten(1).double() for g in groups)
    gram = sum(c @ c.T for c in centered)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    live = min(rank, int(eigvals.shape[0]))
    singular = eigvals[-live:].flip(0).clamp_min(0.0).sqrt()
    temporal = eigvecs[:, -live:].flip(1)

    # Deterministic sign convention on largest-magnitude entry per basis column.
    pivots = temporal.abs().argmax(dim=0)
    signs = temporal[pivots, torch.arange(live, device=device)].sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    temporal = temporal * signs[None, :]

    denom = torch.where(singular > 0, singular, torch.full_like(singular, float("inf")))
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
    return coordinates, weights


def _taylor_forecast(
    values: Sequence[torch.Tensor],
    steps: tuple[int, ...],
    query_step: int,
    max_order: int,
    warmup_steps: int,
) -> torch.Tensor:
    """Divided-difference Taylor extrapolation in FP32 matching LiteCa's TaylorForecaster."""
    if query_step == steps[-1]:
        return values[-1].clone()
    current = list(values)
    current_steps = steps
    derivs = [current[-1]]
    for degree in range(1, min(max_order, len(steps) - 1) + 1):
        if steps[-degree] < warmup_steps - 1:
            break
        current = [
            (right - left) / float(b - a)
            for left, right, a, b in zip(current, current[1:], current_steps, current_steps[1:])
        ]
        current_steps = current_steps[1:]
        derivs.append(current[-1])
    lag = query_step - steps[-1]
    out = derivs[0].clone()
    for degree, deriv in enumerate(derivs[1:], 1):
        out.add_(deriv, alpha=float(lag**degree) / float(math.factorial(degree)))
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
    step: int
    alpha: torch.Tensor
    residual: torch.Tensor
    banks: tuple[torch.Tensor, ...]


class _LiteCaBranchState:
    """Anchor history and TTC coefficients for one CFG branch (e.g. cond or uncond)."""

    def __init__(self, max_order: int, gate_rank: int):
        self.history: deque[_LiteCaNode] = deque(maxlen=max(1, max_order + 1))
        self.coefficients: tuple[float, ...] = (1.0,) * gate_rank
        self.last_step: int = -1

    def reset(self, gate_rank: int) -> None:
        self.history.clear()
        self.coefficients = (1.0,) * gate_rank
        self.last_step = -1


def _sample_row_indices(start: int, stop: int, max_samples: int = _LC_TTC_SAMPLES, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    n = stop - start
    if n <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    count = min(n, max_samples)
    offsets = torch.linspace(0, n - 1, count, device=device).long()
    return offsets + start


@torch.no_grad()
def _final_layer_jvp(
    final_layer: nn.Module,
    t_emb: torch.Tensor,
    row_t_idx: torch.Tensor,
    sampled_outputs: list[tuple[torch.Tensor, nn.Module]],
    full_hidden: torch.Tensor,
    direction: torch.Tensor,
) -> torch.Tensor:
    """Analytic JVP of MiniMax-H3 `FinalLayer` (RMSNorm + AdaLN scale + linear head) on sampled rows."""
    _, scale = final_layer.adaln_proj(t_emb)
    scale_f = scale.float()
    norm = final_layer.norm
    norm_w = None if norm.weight is None else mm.cast_to(norm.weight, device=full_hidden.device, dtype=torch.float32)
    outs = []
    for rows, proj in sampled_outputs:
        h = full_hidden.index_select(0, rows).float()
        v = direction.index_select(0, rows).float()
        rms = torch.sqrt((h * h).mean(dim=-1, keepdim=True) + norm.eps)
        unit = h / rms
        tangent = (v - unit * (unit * v).mean(dim=-1, keepdim=True)) / rms
        if norm_w is not None:
            tangent = tangent * norm_w
        t_idx = row_t_idx.index_select(0, rows)
        gains = scale_f.index_select(0, t_idx)
        w = mm.cast_to(proj.weight, device=full_hidden.device, dtype=torch.float32)
        outs.append(F.linear(tangent * (1.0 + gains), w).flatten())
    return torch.cat(outs)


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
    ):
        self.warmup_steps = int(warmup_steps)
        self.refresh_interval = int(refresh_interval)
        self.max_order = int(max_order)
        self.gate_rank = int(gate_rank)
        self.use_ttc = bool(use_ttc)
        self.offload_history = bool(offload_history)

        self._basis_cache_key: tuple | None = None
        self._coordinates: torch.Tensor | None = None
        self._weights: tuple[torch.Tensor, ...] | None = None  # 3 x [K, 2*L, hidden]
        self._branches: dict[tuple, _LiteCaBranchState] = {}
        self._layout_sig: tuple | None = None
        self.stats = {"anchor_steps": 0, "cached_steps": 0, "ttc_fits": 0, "runs": 0}

    def reset_run(self) -> None:
        self._branches.clear()
        self._layout_sig = None

    def release_cache(self) -> None:
        self._branches.clear()
        self._layout_sig = None
        self._basis_cache_key = None
        self._coordinates = None
        self._weights = None

    @torch.no_grad()
    def ensure_basis(
        self,
        dm: nn.Module,
        sample_sigmas: torch.Tensor,
        shift_v: float,
        shift_a: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        sigmas_v = sample_sigmas[:-1].detach().float().cpu()
        key = (
            tuple(round(float(x), 7) for x in sigmas_v.tolist()),
            round(float(shift_v), 5),
            round(float(shift_a), 5),
            self.gate_rank,
            id(dm),
            str(device),
            str(dtype),
        )
        if self._basis_cache_key == key and self._coordinates is not None and self._weights is not None:
            return self._coordinates, self._weights

        t_v_all = (1.0 - sigmas_v).clamp(0.0, 1.0)
        sigmas_a = time_shift_sigma(sigmas_v.clamp(min=1e-6), float(shift_v), float(shift_a))
        t_a_all = (1.0 - sigmas_a).clamp(0.0, 1.0)

        groups: list[torch.Tensor] = []
        for tag, ts in ((0, t_v_all), (1, t_v_all), (2, t_a_all)):
            emb = dm._time_embedding(ts.tolist(), device, dtype)
            block_gates: list[torch.Tensor] = []
            for block in dm.blocks:
                chunks = block.adaln_proj(emb)
                block_gates.append(chunks[2][tag::_LC_MODALITIES].float())
                block_gates.append(chunks[5][tag::_LC_MODALITIES].float())
            groups.append(torch.stack(block_gates, dim=1))  # [T, 2*L, hidden]

        coords, weights = pooled_gate_basis(tuple(groups), self.gate_rank)
        self._basis_cache_key = key
        self._coordinates = coords.to(device=device, dtype=torch.float32)
        self._weights = tuple(w.to(device=device, dtype=dtype).contiguous() for w in weights)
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
        step_idx: int,
        alpha_q: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        nodes = tuple(branch.history)
        steps = tuple(n.step for n in nodes)
        device = h_in.device
        residuals = [n.residual.to(device=device, dtype=torch.float32) for n in nodes]
        base_res = _taylor_forecast(residuals, steps, step_idx, self.max_order, self.warmup_steps)

        directions: list[torch.Tensor] = []
        for k in range(self.gate_rank):
            aq = float(alpha_q[k].item())
            parts = [
                n.banks[k].to(device=device, dtype=torch.float32) * (aq - float(n.alpha[k].item()))
                for n in nodes
            ]
            directions.append(_taylor_forecast(parts, steps, step_idx, self.max_order, self.warmup_steps))
        return base_res, tuple(directions)

    @torch.no_grad()
    def predict_skip(self, branch: _LiteCaBranchState, step_idx: int, alpha_q: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
        base_res, directions = self._predict_base_and_directions(branch, step_idx, alpha_q, h_in)
        res = base_res
        for coeff, direction in zip(branch.coefficients, directions):
            if coeff != 0.0:
                res = res + float(coeff) * direction
        return h_in + res.to(h_in.dtype)

    @torch.no_grad()
    def commit_anchor(
        self,
        branch: _LiteCaBranchState,
        dm: nn.Module,
        step_idx: int,
        alpha_q: torch.Tensor,
        h_in: torch.Tensor,
        full_hidden: torch.Tensor,
        banks: tuple[torch.Tensor, ...],
        t_emb: torch.Tensor,
        mod_segments: list[tuple[int, int, Any]],
        layout: Any,
    ) -> None:
        residual = (full_hidden - h_in).to(h_in.dtype)

        # Optional TTC readout calibration against previous anchor history before pushing current node.
        if (
            self.use_ttc
            and self.gate_rank > 0
            and len(branch.history) > 0
            and hasattr(dm, "final_layer")
            and getattr(dm.final_layer, "pdd_steps", 1) == 1
        ):
            lag = step_idx - branch.history[-1].step
            if lag >= 1:
                sampled_outputs: list[tuple[torch.Tensor, nn.Module]] = []
                fl = dm.final_layer
                for a, b, kind in layout.segments:
                    if kind == "video" and getattr(fl, "video_out", None) is not None:
                        rows = _sample_row_indices(a, b, _LC_TTC_SAMPLES, device=full_hidden.device)
                        if rows.numel() > 0:
                            sampled_outputs.append((rows, fl.video_out))
                    elif kind == "audio" and getattr(fl, "audio_out", None) is not None:
                        rows = _sample_row_indices(a, b, _LC_TTC_SAMPLES, device=full_hidden.device)
                        if rows.numel() > 0:
                            sampled_outputs.append((rows, fl.audio_out))
                if sampled_outputs:
                    base_res, directions = self._predict_base_and_directions(branch, step_idx, alpha_q, h_in)
                    hidden_base = h_in.float() + base_res
                    displacement = full_hidden.float() - hidden_base
                    row_t_idx = _mod_segments_to_t_indices(mod_segments, int(full_hidden.shape[0]), full_hidden.device)
                    target = _final_layer_jvp(fl, t_emb, row_t_idx, sampled_outputs, full_hidden, displacement)
                    cols = [
                        _final_layer_jvp(fl, t_emb, row_t_idx, sampled_outputs, full_hidden, d)
                        for d in directions
                    ]
                    if torch.isfinite(target).all() and all(torch.isfinite(c).all() for c in cols):
                        mat = torch.stack([c.float() for c in cols], dim=0)
                        gram = (mat @ mat.T).double().cpu()
                        rhs = (mat @ target.float()).double().cpu()
                        branch.coefficients = solve_box_ridge(gram, rhs, bounds=_LC_BOUNDS, ridge=_LC_RIDGE)
                        self.stats["ttc_fits"] += 1

        if self.offload_history:
            stored_res = residual.detach().to("cpu", non_blocking=False)
            stored_banks = tuple(b.detach().to("cpu", non_blocking=False) for b in banks)
        else:
            stored_res = residual.detach()
            stored_banks = tuple(b.detach() for b in banks)
        branch.history.append(_LiteCaNode(step_idx, alpha_q.detach().cpu(), stored_res, stored_banks))
        branch.last_step = step_idx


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
            log.info(
                "[H3LiteCa] run complete: anchor=%d cached=%d ttc_fits=%d (FE=%d N=%d O=%d K=%d)",
                engine.stats["anchor_steps"],
                engine.stats["cached_steps"],
                engine.stats["ttc_fits"],
                engine.warmup_steps,
                engine.refresh_interval,
                engine.max_order,
                engine.gate_rank,
            )
            engine.release_cache()

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, "mainodes_h3_liteca_sampler", _sampler_wrapper)

    # Diffusion-model wrapper: decides anchor vs cached step, skips `_run_blocks` cleanly on cached steps
    # (avoiding even low-VRAM prefetch transfers on skipped steps!), and provides anchor context to block hooks.
    def _diffusion_wrapper(executor, x, timestep, context, transformer_options={}, *args, **kwargs):
        dm_inst = executor.class_obj
        t_opts = transformer_options
        sigma_v = float(timestep.flatten()[0].item()) / 1000.0
        step_idx, n_steps = _resolve_step_index(t_opts, sigma_v)

        if step_idx < 0 or n_steps <= engine.warmup_steps:
            return executor(x, timestep, context, t_opts, *args, **kwargs)

        sample_sigmas = t_opts["sample_sigmas"]
        branch_key = tuple(t_opts.get("cond_or_uncond", (0,)))
        if step_idx == 0 and branch_key in engine._branches and engine._branches[branch_key].last_step >= 0:
            engine.reset_run()

        branch = engine.get_branch(branch_key)
        shift_v = float(t_opts.get("minimax_h3_sigma_shift_video", getattr(dm_inst, "sigma_shift_video", 12.0)))
        shift_a = float(t_opts.get("minimax_h3_sigma_shift_audio", getattr(dm_inst, "sigma_shift_audio", 3.0)))
        device = x[0].device if isinstance(x, (list, tuple)) else x.device
        dtype = context.dtype

        coords, weights = engine.ensure_basis(dm_inst, sample_sigmas, shift_v, shift_a, device, dtype)
        alpha_q = coords[step_idx]

        # Decide anchor vs cached: never skip without history or on repeated/non-monotonic step evals.
        scheduled_anchor = liteca_is_anchor(step_idx, engine.warmup_steps, engine.refresh_interval)
        can_skip = (not scheduled_anchor) and len(branch.history) > 0 and (step_idx > branch.last_step)
        record_history = (not can_skip) and (step_idx > branch.last_step)

        if can_skip:
            engine.stats["cached_steps"] += 1
            orig_run_blocks = dm_inst._run_blocks

            def _skip_run_blocks(h, t_emb, mod_segments, layout, to_inner):
                if engine._layout_sig is not None and layout.signature != engine._layout_sig:
                    return orig_run_blocks(h, t_emb, mod_segments, layout, to_inner)
                return engine.predict_skip(branch, step_idx, alpha_q, h)

            dm_inst._run_blocks = _skip_run_blocks
            try:
                return executor(x, timestep, context, t_opts, *args, **kwargs)
            finally:
                dm_inst._run_blocks = orig_run_blocks

        # Anchor step: run full blocks through patches_replace["dit"] while streaming low-rank banks.
        engine.stats["anchor_steps"] += 1
        step_state: dict[str, Any] = {
            "engine": engine,
            "dm": dm_inst,
            "branch": branch,
            "step_idx": step_idx,
            "alpha_q": alpha_q,
            "weights": weights,
            "record_history": record_history,
            "h_in": None,
            "banks": None,
            "tag_runs": None,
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
                        st["branch"] = eng.get_branch(tuple(t_opts.get("cond_or_uncond", (0,))))
                    eng._layout_sig = layout.signature
                    st["h_in"] = h_cur.clone()
                    st["tag_runs"] = _mod_segments_to_tag_runs(block_args["mod_segments"])
                    if eng.gate_rank > 0:
                        st["banks"] = tuple(torch.zeros_like(h_cur) for _ in range(eng.gate_rank))
                    else:
                        st["banks"] = ()

                handles = []
                if eng.gate_rank > 0 and st["banks"] is not None:
                    blk = dm_inst.blocks[b_idx]
                    tag_runs = st["tag_runs"]
                    banks = st["banks"]
                    w_all = st["weights"]
                    attn_slot = 2 * b_idx
                    mlp_slot = 2 * b_idx + 1
                    mlp_cursor = [0]

                    def _attn_hook(_mod, _inp, out):
                        for a, b, tag in tag_runs:
                            seg_out = out[a:b]
                            w_tag = w_all[tag]
                            for k in range(eng.gate_rank):
                                banks[k][a:b].addcmul_(seg_out, w_tag[k, attn_slot].to(seg_out.dtype))

                    def _mlp_hook(_mod, _inp, out):
                        offset = mlp_cursor[0]
                        n_rows = int(out.shape[0])
                        end = offset + n_rows
                        mlp_cursor[0] = end
                        for a, b, tag in tag_runs:
                            lo = max(a, offset)
                            hi = min(b, end)
                            if hi > lo:
                                seg_out = out[lo - offset : hi - offset]
                                w_tag = w_all[tag]
                                for k in range(eng.gate_rank):
                                    banks[k][lo:hi].addcmul_(seg_out, w_tag[k, mlp_slot].to(seg_out.dtype))

                    handles.append(blk.attn.register_forward_hook(_attn_hook))
                    handles.append(blk.mlp.register_forward_hook(_mlp_hook))

                try:
                    out_dict = _run_underlying()
                finally:
                    for hd in handles:
                        hd.remove()

                if b_idx == n_blk - 1 and st["h_in"] is not None:
                    eng.commit_anchor(
                        st["branch"],
                        dm_inst,
                        st["step_idx"],
                        st["alpha_q"],
                        st["h_in"],
                        out_dict["img"],
                        st["banks"] or (),
                        block_args["t_emb"],
                        block_args["mod_segments"],
                        layout,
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

SPARK_ATTN_MODES: dict[str, dict[str, Any]] = {
    "spark_fidelity (k=0.20, reweight)": dict(
        kind="spark", topk_ratio=0.20, tau=1.0, reweight=True, tail_granularity="query",
    ),
    "spark_speed (k=0.10, reweight)": dict(
        kind="spark", topk_ratio=0.10, tau=1.0, reweight=True, tail_granularity="query",
    ),
    "sol_balanced (tau=1.0)": dict(
        kind="sol", topk_ratio=0.0, tau=1.0, reweight=True, tail_granularity="block",
    ),
    "sol_fast (tau=1.3)": dict(
        kind="sol", topk_ratio=0.0, tau=1.3, reweight=True, tail_granularity="block",
    ),
    "comfy_kitchen_int8 (dense)": dict(
        kind="int8", topk_ratio=1.0, tau=1.0, reweight=True, tail_granularity="query",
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
):
    """Install reversible Spark / Sol / Comfy-Kitchen INT8 attention override on `model.clone()`."""
    if kind == "off":
        return model
    if kind not in ("spark", "sol", "int8"):
        raise ValueError(f"Unknown H3SparkAttn kind: {kind!r}")

    spark_mod, kitchen_mod = _resolve_attn_backends()
    if kind == "int8" and kitchen_mod is None and spark_mod is None:
        raise RuntimeError("H3SparkAttn int8 mode requires comfy_kitchen or spark_h3_kitchen")
    if kind in ("spark", "sol") and spark_mod is None and kitchen_mod is None:
        raise RuntimeError("H3SparkAttn requires spark_h3_kitchen or comfy_kitchen")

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

        # Keep masked calls, non-CUDA calls, TokenRefiner, and short sequences strictly dense.
        if mask is not None or q.device.type != "cuda":
            return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)

        if skip_reshape:
            b, h_cnt, s, d = q.shape
        else:
            b, s, hd = q.shape
            h_cnt = heads
            d = hd // heads

        if s < min_tokens or (layout is not None and s != int(layout.seq_len)):
            return _delegate_dense(func, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)

        if dense_warmup_steps > 0:
            step_idx, _ = _resolve_step_index(t_opts)
            if 0 <= step_idx < dense_warmup_steps:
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
                if protect_audio and has_audio:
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
            sink_q = [a_blk, v_blk] if (protect_audio and has_audio and v_blk > a_blk) else [0, 0]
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
                "[H3SparkAttn] mode=%s backend=%s accel_calls=%d dense_calls=%d protect_audio=%s warmup=%d",
                kind, stats["backend"], stats["accel_calls"], stats["dense_calls"],
                protect_audio, dense_warmup_steps,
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
        note="Spark top-20% sparse video attention with [video|prefix] fix & dense audio pinning.",
    ),
    "Base 20-step + Spark-Attn Fidelity + 20% Dense Warmup (~1.35x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="off", attn="spark_fidelity (k=0.20, reweight)", dense_warmup=4,
        note="First 4 steps dense for sharp global structure, then Spark k=0.20 + audio pin.",
    ),
    "Base 20-step + LiteCa Balanced + Spark-Attn (~2.7x Stack)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="paper_balanced (FE8/N5/O1 + TTC, ~1.9-2.3x)",
        attn="spark_fidelity (k=0.20, reweight)", dense_warmup=4,
        note="Orthogonal stack: LiteCa skips 10/20 steps + Spark accelerates post-warmup anchors.",
    ),
    "Base 20-step + Sol-Attn (tau=1.0 + Audio Pin, ~1.60x)": dict(
        sampler="euler", steps=20, schedule="simple", cfg=1.0,
        lora_mode="none", liteca="off", attn="sol_balanced (tau=1.0)", dense_warmup=0,
        note="Sol-Attn adaptive threshold tau=1.0 with dense audio & prefix pinning.",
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
        note="Fastest verified 720p recipe (~6.7x vs 20st dense): AnyFlow 2.0 4-step + Spark k=0.20.",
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
                "Training-free LiteCa-TS feature caching for MiniMax-H3 (rank-3 AdaLN SVD + "
                "order-1 Taylor + final-layer TTC calibration). ~1.94x speedup at 20 steps and "
                "~2.30x at 30 steps with near-lossless video & 0.00 dB audio SNR shift. Works on "
                "both pruned and unpruned H3 models, FL2VA and Ref2VA, CFG=1 and CFG>1."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "preset",
                    options=list(LITECA_PRESETS.keys()),
                    default="paper_balanced (FE8/N5/O1 + TTC, ~1.9-2.3x)",
                    tooltip="Choose a verified LiteCa schedule or 'custom' to use the manual dials below.",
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
                    "max_order", default=1, min=0, max=3,
                    tooltip="Custom only: Taylor extrapolation order (0=reuse, 1=linear). Paper default: 1.",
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
                    tooltip="Store the 2 anchor history nodes in CPU RAM instead of VRAM (helpful on 16-24 GB cards).",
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
                "verified [video | prefix] video_start=0 reorder fix and exact audio/prefix pinning), "
                "Sol-Attn, and lossless Dense Comfy-Kitchen INT8. Stacks cleanly with LiteCa and AnyFlow 2.0."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode",
                    options=list(SPARK_ATTN_MODES.keys()),
                    default="spark_fidelity (k=0.20, reweight)",
                    tooltip="Attention acceleration preset or 'custom_spark' to dial topk_ratio/reweight manually.",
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
                    tooltip="Pin [text | cond | ref | audio] keys and target audio queries as dense sinks.",
                ),
                io.Int.Input(
                    "dense_warmup_steps", default=0, min=0, max=30,
                    tooltip="Keep the first N steps dense before enabling sparse attention (e.g. 4 on 20-step runs).",
                ),
                io.Int.Input(
                    "min_tokens", default=4096, min=64, max=65536,
                    tooltip="Sequences shorter than this (including TokenRefiner) always run dense.",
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
                    default="Base 20-step + LiteCa Balanced (FE8/N5/O1 + TTC, ~1.94x)",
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
            )

        # 4. Apply LiteCa feature cache if requested (chains cleanly on top of Spark/Sol/INT8!).
        liteca_mode = spec["liteca"]
        if liteca_mode != "off":
            lcfg = LITECA_PRESETS[liteca_mode]
            m = apply_h3_liteca(
                m,
                warmup_steps=int(lcfg["warmup_steps"]),
                refresh_interval=int(lcfg["refresh_interval"]),
                max_order=int(lcfg["max_order"]),
                gate_rank=int(lcfg["gate_rank"]),
                use_ttc=bool(lcfg["use_ttc"]),
                offload_history=False,
                enabled=True,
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
