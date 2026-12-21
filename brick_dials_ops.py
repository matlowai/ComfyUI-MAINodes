# SPDX-License-Identifier: GPL-3.0-or-later
"""P2 PyTorch LSE Partition, Beat/Pairwise Coupling, Retake Composition & Layout Helpers.

Implements §§3.3, 4.1, 5.2, and 6.1 math operators in PyTorch (FP32/FP64 accumulation):
  - `torch_group_lse_and_output`: unpadded runtime `d_orig` scaled attention returning `(O_g, L_g)`
  - `torch_beat_coupled_base`: exact 2/3-group LSE `Beat` (`Q_vid -> K_aud_L/R`), zero `S^2` matrix
  - `torch_pairwise_coupled_base`: bounded-memory `pair`/`viscosity` with fail-closed `S^2` cap
  - `torch_mix_lse_stems`: exact RAMP LSE mass conservation (`sum(w)==1`, `w_0 >= p_0`, `s=0` bypass)
  - `torch_compose_retake`: `O_final = O_U + R(q) * (O_mix - O_U)` without double-multiplying `R`
  - `extract_layout_spans` & `extract_retake_receiver_gate`: dynamic `guard_end` & `R(q)` extraction
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from brick_dials.clock import (
    compute_guard_end_from_segments, compute_guard_sink_blocks,
    validate_stereo_audio_layout, video_latent_frame_spans,
)
from brick_dials.schema import CouplerSpec

MAX_PAIRWISE_DENSE_TOKENS: int = 2048
Q_TILE_BLOCK_SIZE: int = 512
K_TILE_BLOCK_SIZE: int = 1024


def _accum_dtype(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def torch_group_lse_and_output(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    scale: Optional[float] = None, valid_mask: Optional[torch.Tensor] = None,
    q_block_size: int = Q_TILE_BLOCK_SIZE, k_block_size: int = K_TILE_BLOCK_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Query/Key-tiled online logsumexp `(O_g, L_g)` in FP32/FP64 (avoids O(S^2) materialization)."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, S, D], got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if k.shape[2] == 0:
        raise ValueError("Group has zero keys (empty group is illegal)")
    if int(v.shape[2]) != int(k.shape[2]):
        raise ValueError(f"Key/value sequence length mismatch: k.shape[2]={int(k.shape[2])} != v.shape[2]={int(v.shape[2])}")
    eff_scale = float(scale) if scale is not None else (float(q.shape[-1]) ** -0.5)
    if not math.isfinite(eff_scale) or eff_scale <= 0.0:
        raise ValueError(f"Invalid attention scale: {eff_scale!r}")

    acc_dt = _accum_dtype(q)
    b_sz, n_heads, q_len, _ = q.shape
    k_len, dv, q_blk, k_blk = int(k.shape[2]), int(v.shape[-1]), max(1, int(q_block_size)), max(1, int(k_block_size))
    kf, vf = k.to(acc_dt), v.to(acc_dt)
    if not bool(torch.isfinite(vf).all().item()):
        raise ValueError("Non-finite value tensor")
    vm = valid_mask.to(device=q.device, dtype=torch.bool) if valid_mask is not None else None
    slice_vm_q = vm is not None and vm.ndim >= 2 and int(vm.shape[-2]) == q_len
    slice_vm_k = vm is not None and vm.ndim >= 1 and int(vm.shape[-1]) == k_len
    out = torch.empty((b_sz, n_heads, q_len, dv), device=q.device, dtype=v.dtype)
    lse = torch.empty((b_sz, n_heads, q_len), device=q.device, dtype=acc_dt)
    for q0 in range(0, q_len, q_blk):
        q1 = min(q_len, q0 + q_blk)
        qf_t = q[:, :, q0:q1, :].to(acc_dt)
        m = torch.full((b_sz, n_heads, q1 - q0), float("-inf"), device=q.device, dtype=acc_dt)
        l_acc = torch.zeros((b_sz, n_heads, q1 - q0), device=q.device, dtype=acc_dt)
        o_acc = torch.zeros((b_sz, n_heads, q1 - q0, dv), device=q.device, dtype=acc_dt)
        for k0 in range(0, k_len, k_blk):
            k1 = min(k_len, k0 + k_blk)
            scores = torch.matmul(qf_t, kf[:, :, k0:k1, :].transpose(-2, -1)) * eff_scale
            if vm is not None:
                vm_t = vm[..., q0:q1, :] if slice_vm_q else vm
                vm_t = vm_t[..., k0:k1] if slice_vm_k else vm_t
                if not bool(torch.isfinite(scores.masked_select(vm_t)).all().item()):
                    raise ValueError("Non-finite score on legal key")
                scores = scores.masked_fill(~vm_t, float("-inf"))
            elif not bool(torch.isfinite(scores).all().item()):
                raise ValueError("Non-finite attention score")
            new_m = torch.maximum(m, scores.max(dim=-1).values)
            safe_m = torch.where(torch.isneginf(new_m), torch.zeros_like(new_m), new_m)
            alpha = torch.where(torch.isneginf(m), torch.zeros_like(m), torch.exp(m - safe_m))
            t_exp = torch.where(torch.isneginf(scores), torch.zeros_like(scores), torch.exp(scores - safe_m.unsqueeze(-1)))
            l_acc = l_acc * alpha + t_exp.sum(dim=-1)
            o_acc = o_acc * alpha.unsqueeze(-1) + torch.matmul(t_exp, vf[:, :, k0:k1, :])
            m = new_m
        if bool(torch.isneginf(m).any().item()) or bool((l_acc <= 0.0).any().item()):
            raise ValueError("All-masked query row encountered (zero legal key support)")
        lse[:, :, q0:q1], out[:, :, q0:q1, :] = m + torch.log(l_acc), (o_acc / l_acc.unsqueeze(-1)).to(dtype=v.dtype)
    return out, lse


def _merge_disjoint_lse_groups(
    group_outs: Sequence[torch.Tensor], group_lses: Sequence[torch.Tensor],
    group_factors: Sequence[torch.Tensor], *, out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact log-domain merge of disjoint key-group `(O_g, L_g)` weighted by `a_g(q) >= 0`."""
    acc_dt = group_lses[0].dtype
    eff_lses: List[torch.Tensor] = []
    for lg, ag in zip(group_lses, group_factors):
        ag_f = ag.to(device=lg.device, dtype=acc_dt)
        pos = ag_f > 0.0
        safe_a = torch.where(pos, ag_f, torch.ones_like(ag_f))
        eff_lses.append(torch.where(pos, lg + torch.log(safe_a), torch.full_like(lg, float("-inf"))))

    stacked = torch.stack(eff_lses, dim=0)
    l_total = torch.logsumexp(stacked, dim=0)
    if bool(torch.isneginf(l_total).any().item()) or bool(torch.isnan(l_total).any().item()):
        raise ValueError("Coupling produced a zero-denominator query row (all legal keys excluded)")

    weights = torch.exp(stacked - l_total.unsqueeze(0))
    o_acc = torch.zeros_like(group_outs[0], dtype=acc_dt)
    for idx, og in enumerate(group_outs):
        o_acc = o_acc + weights[idx].unsqueeze(-1) * og.to(acc_dt)
    return o_acc.to(dtype=out_dtype), l_total


def torch_beat_coupled_base(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    video_q_mask: torch.Tensor, audio_l_k_mask: Optional[torch.Tensor] = None,
    audio_r_k_mask: Optional[torch.Tensor] = None, beat_rules: Sequence[CouplerSpec] = (),
    curve_q_by_rule: Optional[Mapping[str, torch.Tensor]] = None, scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[str, ...]]:
    """Exact 2/3-group LSE `Beat` coupler (`Q_vid -> K_aud_L/R`) with ZERO `S^2` matrix."""
    active = sorted([r for r in beat_rules if r.kind == "beat" and not r.is_neutral()], key=lambda r: r.id)
    if not active:
        o0, l0 = torch_group_lse_and_output(q, k, v, scale=scale)
        return o0, l0, ()

    device, acc_dt = q.device, _accum_dtype(q)
    q_len, k_len = int(q.shape[2]), int(k.shape[2])
    vq = video_q_mask.to(device=device, dtype=torch.bool).reshape(1, 1, q_len)
    al = audio_l_k_mask.to(device=device, dtype=torch.bool).reshape(k_len) if audio_l_k_mask is not None else torch.zeros(k_len, device=device, dtype=torch.bool)
    ar = audio_r_k_mask.to(device=device, dtype=torch.bool).reshape(k_len) if audio_r_k_mask is not None else torch.zeros(k_len, device=device, dtype=torch.bool)
    if bool((al & ar).any().item()): raise ValueError("audio_l_k_mask and audio_r_k_mask must be disjoint")

    a_l = torch.ones((1, 1, q_len), device=device, dtype=acc_dt)
    a_r = torch.ones((1, 1, q_len), device=device, dtype=acc_dt)
    applied: List[str] = []
    for rule in active:
        cq = curve_q_by_rule[rule.id].to(device=device, dtype=acc_dt).reshape(1, 1, q_len) if (curve_q_by_rule and rule.id in curve_q_by_rule) else torch.ones((1, 1, q_len), device=device, dtype=acc_dt)
        factor = torch.where(vq, 1.0 + (float(rule.gain) - 1.0) * cq, torch.ones_like(cq))
        hit = False
        if "audio_l" in rule.channels and bool(al.any().item()): a_l, hit = a_l * factor, True
        if "audio_r" in rule.channels and bool(ar.any().item()): a_r, hit = a_r * factor, True
        if hit: applied.append(rule.id)

    if not applied:
        o0, l0 = torch_group_lse_and_output(q, k, v, scale=scale)
        return o0, l0, ()

    rest = ~(al | ar)
    g_outs, g_lses, g_facs = [], [], []
    for mask_k, fac in ((rest, torch.ones((1, 1, q_len), device=device, dtype=acc_dt)), (al, a_l), (ar, a_r)):
        if bool(mask_k.any().item()):
            idx = torch.nonzero(mask_k, as_tuple=False).flatten()
            og, lg = torch_group_lse_and_output(q, k.index_select(2, idx), v.index_select(2, idx), scale=scale)
            g_outs.append(og); g_lses.append(lg); g_facs.append(fac)

    o_c, l_c = _merge_disjoint_lse_groups(g_outs, g_lses, g_facs, out_dtype=v.dtype)
    return o_c, l_c, tuple(applied)


def torch_pairwise_coupled_base(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    rules: Sequence[Tuple[str, float, torch.Tensor]], scale: Optional[float] = None,
    max_pairwise_tokens: int = MAX_PAIRWISE_DENSE_TOKENS,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[str, ...]]:
    """Bounded-memory pairwise coupling (`pair`/`viscosity`), fail-closing unsafe `S^2`."""
    q_len, k_len = int(q.shape[2]), int(k.shape[2])
    active = sorted([(str(rid), float(g), f) for rid, g, f in rules if float(g) != 1.0], key=lambda x: x[0])
    if not active:
        o0, l0 = torch_group_lse_and_output(q, k, v, scale=scale)
        return o0, l0, ()
    if q_len > int(max_pairwise_tokens) or k_len > int(max_pairwise_tokens):
        raise RuntimeError(
            f"Pairwise coupler (pair/viscosity) blocked to prevent unsafe O(S^2) materialization "
            f"at Q={q_len}, K={k_len} > max_pairwise_tokens={int(max_pairwise_tokens)} "
            f"(NEON-012 Note #2: awaits P4 tiled Triton/Flex kernel)."
        )

    acc_dt = _accum_dtype(q)
    eff_scale = float(scale) if scale is not None else (float(q.shape[-1]) ** -0.5)
    scores = torch.matmul(q.to(acc_dt), k.to(acc_dt).transpose(-2, -1)) * eff_scale
    a_prod = torch.ones((q_len, k_len), device=q.device, dtype=acc_dt)
    for rid, g, f_t in active:
        if not math.isfinite(g) or g < 0.0:
            raise ValueError(f"rule[{rid}]: invalid gain {g!r}")
        a_prod = a_prod * (1.0 + (g - 1.0) * f_t.to(device=q.device, dtype=acc_dt).reshape(q_len, k_len))

    pos = a_prod > 0.0
    if not bool(pos.any(dim=-1).all().item()):
        raise ValueError("Pairwise coupling produced a zero-denominator query row")
    safe_a = torch.where(pos, a_prod, torch.ones_like(a_prod))
    eff_scores = torch.where(pos.unsqueeze(0).unsqueeze(0), scores + torch.log(safe_a).unsqueeze(0).unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(eff_scores, dim=-1)
    weights = torch.exp(eff_scores - lse.unsqueeze(-1))
    out = torch.matmul(weights, v.to(acc_dt)).to(dtype=v.dtype)
    return out, lse, tuple(rid for rid, _, _ in active)


def match_stem_v_rms(
    v_stem: torch.Tensor, v_ref: torch.Tensor, *, eps: float = 1e-6, min_scale: float = 0.05, max_scale: float = 20.0,
) -> torch.Tensor:
    """Per-head RMS-match `v_stem` `[B, H, S_stem, D]` to live block `v_ref` `[B, H, S_ref, D]`."""
    acc_dt = _accum_dtype(v_stem)
    vs_f, vr_f = v_stem.to(acc_dt), v_ref.to(device=v_stem.device, dtype=acc_dt)
    if int(vr_f.shape[0]) != int(vs_f.shape[0]):
        if int(vs_f.shape[0]) == 1: vs_f = vs_f.expand(int(vr_f.shape[0]), -1, -1, -1)
        elif int(vr_f.shape[0]) == 1: vr_f = vr_f.expand(int(vs_f.shape[0]), -1, -1, -1)
    rms_stem = torch.sqrt(vs_f.pow(2).mean(dim=(-2, -1), keepdim=True) + eps)
    rms_ref = torch.sqrt(vr_f.pow(2).mean(dim=(-2, -1), keepdim=True) + eps)
    return (vs_f * (rms_ref / rms_stem).clamp(min=float(min_scale), max=float(max_scale))).to(dtype=v_stem.dtype)


def torch_mix_lse_stems(
    base_out: torch.Tensor, base_lse: torch.Tensor,
    stem_outs: Sequence[torch.Tensor], stem_lses: Sequence[torch.Tensor],
    stem_gates: Sequence[torch.Tensor | float], *, active_stem_mask: Optional[Sequence[bool]] = None,
    logit_biases: Optional[Sequence[float]] = None,
    lse_anchors: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Exact §3.3 RAMP LSE mass-conserving simultaneous stem mixer (with optional LSE anchoring & logit_biases)."""
    if not (len(stem_outs) == len(stem_lses) == len(stem_gates)):
        raise ValueError("stem_outs, stem_lses, and stem_gates must have equal length")
    if logit_biases is not None and len(logit_biases) != len(stem_lses):
        raise ValueError("logit_biases must have equal length to stem_lses")
    if lse_anchors is not None and len(lse_anchors) != len(stem_lses):
        raise ValueError("lse_anchors must have equal length to stem_lses")

    keep_idx = list(range(len(stem_outs))) if active_stem_mask is None else [i for i, fl in enumerate(active_stem_mask) if bool(fl)]
    acc_dt = base_lse.dtype
    if not keep_idx:
        ones = torch.ones_like(base_lse, dtype=acc_dt)
        return {
            "output": base_out, "w_base": ones,
            "w_stems": torch.zeros((0,) + tuple(base_lse.shape), device=base_lse.device, dtype=acc_dt),
            "p_natural": ones.unsqueeze(0), "max_conservation_err": 0.0, "bypassed": True,
        }

    gates_t: List[torch.Tensor] = []
    all_zero = True
    for idx in keep_idx:
        raw_g = stem_gates[idx]
        g_t = raw_g.to(device=base_lse.device, dtype=acc_dt) if torch.is_tensor(raw_g) else torch.tensor(float(raw_g), device=base_lse.device, dtype=acc_dt)
        g_b = torch.broadcast_to(g_t, base_lse.shape)
        if not bool(torch.isfinite(g_b).all().item()) or bool((g_b < 0.0).any().item()) or bool((g_b > 1.0).any().item()):
            raise ValueError(f"Stem {idx}: gate s_i must be finite in [0.0, 1.0]")
        if bool((g_b > 0.0).any().item()): all_zero = False
        gates_t.append(g_b)

    biased_lses: List[torch.Tensor] = [base_lse]
    for i in keep_idx:
        li = stem_lses[i].to(device=base_lse.device, dtype=acc_dt)
        anc_i = lse_anchors[i] if lse_anchors is not None else None
        if anc_i is not None:
            if bool(torch.isnan(li).any().item()) or bool(torch.isposinf(li).any().item()):
                raise ValueError("Non-finite (+inf or NaN) LSE encountered")
            anc_t = torch.broadcast_to(anc_i.to(device=base_lse.device, dtype=acc_dt), base_lse.shape)
            li = torch.where(torch.isneginf(li), li, anc_t)
        if logit_biases is not None:
            bi = float(logit_biases[i])
            if not math.isfinite(bi) or (anc_i is None and bi < 0.0):
                raise ValueError(f"Stem {i}: logit_bias must be finite{' and >= 0.0' if anc_i is None else ''}, got {bi!r}")
            if bi != 0.0: li = li + bi
        biased_lses.append(li)
    lse_stack = torch.stack(biased_lses, dim=0)
    if bool(torch.isnan(lse_stack).any().item()) or bool(torch.isposinf(lse_stack).any().item()):
        raise ValueError("Non-finite (+inf or NaN) LSE encountered")
    if bool(torch.isneginf(lse_stack[0]).any().item()):
        raise ValueError("Base group (index 0) has -inf LSE (missing base support)")

    p_natural = torch.exp(lse_stack - torch.logsumexp(lse_stack, dim=0, keepdim=True))
    if all_zero:
        return {
            "output": base_out, "w_base": torch.ones_like(base_lse, dtype=acc_dt),
            "w_stems": torch.zeros((len(keep_idx),) + tuple(base_lse.shape), device=base_lse.device, dtype=acc_dt),
            "p_natural": p_natural, "max_conservation_err": 0.0, "bypassed": True,
        }

    s_stack = torch.stack(gates_t, dim=0)
    w_stems = s_stack * p_natural[1:]
    w_sum = w_stems.sum(dim=0)
    w_base = 1.0 - w_sum
    tol = 1e-11 if acc_dt == torch.float64 else 1e-5
    if bool((w_base < p_natural[0] - tol).any().item()):
        raise ValueError("Mass conservation invariant violated: w_0 < p_0")

    o_mix_f = w_base.unsqueeze(-1) * base_out.to(acc_dt)
    for k_pos, orig_i in enumerate(keep_idx):
        o_mix_f = o_mix_f + w_stems[k_pos].unsqueeze(-1) * stem_outs[orig_i].to(device=base_out.device, dtype=acc_dt)
    o_mix = o_mix_f.to(dtype=base_out.dtype)

    any_nz = (s_stack > 0.0).any(dim=0)
    if not bool(any_nz.all().item()):
        o_mix = torch.where(any_nz.unsqueeze(-1), o_mix, base_out)
    return {
        "output": o_mix, "w_base": w_base, "w_stems": w_stems, "p_natural": p_natural,
        "max_conservation_err": float((w_base + w_sum - 1.0).abs().max().item()), "bypassed": False,
    }


def torch_compose_retake(
    o_upstream: torch.Tensor, o_mix: torch.Tensor, retake_gate: torch.Tensor | float,
) -> torch.Tensor:
    """Exact §5.2 Retake composition `O_final = O_U + R(q) * (O_mix - O_U)`."""
    acc_dt = _accum_dtype(o_upstream)
    r = retake_gate.to(device=o_upstream.device, dtype=acc_dt) if torch.is_tensor(retake_gate) else torch.tensor(float(retake_gate), device=o_upstream.device, dtype=acc_dt)
    if not bool(torch.isfinite(r).all().item()) or bool((r < 0.0).any().item()) or bool((r > 1.0).any().item()):
        raise ValueError("retake_gate R(q) must be finite and in [0.0, 1.0]")
    if bool((r == 0.0).all().item()):
        return o_upstream
    r_exp = r.unsqueeze(-1) if r.ndim == o_upstream.ndim - 1 else r
    blended = (o_upstream.to(acc_dt) + r_exp * (o_mix.to(acc_dt) - o_upstream.to(acc_dt))).to(dtype=o_upstream.dtype)
    return torch.where(r_exp == 0.0, o_upstream, blended)


def extract_layout_spans(layout: Any, seq_len: int, *, block_size: Optional[int] = None) -> Dict[str, Any]:
    """Validate packed H3 layout segments and derive dynamic `guard_end` / `N = ceil(guard_end/B)`."""
    if layout is None or not hasattr(layout, "segments"):
        raise RuntimeError("Brick Dials active path requires authoritative packed `minimax_h3_layout`")
    layout_s = int(getattr(layout, "seq_len", seq_len))
    if layout_s != int(seq_len):
        raise ValueError(f"Layout seq_len mismatch: layout={layout_s} vs tensor S={seq_len}")

    norm_segs: List[Tuple[str, int, int]] = []
    vid_span = aud_span = txt_span = None
    for seg in layout.segments:
        if len(seg) != 3:
            raise ValueError(f"Malformed layout segment: {seg!r}")
        if isinstance(seg[2], str):
            start, end, kind = int(seg[0]), int(seg[1]), str(seg[2])
        else:
            kind, start, end = str(seg[0]), int(seg[1]), int(seg[2])
        norm_segs.append((kind, start, end))
        if kind == "video":
            vid_span = (start, end)
        elif kind == "audio":
            aud_span = (start, end)
        elif kind == "text":
            txt_span = (start, end)

    guard_end = compute_guard_end_from_segments(norm_segs)
    eff_bs = block_size if block_size is not None else getattr(layout, "block_size", None)
    n_sink, sink_blocks, sink_q = (
        compute_guard_sink_blocks(guard_end, int(eff_bs)) if eff_bs is not None else (None, None, None)
    )

    aud_l_span = aud_r_span = None
    aud_t = 0
    if aud_span is not None and (aud_span[1] - aud_span[0]) > 0:
        n_aud = aud_span[1] - aud_span[0]
        if n_aud >= 2 and (n_aud % 2) == 0:
            aud_t, rel_l, rel_r = validate_stereo_audio_layout(n_aud)
            aud_l_span = (aud_span[0] + rel_l[0], aud_span[0] + rel_l[1])
            aud_r_span = (aud_span[0] + rel_r[0], aud_span[0] + rel_r[1])

    lat_t, lat_h, lat_w = getattr(layout, "latent_t", None), getattr(layout, "latent_h", None), getattr(layout, "latent_w", None)
    sig = getattr(layout, "signature", None)
    if lat_t is None and isinstance(sig, (tuple, list)) and len(sig) >= 4:
        st, sh, sw = int(sig[1]), int(sig[2]), int(sig[3])
        lat_t = st
        if vid_span is not None and lat_h is None and lat_w is None:
            nv = vid_span[1] - vid_span[0]
            if st * (sh // 2) * (sw // 2) == nv: lat_h, lat_w = sh // 2, sw // 2
            elif st * sh * sw == nv: lat_h, lat_w = sh, sw
    return {
        "seq_len": layout_s, "segments": norm_segs, "guard_end": guard_end,
        "block_size": int(eff_bs) if eff_bs is not None else None,
        "n_sink": n_sink, "sink_blocks": sink_blocks, "sink_q": sink_q,
        "video_span": vid_span, "audio_span": aud_span, "audio_l_span": aud_l_span,
        "audio_r_span": aud_r_span, "audio_t": aud_t, "text_span": txt_span,
        "latent_t": lat_t, "latent_h": lat_h, "latent_w": lat_w,
    }


def _infer_latent_hw(
    per_frame: int, src_h: int, src_w: int, latent_h: Optional[int] = None, latent_w: Optional[int] = None
) -> Tuple[int, int]:
    if latent_h is not None and latent_w is not None:
        lh, lw = int(latent_h), int(latent_w)
        if lh <= 0 or lw <= 0 or lh * lw != per_frame:
            raise ValueError(f"Explicit (latent_h={lh}, latent_w={lw}) != per-frame tokens {per_frame}")
        return lh, lw
    if latent_h is not None:
        lh = int(latent_h)
        if lh <= 0 or per_frame % lh != 0: raise ValueError(f"Explicit latent_h={lh} does not divide per-frame tokens {per_frame}")
        return lh, per_frame // lh
    if latent_w is not None:
        lw = int(latent_w)
        if lw <= 0 or per_frame % lw != 0: raise ValueError(f"Explicit latent_w={lw} does not divide per-frame tokens {per_frame}")
        return per_frame // lw, lw
    target_ar, best_pair, best_err = float(src_h) / float(src_w), (1, per_frame), float("inf")
    for d in range(1, math.isqrt(per_frame) + 1):
        if per_frame % d != 0: continue
        q = per_frame // d
        for hc, wc in ((d, q), (q, d)):
            err = abs(math.log((float(hc) / float(wc)) / target_ar))
            if err < best_err: best_err, best_pair = err, (hc, wc)
    return best_pair


def adapt_spatial_temporal_mask_to_video_tokens(
    mask: torch.Tensor, n_vid: int, lt: int, latent_h: Optional[int] = None, latent_w: Optional[int] = None,
) -> torch.Tensor:
    """Adapt 1D/2D/3D/4D spatial or tracked SAM2/SAM3 `MASK` to `[n_vid]` video tokens in `[0, 1]`."""
    n_vid_i, lt_i = int(n_vid), int(lt)
    if n_vid_i <= 0 or lt_i <= 0:
        raise ValueError(f"Invalid video token geometry: n_vid={n_vid_i}, lt={lt_i}")
    if not torch.is_tensor(mask):
        raise ValueError(f"spatial_mask must be a torch.Tensor, got {type(mask).__name__}")
    if not bool(torch.isfinite(mask).all().item()):
        raise ValueError("spatial_mask contains non-finite values (NaN/Inf)")

    sm = mask.clamp(0.0, 1.0)
    if sm.numel() == n_vid_i:
        return sm.reshape(n_vid_i)
    if n_vid_i % lt_i == 0 and sm.numel() == (n_vid_i // lt_i):
        return sm.reshape(-1).repeat(lt_i)
    if n_vid_i % lt_i != 0:
        raise ValueError(f"spatial_mask size {sm.numel()} does not match video tokens {n_vid_i} (lt={lt_i})")

    if sm.ndim == 2: frames = sm.unsqueeze(0)
    elif sm.ndim == 3: frames = sm
    elif sm.ndim == 4 and int(sm.shape[1]) == 1: frames = sm.squeeze(1)
    else: raise ValueError(f"spatial_mask size {sm.numel()} (unsupported shape {tuple(sm.shape)}) does not match video tokens {n_vid_i} (lt={lt_i})")
    f_pix, src_h, src_w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    if f_pix <= 0 or src_h <= 0 or src_w <= 0: raise ValueError(f"spatial_mask has empty dimension: {tuple(frames.shape)}")
    per_frame = n_vid_i // lt_i
    h_lat, w_lat = _infer_latent_hw(per_frame, src_h, src_w, latent_h=latent_h, latent_w=latent_w)
    x = frames.to(dtype=torch.float32).unsqueeze(1)
    if (src_h, src_w) != (h_lat, w_lat): x = F.interpolate(x, size=(h_lat, w_lat), mode="area")
    x = x.squeeze(1)
    if f_pix == 1: x_t = x.repeat(lt_i, 1, 1)
    elif f_pix == lt_i: x_t = x
    elif f_pix > lt_i:
        h3_spans = video_latent_frame_spans(lt_i)
        if f_pix == h3_spans[-1][1]: x_t = torch.stack([x[s:e].mean(dim=0) for s, e in h3_spans], dim=0)
        elif lt_i >= 2 and f_pix == 1 + 4 * (lt_i - 1):
            x_t = torch.stack([x[0]] + [x[1 + 4 * (k - 1) : 1 + 4 * k].mean(dim=0) for k in range(1, lt_i)], dim=0)
        else:
            xf = x.reshape(f_pix, per_frame).transpose(0, 1).unsqueeze(0)
            x_t = F.interpolate(xf, size=lt_i, mode="area").squeeze(0).transpose(0, 1).reshape(lt_i, h_lat, w_lat)
    else:
        xf = x.reshape(f_pix, per_frame).transpose(0, 1).unsqueeze(0)
        x_t = F.interpolate(xf, size=lt_i, mode="linear", align_corners=False).squeeze(0).transpose(0, 1).reshape(lt_i, h_lat, w_lat)
    return x_t.clamp(0.0, 1.0).reshape(n_vid_i).to(dtype=sm.dtype)


def extract_retake_receiver_gate(retake_latent: Any) -> Optional[Dict[str, Any]]:
    """Extract verified `R(q)` receiver gate & metadata from `MAINodes_H3SurgicalRetake.masked_latent`."""
    if retake_latent is None:
        return None
    if not isinstance(retake_latent, Mapping) or "noise_mask" not in retake_latent:
        raise ValueError("retake_latent must be a LATENT dict containing 'noise_mask'")
    nm, is_nested = retake_latent["noise_mask"], False
    if hasattr(nm, "unbind") and getattr(nm, "is_nested", False):
        parts = nm.unbind(); v_mask, a_mask, is_nested = parts[0], (parts[1] if len(parts) >= 2 else None), True
    elif isinstance(nm, (tuple, list)):
        v_mask, a_mask, is_nested = nm[0], (nm[1] if len(nm) >= 2 else None), True
    else:
        v_mask, a_mask = nm, None
    if not torch.is_tensor(v_mask): raise ValueError("retake_latent['noise_mask'] video mask must be a Tensor")
    vm = v_mask.detach().float().cpu()
    if vm.ndim == 5:
        _, _, lt, lh, lw = vm.shape
        ph_pad, pw_pad = lh + (lh % 2), lw + (lw % 2)
        if ph_pad != lh or pw_pad != lw: vm = F.pad(vm, (0, pw_pad - lw, 0, ph_pad - lh), mode="replicate")
        v_patch = vm[0, 0].reshape(lt, ph_pad // 2, 2, pw_pad // 2, 2).mean(dim=(2, 4)).clamp(0.0, 1.0).reshape(-1)
    elif vm.ndim == 1: v_patch = vm.clamp(0.0, 1.0)
    else: raise ValueError(f"Unsupported retake video noise_mask shape: {tuple(vm.shape)}")
    a_gate = a_mask.detach().float().cpu().reshape(-1).clamp(0.0, 1.0) if torch.is_tensor(a_mask) else None
    meta = retake_latent.get("kvdeck_surgical_retake_meta")
    return {
        "video_gate_1d": v_patch, "audio_gate_1d": a_gate, "is_nested_av": is_nested,
        "meta": dict(meta) if isinstance(meta, Mapping) else None,
        "summary": {
            "video_tokens": int(v_patch.numel()), "locked_video_tokens": int((v_patch == 0.0).sum().item()),
            "has_audio_gate": a_gate is not None, "is_nested_av": is_nested,
            "boundary": dict(meta["boundary"]) if isinstance(meta, Mapping) and isinstance(meta.get("boundary"), Mapping) else None,
        },
    }
