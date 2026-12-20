# SPDX-License-Identifier: GPL-3.0-or-later
"""P2 Shared Single-Owner Pre-`out_proj` Runtime Seam for H3 Self-Attention Brick Dials.

Implements §§5–6 of `MAINODES_SELF_ATTN_BRICK_DIALS_SPEC.md`:
  - Exact bit-identical neutral bypass (`out_model is model`, zero clone / zero device kernels)
  - Single-owner pre-`out_proj` dispatch with fail-closed duplicate-owner & output-only Spark guards
  - Seamless composition with `H3SurgicalRetake` (`O_final = O_U + R(q)*(O_mix - O_U)`) & override chains
  - Guaranteed per-evaluation cleanup in `finally:` (zero cross-run state or leaked hooks)
"""
from __future__ import annotations

import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from brick_dials.clock import (
    eval_audio_latent_curve,
    eval_video_latent_curve,
    resolve_band_eq_gain,
)
from brick_dials.schema import BrickDialStack, CouplerSpec, DialSpec
from brick_dials_ops import (
    MAX_PAIRWISE_DENSE_TOKENS,
    extract_layout_spans,
    extract_retake_receiver_gate,
    torch_beat_coupled_base,
    torch_compose_retake,
    torch_group_lse_and_output,
    torch_mix_lse_stems,
    torch_pairwise_coupled_base,
)
from brick_dials_receipts import (
    BRICK_DIALS_OVERRIDE_ATTR,
    BRICK_DIALS_OWNER_ATTR,
    BRICK_DIALS_RECEIPT_KEY,
    BRICK_DIALS_WRAPPER_KEY,
    BrickDialReceipt,
    compute_plan_id,
    detect_output_only_backend,
    inspect_model_attention_ownership,
)


class BrickDialRuntimeContext:
    """Per-model runtime state for single-owner pre-`out_proj` Brick Dials execution."""

    def __init__(
        self,
        stack: BrickDialStack,
        receipt: BrickDialReceipt,
        *,
        retake_info: Optional[Dict[str, Any]] = None,
        spatial_mask: Optional[torch.Tensor] = None,
        stem_provider: Optional[Callable[[int, torch.Tensor, Dict[str, Any]], Mapping[str, Tuple[torch.Tensor, torch.Tensor]]]] = None,
        max_pairwise_tokens: int = MAX_PAIRWISE_DENSE_TOKENS,
        block_size: Optional[int] = None,
    ) -> None:
        self.stack = stack
        self.receipt = receipt
        self.retake_info = retake_info
        self.spatial_mask = spatial_mask.detach().float().cpu() if torch.is_tensor(spatial_mask) else None
        self.stem_provider = stem_provider
        self.max_pairwise_tokens = int(max_pairwise_tokens)
        self.block_size = block_size
        self._active_eval_id: int = 0
        self._seen_slots: set[Tuple[int, int, Tuple[int, int]]] = set()

    def begin_eval(self) -> int:
        self._active_eval_id += 1
        self._seen_slots.clear()
        self.receipt.main_evals += 1
        return self._active_eval_id

    def end_eval(self) -> None:
        self._seen_slots.clear()

    def active_rows_for_block(self, block_idx: int) -> List[DialSpec]:
        return [r for r in self.stack.active_rows if resolve_band_eq_gain(r.eq, block_idx) > 0.0]

    def active_couplers_for_block(self, block_idx: int) -> List[CouplerSpec]:
        return [c for c in self.stack.active_couplers if c.blocks[0] <= block_idx <= c.blocks[1]]

    def all_active_blocks(self) -> List[int]:
        blks: set[int] = set()
        for r in self.stack.active_rows:
            blks.update(r.eq.active_block_indices())
        for c in self.stack.active_couplers:
            blks.update(range(c.blocks[0], c.blocks[1] + 1))
        return sorted(blks)

    def _build_retake_gate_q(self, spans: Mapping[str, Any], device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.retake_info is None:
            return None
        r_q = torch.ones((spans["seq_len"],), device=device, dtype=dtype)
        v_span = spans["video_span"]
        if v_span is not None:
            vg = self.retake_info["video_gate_1d"]
            va, vb = v_span
            if vg.numel() != (vb - va):
                raise ValueError(f"Retake video gate length {vg.numel()} != video segment {vb - va}")
            r_q[va:vb] = vg.to(device=device, dtype=dtype)
        a_gate = self.retake_info.get("audio_gate_1d")
        if a_gate is not None and spans["audio_l_span"] is not None and spans["audio_r_span"] is not None:
            al_a, al_b = spans["audio_l_span"]
            ar_a, ar_b = spans["audio_r_span"]
            if a_gate.numel() == (al_b - al_a):
                ag = a_gate.to(device=device, dtype=dtype)
                r_q[al_a:al_b] = ag
                r_q[ar_a:ar_b] = ag
        return r_q

    def _build_row_gate_q(
        self, row: DialSpec, block_idx: int, spans: Mapping[str, Any], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        s_len = spans["seq_len"]
        band_g = resolve_band_eq_gain(row.eq, block_idx)
        gate_q = torch.zeros((s_len,), device=device, dtype=dtype)
        if row.receive.video and spans["video_span"] is not None:
            va, vb = spans["video_span"]
            n_vid = vb - va
            lt = spans.get("latent_t") or 1
            if n_vid % int(lt) == 0:
                cv_np = eval_video_latent_curve(row.curve, int(lt))
                cv = torch.from_numpy(np.repeat(cv_np, n_vid // int(lt))).to(device=device, dtype=dtype)
            else:
                cv = torch.ones((n_vid,), device=device, dtype=dtype)
            m_vid = torch.ones((n_vid,), device=device, dtype=dtype)
            if self.spatial_mask is not None:
                sm = self.spatial_mask.to(device=device, dtype=dtype).clamp(0.0, 1.0)
                if sm.numel() == n_vid:
                    m_vid = sm.reshape(n_vid)
                elif n_vid % int(lt) == 0 and sm.numel() == (n_vid // int(lt)):
                    m_vid = sm.reshape(-1).repeat(int(lt))
                else:
                    raise ValueError(
                        f"spatial_mask size {sm.numel()} does not match video tokens {n_vid} (or per-frame {n_vid // int(lt)})"
                    )
            gate_q[va:vb] = (float(row.strength) * float(band_g)) * cv * m_vid

        for flag, sp_key in ((row.receive.audio_l, "audio_l_span"), (row.receive.audio_r, "audio_r_span")):
            if flag and spans[sp_key] is not None:
                aa, ab = spans[sp_key]
                ca = torch.from_numpy(eval_audio_latent_curve(row.curve, ab - aa)).to(device=device, dtype=dtype)
                gate_q[aa:ab] = (float(row.strength) * float(band_g)) * ca
        return gate_q.clamp(0.0, 1.0)

    def compute_pre_out_proj_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        block_idx: int,
        layout: Any,
        scale: Optional[float] = None,
        stem_kv_by_row: Optional[Mapping[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        retake_gate_q: Optional[torch.Tensor] = None,
        upstream_out: Optional[torch.Tensor] = None,
        pairwise_eligibilities: Optional[Sequence[Tuple[str, float, torch.Tensor]]] = None,
        branch: str = "positive",
        eval_id: Optional[int] = None,
        head_slice: Optional[Tuple[int, int]] = None,
        backend_label: str = "dense_lse_pre_out_proj",
    ) -> Tuple[Optional[torch.Tensor], bool]:
        """Single-owner pre-`out_proj` attention execution returning `(out_or_None, bypassed)`."""
        eid = self._active_eval_id if eval_id is None else int(eval_id)
        hs = (0, int(q.shape[1])) if head_slice is None else (int(head_slice[0]), int(head_slice[1]))
        slot = (eid, int(block_idx), hs)
        if slot in self._seen_slots:
            self.receipt.record_duplicate_hit()
            raise RuntimeError(f"Duplicate Brick Dials application on eval={eid}, block={block_idx}, heads={hs}")
        self._seen_slots.add(slot)

        if str(branch).lower() != "positive":
            self.receipt.record_bypass(block_idx=block_idx)
            return None, True

        rows_b = self.active_rows_for_block(block_idx)
        couplers_b = self.active_couplers_for_block(block_idx)
        if not rows_b and not couplers_b:
            self.receipt.record_bypass(block_idx=block_idx)
            return None, True

        s_len = int(q.shape[2])
        spans = extract_layout_spans(layout, s_len, block_size=self.block_size)
        self.receipt.record_backend_observation(
            backend_mode="dense_lse", backend_observed=backend_label,
            scale_source="explicit" if scale is not None else "1/sqrt(d_orig)",
            head_dim=int(q.shape[-1]), guard_end=spans["guard_end"], block_size=spans["block_size"],
            sink_blocks=spans["sink_blocks"], sink_q=spans["sink_q"],
        )

        o_u_ref = upstream_out
        beat_rules = [c for c in couplers_b if c.kind == "beat"]
        pw_rules = [c for c in couplers_b if c.kind in ("pair", "viscosity")]
        applied_rules: List[str] = []

        if pw_rules:
            pw_inputs = list(pairwise_eligibilities or ())
            if not pw_inputs:
                if s_len > self.max_pairwise_tokens:
                    raise RuntimeError(
                        f"Pairwise coupler {[c.id for c in pw_rules]} blocked on S={s_len} > "
                        f"max_pairwise_tokens={self.max_pairwise_tokens} (awaits P4 tiled Triton kernel)."
                    )
                raise RuntimeError(f"Active pairwise coupler {[c.id for c in pw_rules]} requires runtime eligibility masks.")
            if o_u_ref is None and (retake_gate_q is not None or self.retake_info is not None):
                o_u_ref, _ = torch_group_lse_and_output(q, k, v, scale=scale)
            o_base, l_base, app_pw = torch_pairwise_coupled_base(
                q, k, v, rules=pw_inputs, scale=scale, max_pairwise_tokens=self.max_pairwise_tokens
            )
            applied_rules.extend(app_pw)
        elif beat_rules:
            if spans["video_span"] is None or (spans["audio_l_span"] is None and spans["audio_r_span"] is None):
                raise RuntimeError("Active Beat coupler requires both target video and stereo target audio segments.")
            if o_u_ref is None and (retake_gate_q is not None or self.retake_info is not None):
                o_u_ref, _ = torch_group_lse_and_output(q, k, v, scale=scale)
            va, vb = spans["video_span"]
            vq_mask = torch.zeros((s_len,), device=q.device, dtype=torch.bool)
            vq_mask[va:vb] = True
            al_mask = torch.zeros((s_len,), device=q.device, dtype=torch.bool)
            if spans["audio_l_span"] is not None:
                al_mask[spans["audio_l_span"][0] : spans["audio_l_span"][1]] = True
            ar_mask = torch.zeros((s_len,), device=q.device, dtype=torch.bool)
            if spans["audio_r_span"] is not None:
                ar_mask[spans["audio_r_span"][0] : spans["audio_r_span"][1]] = True
            o_base, l_base, app_beat = torch_beat_coupled_base(
                q, k, v, video_q_mask=vq_mask, audio_l_k_mask=al_mask, audio_r_k_mask=ar_mask,
                beat_rules=beat_rules, scale=scale,
            )
            applied_rules.extend(app_beat)
        else:
            o_base, l_base = torch_group_lse_and_output(q, k, v, scale=scale)
            if o_u_ref is None:
                o_u_ref = o_base

        acc_dt = l_base.dtype
        r_gate = retake_gate_q if retake_gate_q is not None else self._build_retake_gate_q(spans, q.device, acc_dt)
        if rows_b:
            kv_map = stem_kv_by_row if stem_kv_by_row is not None else (self.stem_provider(block_idx, q, spans) if self.stem_provider else {})
            stem_outs, stem_lses, stem_gates, used_rows = [], [], [], []
            for row in rows_b:
                if row.id not in kv_map:
                    raise RuntimeError(f"Active Brick Dial row {row.id!r} missing projected (K_stem, V_stem) on block {block_idx}")
                ks, vs = kv_map[row.id]
                os_i, ls_i = torch_group_lse_and_output(q, ks, vs, scale=scale)
                stem_outs.append(os_i)
                stem_lses.append(ls_i)
                stem_gates.append(self._build_row_gate_q(row, block_idx, spans, q.device, acc_dt).view(1, 1, s_len))
                used_rows.append(row)
            mix = torch_mix_lse_stems(o_base, l_base, stem_outs, stem_lses, stem_gates)
            o_mix = mix["output"]
            self.receipt.record_active_call(block_idx=block_idx, applied_rule_ids=applied_rules, group_calls_inc=1 + len(used_rows))
            n_qh = int(l_base.numel())
            r_bc = r_gate.view(1, 1, s_len) if r_gate is not None else None
            w0 = mix["w_base"]
            self.receipt.record_share_observation(
                stream="all", block_idx=block_idx, group_id="base", count=n_qh,
                natural_sum=float(mix["p_natural"][0].sum().item()), assigned_sum=float(w0.sum().item()),
                min_assigned=float(w0.min().item()), max_assigned=float(w0.max().item()),
                post_retake_sum=float((1.0 - r_bc * (1.0 - w0)).sum().item()) if r_bc is not None else None,
                max_abs_sum_error=mix["max_conservation_err"],
            )
            for idx, row in enumerate(used_rows):
                wi = mix["w_stems"][idx]
                self.receipt.record_share_observation(
                    stream=",".join(row.receive.to_receive_list()), block_idx=block_idx, group_id=row.id, count=n_qh,
                    natural_sum=float(mix["p_natural"][idx + 1].sum().item()), assigned_sum=float(wi.sum().item()),
                    min_assigned=float(wi.min().item()), max_assigned=float(wi.max().item()),
                    post_retake_sum=float((r_bc * wi).sum().item()) if r_bc is not None else None,
                    max_abs_sum_error=mix["max_conservation_err"],
                )
        else:
            o_mix = o_base
            self.receipt.record_active_call(block_idx=block_idx, applied_rule_ids=applied_rules, group_calls_inc=1)

        if r_gate is not None:
            o_final = torch_compose_retake(o_u_ref, o_mix, r_gate.view(1, 1, s_len))
            locked = int((r_gate == 0.0).sum().item())
            self.receipt.record_retake_rows(locked_rows=locked, editable_rows=s_len - locked)
            return o_final, False
        return o_mix, False


def _project_qkv_for_block(self_attn: Any, xt: torch.Tensor, rope_freqs: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        from kvdeck_text_bricks import _project_minimax_h3_qkv
        return _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
    except Exception:
        s_len, h, d = int(xt.shape[0]), int(self_attn.heads), int(self_attn.head_dim)
        q, k, v = self_attn.qkv_proj(xt).split(h * d, dim=-1)
        q = self_attn.q_norm(q.view(s_len, h, d)).transpose(0, 1).unsqueeze(0)
        k = self_attn.k_norm(k.view(s_len, h, d)).transpose(0, 1).unsqueeze(0)
        return q, k, v.view(s_len, h, d).transpose(0, 1).unsqueeze(0)


def _install_h3_block_seam(m: Any, ctx: BrickDialRuntimeContext, active_blocks: Sequence[int]) -> None:
    h3_blocks = m.get_model_object("diffusion_model").blocks
    for bi in active_blocks:
        if not (0 <= bi < len(h3_blocks)):
            continue
        attn = h3_blocks[bi].attn
        key_name = f"diffusion_model.blocks.{bi}.attn.forward"
        prev = m.object_patches.get(key_name) if hasattr(m, "object_patches") else None
        retake_spec = getattr(prev, "_kvdeck_retake_room_kv_spec", None) if prev is not None else None
        if prev is None:
            prev = types.MethodType(type(attn).forward, attn)

        def _make_fwd(b_idx: int, prev_fn: Any, rk_spec: Optional[Dict[str, Any]]):
            def forward(self_attn, x, rope_freqs=None, transformer_options=None):
                topts = transformer_options if isinstance(transformer_options, dict) else {}
                layout = topts.get("minimax_h3_layout")
                is_list = isinstance(x, list)
                xt = x[0] if is_list else x
                s_len = int(xt.shape[0])
                branch = topts.get("cond_or_uncond_branch", "positive")
                if layout is None or int(getattr(layout, "seq_len", -1)) != s_len or str(branch).lower() != "positive":
                    ctx.receipt.record_bypass(block_idx=b_idx)
                    return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

                if is_list:
                    xt = x.pop()
                q, k, v = _project_qkv_for_block(self_attn, xt, rope_freqs)
                device, dtype = xt.device, xt.dtype
                del xt

                if rk_spec is not None:
                    st_rk = topts.get(rk_spec["wrapper_key"])
                    if st_rk and float(st_rk.get("gate", 0.0)) > 1e-4:
                        vs = extract_layout_spans(layout, s_len, block_size=ctx.block_size)["video_span"]
                        if vs is not None and (vs[1] - vs[0]) == rk_spec["s_vid_expected"]:
                            from kvdeck_text_bricks import blend_pinned_video_kv_inplace
                            pin_w = (rk_spec["pin_base_cpu"] * float(st_rk["gate"])).to(device=device, dtype=dtype)
                            k, v = blend_pinned_video_kv_inplace(
                                k, v, rk_spec["k_clean_ref"], rk_spec["v_clean_ref"], pin_w, vs[0], vs[1]
                            )

                eval_id = topts.get(BRICK_DIALS_WRAPPER_KEY, {}).get("eval_id", ctx._active_eval_id)
                o_bhsd, bypassed = ctx.compute_pre_out_proj_attention(
                    q, k, v, block_idx=b_idx, layout=layout, branch=branch, eval_id=eval_id,
                )
                if bypassed or o_bhsd is None:
                    o_bhsd = F.scaled_dot_product_attention(q, k, v, scale=float(self_attn.head_dim) ** -0.5)
                out_2d = o_bhsd.squeeze(0).transpose(0, 1).reshape(s_len, self_attn.heads * self_attn.head_dim)
                del q, k, v
                return self_attn.out_proj(out_2d)

            setattr(forward, BRICK_DIALS_OWNER_ATTR, True)
            return forward

        m.add_object_patch(key_name, types.MethodType(_make_fwd(bi, prev, retake_spec), attn))


def _install_override_seam(m: Any, ctx: BrickDialRuntimeContext) -> None:
    to = m.model_options.setdefault("transformer_options", {})
    previous = to.get("optimized_attention_override")
    is_oo, oo_desc = detect_output_only_backend(previous)
    if is_oo:
        raise RuntimeError(f"Output-only sparse override ({oo_desc}) cannot host active Brick Dials.")

    def override(func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        def _delegate():
            if previous is not None:
                return previous(
                    func, q, k, v, heads, mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs,
                )
            return func(
                q, k, v, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs,
            )

        topts = kwargs.get("transformer_options") or {}
        layout, block_idx = topts.get("minimax_h3_layout"), topts.get("block_index")
        if layout is None or block_idx is None:
            ctx.receipt.record_bypass()
            return _delegate()
        if skip_reshape:
            q4, k4, v4 = q, k, v
        else:
            b, s, hd = q.shape
            d = hd // heads
            q4 = q.view(b, s, heads, d).transpose(1, 2)
            k4 = k.view(b, k.shape[1], heads, d).transpose(1, 2)
            v4 = v.view(b, v.shape[1], heads, d).transpose(1, 2)
        if int(q4.shape[2]) != int(getattr(layout, "seq_len", -1)):
            ctx.receipt.record_bypass(block_idx=int(block_idx))
            return _delegate()

        o4, bypassed = ctx.compute_pre_out_proj_attention(
            q4, k4, v4, block_idx=int(block_idx), layout=layout, scale=kwargs.get("scale"),
            branch=topts.get("cond_or_uncond_branch", "positive"),
            eval_id=topts.get(BRICK_DIALS_WRAPPER_KEY, {}).get("eval_id", ctx._active_eval_id),
            backend_label="override_chain_dense_lse",
        )
        if bypassed or o4 is None:
            return _delegate()
        return o4 if skip_output_reshape else o4.transpose(1, 2).reshape(o4.shape[0], o4.shape[2], o4.shape[1] * o4.shape[3])

    setattr(override, BRICK_DIALS_OVERRIDE_ATTR, True)
    to["optimized_attention_override"] = override


def attach_brick_dials_runtime(
    model: Any,
    stack: BrickDialStack,
    *,
    retake_latent: Any = None,
    spatial_mask: Optional[torch.Tensor] = None,
    stem_provider: Optional[Callable[[int, torch.Tensor, Dict[str, Any]], Mapping[str, Tuple[torch.Tensor, torch.Tensor]]]] = None,
    node_id: Optional[str] = None,
    plan_id: Optional[str] = None,
    use_override_seam: Optional[bool] = None,
    max_pairwise_tokens: int = MAX_PAIRWISE_DENSE_TOKENS,
    block_size: Optional[int] = None,
) -> Tuple[Any, BrickDialReceipt, Dict[str, Any]]:
    """Attach the single-owner pre-`out_proj` Brick Dials seam (or exact identity bypass)."""
    pid = plan_id or compute_plan_id(stack, node_id=node_id)
    ownership = inspect_model_attention_ownership(model)
    if stack.is_globally_neutral:
        return model, BrickDialReceipt(plan_id=pid, node_id=node_id, status="bypassed"), ownership

    if ownership["has_brick_dials_owner"]:
        raise RuntimeError(
            "Duplicate Brick Dials owner detected on model: only one MAINodes_H3BrickDial may own attention dispatch."
        )
    if ownership["override"]["is_output_only_sparse"]:
        raise RuntimeError(
            f"Active Brick Dials Share/Coupling is unsupported on output-only sparse backend "
            f"({ownership['override']['output_only_reason']}): backend exposes no LSE normalizer."
        )

    retake_info = extract_retake_receiver_gate(retake_latent) if retake_latent is not None else None
    receipt = BrickDialReceipt(
        plan_id=pid, node_id=node_id, status="pending",
        backend_requested=ownership["override"]["name"] or "dense_lse",
    )
    ctx = BrickDialRuntimeContext(
        stack, receipt, retake_info=retake_info, spatial_mask=spatial_mask,
        stem_provider=stem_provider, max_pairwise_tokens=max_pairwise_tokens, block_size=block_size,
    )
    active_blocks = ctx.all_active_blocks()
    for bi in active_blocks:
        existing = ownership["block_owners"].get(bi)
        if existing is not None and not existing.get("composable", False):
            raise RuntimeError(
                f"Room KV / direct-forward owner ({existing['kind']}: {existing['name']}) on block {bi} "
                f"lacks a certified pre-out_proj LSE seam; active Brick Dials cannot silently bypass it."
            )

    m = model.clone()
    if hasattr(m, "model_options") and isinstance(m.model_options, dict):
        m.model_options.setdefault("transformer_options", {})[BRICK_DIALS_RECEIPT_KEY] = receipt

    def dm_wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
        topts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        topts[BRICK_DIALS_WRAPPER_KEY] = {"ctx": ctx, "eval_id": ctx.begin_eval()}
        try:
            return executor(x, timestep, context, topts, *args, **kwargs)
        finally:
            ctx.end_eval()
            topts.pop(BRICK_DIALS_WRAPPER_KEY, None)

    if hasattr(m, "add_wrapper_with_key"):
        try:
            import comfy.patcher_extension as pe
            m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, BRICK_DIALS_WRAPPER_KEY, dm_wrapper)
        except Exception:
            m.add_wrapper_with_key("diffusion_model", BRICK_DIALS_WRAPPER_KEY, dm_wrapper)

    install_override = (not ownership["has_h3_blocks"]) if use_override_seam is None else bool(use_override_seam)
    if not install_override and ownership["has_h3_blocks"]:
        _install_h3_block_seam(m, ctx, active_blocks)
    else:
        _install_override_seam(m, ctx)
    return m, receipt, ownership
