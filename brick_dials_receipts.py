# SPDX-License-Identifier: GPL-3.0-or-later
"""P2 Plan, Ownership Inventory & Real-Only Telemetry Receipt Contract for H3 Brick Dials.

Pure-Python module (zero `torch` or `comfy` imports required).
Implements `mainodes.h3.brick_plan/1`, `mainodes.h3.brick_receipt/1`, `mai-h3-brick-observation`,
count-weighted share reduction (C12), and single-owner / output-only sparse detection (C09/C10).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import threading
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from brick_dials.clock import H3_BAND_RANGES
from brick_dials.schema import BrickDialStack, SCHEMA_VERSION

PLAN_SCHEMA_ID: str = "mainodes.h3.brick_plan/1"
RECEIPT_SCHEMA_ID: str = "mainodes.h3.brick_receipt/1"
OBSERVATION_EVENT_NAME: str = "mai-h3-brick-observation"

BRICK_DIALS_WRAPPER_KEY: str = "mainodes_h3_brick_dials"
BRICK_DIALS_OWNER_ATTR: str = "_mainodes_brick_dials_owner"
BRICK_DIALS_OVERRIDE_ATTR: str = "mainodes_brick_dials_override"
BRICK_DIALS_RECEIPT_KEY: str = "mainodes_brick_dials_receipt"

SPARSE_OUTPUT_ONLY_MARKERS: Tuple[str, ...] = ("sol_attn", "spark_attn", "sparse", "sla_", "_sla", "vsa")


def describe_callable(fn: Any) -> str:
    """Return a concise sanitized `<module>.<qualname>` descriptor for a callable."""
    if fn is None:
        return "none"
    return f"{getattr(fn, '__module__', None) or '?'}.{getattr(fn, '__qualname__', None) or type(fn).__name__}"


def detect_output_only_backend(fn: Any) -> Tuple[bool, Optional[str]]:
    """Fail-closed detection of output-only attention backends exposing no LSE normalizer (§6)."""
    if fn is None:
        return False, None
    desc = describe_callable(fn)
    if getattr(fn, "exposes_lse", None) is True or getattr(fn, "supports_lse", None) is True:
        return False, None
    if getattr(fn, "exposes_lse", None) is False or getattr(fn, "output_only", False) is True:
        return True, desc
    if getattr(fn, "mainodes_attention_measure", False) or getattr(fn, BRICK_DIALS_OVERRIDE_ATTR, False):
        return False, None
    low = desc.lower()
    if any(mark in low for mark in SPARSE_OUTPUT_ONLY_MARKERS):
        return True, desc
    return False, None


def classify_block_forward_owner(fn: Any) -> Dict[str, Any]:
    """Classify an existing `diffusion_model.blocks.{i}.attn.forward` patch owner."""
    desc = describe_callable(fn)
    if getattr(fn, BRICK_DIALS_OWNER_ATTR, False):
        return {"kind": "brick_dials", "name": desc, "composable": False}
    if getattr(fn, "_kvdeck_surgical_retake_kv", False):
        has_spec = isinstance(getattr(fn, "_kvdeck_retake_room_kv_spec", None), dict)
        return {"kind": "kvdeck_surgical_retake", "name": desc, "composable": has_spec, "has_pre_out_proj_spec": has_spec}
    if getattr(fn, "_kvdeck_dynamic_room_brick", False):
        has_spec = isinstance(getattr(fn, "_kvdeck_pre_out_proj_spec", None), dict)
        return {"kind": "kvdeck_dynamic_room", "name": desc, "composable": has_spec, "has_pre_out_proj_spec": has_spec}
    if getattr(fn, "_kvdeck_dit_keystone", False):
        return {"kind": "kvdeck_dit_keystone", "name": desc, "composable": False}
    return {"kind": "foreign", "name": desc, "composable": False}


def inspect_model_attention_ownership(model: Any) -> Dict[str, Any]:
    """Inspect existing attention owners on `model` without mutating or cloning it."""
    model_options = getattr(model, "model_options", None)
    to = model_options.get("transformer_options", {}) if isinstance(model_options, Mapping) else {}
    override_fn = to.get("optimized_attention_override") if isinstance(to, Mapping) else None
    is_out_only, out_only_desc = detect_output_only_backend(override_fn)

    override_info: Dict[str, Any] = {
        "present": override_fn is not None,
        "name": describe_callable(override_fn) if override_fn is not None else None,
        "is_brick_dials": bool(getattr(override_fn, BRICK_DIALS_OVERRIDE_ATTR, False)),
        "is_attention_measure": bool(getattr(override_fn, "mainodes_attention_measure", False)),
        "is_output_only_sparse": bool(is_out_only),
        "output_only_reason": out_only_desc,
        "exposes_lse": getattr(override_fn, "exposes_lse", None) if override_fn is not None else None,
    }

    block_owners: Dict[int, Dict[str, Any]] = {}
    obj_patches = getattr(model, "object_patches", None)
    if isinstance(obj_patches, Mapping):
        for key, fn in obj_patches.items():
            if isinstance(key, str) and key.startswith("diffusion_model.blocks.") and key.endswith(".attn.forward"):
                parts = key.split(".")
                if len(parts) >= 5 and parts[2].isdigit():
                    block_owners[int(parts[2])] = classify_block_forward_owner(fn)

    wrappers = getattr(model, "wrappers", None)
    has_wrapper_owner = False
    if isinstance(wrappers, Mapping):
        has_wrapper_owner = BRICK_DIALS_WRAPPER_KEY in wrappers or any(
            isinstance(v, Mapping) and BRICK_DIALS_WRAPPER_KEY in v for v in wrappers.values()
        )

    double_block_owners: List[str] = []
    dit_replace = (to.get("patches_replace") or {}).get("dit", {}) if isinstance(to, Mapping) else {}
    if isinstance(dit_replace, Mapping):
        for fn in dit_replace.values():
            name = describe_callable(fn)
            if name not in double_block_owners:
                double_block_owners.append(name)

    dm = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else None
    blocks = getattr(dm, "blocks", None) if dm is not None else None
    has_h3_blocks = bool(
        blocks and len(blocks) > 0 and hasattr(blocks[0], "attn")
        and hasattr(blocks[0].attn, "qkv_proj") and hasattr(blocks[0].attn, "out_proj")
    )
    has_dup = has_wrapper_owner or override_info["is_brick_dials"] or any(
        info["kind"] == "brick_dials" for info in block_owners.values()
    )
    return {
        "has_h3_blocks": has_h3_blocks,
        "num_blocks": len(blocks) if blocks is not None else None,
        "override": override_info,
        "block_owners": block_owners,
        "double_block_owners": double_block_owners,
        "has_brick_dials_owner": has_dup,
    }


def compute_plan_id(stack: BrickDialStack, *, node_id: Optional[str] = None) -> str:
    """Compute deterministic sanitized plan fingerprint (never embeds raw private prompts)."""
    row_sig = [
        {
            "id": r.id, "on": r.on, "solo": r.solo, "source_kind": r.source.kind,
            "source_hash": hashlib.sha256(
                f"{r.source.kind}:{r.source.text if r.source.kind == 'text' else r.source.socket}".encode("utf-8")
            ).hexdigest()[:12],
            "strength": r.strength, "eq": list(r.eq.as_tuple()),
            **({"logit_bias": r.logit_bias} if getattr(r, "logit_bias", 0.0) != 0.0 else {}),
            **({"lse_anchor": r.lse_anchor} if getattr(r, "lse_anchor", "auto") != "auto" else {}),
            "receive": list(r.receive.to_receive_list()), "mask_kind": r.mask.kind,
            "mask_invert": r.mask.invert, "curve": r.curve.to_dict(),
        }
        for r in stack.active_rows
    ]
    rule_sig = [
        {
            "id": c.id, "kind": c.kind, "gain": c.gain, "blocks": list(c.blocks),
            "channels": list(c.channels), "direction": c.direction if c.kind == "pair" else None,
            "radius_frames": c.radius_frames if c.kind == "viscosity" else None, "curve": c.curve.to_dict(),
        }
        for c in stack.active_couplers
    ]
    payload = json.dumps(
        {"v": stack.v, "enabled": stack.enabled, "node_id": str(node_id or ""), "rows": row_sig, "rules": rule_sig},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return "plan_" + hashlib.sha256(payload).hexdigest()[:16]


def _band_for_block(block_idx: int) -> int:
    for idx, (lo, hi) in enumerate(H3_BAND_RANGES):
        if lo <= block_idx <= hi:
            return idx
    return -1


@dataclass
class _ShareBucket:
    count: int = 0
    natural_sum: float = 0.0
    assigned_sum: float = 0.0
    post_retake_sum: float = 0.0
    post_retake_count: int = 0
    min_assigned: float = float("inf")
    max_assigned: float = float("-inf")


class BrickDialReceipt:
    """Real-only runtime telemetry accumulator (count-weighted reduction, zero fabricated values)."""

    def __init__(
        self,
        *,
        plan_id: str,
        node_id: Optional[str] = None,
        run_id: Optional[str] = None,
        status: str = "pending",
        backend_requested: Optional[str] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.plan_id: str = str(plan_id)
        self.node_id: Optional[str] = str(node_id) if node_id is not None else None
        self.run_id: str = str(run_id) if run_id else f"run_{uuid.uuid4().hex[:12]}"
        self.seq: int = 0
        self.status: str = str(status)
        self.reason: Optional[str] = None

        self.backend_requested: Optional[str] = backend_requested
        self.backend_observed: Optional[str] = None
        self.backend_mode: Optional[str] = None
        self.scale_source: Optional[str] = None
        self.head_dim: Optional[int] = None
        self.guard_end: Optional[int] = None
        self.block_size: Optional[int] = None
        self.sink_blocks: Optional[List[int]] = None
        self.sink_q: Optional[List[int]] = None
        self.fallback_reason: Optional[str] = None
        self.support_kind: Optional[str] = None

        self.bypass_steps: int = 0
        self.active_calls: int = 0
        self.active_blocks: set[int] = set()
        self.main_evals: int = 0
        self.shadow_updates: int = 0
        self.group_calls: int = 0
        self.indicator_calls: int = 0
        self.guarded_calls: int = 0
        self.fallback_calls: int = 0
        self.duplicate_hits: int = 0
        self.coupling_applied_rules: set[str] = set()
        self.retake_locked_rows: int = 0
        self.retake_editable_rows: int = 0
        self.max_abs_sum_error: Optional[float] = None
        self._buckets: Dict[Tuple[str, int, str], _ShareBucket] = {}

    def record_backend_observation(
        self,
        *,
        backend_mode: str,
        backend_observed: str,
        scale_source: str,
        head_dim: int,
        guard_end: Optional[int] = None,
        block_size: Optional[int] = None,
        sink_blocks: Optional[Tuple[int, int]] = None,
        sink_q: Optional[Tuple[int, int]] = None,
        support_kind: str = "all_legal_keys",
        fallback_reason: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.backend_mode, self.backend_observed = str(backend_mode), str(backend_observed)
            self.scale_source, self.head_dim, self.support_kind = str(scale_source), int(head_dim), str(support_kind)
            if guard_end is not None:
                self.guard_end = int(guard_end)
            if block_size is not None:
                self.block_size = int(block_size)
            if sink_blocks is not None:
                self.sink_blocks = [int(sink_blocks[0]), int(sink_blocks[1])]
            if sink_q is not None:
                self.sink_q = [int(sink_q[0]), int(sink_q[1])]
            if fallback_reason is not None:
                self.fallback_reason = str(fallback_reason)

    def record_bypass(self, *, block_idx: Optional[int] = None) -> None:
        with self._lock:
            self.bypass_steps += 1
            if self.status == "pending":
                self.status = "bypassed"

    def record_active_call(
        self, *, block_idx: int, applied_rule_ids: Sequence[str] = (), group_calls_inc: int = 1, guarded_inc: int = 0
    ) -> None:
        with self._lock:
            self.active_calls += 1
            self.active_blocks.add(int(block_idx))
            self.group_calls += int(group_calls_inc)
            self.guarded_calls += int(guarded_inc)
            self.coupling_applied_rules.update(str(rid) for rid in applied_rule_ids)
            if self.status in ("pending", "running", "bypassed"):
                self.status = "observed"

    def record_share_observation(
        self,
        *,
        stream: str,
        block_idx: int,
        group_id: str,
        count: int,
        natural_sum: float,
        assigned_sum: float,
        min_assigned: float,
        max_assigned: float,
        post_retake_sum: Optional[float] = None,
        max_abs_sum_error: Optional[float] = None,
    ) -> None:
        if count <= 0:
            return
        nat_f = float(natural_sum)
        asg_f = float(assigned_sum)
        min_f = float(min_assigned)
        max_f = float(max_assigned)
        for name, val in (
            ("natural_sum", nat_f),
            ("assigned_sum", asg_f),
            ("min_assigned", min_f),
            ("max_assigned", max_f),
        ):
            if not math.isfinite(val):
                raise ValueError(f"record_share_observation: {name} must be finite, got {val!r}")
        pr_f: Optional[float] = None
        if post_retake_sum is not None:
            pr_f = float(post_retake_sum)
            if not math.isfinite(pr_f):
                raise ValueError(f"record_share_observation: post_retake_sum must be finite, got {pr_f!r}")
        err_f: Optional[float] = None
        if max_abs_sum_error is not None:
            err_f = float(max_abs_sum_error)
            if not math.isfinite(err_f):
                raise ValueError(f"record_share_observation: max_abs_sum_error must be finite, got {err_f!r}")
        with self._lock:
            key = (str(stream), _band_for_block(int(block_idx)), str(group_id))
            b = self._buckets.setdefault(key, _ShareBucket())
            b.count += int(count)
            b.natural_sum += nat_f
            b.assigned_sum += asg_f
            b.min_assigned = min(b.min_assigned, min_f)
            b.max_assigned = max(b.max_assigned, max_f)
            if pr_f is not None:
                b.post_retake_sum += pr_f
                b.post_retake_count += int(count)
            if err_f is not None:
                self.max_abs_sum_error = err_f if self.max_abs_sum_error is None else max(self.max_abs_sum_error, err_f)
            if self.status in ("pending", "running"):
                self.status = "observed"

    def record_retake_rows(self, *, locked_rows: int, editable_rows: int) -> None:
        with self._lock:
            self.retake_locked_rows += int(locked_rows)
            self.retake_editable_rows += int(editable_rows)

    def record_duplicate_hit(self) -> None:
        with self._lock:
            self.duplicate_hits += 1

    def finalize(self, *, expected_active: bool) -> Dict[str, Any]:
        with self._lock:
            if expected_active and self.group_calls == 0 and not self.coupling_applied_rules:
                self.status, self.reason = "failed", "no_eligible_callbacks"
            elif self.status in ("observed", "running"):
                self.status = "finished"
            elif not expected_active and self.status == "pending":
                self.status = "bypassed"
            return self.to_dict()

    def measured_shares_list(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows: List[Dict[str, Any]] = []
            for (stream, band, group_id), b in sorted(self._buckets.items()):
                if b.count <= 0:
                    continue
                entry: Dict[str, Any] = {
                    "stream": stream, "band": band, "group_id": group_id, "count": b.count,
                    "natural_sum": b.natural_sum, "natural_mean": b.natural_sum / b.count,
                    "assigned_sum": b.assigned_sum, "assigned_mean": b.assigned_sum / b.count,
                    "assigned_min": b.min_assigned, "assigned_max": b.max_assigned,
                }
                if b.post_retake_count > 0:
                    entry["post_retake_sum"] = b.post_retake_sum
                    entry["post_retake_mean"] = b.post_retake_sum / b.post_retake_count
                rows.append(entry)
            return rows

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "schema": RECEIPT_SCHEMA_ID, "v": SCHEMA_VERSION, "plan_id": self.plan_id,
                "node_id": self.node_id, "run_id": self.run_id, "status": self.status, "reason": self.reason,
                "backend_requested": self.backend_requested, "backend_observed": self.backend_observed,
                "backend_mode": self.backend_mode, "scale_source": self.scale_source, "head_dim": self.head_dim,
                "guard_end": self.guard_end, "block_size": self.block_size,
                "sink_blocks": list(self.sink_blocks) if self.sink_blocks is not None else None,
                "sink_q": list(self.sink_q) if self.sink_q is not None else None,
                "support_kind": self.support_kind, "fallback_reason": self.fallback_reason,
                "bypass_steps": self.bypass_steps, "active_calls": self.active_calls, "active_blocks": sorted(self.active_blocks),
                "main_evals": self.main_evals, "shadow_updates": self.shadow_updates,
                "group_calls": self.group_calls, "indicator_calls": self.indicator_calls,
                "guarded_calls": self.guarded_calls, "fallback_calls": self.fallback_calls,
                "duplicate_hits": self.duplicate_hits,
                "coupling_applied_rules": sorted(self.coupling_applied_rules),
                "retake_locked_rows": self.retake_locked_rows, "retake_editable_rows": self.retake_editable_rows,
                "max_abs_sum_error": self.max_abs_sum_error, "measured_shares": self.measured_shares_list(),
            }

    def next_observation_event(self, phase: str) -> Dict[str, Any]:
        """Emit a §7.2 `mai-h3-brick-observation` payload with monotonic `seq`."""
        if phase not in ("started", "captured", "observed", "finished", "cancelled", "failed"):
            raise ValueError(f"Unsupported observation phase: {phase!r}")
        with self._lock:
            self.seq += 1
            snap = self.to_dict()
            return {
                "event": OBSERVATION_EVENT_NAME, "v": SCHEMA_VERSION, "node": self.node_id,
                "plan_id": self.plan_id, "run_id": self.run_id, "seq": self.seq, "phase": phase,
                "status": snap["status"], "reason": snap["reason"],
                "backend_requested": snap["backend_requested"], "backend_observed": snap["backend_observed"],
                "scale_source": snap["scale_source"], "head_dim": snap["head_dim"],
                "guard_end": snap["guard_end"], "block_size": snap["block_size"],
                "sink_blocks": snap["sink_blocks"], "sink_q": snap["sink_q"],
                "support_kind": snap["support_kind"], "fallback_reason": snap["fallback_reason"],
                "active_blocks": snap["active_blocks"], "max_abs_sum_error": snap["max_abs_sum_error"],
                "weights": snap["measured_shares"], "main_evals": snap["main_evals"],
                "shadow_updates": snap["shadow_updates"], "group_calls": snap["group_calls"],
                "indicator_calls": snap["indicator_calls"], "guarded_calls": snap["guarded_calls"],
                "fallback_calls": snap["fallback_calls"], "duplicate_hits": snap["duplicate_hits"],
            }


def build_plan_report(
    stack: BrickDialStack,
    *,
    plan_id: str,
    node_id: Optional[str],
    ownership: Mapping[str, Any],
    retake_binding: Optional[Mapping[str, Any]] = None,
    warnings: Sequence[str] = (),
) -> Dict[str, Any]:
    """Build config-only `mainodes.h3.brick_plan/1` JSON report (never claims runtime telemetry)."""
    is_bypassed = stack.is_globally_neutral
    block_ranges: Dict[str, List[List[int]]] = {}
    required_sources: List[Dict[str, Any]] = []
    for r in stack.active_rows:
        block_ranges[r.id] = [[lo, hi] for val, (lo, hi) in zip(r.eq.as_tuple(), H3_BAND_RANGES) if val > 0.0]
        required_sources.append({
            "row_id": r.id, "kind": r.source.kind,
            "socket": r.source.socket if r.source.kind == "brick" else None,
            "receive": list(r.receive.to_receive_list()), "mask_kind": r.mask.kind,
        })
    for c in stack.active_couplers:
        block_ranges[c.id] = [[c.blocks[0], c.blocks[1]]]

    seam_mode = "bypass" if is_bypassed else (
        "h3_block_pre_out_proj" if ownership.get("has_h3_blocks") else "optimized_attention_override"
    )
    return {
        "schema": PLAN_SCHEMA_ID, "v": SCHEMA_VERSION,
        "node_id": str(node_id) if node_id is not None else None, "plan_id": plan_id,
        "state": "bypassed" if is_bypassed else "configured",
        "active_row_ids": [r.id for r in stack.active_rows],
        "active_rule_ids": [c.id for c in stack.active_couplers],
        "required_sources": required_sources, "block_ranges": block_ranges, "warnings": list(warnings),
        "runtime_owner": {
            "owner_key": BRICK_DIALS_WRAPPER_KEY, "seam_mode": seam_mode,
            "preserves_override_chain": True,
            "existing_override": ownership.get("override", {}).get("name"),
            "existing_block_patch_count": len(ownership.get("block_owners", {})),
        },
        "retake_binding": dict(retake_binding) if retake_binding is not None else None,
        "receipt_contract": {
            "receipt_schema": RECEIPT_SCHEMA_ID, "observation_event": OBSERVATION_EVENT_NAME,
            "real_only": True, "status": "bypassed" if is_bypassed else "pending",
        },
    }
