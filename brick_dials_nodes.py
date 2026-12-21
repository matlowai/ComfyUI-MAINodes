# SPDX-License-Identifier: GPL-3.0-or-later
"""P2 ComfyUI Nodes for H3 Self-Attention Brick Dials & Attention Couplers.

Authoritative P2 Socket & Registration Contract (Spec §2.1):
  - `MAINodes_H3BrickDial` ("H3 Brick Dials", category "MAINodes/KVDeck Text Bricks")
      Inputs (exact positional order):
        0: model              (MODEL, required)
        1: rack               (STRING widget, default '{"v":1,"enabled":true,"rows":[]}')
        2: clip               (CLIP, optional)
        3: base_conditioning  (CONDITIONING, optional)
        4: base_prompt        (STRING, optional, forceInput=True)
        5: couplers           (H3_ATTENTION_COUPLERS, optional)
        6: retake_latent      (LATENT, optional)
        7..11: brick_1..brick_5 (KVDECK_TEXT_BRICK, optional)
        12: spatial_mask      (MASK, optional)
      Hidden:
        unique_id             (UNIQUE_ID)
      Outputs:
        0: model              (MODEL)
        1: plan               (STRING — `mainodes.h3.brick_plan/1` UTF-8 JSON)

  - `MAINodes_H3AttentionCoupler` ("H3 Attention Coupler", category "MAINodes/KVDeck Text Bricks")
      Inputs (exact positional order):
        0: rules              (STRING widget, default '{"v":1,"enabled":true,"rules":[]}')
        1: previous           (H3_ATTENTION_COUPLERS, optional)
      Outputs:
        0: couplers           (H3_ATTENTION_COUPLERS — frozen validated plan)
        1: summary            (STRING — UTF-8 JSON summary)

Preserves `MAIDialRack` and every existing MAINodes class/socket untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

from brick_dials.schema import (
    CouplerSpec,
    SCHEMA_VERSION,
    VALID_BRICK_SOCKETS,
    canonicalize_stack,
    merge_coupler_rules,
    parse_couplers_json,
    parse_rack_json,
)
from brick_dials_audio_reactive import MAINodes_H3AudioReactiveDialMask
from brick_dials_receipts import (
    build_plan_report,
    compute_plan_id,
    inspect_model_attention_ownership,
)
from brick_dials_runtime import (
    attach_brick_dials_runtime,
    extract_retake_receiver_gate,
)
from brick_dials_stems import build_h3_stem_provider

CATEGORY_BRICK_DIALS: str = "MAINodes/KVDeck Text Bricks"
COUPLERS_SOCKET_TYPE: str = "H3_ATTENTION_COUPLERS"
DEFAULT_RACK_JSON: str = '{"v":1,"enabled":true,"rows":[]}'
DEFAULT_COUPLERS_JSON: str = '{"v":1,"enabled":true,"rules":[]}'

_DISALLOWED_BRICK_MODALITIES = frozenset({"image", "ref_img", "video", "ref_video", "visual", "multimodal"})


@dataclass(frozen=True)
class H3AttentionCouplersPlan:
    """Immutable validated data-only container carried over `H3_ATTENTION_COUPLERS`."""

    v: int
    enabled: bool
    rules: Tuple[CouplerSpec, ...]
    canonical_json: str

    @property
    def active_rules(self) -> Tuple[CouplerSpec, ...]:
        if not self.enabled:
            return ()
        return tuple(sorted((r for r in self.rules if not r.is_neutral()), key=lambda r: r.id))

    @property
    def bypassed_rules(self) -> Tuple[CouplerSpec, ...]:
        if not self.enabled:
            return self.rules
        return tuple(r for r in self.rules if r.is_neutral())


def _validate_text_only_brick(socket_name: str, brick_obj: Any) -> None:
    """Validate an active wired `KVDECK_TEXT_BRICK` is text-only (rejects visual-ref bricks; §2.2)."""
    if brick_obj is None:
        raise ValueError(f"{socket_name}: active brick socket is not connected")
    if isinstance(brick_obj, Mapping):
        modality = str(brick_obj.get("modality", brick_obj.get("kind", "text"))).strip().lower()
        if modality in _DISALLOWED_BRICK_MODALITIES:
            raise ValueError(
                f"{socket_name}: visual/multimodal brick ({modality!r}) is forbidden in v1 text-only stems"
            )
        if brick_obj.get("has_visual_refs") or brick_obj.get("ref_images") or brick_obj.get("image_embeds") is not None:
            raise ValueError(f"{socket_name}: bricks containing visual references are rejected in v1 text-only stems")
        return
    modality = str(getattr(brick_obj, "modality", getattr(brick_obj, "kind", "text"))).strip().lower()
    if modality in _DISALLOWED_BRICK_MODALITIES:
        raise ValueError(
            f"{socket_name}: visual/multimodal brick ({modality!r}) is forbidden in v1 text-only stems"
        )
    if (
        getattr(brick_obj, "has_visual_refs", False)
        or getattr(brick_obj, "ref_images", None)
        or getattr(brick_obj, "image_embeds", None) is not None
    ):
        raise ValueError(f"{socket_name}: bricks containing visual references are rejected in v1 text-only stems")


def _unpack_couplers_input(couplers: Any) -> Tuple[bool, Tuple[CouplerSpec, ...]]:
    """Accept `None`, `H3AttentionCouplersPlan`, or a canonical couplers JSON string."""
    if couplers is None:
        return True, ()
    if isinstance(couplers, H3AttentionCouplersPlan):
        return couplers.enabled, couplers.rules
    if isinstance(couplers, str):
        return parse_couplers_json(couplers)
    raise ValueError(f"couplers: expected H3AttentionCouplersPlan or JSON string, got {type(couplers).__name__}")


class MAINodes_H3AttentionCoupler:
    """Data-only H3 Attention Coupler node (`Beat`, `Pair`, `Viscosity`).

    Performs zero model cloning, zero device allocations, and zero attention patching.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "rules": (
                    "STRING",
                    {
                        "default": DEFAULT_COUPLERS_JSON,
                        "multiline": False,
                        "tooltip": "Canonical v1 attention-coupler rules JSON (single serialization authority).",
                    },
                ),
            },
            "optional": {
                "previous": (
                    COUPLERS_SOCKET_TYPE,
                    {
                        "tooltip": "Optional upstream H3 Attention Coupler plan to merge (rejects duplicate rule IDs).",
                    },
                ),
            },
        }

    RETURN_TYPES = (COUPLERS_SOCKET_TYPE, "STRING")
    RETURN_NAMES = ("couplers", "summary")
    FUNCTION = "compose"
    CATEGORY = CATEGORY_BRICK_DIALS

    def compose(
        self,
        rules: str = DEFAULT_COUPLERS_JSON,
        previous: Optional[H3AttentionCouplersPlan] = None,
    ) -> Tuple[H3AttentionCouplersPlan, str]:
        enabled_cur, parsed_cur = parse_couplers_json(rules)
        warnings: List[str] = []

        if previous is not None:
            if not isinstance(previous, H3AttentionCouplersPlan):
                raise ValueError(f"previous: expected H3AttentionCouplersPlan, got {type(previous).__name__}")
            prev_rules = previous.rules if previous.enabled else ()
            if not previous.enabled and previous.rules:
                warnings.append("upstream_coupler_disabled_rules_ignored")
            merged_rules = merge_coupler_rules(prev_rules, parsed_cur)
        else:
            merged_rules = parsed_cur

        canonical_doc = {
            "v": SCHEMA_VERSION,
            "enabled": enabled_cur,
            "rules": [r.to_dict() for r in merged_rules],
        }
        canonical_json = json.dumps(canonical_doc, separators=(",", ":"), ensure_ascii=False)
        plan = H3AttentionCouplersPlan(
            v=SCHEMA_VERSION,
            enabled=enabled_cur,
            rules=merged_rules,
            canonical_json=canonical_json,
        )
        summary = {
            "v": SCHEMA_VERSION,
            "enabled": enabled_cur,
            "active_ids": [r.id for r in plan.active_rules],
            "bypassed_ids": [r.id for r in plan.bypassed_rules],
            "warnings": warnings,
        }
        return (plan, json.dumps(summary, separators=(",", ":"), ensure_ascii=False))


class MAINodes_H3BrickDial:
    """Single-owner H3 Self-Attention Brick Dials rack node (`MAINodes_H3BrickDial`).

    Compiles up to 5 active concept stems + optional `H3_ATTENTION_COUPLERS` plan +
    optional `MAINodes_H3SurgicalRetake` `masked_latent` into ONE pre-`out_proj` seam.
    Structural neutral plans return the exact incoming `model` by identity (`0` clone/hooks).
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        optional_inputs: Dict[str, Any] = {
            "clip": ("CLIP", {"tooltip": "Optional CLIP encoder for active inline text stems (never invoked on neutral path)."}),
            "base_conditioning": ("CONDITIONING", {"tooltip": "Optional positive branch CONDITIONING (read-only metadata)."}),
            "base_prompt": ("STRING", {"forceInput": True, "tooltip": "Optional positive prompt text for phrase resolution."}),
            "couplers": (COUPLERS_SOCKET_TYPE, {"tooltip": "Optional data-only H3 Attention Coupler plan."}),
            "retake_latent": ("LATENT", {"tooltip": "Optional masked_latent from MAINodes_H3SurgicalRetake for R(q) gating."}),
        }
        for sock in VALID_BRICK_SOCKETS:
            optional_inputs[sock] = (
                "KVDECK_TEXT_BRICK",
                {"tooltip": f"Optional text-only KVDeck brick bound by socket name '{sock}'."},
            )
        optional_inputs["spatial_mask"] = (
            "MASK",
            {"tooltip": "Optional explicit spatial mask override aligned to target video patch tokens."},
        )
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Upstream model chain. Neutral configuration returns this exact object."}),
                "rack": (
                    "STRING",
                    {
                        "default": DEFAULT_RACK_JSON,
                        "multiline": False,
                        "tooltip": "Canonical v1 Brick Dials rack JSON (single serialization authority).",
                    },
                ),
            },
            "optional": optional_inputs,
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "plan")
    FUNCTION = "apply"
    CATEGORY = CATEGORY_BRICK_DIALS

    def apply(
        self,
        model: Any,
        rack: str = DEFAULT_RACK_JSON,
        clip: Any = None,
        base_conditioning: Any = None,
        base_prompt: Optional[str] = None,
        couplers: Any = None,
        retake_latent: Any = None,
        brick_1: Any = None,
        brick_2: Any = None,
        brick_3: Any = None,
        brick_4: Any = None,
        brick_5: Any = None,
        spatial_mask: Optional[torch.Tensor] = None,
        unique_id: Optional[str] = None,
    ) -> Tuple[Any, str]:
        rack_enabled, rows = parse_rack_json(rack)
        couplers_enabled, coupler_rules = _unpack_couplers_input(couplers)

        bricks_by_socket: Dict[str, Any] = {
            "brick_1": brick_1,
            "brick_2": brick_2,
            "brick_3": brick_3,
            "brick_4": brick_4,
            "brick_5": brick_5,
        }
        connected = frozenset(k for k, v in bricks_by_socket.items() if v is not None)

        stack = canonicalize_stack(
            rack_enabled,
            rows,
            couplers_enabled=couplers_enabled,
            couplers=coupler_rules,
            connected_sockets=connected,
        )
        plan_id = compute_plan_id(stack, node_id=unique_id)
        warnings: List[str] = []

        # Structural neutral fast path (C02): NEVER touch clip, retake_latent, spatial_mask, or clone!
        if stack.is_globally_neutral:
            ownership = inspect_model_attention_ownership(model)
            report = build_plan_report(
                stack,
                plan_id=plan_id,
                node_id=unique_id,
                ownership=ownership,
                retake_binding=None,
                warnings=warnings,
            )
            return (model, json.dumps(report, separators=(",", ":"), ensure_ascii=False))

        # Validate active brick inputs strictly (text-only v1 contract; §2.2)
        for row in stack.active_rows:
            if row.source.kind == "brick":
                _validate_text_only_brick(row.source.socket, bricks_by_socket.get(row.source.socket))
            elif row.source.kind == "text" and clip is None:
                warnings.append(f"row[{row.id}]: inline text row configured without clip socket")
            if row.mask.kind == "phrase" and base_prompt is None and base_conditioning is None:
                warnings.append(f"row[{row.id}]: phrase mask configured without base_prompt/base_conditioning")

        retake_info = extract_retake_receiver_gate(retake_latent) if retake_latent is not None else None
        stem_provider = build_h3_stem_provider(
            model,
            stack,
            clip=clip,
            bricks_by_socket=bricks_by_socket,
        )
        patched_model, _receipt, ownership = attach_brick_dials_runtime(
            model,
            stack,
            retake_latent=retake_latent,
            spatial_mask=spatial_mask,
            stem_provider=stem_provider,
            node_id=unique_id,
            plan_id=plan_id,
        )
        report = build_plan_report(
            stack,
            plan_id=plan_id,
            node_id=unique_id,
            ownership=ownership,
            retake_binding=retake_info["summary"] if retake_info is not None else None,
            warnings=warnings,
        )
        return (patched_model, json.dumps(report, separators=(",", ":"), ensure_ascii=False))


NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "MAINodes_H3BrickDial": MAINodes_H3BrickDial,
    "MAINodes_H3AttentionCoupler": MAINodes_H3AttentionCoupler,
    "MAINodes_H3AudioReactiveDialMask": MAINodes_H3AudioReactiveDialMask,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "MAINodes_H3BrickDial": "H3 Brick Dials",
    "MAINodes_H3AttentionCoupler": "H3 Attention Coupler",
    "MAINodes_H3AudioReactiveDialMask": "H3 Audio-Reactive Dial & Mask",
}
