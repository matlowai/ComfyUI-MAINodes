# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python immutable schema, validation, and canonicalization for H3 Brick Dials (v1).

STRICT ZERO-TORCH / ZERO-COMFY INVARIANT: imports ONLY Python stdlib.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Mapping, Sequence, Tuple

SCHEMA_VERSION: int = 1
MAX_ACTIVE_ROWS_V1: int = 5
MAX_LOGIT_BIAS: float = 12.0
H3_NUM_BLOCKS: int = 50
H3_BLOCK_MIN: int = 0
H3_BLOCK_MAX: int = 49
ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")

CANONICAL_RECEIVERS: Tuple[str, ...] = ("video", "audio_l", "audio_r")
CANONICAL_AUDIO_CHANNELS: Tuple[str, ...] = ("audio_l", "audio_r")
VALID_BRICK_SOCKETS: Tuple[str, ...] = ("brick_1", "brick_2", "brick_3", "brick_4", "brick_5")
VALID_COUPLER_KINDS: Tuple[str, ...] = ("beat", "pair", "viscosity")
VALID_PAIR_DIRECTIONS: Tuple[str, ...] = ("a_reads_b", "b_reads_a", "both")
VALID_LSE_ANCHORS: Tuple[str, ...] = ("auto", "base", "text", "none")

_RACK_KEYS = frozenset({"v", "enabled", "rows"})
_ROW_KEYS = frozenset({"id", "on", "solo", "source", "strength", "eq", "receive", "mask", "curve"})
_ROW_OPT_KEYS = frozenset({"logit_bias", "lse_anchor"})
_COUPLER_DOC_KEYS = frozenset({"v", "enabled", "rules"})
_COUPLER_COMMON_KEYS = frozenset({"id", "on", "kind", "gain", "blocks", "curve"})
_COUPLER_EXTRA_KEYS = {
    "beat": frozenset({"channels"}),
    "pair": frozenset({"subject_a", "subject_b", "direction"}),
    "viscosity": frozenset({"radius_frames"}),
}


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out: raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out

def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON numeric constant is forbidden: {token!r}")

def _loads_strict_json(raw: str, *, field_name: str) -> dict[str, Any]:
    if not isinstance(raw, str): raise ValueError(f"{field_name}: expected JSON string, got {type(raw).__name__}")
    try: parsed = json.loads(raw, object_pairs_hook=_reject_dup_keys, parse_constant=_reject_nonfinite)
    except ValueError as exc: raise ValueError(f"{field_name}: invalid JSON ({exc})") from exc
    if not isinstance(parsed, dict): raise ValueError(f"{field_name}: top-level JSON must be an object")
    return parsed

def _check_id(val: Any, path: str) -> str:
    if not isinstance(val, str) or not ID_PATTERN.match(val):
        raise ValueError(f"{path}: invalid ID {val!r} (must match {ID_PATTERN.pattern})")
    return val

def _check_bool(val: Any, path: str) -> bool:
    if not isinstance(val, bool): raise ValueError(f"{path}: expected boolean, got {type(val).__name__}")
    return val


def _check_float(val: Any, path: str, *, lower: float = 0.0, upper: float | None = 1.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{path}: expected finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f < lower or (upper is not None and f > upper):
        bound = f"[{lower}, {upper}]" if upper is not None else f">= {lower}"
        raise ValueError(f"{path}: value {f!r} out of {bound}")
    return f


def _check_exact_keys(
    obj: Mapping[str, Any], allowed: frozenset[str], path: str, optional: frozenset[str] = frozenset()
) -> None:
    keys = frozenset(obj.keys())
    unknown, missing = sorted(keys - (allowed | optional)), sorted(allowed - keys)
    if unknown:
        raise ValueError(f"{path}: unknown key(s): {unknown}")
    if missing:
        raise ValueError(f"{path}: missing required key(s): {missing}")


def _wrap_str_or_seq(val: Any, path: str) -> Tuple[Any, ...]:
    if isinstance(val, str): return (val,)
    if isinstance(val, (list, tuple)): return tuple(val)
    raise ValueError(f"{path}: expected string or list of strings, got {type(val).__name__}")


@dataclass(frozen=True)
class BandEQ:
    """Three-band H3 block EQ: B00-14 (layout), B15-29 (motion), B30-49 (look)."""
    layout: float = 1.0
    motion: float = 1.0
    look: float = 1.0

    def __post_init__(self) -> None:
        for i, name in enumerate(("layout", "motion", "look")):
            object.__setattr__(self, name, _check_float(getattr(self, name), f"eq[{i}]"))

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.layout, self.motion, self.look)

    def is_zero(self) -> bool:
        return self.layout == 0.0 and self.motion == 0.0 and self.look == 0.0

    def active_block_indices(self) -> frozenset[int]:
        out: set[int] = set()
        for val, rng in ((self.layout, range(0, 15)), (self.motion, range(15, 30)), (self.look, range(30, 50))):
            if val > 0.0:
                out.update(rng)
        return frozenset(out)

    @classmethod
    def from_raw(cls, raw: Any, path: str = "eq") -> "BandEQ":
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError(f"{path}: expected 3-element [layout, motion, look] list")
        return cls(_check_float(raw[0], f"{path}[0]"), _check_float(raw[1], f"{path}[1]"), _check_float(raw[2], f"{path}[2]"))


@dataclass(frozen=True)
class ModalityMask:
    """Canonical receiver stream subset over (video, audio_l, audio_r)."""
    video: bool = True
    audio_l: bool = False
    audio_r: bool = False

    def __post_init__(self) -> None:
        v, al, ar = _check_bool(self.video, "receive.video"), _check_bool(self.audio_l, "receive.audio_l"), _check_bool(self.audio_r, "receive.audio_r")
        if not (v or al or ar):
            raise ValueError("receive: must include at least one of ('video', 'audio_l', 'audio_r')")
        object.__setattr__(self, "video", v); object.__setattr__(self, "audio_l", al); object.__setattr__(self, "audio_r", ar)

    @property
    def is_video_only(self) -> bool: return self.video and not self.audio_l and not self.audio_r

    def to_receive_list(self) -> Tuple[str, ...]:
        return tuple(k for k, on in (("video", self.video), ("audio_l", self.audio_l), ("audio_r", self.audio_r)) if on)

    @classmethod
    def from_raw(cls, raw: Any, path: str = "receive") -> "ModalityMask":
        if not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError(f"{path}: must be a non-empty list of receiver streams")
        seen: set[str] = set()
        for idx, item in enumerate(raw):
            if not isinstance(item, str) or item not in CANONICAL_RECEIVERS or item in seen:
                raise ValueError(f"{path}[{idx}]: invalid or duplicate receiver {item!r}")
            seen.add(item)
        return cls(video=("video" in seen), audio_l=("audio_l" in seen), audio_r=("audio_r" in seen))


@dataclass(frozen=True)
class TemporalCurve:
    """Normalized [0, 1] -> [0, 1] piecewise-linear or monotonic cubic Bezier curve."""
    kind: str = "linear"
    points: Tuple[Tuple[float, float], ...] = ((0.0, 1.0), (1.0, 1.0))
    handles: Tuple[Tuple[float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("linear", "bezier") or len(self.points) < 2:
            raise ValueError(f"curve: invalid kind={self.kind!r} or <2 points")
        norm_pts: list[Tuple[float, float]] = []
        prev_u = -1.0
        for idx, pt in enumerate(self.points):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"curve.points[{idx}]: expected [u, y] pair")
            u, y = _check_float(pt[0], f"curve.points[{idx}][0]"), _check_float(pt[1], f"curve.points[{idx}][1]")
            if (idx == 0 and u != 0.0) or (idx == len(self.points) - 1 and u != 1.0) or u <= prev_u:
                raise ValueError(f"curve.points[{idx}]: invalid knot u={u} (prev={prev_u})")
            prev_u = u
            norm_pts.append((u, y))
        object.__setattr__(self, "points", tuple(norm_pts))
        if self.kind == "linear":
            if self.handles:
                raise ValueError("curve.handles: not allowed when kind == 'linear'")
            object.__setattr__(self, "handles", ())
        else:
            if len(self.handles) != len(norm_pts) - 1:
                raise ValueError(f"curve.handles: expected {len(norm_pts) - 1} segments, got {len(self.handles)}")
            norm_h: list[Tuple[float, float, float, float]] = []
            for seg_i, h in enumerate(self.handles):
                if not isinstance(h, (list, tuple)) or len(h) != 4:
                    raise ValueError(f"curve.handles[{seg_i}]: expected [u1, y1, u2, y2]")
                u1, y1, u2, y2 = (_check_float(h[k], f"curve.handles[{seg_i}][{k}]") for k in range(4))
                u_l, u_r = norm_pts[seg_i][0], norm_pts[seg_i + 1][0]
                if not (u_l <= u1 <= u2 <= u_r):
                    raise ValueError(f"curve.handles[{seg_i}]: crossed or out-of-span handles ({u_l} <= {u1} <= {u2} <= {u_r})")
                norm_h.append((u1, y1, u2, y2))
            object.__setattr__(self, "handles", tuple(norm_h))

    def is_globally_zero(self) -> bool:
        return all(y == 0.0 for _, y in self.points) and (self.kind != "bezier" or all(y1 == 0.0 and y2 == 0.0 for _, y1, _, y2 in self.handles))

    def is_constant(self) -> bool:
        y0 = self.points[0][1]
        return all(y == y0 for _, y in self.points) and (self.kind != "bezier" or all(y1 == y0 and y2 == y0 for _, y1, _, y2 in self.handles))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "points": [[u, y] for u, y in self.points]}
        if self.kind == "bezier":
            d["handles"] = [[u1, y1, u2, y2] for u1, y1, u2, y2 in self.handles]
        return d

    @classmethod
    def from_raw(cls, raw: Any, path: str = "curve") -> "TemporalCurve":
        if not isinstance(raw, Mapping):
            raise ValueError(f"{path}: expected object")
        kind = raw.get("kind")
        _check_exact_keys(raw, frozenset({"kind", "points", "handles"} if kind == "bezier" else {"kind", "points"}), path)
        pts = tuple(tuple(p) for p in raw["points"]) if isinstance(raw["points"], (list, tuple)) else ()
        hdls = tuple(tuple(h) for h in raw.get("handles", ())) if isinstance(raw.get("handles", ()), (list, tuple)) else ()
        return cls(kind=str(kind), points=pts, handles=hdls)


@dataclass(frozen=True)
class PhraseMaskSpec:
    """Spatial phrase mask specification (`all` or `phrase`)."""
    kind: str = "all"
    target: Tuple[str, ...] = ()
    contrast: Tuple[str, ...] = ()
    invert: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("all", "phrase"):
            raise ValueError(f"mask.kind: unsupported {self.kind!r}")
        inv = _check_bool(self.invert, "mask.invert")
        tgt = tuple(self._clean(self.target, "mask.target"))
        con = tuple(self._clean(self.contrast, "mask.contrast"))
        if self.kind == "all" and (tgt or con or inv):
            raise ValueError("mask: kind=='all' requires empty target, empty contrast, and invert==False")
        if self.kind == "phrase" and not tgt:
            raise ValueError("mask: kind=='phrase' requires non-empty target chips")
        object.__setattr__(self, "target", tgt); object.__setattr__(self, "contrast", con); object.__setattr__(self, "invert", inv)

    @staticmethod
    def _clean(chips: Sequence[str], path: str) -> list[str]:
        if not isinstance(chips, (list, tuple)): raise ValueError(f"{path}: expected list of strings")
        out: list[str] = []
        for idx, c in enumerate(chips):
            if not isinstance(c, str) or not c.strip(): raise ValueError(f"{path}[{idx}]: chip must be a non-blank string")
            out.append(c.strip())
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "target": list(self.target), "contrast": list(self.contrast), "invert": self.invert}

    @classmethod
    def from_raw(cls, raw: Any, path: str = "mask") -> "PhraseMaskSpec":
        if not isinstance(raw, Mapping): raise ValueError(f"{path}: expected object")
        _check_exact_keys(raw, frozenset({"kind", "target", "contrast", "invert"}), path)
        return cls(str(raw["kind"]), _wrap_str_or_seq(raw["target"], f"{path}.target"), _wrap_str_or_seq(raw["contrast"], f"{path}.contrast"), raw["invert"])


@dataclass(frozen=True)
class SourceSpec:
    """Exactly one of inline text (`kind='text'`) or wired brick socket (`kind='brick'`)."""
    kind: str = "text"
    text: str = ""
    socket: str = ""

    def __post_init__(self) -> None:
        if self.kind == "text":
            if not isinstance(self.text, str) or self.socket != "":
                raise ValueError("source: kind=='text' requires string text and empty socket")
        elif self.kind == "brick":
            if self.socket not in VALID_BRICK_SOCKETS or self.text != "":
                raise ValueError(f"source: invalid brick socket {self.socket!r}")
        else:
            raise ValueError(f"source.kind: unsupported {self.kind!r}")

    def fingerprint(self) -> Tuple[str, str]:
        return ("text", self.text.strip()) if self.kind == "text" else ("brick", self.socket)

    def has_material(self, connected_sockets: frozenset[str] | None = None) -> bool:
        return bool(self.text.strip()) if self.kind == "text" else (True if connected_sockets is None else self.socket in connected_sockets)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "text", "text": self.text} if self.kind == "text" else {"kind": "brick", "socket": self.socket}

    @classmethod
    def from_raw(cls, raw: Any, path: str = "source") -> "SourceSpec":
        if not isinstance(raw, Mapping):
            raise ValueError(f"{path}: expected object")
        kind = raw.get("kind")
        if kind == "text":
            _check_exact_keys(raw, frozenset({"kind", "text"}), path)
            return cls(kind="text", text=raw["text"])
        if kind == "brick":
            _check_exact_keys(raw, frozenset({"kind", "socket"}), path)
            return cls(kind="brick", socket=raw["socket"])
        raise ValueError(f"{path}.kind: unsupported {kind!r}")


@dataclass(frozen=True)
class DialSpec:
    """Single immutable concept-dial row (strict v1 Share contract: strength in [0, 1], optional logit_bias)."""
    id: str
    on: bool = True
    solo: bool = False
    source: SourceSpec = SourceSpec()
    strength: float = 0.0
    eq: BandEQ = BandEQ()
    receive: ModalityMask = ModalityMask()
    mask: PhraseMaskSpec = PhraseMaskSpec()
    curve: TemporalCurve = TemporalCurve()
    logit_bias: float = 0.0
    lse_anchor: str = "auto"

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _check_id(self.id, "row.id"))
        object.__setattr__(self, "on", _check_bool(self.on, f"row[{self.id}].on"))
        object.__setattr__(self, "solo", _check_bool(self.solo, f"row[{self.id}].solo"))
        object.__setattr__(self, "strength", _check_float(self.strength, f"row[{self.id}].strength"))
        if not isinstance(self.lse_anchor, str) or self.lse_anchor not in VALID_LSE_ANCHORS:
            raise ValueError(f"row[{self.id}].lse_anchor: unsupported {self.lse_anchor!r}")
        lb_lo = -MAX_LOGIT_BIAS if self.lse_anchor in ("base", "text") else 0.0
        object.__setattr__(self, "logit_bias", _check_float(self.logit_bias, f"row[{self.id}].logit_bias", lower=lb_lo, upper=MAX_LOGIT_BIAS))
        if self.mask.kind == "phrase" and not self.receive.is_video_only:
            raise ValueError(f"row[{self.id}]: spatial phrase mask requires receive == ['video'] only")

    def is_effective(self) -> bool: return self.on and self.strength > 0.0 and not self.eq.is_zero() and not self.curve.is_globally_zero()

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "on": self.on, "solo": self.solo, "source": self.source.to_dict(), "strength": self.strength, "eq": list(self.eq.as_tuple()), "receive": list(self.receive.to_receive_list()), "mask": self.mask.to_dict(), "curve": self.curve.to_dict()}
        if self.logit_bias != 0.0: d["logit_bias"] = self.logit_bias
        if self.lse_anchor != "auto": d["lse_anchor"] = self.lse_anchor
        return d

    @classmethod
    def from_raw(cls, raw: Any, idx: int) -> "DialSpec":
        path = f"rows[{idx}]"
        if not isinstance(raw, Mapping): raise ValueError(f"{path}: expected object")
        _check_exact_keys(raw, _ROW_KEYS, path, _ROW_OPT_KEYS)
        return cls(
            raw["id"], raw["on"], raw["solo"], SourceSpec.from_raw(raw["source"], f"{path}.source"),
            raw["strength"], BandEQ.from_raw(raw["eq"], f"{path}.eq"), ModalityMask.from_raw(raw["receive"], f"{path}.receive"),
            PhraseMaskSpec.from_raw(raw["mask"], f"{path}.mask"), TemporalCurve.from_raw(raw["curve"], f"{path}.curve"),
            raw.get("logit_bias", 0.0), raw.get("lse_anchor", "auto"),
        )


@dataclass(frozen=True)
class CouplerSpec:
    """Single immutable attention-coupling rule (beat, pair, or viscosity)."""
    id: str
    on: bool = True
    kind: str = "beat"
    gain: float = 1.0
    blocks: Tuple[int, int] = (0, 49)
    curve: TemporalCurve = TemporalCurve()
    channels: Tuple[str, ...] = ()
    subject_a: Tuple[str, ...] = ()
    subject_b: Tuple[str, ...] = ()
    direction: str = "both"
    radius_frames: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _check_id(self.id, "rule.id"))
        object.__setattr__(self, "on", _check_bool(self.on, f"rule[{self.id}].on"))
        if self.kind not in VALID_COUPLER_KINDS:
            raise ValueError(f"rule[{self.id}].kind: unsupported {self.kind!r}")
        object.__setattr__(self, "gain", _check_float(self.gain, f"rule[{self.id}].gain", upper=None))
        if not isinstance(self.blocks, (list, tuple)) or len(self.blocks) != 2:
            raise ValueError(f"rule[{self.id}].blocks: expected [lo, hi] integer pair")
        lo, hi = self.blocks
        if any(isinstance(b, bool) or not isinstance(b, int) for b in (lo, hi)) or not (H3_BLOCK_MIN <= lo <= hi <= H3_BLOCK_MAX):
            raise ValueError(f"rule[{self.id}].blocks: [{lo}, {hi}] outside [0, 49]")
        object.__setattr__(self, "blocks", (lo, hi))
        if self.kind == "beat":
            if lo < 15 or hi > 29 or not self.channels:
                raise ValueError(f"rule[{self.id}]: beat coupler needs blocks in [15, 29] and non-empty channels")
            seen_ch = set()
            for ch in self.channels:
                if ch not in CANONICAL_AUDIO_CHANNELS or ch in seen_ch:
                    raise ValueError(f"rule[{self.id}].channels: invalid or duplicate {ch!r}")
                seen_ch.add(ch)
            object.__setattr__(self, "channels", tuple(c for c in CANONICAL_AUDIO_CHANNELS if c in seen_ch))
        elif self.kind == "pair":
            if self.direction not in VALID_PAIR_DIRECTIONS:
                raise ValueError(f"rule[{self.id}].direction: invalid {self.direction!r}")
            object.__setattr__(self, "subject_a", tuple(s.strip() for s in self.subject_a if isinstance(s, str) and s.strip()))
            object.__setattr__(self, "subject_b", tuple(s.strip() for s in self.subject_b if isinstance(s, str) and s.strip()))
        elif isinstance(self.radius_frames, bool) or not isinstance(self.radius_frames, int) or self.radius_frames < 1:
            raise ValueError(f"rule[{self.id}].radius_frames: must be integer >= 1, got {self.radius_frames!r}")

    def is_neutral(self) -> bool:
        return (not self.on) or (self.gain == 1.0) or self.curve.is_globally_zero()

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "on": self.on, "kind": self.kind, "gain": self.gain, "blocks": [self.blocks[0], self.blocks[1]], "curve": self.curve.to_dict()}
        if self.kind == "beat":
            d["channels"] = list(self.channels)
        elif self.kind == "pair":
            d.update({"subject_a": list(self.subject_a), "subject_b": list(self.subject_b), "direction": self.direction})
        else:
            d["radius_frames"] = self.radius_frames
        return d

    @classmethod
    def from_raw(cls, raw: Any, idx: int) -> "CouplerSpec":
        path = f"rules[{idx}]"
        if not isinstance(raw, Mapping) or raw.get("kind") not in VALID_COUPLER_KINDS:
            raise ValueError(f"{path}: expected coupler object with valid kind")
        kind = raw["kind"]
        _check_exact_keys(raw, _COUPLER_COMMON_KEYS | _COUPLER_EXTRA_KEYS[kind], path)
        common = dict(id=raw["id"], on=raw["on"], kind=kind, gain=raw["gain"], blocks=tuple(raw["blocks"]), curve=TemporalCurve.from_raw(raw["curve"], f"{path}.curve"))
        if kind == "beat": return cls(**common, channels=_wrap_str_or_seq(raw["channels"], f"{path}.channels"))
        if kind == "pair": return cls(**common, subject_a=_wrap_str_or_seq(raw["subject_a"], f"{path}.subject_a"), subject_b=_wrap_str_or_seq(raw["subject_b"], f"{path}.subject_b"), direction=raw["direction"])
        return cls(**common, radius_frames=raw["radius_frames"])


@dataclass(frozen=True)
class BrickDialStack:
    """Validated, canonicalized Brick Dial + Attention Coupler execution stack."""
    v: int = SCHEMA_VERSION
    enabled: bool = True
    authored_rows: Tuple[DialSpec, ...] = ()
    active_rows: Tuple[DialSpec, ...] = ()
    couplers_enabled: bool = True
    authored_couplers: Tuple[CouplerSpec, ...] = ()
    active_couplers: Tuple[CouplerSpec, ...] = ()

    @property
    def is_globally_neutral(self) -> bool: return (not self.enabled) or (not self.active_rows and not self.active_couplers)

    def to_canonical_rack_json(self) -> str: return json.dumps({"v": self.v, "enabled": self.enabled, "rows": [r.to_dict() for r in self.authored_rows]}, separators=(",", ":"), ensure_ascii=False)

    def to_canonical_couplers_json(self) -> str: return json.dumps({"v": self.v, "enabled": self.couplers_enabled, "rules": [c.to_dict() for c in self.authored_couplers]}, separators=(",", ":"), ensure_ascii=False)


def _parse_doc(raw: str, *, field_name: str, doc_keys: frozenset[str], list_key: str, item_cls: Any, id_label: str) -> Tuple[bool, Tuple[Any, ...]]:
    doc = _loads_strict_json(raw, field_name=field_name)
    _check_exact_keys(doc, doc_keys, field_name)
    if doc["v"] != SCHEMA_VERSION or isinstance(doc["v"], bool):
        raise ValueError(f"{field_name}.v: unsupported version {doc['v']!r}")
    enabled = _check_bool(doc["enabled"], f"{field_name}.enabled")
    if not isinstance(doc[list_key], list):
        raise ValueError(f"{field_name}.{list_key}: expected list")
    items, seen = [], set()
    for idx, entry in enumerate(doc[list_key]):
        obj = item_cls.from_raw(entry, idx)
        if obj.id in seen:
            raise ValueError(f"{field_name}.{list_key}[{idx}]: duplicate {id_label} id {obj.id!r}")
        seen.add(obj.id)
        items.append(obj)
    return enabled, tuple(items)


def parse_rack_json(raw: str) -> Tuple[bool, Tuple[DialSpec, ...]]: return _parse_doc(raw, field_name="rack", doc_keys=_RACK_KEYS, list_key="rows", item_cls=DialSpec, id_label="row")
def parse_couplers_json(raw: str) -> Tuple[bool, Tuple[CouplerSpec, ...]]: return _parse_doc(raw, field_name="rules", doc_keys=_COUPLER_DOC_KEYS, list_key="rules", item_cls=CouplerSpec, id_label="rule")


def merge_coupler_rules(first: Sequence[CouplerSpec], second: Sequence[CouplerSpec]) -> Tuple[CouplerSpec, ...]:
    seen, merged = set(), []
    for r in (*first, *second):
        if r.id in seen:
            raise ValueError(f"couplers: duplicate rule id across merged nodes: {r.id!r}")
        seen.add(r.id)
        merged.append(r)
    return tuple(merged)


def canonicalize_stack(
    rack_enabled: bool,
    rows: Sequence[DialSpec],
    *,
    couplers_enabled: bool = True,
    couplers: Sequence[CouplerSpec] = (),
    connected_sockets: frozenset[str] | None = None,
) -> BrickDialStack:
    authored_rows, authored_couplers = tuple(rows), tuple(couplers)
    if not rack_enabled:
        return BrickDialStack(SCHEMA_VERSION, False, authored_rows, (), couplers_enabled, authored_couplers, ())
    enabled_rows = [r for r in authored_rows if r.on]
    has_solo = any(r.solo for r in enabled_rows)
    eff_rows = [r for r in enabled_rows if (r.solo if has_solo else True) and r.is_effective()]
    if len(eff_rows) > MAX_ACTIVE_ROWS_V1:
        raise ValueError(f"rack: at most {MAX_ACTIVE_ROWS_V1} active rows allowed in v1, got {len(eff_rows)}")
    by_fp: dict[Tuple[str, str], list[DialSpec]] = {}
    for r in eff_rows:
        if not r.source.has_material(connected_sockets):
            raise ValueError(f"row[{r.id}]: active text row has blank text" if r.source.kind == "text" else f"row[{r.id}]: active brick socket {r.source.socket!r} is not connected")
        fp = r.source.fingerprint()
        for prev in by_fp.get(fp, ()):
            if (set(prev.receive.to_receive_list()) & set(r.receive.to_receive_list())) and (prev.eq.active_block_indices() & r.eq.active_block_indices()):
                raise ValueError(f"rack: duplicate source {fp!r} on overlapping domains between {prev.id!r} and {r.id!r}")
        by_fp.setdefault(fp, []).append(r)
    active_couplers: Tuple[CouplerSpec, ...] = ()
    if couplers_enabled:
        eff_couplers = [c for c in authored_couplers if not c.is_neutral()]
        for c in eff_couplers:
            if c.kind == "pair" and (not c.subject_a or not c.subject_b or {s.lower() for s in c.subject_a} == {s.lower() for s in c.subject_b}):
                raise ValueError(f"rule[{c.id}]: active pair rule requires non-empty disjoint subject_a and subject_b")
        active_couplers = tuple(sorted(eff_couplers, key=lambda c: c.id))
    return BrickDialStack(SCHEMA_VERSION, True, authored_rows, tuple(sorted(eff_rows, key=lambda r: r.id)), couplers_enabled, authored_couplers, active_couplers)
