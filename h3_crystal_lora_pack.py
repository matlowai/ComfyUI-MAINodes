# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-Requantization Multi-LoRA Stack, Pack & Bake Engine for Alpha v0.3 & E8 Crystal Models.

Self-contained engine for ComfyUI-MAINodes (100% CPU-safe on import, zero pickle):
  - Stacks arbitrary N standard ComfyUI/Diffusers/Kohya `.safetensors` LoRAs with independent
    positive OR negative strengths (`-2.0 .. +2.0`, exact sign-preserving `sqrt(|s|) A`, `sign(s) sqrt(|s|) B`).
  - Zero-requantization residual patching: concatenates LoRAs straight onto `Λ_16` / `E_8`'s native
    BF16 `(V_base, U_base)` branch and attaches cleanly as an additive BF16 residual on `B48-B49`
    co-rotated `INT8` cliff layers (`0.00000000` crystal mutation, zero RHT conversion required).
  - Per-LoRA surgical controls: `strength`, `block_scope`, `target_scope`, and `anatomy_guard`
    (`off` = `1.0x`, `soft` = `0.5x`, `lock` = `0.0x` exclusively on causal anatomy head slices).
  - Zero-recapture padded rank buffers (`pad_rank in {auto, 64, 96, 128}`) keeping `data_ptr()`
    strictly invariant across strength edits and LoRA swaps.
  - Exact thin-QR + core SVD Multi-LoRA Pack & Bake into reusable `.h3lorapack.safetensors`
    presets with self-describing JSON provenance & retained Frobenius energy metadata.
  - Clone-isolated ComfyUI `ModelPatcher` `PatcherInjection` + standard `LoraLoaderModelOnly`
    fast-path interception (zero `8.25 GB` crystal duplication, `--lowvram` offload compliant).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import uuid

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

try:
    from . import e8_e2m1_ops as e8ops
    from . import h3_alpha_v03_ops as v03ops
except ImportError:
    import e8_e2m1_ops as e8ops  # type: ignore[no-redef]
    import h3_alpha_v03_ops as v03ops  # type: ignore[no-redef]


# =============================================================================
# 1. Format Constants & Scope Definitions
# =============================================================================

LORA_PACK_FORMAT_VERSION: str = "mainodes_h3_lora_pack_v1"
LORA_PACK_SUFFIX: str = ".h3lorapack.safetensors"

VALID_BLOCK_SCOPES: Tuple[str, ...] = (
    "all",
    "early_0_24",
    "late_25_49",
    "mid_15_37",
    "no_cliff_0_47",
    "custom",
)

VALID_TARGET_SCOPES: Tuple[str, ...] = (
    "all",
    "attn_only",
    "mlp_only",
    "qkv_only",
    "down_proj_only",
)

VALID_ANATOMY_GUARDS: Tuple[str, ...] = ("off", "soft", "lock")
ANATOMY_GUARD_SCALE: Dict[str, float] = {
    "off": 1.0,
    "soft": 0.5,
    "lock": 0.0,
}
_ANATOMY_GUARD_STRICTNESS: Dict[str, int] = {
    "off": 0,
    "soft": 1,
    "lock": 2,
}

VALID_PACK_MODES: Tuple[str, ...] = ("concat", "svd_compress")
VALID_TARGET_RANKS: Tuple[int, ...] = (32, 64, 96, 128)
VALID_PAD_RANK_CHOICES: Tuple[str, ...] = ("auto", "64", "96", "128")

_BLOCK_IDX_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


# =============================================================================
# 2. Scope Parsing, Key Canonicalization & Anatomy Guard Masking
# =============================================================================

def parse_block_scope(block_scope: str, custom_ranges: str = "") -> Optional[Set[int]]:
    """Return allowed block indices `Set[int]`, or `None` when all blocks/layers are allowed."""
    scope = str(block_scope or "all").strip().lower()
    if scope == "all" and not str(custom_ranges or "").strip():
        return None
    if scope == "early_0_24":
        return set(range(0, 25))
    if scope == "late_25_49":
        return set(range(25, 50))
    if scope == "mid_15_37":
        return set(range(15, 38))
    if scope == "no_cliff_0_47":
        return set(range(0, 48))

    # Support either `block_scope="0-15,30-47"` directly OR `block_scope="custom", custom_ranges="0-15,30-47"`
    spec = str(custom_ranges).strip() if scope == "custom" else scope
    if not spec:
        return None
    allowed: Set[int] = set()
    for token in spec.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-", 1)
            lo, hi = int(parts[0].strip()), int(parts[1].strip())
            if lo > hi:
                lo, hi = hi, lo
            allowed.update(range(lo, hi + 1))
        else:
            allowed.add(int(tok))
    return allowed


def extract_block_index(layer_key: str) -> Optional[int]:
    m = _BLOCK_IDX_RE.search(e8ops.strip_comfy_prefix(layer_key))
    return int(m.group(1)) if m else None


def layer_matches_block_scope(layer_key: str, allowed_blocks: Optional[Set[int]]) -> bool:
    if allowed_blocks is None:
        return True
    bi = extract_block_index(layer_key)
    if bi is None:
        return False
    return bi in allowed_blocks


def layer_matches_target_scope(layer_key: str, target_scope: str) -> bool:
    scope = str(target_scope or "all").strip().lower()
    if scope not in VALID_TARGET_SCOPES:
        raise ValueError(f"Unknown target_scope={target_scope!r}; expected one of {VALID_TARGET_SCOPES}")
    if scope == "all":
        return True
    norm = e8ops.strip_comfy_prefix(layer_key)
    if scope == "attn_only":
        return ".attn." in norm
    if scope == "mlp_only":
        return ".mlp." in norm
    if scope == "qkv_only":
        return norm.endswith(".attn.qkv_proj") or norm.endswith(".qkv_proj")
    if scope == "down_proj_only":
        return norm.endswith(".attn.out_proj") or norm.endswith(".mlp.fc2") or norm.endswith(".out_proj") or norm.endswith(".fc2")
    return True


def parse_pad_rank(pad_rank: Union[str, int, None]) -> Optional[int]:
    """Normalize `pad_rank` (`'auto'` / `None` -> `None`, else positive int)."""
    if pad_rank is None:
        return None
    if isinstance(pad_rank, str):
        s = pad_rank.strip().lower()
        if s in ("", "auto", "none"):
            return None
        val = int(s)
    else:
        val = int(pad_rank)
    if val <= 0:
        raise ValueError(f"pad_rank must be positive or 'auto', got {pad_rank!r}")
    return val


def file_sha256(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fp:
        while True:
            chunk = fp.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(sd: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().to(device="cpu").contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# =============================================================================
# 3. Standard ComfyUI / Diffusers / Kohya LoRA Key Parser
# =============================================================================

_KOHYA_BLOCK_RE = re.compile(
    r"^(?:lora_unet_|lora_transformer_|lycoris_)?(token_refiner_)?blocks_(\d+)_(attn|mlp)_(.+)$"
)
_DIFFUSERS_PREFIXES: Tuple[str, ...] = (
    "base_model.model.diffusion_model.",
    "base_model.model.transformer.",
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "unet.",
)
_LEAF_MAP: Dict[str, Tuple[str, Optional[int]]] = {
    # (canonical_leaf, optional_qkv_slice_index: 0=Q, 1=K, 2=V)
    "attn.qkv_proj": ("attn.qkv_proj", None),
    "attn.out_proj": ("attn.out_proj", None),
    "attn.to_out.0": ("attn.out_proj", None),
    "attn.to_out": ("attn.out_proj", None),
    "attn.to_q": ("attn.qkv_proj", 0),
    "attn.to_k": ("attn.qkv_proj", 1),
    "attn.to_v": ("attn.qkv_proj", 2),
    "attn.q_proj": ("attn.qkv_proj", 0),
    "attn.k_proj": ("attn.qkv_proj", 1),
    "attn.v_proj": ("attn.qkv_proj", 2),
    "mlp.fc1": ("mlp.fc1", None),
    "mlp.fc2": ("mlp.fc2", None),
    "mlp.w1": ("mlp.fc1", None),
    "mlp.w2": ("mlp.fc2", None),
    "ff.net.0.proj": ("mlp.fc1", None),
    "ff.net.2": ("mlp.fc2", None),
}


def canonicalize_lora_base_key(raw_base: str) -> Tuple[str, Optional[int]]:
    """Map Kohya / Diffusers / PEFT / ComfyUI LoRA prefix -> `(canonical_layer_key, qkv_slice_idx)`."""
    s = raw_base.strip().rstrip(".")
    for pfx in _DIFFUSERS_PREFIXES:
        if s.startswith(pfx):
            s = s[len(pfx) :]
            break

    # Handle Kohya underscore keys (`lora_unet_blocks_12_attn_qkv_proj`, etc.)
    m = _KOHYA_BLOCK_RE.match(s)
    if m:
        tr_pfx = "token_refiner." if m.group(1) else ""
        bi = m.group(2)
        sub = m.group(3)
        leaf_raw = m.group(4)
        leaf_norm = leaf_raw.replace("_to_out_0", ".to_out.0")
        cand = f"{sub}.{leaf_norm}"
        if cand in _LEAF_MAP:
            canon_leaf, qkv_idx = _LEAF_MAP[cand]
            return f"{tr_pfx}blocks.{bi}.{canon_leaf}", qkv_idx
        return f"{tr_pfx}blocks.{bi}.{sub}.{leaf_raw}", None

    # Handle dot-delimited keys (`blocks.12.attn.to_q`, `blocks.12.attn.qkv_proj`, etc.)
    for suffix, (canon_leaf, qkv_idx) in _LEAF_MAP.items():
        dot_suf = "." + suffix
        if s.endswith(dot_suf):
            return s[: -len(dot_suf)] + "." + canon_leaf, qkv_idx

    return s, None


@dataclass
class ExtractedLoRALayer:
    """Sign-preserving balanced low-rank residual `DeltaW = U @ V^T` (`U: [out_f, r]`, `V: [in_f, r]`)."""

    u: torch.Tensor  # [out_f, r] float32/bf16
    v: torch.Tensor  # [in_f, r] float32/bf16
    qkv_slice: Optional[int] = None  # 0=Q, 1=K, 2=V if targeting 1/3 slice of fused qkv_proj


def _extract_lora_pairs_from_state_dict(
    lora_sd: Mapping[str, torch.Tensor],
    *,
    strength: float,
) -> Dict[str, List[ExtractedLoRALayer]]:
    """Parse standard ComfyUI / Kohya / Diffusers / PEFT LoRA tensors into balanced `(U, V)` pairs.

    Exact sign-preserving balanced factorization for ANY strength `s in [-2.0, +2.0]`:
      `eff = strength * (alpha / rank)`
      `V = sqrt(|eff|) * A^T`
      `U = sign(eff) * sqrt(|eff|) * B`
      => `U @ V^T == eff * (B @ A)`!
    """
    # Group candidate tensors by raw base prefix
    bases: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, t in lora_sd.items():
        if k.endswith(".lora_down.weight"):
            bases.setdefault(k[: -len(".lora_down.weight")], {})["down"] = t
        elif k.endswith(".lora_up.weight"):
            bases.setdefault(k[: -len(".lora_up.weight")], {})["up"] = t
        elif k.endswith(".lora_A.weight"):
            bases.setdefault(k[: -len(".lora_A.weight")], {})["down"] = t
        elif k.endswith(".lora_B.weight"):
            bases.setdefault(k[: -len(".lora_B.weight")], {})["up"] = t
        elif k.endswith(".lora_A.default.weight"):
            bases.setdefault(k[: -len(".lora_A.default.weight")], {})["down"] = t
        elif k.endswith(".lora_B.default.weight"):
            bases.setdefault(k[: -len(".lora_B.default.weight")], {})["up"] = t
        elif k.endswith(".alpha"):
            bases.setdefault(k[: -len(".alpha")], {})["alpha"] = t
        elif k.endswith(".lora.down.weight"):
            bases.setdefault(k[: -len(".lora.down.weight")], {})["down"] = t
        elif k.endswith(".lora.up.weight"):
            bases.setdefault(k[: -len(".lora.up.weight")], {})["up"] = t

    out: Dict[str, List[ExtractedLoRALayer]] = {}
    for raw_base, parts in sorted(bases.items()):
        if "down" not in parts or "up" not in parts:
            continue
        down = parts["down"].detach().to(device="cpu", dtype=torch.float32)
        up = parts["up"].detach().to(device="cpu", dtype=torch.float32)
        if down.ndim == 4 and down.shape[2:] == (1, 1):
            down = down.squeeze(-1).squeeze(-1)
        if up.ndim == 4 and up.shape[2:] == (1, 1):
            up = up.squeeze(-1).squeeze(-1)
        if down.ndim != 2 or up.ndim != 2:
            continue

        rank = int(down.shape[0])
        if rank <= 0 or int(up.shape[1]) != rank:
            continue
        alpha = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
        eff_scale = float(strength) * (alpha / float(rank))
        if eff_scale == 0.0:
            continue

        mag = math.sqrt(abs(eff_scale))
        sgn = 1.0 if eff_scale >= 0.0 else -1.0
        # V: [in_f, r], U: [out_f, r] so U @ V^T = sgn * |eff| * (up @ down) = eff * (up @ down)
        v_mat = (down.t().contiguous() * mag)
        u_mat = (up.contiguous() * (sgn * mag))

        canon_key, qkv_slice = canonicalize_lora_base_key(raw_base)
        out.setdefault(canon_key, []).append(ExtractedLoRALayer(u=u_mat, v=v_mat, qkv_slice=qkv_slice))
    return out


# =============================================================================
# 4. Anatomy Guard Attenuator (`off`=1.0x | `soft`=0.5x | `lock`=0.0x)
# =============================================================================

@torch.no_grad()
def apply_anatomy_guard_to_uv(
    layer_key: str,
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    anatomy_guard: str,
    causal_heads_by_block: Mapping[int, Sequence[int]],
    num_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Attenuate ONLY the `Alpha v0.3` `Top-2%` causal anatomy head slices on `(U, V)`.

    - On `attn.qkv_proj` (`out_f = 3 * num_heads * head_dim`): scales rows of `U` for Q, K, and V
      of every causal head in this block by `guard_scale` (`1.0`, `0.5`, or `0.0`), leaving all
      non-causal heads 100% untouched!
    - On `attn.out_proj` (`in_f = num_heads * head_dim`): scales rows of `V` (input columns) for
      every causal head in this block by `guard_scale`, leaving all non-causal heads 100% untouched!
    Returns `(u_guarded, v_guarded, num_heads_guarded)`.
    """
    guard = str(anatomy_guard or "off").strip().lower()
    if guard not in ANATOMY_GUARD_SCALE:
        raise ValueError(f"Unknown anatomy_guard={anatomy_guard!r}; expected one of {VALID_ANATOMY_GUARDS}")
    g_scale = ANATOMY_GUARD_SCALE[guard]
    if g_scale == 1.0 or not causal_heads_by_block:
        return u, v, 0

    bi = extract_block_index(layer_key)
    if bi is None or bi not in causal_heads_by_block:
        return u, v, 0
    heads = sorted(set(int(h) for h in causal_heads_by_block[bi]))
    if not heads:
        return u, v, 0

    norm = e8ops.strip_comfy_prefix(layer_key)
    out_f, in_f = int(u.shape[0]), int(v.shape[0])

    if norm.endswith(".attn.qkv_proj") or norm.endswith(".qkv_proj"):
        if out_f % 3 != 0:
            return u, v, 0
        inner_dim = out_f // 3
        hd = int(head_dim) if head_dim is not None else (
            v03ops.H3_HEAD_DIM
            if (inner_dim % v03ops.H3_HEAD_DIM == 0 and (num_heads is None or inner_dim // v03ops.H3_HEAD_DIM == num_heads))
            else (inner_dim // num_heads if num_heads else v03ops.H3_HEAD_DIM)
        )
        nh = inner_dim // hd
        u_out = u.clone()
        guarded = 0
        for hi in heads:
            if 0 <= hi < nh:
                guarded += 1
                for part in (0, 1, 2):
                    r0 = part * inner_dim + hi * hd
                    u_out[r0 : r0 + hd].mul_(g_scale)
        return u_out, v, guarded

    if norm.endswith(".attn.out_proj") or norm.endswith(".out_proj"):
        inner_dim = in_f
        hd = int(head_dim) if head_dim is not None else (
            v03ops.H3_HEAD_DIM
            if (inner_dim % v03ops.H3_HEAD_DIM == 0 and (num_heads is None or inner_dim // v03ops.H3_HEAD_DIM == num_heads))
            else (inner_dim // num_heads if num_heads else v03ops.H3_HEAD_DIM)
        )
        nh = inner_dim // hd
        v_out = v.clone()
        guarded = 0
        for hi in heads:
            if 0 <= hi < nh:
                guarded += 1
                c0 = hi * hd
                v_out[c0 : c0 + hd].mul_(g_scale)
        return u, v_out, guarded

    return u, v, 0


# =============================================================================
# 5. Fast Exact Thin-QR + Core SVD Compression (Zero Dense [out_f, in_f] Alloc!)
# =============================================================================

@torch.no_grad()
def compress_uv_qr_svd(
    u_cat: torch.Tensor,
    v_cat: torch.Tensor,
    target_rank: int,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compress concatenated low-rank factors `U_cat @ V_cat^T` into rank `<= target_rank`
    via exact thin-QR + small-core SVD (NEVER materializes dense `[out_f, in_f]`!).

    Returns `(U_comp [out_f, k], V_comp [in_f, k], retained_frobenius_energy_pct)`.
    """
    out_f, r_tot = int(u_cat.shape[0]), int(u_cat.shape[1])
    in_f = int(v_cat.shape[0])
    k = min(int(target_rank), r_tot, out_f, in_f)
    if k <= 0:
        return (
            torch.zeros((out_f, 0), dtype=out_dtype),
            torch.zeros((in_f, 0), dtype=out_dtype),
            100.0,
        )

    uf = u_cat.detach().float()
    vf = v_cat.detach().float()

    # Exact thin QR: U_cat = Q_u R_u, V_cat = Q_v R_v => U_cat V_cat^T = Q_u (R_u R_v^T) Q_v^T
    q_u, r_u = torch.linalg.qr(uf, mode="reduced")
    q_v, r_v = torch.linalg.qr(vf, mode="reduced")
    core = torch.matmul(r_u, r_v.t())  # [r_eff, r_eff] — tiny!
    u_m, s_vals, vh_m = torch.linalg.svd(core, full_matrices=False)

    s2 = s_vals.double().pow(2)
    total_e = float(s2.sum().item())
    if total_e <= 1e-30:
        return (
            torch.zeros((out_f, k), dtype=out_dtype),
            torch.zeros((in_f, k), dtype=out_dtype),
            100.0,
        )
    kept_e = float(s2[:k].sum().item())
    energy_pct = min(100.0, max(0.0, 100.0 * kept_e / total_e))

    sqrt_s = torch.sqrt(s_vals[:k].clamp(min=0.0))
    u_comp = (torch.matmul(q_u, u_m[:, :k]) * sqrt_s.unsqueeze(0)).to(dtype=out_dtype).contiguous()
    v_comp = (torch.matmul(q_v, vh_m[:k, :].t()) * sqrt_s.unsqueeze(0)).to(dtype=out_dtype).contiguous()
    return u_comp, v_comp, round(energy_pct, 4)


# =============================================================================
# 6. Stack Specification, Compiled Plan & `CrystalMultiLoRAEngine`
# =============================================================================

@dataclass(frozen=True)
class LoRAStackItem:
    """One LoRA entry in a chainable Multi-LoRA stack."""

    name: str
    strength: float = 1.0
    block_scope: str = "all"
    target_scope: str = "all"
    anatomy_guard: str = "off"
    custom_block_ranges: str = ""
    path: Optional[str] = None
    state_dict: Optional[Mapping[str, torch.Tensor]] = None
    enabled: bool = True

    def resolved_sha256(self) -> str:
        if self.path and Path(self.path).is_file():
            return file_sha256(self.path)
        if self.state_dict is not None:
            return state_dict_sha256(self.state_dict)
        return ""

    def load_tensors(self) -> Dict[str, torch.Tensor]:
        if self.state_dict is not None:
            return {k: v for k, v in self.state_dict.items()}
        if not self.path or not Path(self.path).is_file():
            raise FileNotFoundError(f"LoRA file not found for {self.name!r}: {self.path!r}")
        sd: Dict[str, torch.Tensor] = {}
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        return sd


@dataclass
class CompiledLayerUV:
    u: torch.Tensor  # [out_f, r] BF16/FP32 on CPU
    v: torch.Tensor  # [in_f, r] BF16/FP32 on CPU
    energy_pct: float = 100.0
    guarded_heads: int = 0


@dataclass
class CompiledCrystalLoRAPlan:
    """Self-contained, clone-safe compiled Multi-LoRA plan ready for `< 15 ms` hot-swap or `.h3lorapack.safetensors` bake."""

    plan_id: str
    pack_mode: str
    target_rank: int
    pad_rank: Optional[int]
    layers: Dict[str, CompiledLayerUV]
    sources: List[Dict[str, Any]]
    energy_summary: Dict[str, Any]
    anatomy_guard_summary: str = "per_lora"
    out_dtype: torch.dtype = torch.bfloat16
    diff_residuals: Dict[str, torch.Tensor] = field(default_factory=dict)
    baked_anatomy_guard: Optional[str] = None
    guarded_heads_total: int = 0

    def summary_text(self) -> str:
        es = self.energy_summary
        diff_txt = f", diff_layers={len(self.diff_residuals)}" if self.diff_residuals else ""
        return (
            f"H3 Crystal LoRA Plan ({self.pack_mode}, layers={len(self.layers)}{diff_txt}, "
            f"sources={len(self.sources)}, pad_rank={self.pad_rank or 'auto'}, "
            f"guard={self.anatomy_guard_summary}, guarded_heads={self.guarded_heads_total}, "
            f"energy={es.get('mean_energy_pct', 100.0):.2f}% min={es.get('min_energy_pct', 100.0):.2f}%)"
        )


def _expand_qkv_slice_uv(
    u: torch.Tensor,
    v: torch.Tensor,
    qkv_slice: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Embed a single Q/K/V `[inner_dim, r]` LoRA into a fused `qkv_proj` `[3*inner_dim, r]` factor."""
    inner_dim, r = int(u.shape[0]), int(u.shape[1])
    u_full = torch.zeros((3 * inner_dim, r), dtype=u.dtype, device=u.device)
    u_full[qkv_slice * inner_dim : (qkv_slice + 1) * inner_dim] = u
    return u_full, v


class CrystalMultiLoRAEngine:
    """Compiles, applies, hot-swaps, packs, and bakes Multi-LoRA stacks onto Alpha v0.3 & E8 crystal models."""

    @staticmethod
    @torch.no_grad()
    def compile_stack(
        stack: Sequence[LoRAStackItem],
        *,
        pack_mode: str = "concat",
        target_rank: int = 64,
        pad_rank: Union[str, int, None] = "auto",
        global_strength: float = 1.0,
        anatomy_guard_override: str = "per_lora",
        causal_heads_by_block: Optional[Mapping[int, Sequence[int]]] = None,
        num_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        out_dtype: torch.dtype = torch.bfloat16,
        require_causal_heads_when_guarded: bool = True,
    ) -> CompiledCrystalLoRAPlan:
        """Compile N stacked LoRAs into a compact `CompiledCrystalLoRAPlan` (strictly on CPU, zero crystal mutation).

        Fail-closed `anatomy_guard`: when ANY enabled LoRA requests `soft` or `lock` (via override or
        per-LoRA setting) and `causal_heads_by_block` is empty, raises `ValueError` instead of silently
        guarding 0 heads while emitting guarded metadata!
        """
        if pack_mode not in VALID_PACK_MODES:
            raise ValueError(f"Unknown pack_mode={pack_mode!r}; expected one of {VALID_PACK_MODES}")
        parsed_pad = parse_pad_rank(pad_rank)
        causal_map = {int(k): sorted(set(int(h) for h in v)) for k, v in (causal_heads_by_block or {}).items() if v}

        enabled_items = [it for it in stack if it.enabled]
        override_norm = str(anatomy_guard_override or "per_lora").strip().lower()
        requested_guards = [
            str((it.anatomy_guard if override_norm == "per_lora" else override_norm) or "off").strip().lower()
            for it in enabled_items
        ]
        for g in requested_guards:
            if g not in ANATOMY_GUARD_SCALE:
                raise ValueError(f"Unknown anatomy_guard={g!r}; expected one of {VALID_ANATOMY_GUARDS}")
        any_guard_requested = any(g != "off" for g in requested_guards)
        if require_causal_heads_when_guarded and any_guard_requested and not causal_map:
            raise ValueError(
                f"anatomy_guard ({sorted(set(g for g in requested_guards if g != 'off'))}) requires causal anatomy "
                "head metadata from a connected Alpha v0.3 'model' (or explicit causal_heads_by_block). "
                "Connect an Alpha v0.3 model or set anatomy_guard='off' to proceed without anatomy guarding."
            )

        per_layer_u: Dict[str, List[torch.Tensor]] = {}
        per_layer_v: Dict[str, List[torch.Tensor]] = {}
        per_layer_guarded: Dict[str, int] = {}
        source_records: List[Dict[str, Any]] = []

        for item, guard in zip(enabled_items, requested_guards):
            eff_strength = float(item.strength) * float(global_strength)
            allowed_blocks = parse_block_scope(item.block_scope, item.custom_block_ranges)

            source_records.append(
                {
                    "name": item.name,
                    "path": str(item.path) if item.path else "",
                    "sha256": item.resolved_sha256(),
                    "strength": round(eff_strength, 6),
                    "raw_strength": round(float(item.strength), 6),
                    "block_scope": item.block_scope,
                    "custom_block_ranges": item.custom_block_ranges,
                    "target_scope": item.target_scope,
                    "anatomy_guard": guard,
                }
            )
            if eff_strength == 0.0:
                continue

            lora_sd = item.load_tensors()
            extracted = _extract_lora_pairs_from_state_dict(lora_sd, strength=eff_strength)

            for canon_key, entries in extracted.items():
                if not layer_matches_block_scope(canon_key, allowed_blocks):
                    continue
                if not layer_matches_target_scope(canon_key, item.target_scope):
                    continue

                for ent in entries:
                    u_e, v_e = ent.u, ent.v
                    if ent.qkv_slice is not None:
                        u_e, v_e = _expand_qkv_slice_uv(u_e, v_e, ent.qkv_slice)
                    u_e, v_e, n_g = apply_anatomy_guard_to_uv(
                        canon_key,
                        u_e,
                        v_e,
                        anatomy_guard=guard,
                        causal_heads_by_block=causal_map,
                        num_heads=num_heads,
                        head_dim=head_dim,
                    )
                    per_layer_u.setdefault(canon_key, []).append(u_e)
                    per_layer_v.setdefault(canon_key, []).append(v_e)
                    per_layer_guarded[canon_key] = max(per_layer_guarded.get(canon_key, 0), n_g)

        compiled_layers: Dict[str, CompiledLayerUV] = {}
        energies: Dict[str, float] = {}
        total_params = 0
        total_bytes = 0
        guarded_total = 0

        for lk in sorted(per_layer_u.keys()):
            u_cat = torch.cat(per_layer_u[lk], dim=1)
            v_cat = torch.cat(per_layer_v[lk], dim=1)
            if pack_mode == "svd_compress" and int(u_cat.shape[1]) > int(target_rank):
                u_fin, v_fin, e_pct = compress_uv_qr_svd(u_cat, v_cat, int(target_rank), out_dtype=out_dtype)
            elif pack_mode == "svd_compress":
                u_fin, v_fin, e_pct = compress_uv_qr_svd(u_cat, v_cat, int(u_cat.shape[1]), out_dtype=out_dtype)
            else:
                u_fin = u_cat.to(dtype=out_dtype).contiguous()
                v_fin = v_cat.to(dtype=out_dtype).contiguous()
                e_pct = 100.0
            n_g_lk = per_layer_guarded.get(lk, 0)
            guarded_total += n_g_lk
            compiled_layers[lk] = CompiledLayerUV(
                u=u_fin,
                v=v_fin,
                energy_pct=e_pct,
                guarded_heads=n_g_lk,
            )
            energies[lk] = e_pct
            total_params += int(u_fin.numel() + v_fin.numel())
            total_bytes += int(u_fin.nbytes + v_fin.nbytes)

        # Compute honest effective guard summary (never claim lock/soft when all items were off)
        uniq_guards = sorted(set(requested_guards))
        if not uniq_guards:
            eff_guard_summary = "off"
        elif len(uniq_guards) == 1:
            eff_guard_summary = uniq_guards[0]
        else:
            eff_guard_summary = "per_lora"

        e_vals = list(energies.values())
        energy_summary = {
            "layer_count": len(compiled_layers),
            "mean_energy_pct": round(sum(e_vals) / len(e_vals), 4) if e_vals else 100.0,
            "min_energy_pct": round(min(e_vals), 4) if e_vals else 100.0,
            "max_energy_pct": round(max(e_vals), 4) if e_vals else 100.0,
            "total_params": total_params,
            "total_bytes": total_bytes,
            "guarded_heads_total": guarded_total,
            "per_layer_energy_pct": energies,
            "per_layer_guarded_heads": {k: v for k, v in per_layer_guarded.items() if v > 0},
        }

        return CompiledCrystalLoRAPlan(
            plan_id=str(uuid.uuid4()),
            pack_mode=pack_mode,
            target_rank=int(target_rank),
            pad_rank=parsed_pad,
            layers=compiled_layers,
            sources=source_records,
            energy_summary=energy_summary,
            anatomy_guard_summary=eff_guard_summary,
            out_dtype=out_dtype,
            baked_anatomy_guard=eff_guard_summary,
            guarded_heads_total=guarded_total,
        )

    @staticmethod
    def _resolve_model_modules(root_module: nn.Module) -> Dict[str, nn.Module]:
        """Map canonical layer key (stripped of ComfyUI prefix) -> leaf module."""
        mapping: Dict[str, nn.Module] = {}
        for name, mod in root_module.named_modules():
            if isinstance(mod, (v03ops.AlphaV03CrystalLinear, e8ops.E8E2M1Linear, nn.Linear)):
                canon = e8ops.strip_comfy_prefix(name)
                mapping[canon] = mod
        return mapping

    @staticmethod
    @torch.no_grad()
    def apply_plan_direct(
        root_module: nn.Module,
        plan: CompiledCrystalLoRAPlan,
    ) -> Dict[str, Any]:
        """Apply `plan` directly to crystal modules in `root_module` (in-place padded buffers, ZERO crystal mutation).

        Returns telemetry including per-layer `(u_data_ptr, v_data_ptr)` for zero-recapture verification!
        """
        mod_map = CrystalMultiLoRAEngine._resolve_model_modules(root_module)
        applied = 0
        skipped = 0
        ptrs: Dict[str, Tuple[int, int]] = {}

        # Clear any previously active LoRA / diff on modules NOT in the new plan (preserving buffer data_ptr!)
        for canon, mod in mod_map.items():
            if isinstance(mod, v03ops.AlphaV03CrystalLinear):
                if canon not in plan.layers and mod._lora_active:
                    mod.clear_lora_overlay(release_buffers=False)
                if canon not in plan.diff_residuals and mod._diff_active:
                    mod.clear_diff_residual(release_buffer=True)

        for canon, layer_uv in plan.layers.items():
            mod = mod_map.get(canon)
            if mod is None:
                skipped += 1
                continue
            if isinstance(mod, v03ops.AlphaV03CrystalLinear):
                # Idempotent skip if this exact plan is already active on matching device!
                cur_dev = mod.weight.device if mod.weight is not None else torch.device("cpu")
                if (
                    mod._lora_active
                    and mod._lora_plan_id == plan.plan_id
                    and mod.lora_pad_u is not None
                    and mod.lora_pad_v is not None
                    and mod.lora_pad_u.device == cur_dev
                    and mod.lora_pad_v.device == cur_dev
                ):
                    ptrs[canon] = (int(mod.lora_pad_u.data_ptr()), int(mod.lora_pad_v.data_ptr()))
                    applied += 1
                    continue
                u_ptr, v_ptr = mod.set_lora_overlay(
                    layer_uv.u,
                    layer_uv.v,
                    pad_rank=plan.pad_rank,
                    plan_id=plan.plan_id,
                )
                ptrs[canon] = (u_ptr, v_ptr)
                applied += 1
            elif isinstance(mod, e8ops.E8E2M1Linear):
                # Non-destructive low-rank overlay on E8E2M1Linear (leaves base crystal untouched!)
                dev = mod.weight.device if mod.weight is not None else torch.device("cpu")
                u_t = layer_uv.u.to(device=dev)
                v_t = layer_uv.v.to(device=dev)
                if not hasattr(mod, "_orig_weight_lr_u"):
                    mod._orig_weight_lr_u = mod.weight_lr_u
                    mod._orig_weight_lr_v = mod.weight_lr_v
                orig_u = mod._orig_weight_lr_u
                orig_v = mod._orig_weight_lr_v
                if orig_u is not None and orig_v is not None:
                    cat_u = torch.cat([orig_u.to(device=dev, dtype=u_t.dtype), u_t], dim=1)
                    cat_v = torch.cat([orig_v.to(device=dev, dtype=v_t.dtype), v_t], dim=1)
                else:
                    cat_u, cat_v = u_t, v_t
                mod.weight_lr_u = nn.Parameter(cat_u.contiguous(), requires_grad=False)
                mod.weight_lr_v = nn.Parameter(cat_v.contiguous(), requires_grad=False)
                ptrs[canon] = (int(mod.weight_lr_u.data_ptr()), int(mod.weight_lr_v.data_ptr()))
                applied += 1
            else:
                skipped += 1

        # Apply any sparse/dense additive `"diff"` residuals (e.g. `CCP6/DopeRef` — zero crystal mutation!)
        diff_applied = 0
        for canon, diff_w in plan.diff_residuals.items():
            mod = mod_map.get(canon)
            if isinstance(mod, v03ops.AlphaV03CrystalLinear):
                mod.set_diff_residual(diff_w)
                diff_applied += 1

        return {
            "plan_id": plan.plan_id,
            "applied_layers": applied,
            "diff_applied_layers": diff_applied,
            "skipped_layers": skipped,
            "buffer_ptrs": ptrs,
        }

    @staticmethod
    @torch.no_grad()
    def unapply_direct(
        root_module: nn.Module,
        *,
        release_buffers: bool = False,
    ) -> int:
        """Cleanly remove active crystal LoRA & diff overlays and clear runtime GPU caches (100% reversible!)."""
        cleared = 0
        for mod in root_module.modules():
            if isinstance(mod, v03ops.AlphaV03CrystalLinear):
                mod.clear_runtime_caches()
                if (
                    mod._lora_active
                    or mod._diff_active
                    or (release_buffers and (mod.lora_pad_u is not None or mod.crystal_diff_w is not None))
                ):
                    mod.clear_lora_overlay(release_buffers=release_buffers)
                    cleared += 1
            elif isinstance(mod, e8ops.E8E2M1Linear) and hasattr(mod, "_orig_weight_lr_u"):
                mod.weight_lr_u = mod._orig_weight_lr_u
                mod.weight_lr_v = mod._orig_weight_lr_v
                delattr(mod, "_orig_weight_lr_u")
                delattr(mod, "_orig_weight_lr_v")
                cleared += 1
        return cleared


# =============================================================================
# 7. `.h3lorapack.safetensors` Bake & 1-Click Load (Zero Pickle, Provenance JSON)
# =============================================================================

def bake_lora_pack(
    plan: CompiledCrystalLoRAPlan,
    out_path: Path | str,
    *,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Save `CompiledCrystalLoRAPlan` atomically to a self-describing `.h3lorapack.safetensors` preset."""
    p = Path(out_path)
    if not p.name.endswith(LORA_PACK_SUFFIX):
        p = p.with_name(p.name + LORA_PACK_SUFFIX)
    p.parent.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}
    for lk, luv in sorted(plan.layers.items()):
        tensors[f"{lk}.pack_u"] = luv.u.detach().to(device="cpu").contiguous()
        tensors[f"{lk}.pack_v"] = luv.v.detach().to(device="cpu").contiguous()

    meta: Dict[str, str] = {
        "format": LORA_PACK_FORMAT_VERSION,
        "pack_mode": str(plan.pack_mode),
        "target_rank": str(int(plan.target_rank)),
        "pad_rank": "auto" if plan.pad_rank is None else str(int(plan.pad_rank)),
        "anatomy_guard": str(plan.anatomy_guard_summary),
        "guarded_heads_total": str(int(plan.guarded_heads_total)),
        "sources_json": json.dumps(plan.sources, sort_keys=True),
        "energy_summary_json": json.dumps(plan.energy_summary, sort_keys=True),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k == "format":
                continue
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v, sort_keys=True)

    tmp_path = p.with_suffix(".tmp.safetensors")
    save_file(tensors, str(tmp_path), metadata=meta)
    os.replace(tmp_path, p)

    return {
        "path": str(p),
        "format": LORA_PACK_FORMAT_VERSION,
        "file_sha256": file_sha256(p),
        "size_bytes": p.stat().st_size,
        "layer_count": len(plan.layers),
        "source_count": len(plan.sources),
        "energy_summary": plan.energy_summary,
        "metadata": meta,
    }


def inspect_lora_pack(path: Path | str) -> Dict[str, Any]:
    """Zero-allocation JSON header inspection of a `.h3lorapack.safetensors` preset."""
    p = Path(path)
    with p.open("rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        raw = json.loads(fp.read(hdr_len))
    meta = dict(raw.pop("__metadata__", {}) or {})
    return {
        "path": str(p),
        "format": meta.get("format", ""),
        "is_valid_h3_lora_pack": meta.get("format") == LORA_PACK_FORMAT_VERSION,
        "pack_mode": meta.get("pack_mode", ""),
        "target_rank": int(meta.get("target_rank", "0") or "0"),
        "anatomy_guard": meta.get("anatomy_guard", "off"),
        "guarded_heads_total": int(meta.get("guarded_heads_total", "0") or "0"),
        "sources": json.loads(meta.get("sources_json", "[]")),
        "energy_summary": json.loads(meta.get("energy_summary_json", "{}")),
        "created_utc": meta.get("created_utc", ""),
        "tensor_count": len(raw),
        "size_bytes": p.stat().st_size,
    }


@torch.no_grad()
def load_lora_pack(
    path: Path | str,
    *,
    pack_strength: float = 1.0,
    anatomy_guard: str = "inherit",
    pad_rank: Union[str, int, None] = "auto",
    causal_heads_by_block: Optional[Mapping[int, Sequence[int]]] = None,
    num_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> CompiledCrystalLoRAPlan:
    """1-click loader for `.h3lorapack.safetensors` supporting live `pack_strength` (`-2..+2`) & `anatomy_guard`."""
    p = Path(path)
    tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        if meta.get("format") != LORA_PACK_FORMAT_VERSION:
            raise ValueError(
                f"Preset {p.name!r} has format={meta.get('format')!r}, expected {LORA_PACK_FORMAT_VERSION!r}"
            )
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    sources = json.loads(meta.get("sources_json", "[]"))
    energy_summary = json.loads(meta.get("energy_summary_json", "{}"))
    per_layer_e = energy_summary.get("per_layer_energy_pct", {})
    baked_guard = str(meta.get("anatomy_guard", "off") or "off").strip().lower()
    baked_guarded_total = int(meta.get("guarded_heads_total", "0") or "0")

    req_guard = str(anatomy_guard or "inherit").strip().lower()
    if req_guard not in ("inherit", *VALID_ANATOMY_GUARDS):
        raise ValueError(f"Unknown anatomy_guard={anatomy_guard!r}; expected 'inherit' or one of {VALID_ANATOMY_GUARDS}")

    baked_level = _ANATOMY_GUARD_STRICTNESS.get(baked_guard, 0)
    req_level = baked_level if req_guard == "inherit" else _ANATOMY_GUARD_STRICTNESS[req_guard]

    # Monotonic strictness: a baked `lock` (0.0 rows) CANNOT be un-locked to `soft`/`off`!
    need_extra_guard = (req_guard != "inherit") and (req_level > baked_level)
    causal_map = {int(k): sorted(set(int(h) for h in v)) for k, v in (causal_heads_by_block or {}).items() if v}
    if need_extra_guard and not causal_map:
        raise ValueError(
            f"Tightening anatomy_guard from baked {baked_guard!r} -> {req_guard!r} requires causal anatomy "
            "head metadata from a connected Alpha v0.3 model (or explicit causal_heads_by_block)."
        )

    if req_guard == "inherit":
        eff_guard_summary = baked_guard
    elif req_level < baked_level:
        eff_guard_summary = f"{baked_guard} (baked)"
    else:
        eff_guard_summary = req_guard

    s = float(pack_strength)
    mag = math.sqrt(abs(s))
    sgn = 1.0 if s >= 0.0 else -1.0

    u_keys = sorted(k for k in tensors if k.endswith(".pack_u"))
    layers: Dict[str, CompiledLayerUV] = {}
    extra_guarded_total = 0
    for uk in u_keys:
        lk = uk[: -len(".pack_u")]
        vk = f"{lk}.pack_v"
        if vk not in tensors:
            continue
        u_t = tensors[uk].float()
        v_t = tensors[vk].float()
        if s == 0.0:
            u_t = torch.zeros_like(u_t)
            v_t = torch.zeros_like(v_t)
        elif s != 1.0:
            u_t = u_t * (sgn * mag)
            v_t = v_t * mag

        guarded = 0
        if need_extra_guard:
            u_t, v_t, guarded = apply_anatomy_guard_to_uv(
                lk,
                u_t,
                v_t,
                anatomy_guard=req_guard,
                causal_heads_by_block=causal_map,
                num_heads=num_heads,
                head_dim=head_dim,
            )
            extra_guarded_total += guarded
        layers[lk] = CompiledLayerUV(
            u=u_t.to(dtype=out_dtype).contiguous(),
            v=v_t.to(dtype=out_dtype).contiguous(),
            energy_pct=float(per_layer_e.get(lk, 100.0)),
            guarded_heads=guarded,
        )

    parsed_pad = parse_pad_rank(pad_rank)
    if parsed_pad is None and meta.get("pad_rank", "auto") != "auto":
        parsed_pad = parse_pad_rank(meta.get("pad_rank"))

    return CompiledCrystalLoRAPlan(
        plan_id=str(uuid.uuid4()),
        pack_mode=str(meta.get("pack_mode", "svd_compress")),
        target_rank=int(meta.get("target_rank", "64") or "64"),
        pad_rank=parsed_pad,
        layers=layers,
        sources=sources,
        energy_summary=energy_summary,
        anatomy_guard_summary=eff_guard_summary,
        out_dtype=out_dtype,
        baked_anatomy_guard=baked_guard,
        guarded_heads_total=max(baked_guarded_total, extra_guarded_total),
    )


# =============================================================================
# 8. Plan Composition, Eager Validation, VRAM Estimation & ComfyUI Auto-Interception
# =============================================================================

def _extract_diffusion_root(model_patcher: Any) -> nn.Module:
    model_obj = getattr(model_patcher, "model", model_patcher)
    diff = getattr(model_obj, "diffusion_model", None)
    if isinstance(diff, nn.Module):
        return diff
    if isinstance(model_obj, nn.Module):
        return model_obj
    raise TypeError(f"Cannot resolve nn.Module root from {type(model_patcher).__name__}")


def _make_patcher_injection(inject_fn: Callable[[Any], None], eject_fn: Callable[[Any], None]) -> Any:
    pe = sys.modules.get("comfy.patcher_extension")
    if pe is not None and hasattr(pe, "PatcherInjection"):
        return pe.PatcherInjection(inject=inject_fn, eject=eject_fn)

    class _StandalonePatcherInjection:
        def __init__(self, inject: Callable[[Any], None], eject: Callable[[Any], None]):
            self.inject = inject
            self.eject = eject

    return _StandalonePatcherInjection(inject=inject_fn, eject=eject_fn)


@torch.no_grad()
def compose_crystal_lora_plans(
    plan_a: CompiledCrystalLoRAPlan,
    plan_b: CompiledCrystalLoRAPlan,
    *,
    pack_mode: Optional[str] = None,
    target_rank: Optional[int] = None,
    pad_rank: Union[str, int, None] = "inherit",
) -> CompiledCrystalLoRAPlan:
    """Compose two `CompiledCrystalLoRAPlan`s (`plan_a + plan_b`) so chained `ApplyLoRAStack` /
    `LoadLoRAPack` / `LoraLoaderModelOnly` nodes accumulate deltas cleanly without dropping `plan_a`!"""
    eff_mode = pack_mode if pack_mode is not None else plan_b.pack_mode
    eff_tr = int(target_rank) if target_rank is not None else max(int(plan_a.target_rank), int(plan_b.target_rank))
    if pad_rank == "inherit":
        if plan_a.pad_rank is not None and plan_b.pad_rank is not None:
            eff_pad: Optional[int] = max(plan_a.pad_rank, plan_b.pad_rank)
        else:
            eff_pad = plan_b.pad_rank if plan_b.pad_rank is not None else plan_a.pad_rank
    else:
        eff_pad = parse_pad_rank(pad_rank)

    out_dtype = plan_b.out_dtype
    merged_layers: Dict[str, CompiledLayerUV] = {}
    energies: Dict[str, float] = {}
    total_params = 0
    total_bytes = 0
    guarded_total = 0

    all_keys = sorted(set(plan_a.layers.keys()) | set(plan_b.layers.keys()))
    for lk in all_keys:
        la = plan_a.layers.get(lk)
        lb = plan_b.layers.get(lk)
        if la is not None and lb is not None:
            u_cat = torch.cat([la.u.float(), lb.u.float()], dim=1)
            v_cat = torch.cat([la.v.float(), lb.v.float()], dim=1)
            if eff_mode == "svd_compress" and int(u_cat.shape[1]) > eff_tr:
                u_fin, v_fin, e_pct = compress_uv_qr_svd(u_cat, v_cat, eff_tr, out_dtype=out_dtype)
            else:
                u_fin = u_cat.to(dtype=out_dtype).contiguous()
                v_fin = v_cat.to(dtype=out_dtype).contiguous()
                e_pct = min(la.energy_pct, lb.energy_pct)
            n_g = max(la.guarded_heads, lb.guarded_heads)
        elif la is not None:
            u_fin = la.u.to(dtype=out_dtype).contiguous()
            v_fin = la.v.to(dtype=out_dtype).contiguous()
            e_pct = la.energy_pct
            n_g = la.guarded_heads
        else:
            assert lb is not None
            u_fin = lb.u.to(dtype=out_dtype).contiguous()
            v_fin = lb.v.to(dtype=out_dtype).contiguous()
            e_pct = lb.energy_pct
            n_g = lb.guarded_heads

        merged_layers[lk] = CompiledLayerUV(u=u_fin, v=v_fin, energy_pct=e_pct, guarded_heads=n_g)
        energies[lk] = e_pct
        total_params += int(u_fin.numel() + v_fin.numel())
        total_bytes += int(u_fin.nbytes + v_fin.nbytes)
        guarded_total += n_g

    merged_diffs: Dict[str, torch.Tensor] = {}
    for dk in sorted(set(plan_a.diff_residuals.keys()) | set(plan_b.diff_residuals.keys())):
        da = plan_a.diff_residuals.get(dk)
        db = plan_b.diff_residuals.get(dk)
        if da is not None and db is not None:
            merged_diffs[dk] = (da.float() + db.float()).to(dtype=out_dtype).contiguous()
        elif da is not None:
            merged_diffs[dk] = da.detach().clone()
        elif db is not None:
            merged_diffs[dk] = db.detach().clone()

    e_vals = list(energies.values())
    guard_summary = (
        plan_a.anatomy_guard_summary
        if plan_a.anatomy_guard_summary == plan_b.anatomy_guard_summary
        else "per_lora"
    )
    return CompiledCrystalLoRAPlan(
        plan_id=str(uuid.uuid4()),
        pack_mode=eff_mode,
        target_rank=eff_tr,
        pad_rank=eff_pad,
        layers=merged_layers,
        sources=list(plan_a.sources) + list(plan_b.sources),
        energy_summary={
            "layer_count": len(merged_layers),
            "mean_energy_pct": round(sum(e_vals) / len(e_vals), 4) if e_vals else 100.0,
            "min_energy_pct": round(min(e_vals), 4) if e_vals else 100.0,
            "max_energy_pct": round(max(e_vals), 4) if e_vals else 100.0,
            "total_params": total_params,
            "total_bytes": total_bytes,
            "guarded_heads_total": guarded_total,
            "per_layer_energy_pct": energies,
        },
        anatomy_guard_summary=guard_summary,
        out_dtype=out_dtype,
        diff_residuals=merged_diffs,
        guarded_heads_total=guarded_total,
    )


def _resolved_pad_rank_for_module(
    mod: v03ops.AlphaV03CrystalLinear,
    r_lora: int,
    pad_rank: Optional[int],
) -> Tuple[int, int]:
    """Return `(req_rank, resolved_pad_rank)` for `mod`, validating explicit `pad_rank` eagerly!"""
    r_base = mod.base_lr_rank if (mod._can_fuse_lora_with_base() and mod.base_lr_rank > 0) else 0
    req_rank = r_base + int(r_lora)
    if pad_rank is not None:
        return req_rank, int(pad_rank)
    if mod.lora_pad_u is not None and int(mod.lora_pad_u.shape[1]) >= req_rank:
        return req_rank, int(mod.lora_pad_u.shape[1])
    return req_rank, max(64, ((req_rank + 31) // 32) * 32)


def validate_plan_against_model(
    root_module: nn.Module,
    plan: CompiledCrystalLoRAPlan,
) -> Dict[str, Any]:
    """Eagerly validate `plan` shapes and `req_rank <= pad_rank` against `root_module` AT NODE EXECUTION TIME!"""
    mod_map = CrystalMultiLoRAEngine._resolve_model_modules(root_module)
    max_req = 0
    matched = 0
    for lk, luv in plan.layers.items():
        mod = mod_map.get(lk)
        if not isinstance(mod, v03ops.AlphaV03CrystalLinear):
            continue
        matched += 1
        if int(luv.u.shape[0]) != mod.out_features or int(luv.v.shape[0]) != mod.in_features:
            raise ValueError(
                f"LoRA shape mismatch on {lk!r}: U={tuple(luv.u.shape)}, V={tuple(luv.v.shape)} "
                f"for Linear({mod.in_features}, {mod.out_features})."
            )
        req_rank, r_pad = _resolved_pad_rank_for_module(mod, int(luv.u.shape[1]), plan.pad_rank)
        max_req = max(max_req, req_rank)
        if plan.pad_rank is not None and req_rank > r_pad:
            r_base = req_rank - int(luv.u.shape[1])
            raise ValueError(
                f"Layer {lk!r} requires combined rank {req_rank} (base={r_base} + lora={luv.u.shape[1]}) "
                f"which exceeds explicit pad_rank={plan.pad_rank}. Increase pad_rank (or set pad_rank='auto') "
                "or use pack_mode='svd_compress' with a smaller target_rank."
            )
    for dk, dw in plan.diff_residuals.items():
        mod = mod_map.get(dk)
        if isinstance(mod, v03ops.AlphaV03CrystalLinear):
            if tuple(dw.shape) != (mod.out_features, mod.in_features):
                raise ValueError(
                    f"Diff residual shape mismatch on {dk!r}: got {tuple(dw.shape)}, "
                    f"expected {(mod.out_features, mod.in_features)}."
                )
    return {"matched_crystal_layers": matched, "max_required_rank": max_req}


def estimate_plan_overlay_bytes(
    root_module: nn.Module,
    plan: CompiledCrystalLoRAPlan,
) -> int:
    """Compute exact additional bytes (`lora_pad_u/v` + `crystal_diff_w`) needed on `root_module`
    BEFORE `comfy.model_management.load_models_gpu()` plans `--lowvram` offloading!"""
    mod_map = CrystalMultiLoRAEngine._resolve_model_modules(root_module)
    extra_bytes = 0
    for lk, luv in plan.layers.items():
        mod = mod_map.get(lk)
        if not isinstance(mod, v03ops.AlphaV03CrystalLinear):
            continue
        _, r_pad = _resolved_pad_rank_for_module(mod, int(luv.u.shape[1]), plan.pad_rank)
        elem_b = luv.u.element_size() if luv.u.dtype in (torch.bfloat16, torch.float16, torch.float32) else 2
        need_b = (mod.out_features + mod.in_features) * r_pad * elem_b
        cur_b = (mod.lora_pad_u.nbytes if mod.lora_pad_u is not None else 0) + (
            mod.lora_pad_v.nbytes if mod.lora_pad_v is not None else 0
        )
        if need_b > cur_b:
            extra_bytes += need_b - cur_b
    for dk, dw in plan.diff_residuals.items():
        mod = mod_map.get(dk)
        if not isinstance(mod, v03ops.AlphaV03CrystalLinear):
            continue
        need_d = dw.numel() * (dw.element_size() if dw.dtype in (torch.bfloat16, torch.float16, torch.float32) else 2)
        cur_d = mod.crystal_diff_w.nbytes if mod.crystal_diff_w is not None else 0
        if need_d > cur_d:
            extra_bytes += need_d - cur_d
    return extra_bytes


@torch.no_grad()
def prepare_plan_buffers_on_offload(
    root_module: nn.Module,
    plan: CompiledCrystalLoRAPlan,
) -> int:
    """Pre-allocate persistent zeroed `(lora_pad_u, lora_pad_v)` and `crystal_diff_w` buffers on each
    module's current device BEFORE `ModelPatcher._load_list()` runs so per-module `module_size(m)`
    accounts for 100% of overlay VRAM on the VERY FIRST `--lowvram` run!"""
    mod_map = CrystalMultiLoRAEngine._resolve_model_modules(root_module)
    prepared = 0
    for lk, luv in plan.layers.items():
        mod = mod_map.get(lk)
        if not isinstance(mod, v03ops.AlphaV03CrystalLinear):
            continue
        _, r_pad = _resolved_pad_rank_for_module(mod, int(luv.u.shape[1]), plan.pad_rank)
        buf_dtype = luv.u.dtype if luv.u.dtype in (torch.bfloat16, torch.float16, torch.float32) else mod.compute_dtype
        mod.prepare_lora_buffers(r_pad, dtype=buf_dtype)
        prepared += 1
    for dk, dw in plan.diff_residuals.items():
        mod = mod_map.get(dk)
        if not isinstance(mod, v03ops.AlphaV03CrystalLinear):
            continue
        dev = mod.weight.device if mod.weight is not None else torch.device("cpu")
        buf_dtype = dw.dtype if dw.dtype in (torch.bfloat16, torch.float16, torch.float32) else mod.compute_dtype
        if (
            mod.crystal_diff_w is None
            or tuple(mod.crystal_diff_w.shape) != (mod.out_features, mod.in_features)
            or mod.crystal_diff_w.dtype != buf_dtype
            or mod.crystal_diff_w.device != dev
        ):
            mod.register_buffer(
                "crystal_diff_w",
                torch.zeros((mod.out_features, mod.in_features), device=dev, dtype=buf_dtype),
                persistent=True,
            )
            prepared += 1
    return prepared


def install_crystal_auto_intercept_hooks(model_patcher: Any) -> None:
    """Install automatic pre-load crystal interception & first-run `--lowvram` buffer reservation on
    `model_patcher` (and propagate automatically to every `clone()` via `ON_CLONE`).

    Ensures built-in ComfyUI `LoraLoaderModelOnly` (both standard LoRAs AND `CCP6/DopeRef` sparse
    `"diff"` adapters!) NEVER touches packed `uint8` `Λ_16` weights in either high-VRAM OR `--lowvram` mode!
    """
    if getattr(model_patcher, "_h3_crystal_auto_hooks_installed", False):
        return

    def _prepare_before_load(patcher: Any) -> None:
        # 1. Intercept any standard ComfyUI `LoraLoaderModelOnly` / `"diff"` patches on crystal layers!
        if getattr(patcher, "patches", None):
            intercept_model_patcher_loras(patcher, clone=False, compose_existing=True)
        # 2. Pre-allocate persistent LoRA/diff buffers BEFORE `_load_list()` so first-run `--lowvram`
        #    budgets 100% of overlay VRAM per module!
        opts = getattr(patcher, "model_options", None)
        active_plan = opts.get("h3_crystal_lora_plan") if isinstance(opts, dict) else None
        if isinstance(active_plan, CompiledCrystalLoRAPlan):
            root = _extract_diffusion_root(patcher)
            prepare_plan_buffers_on_offload(root, active_plan)
            if hasattr(patcher, "size"):
                patcher.size = 0

    for meth_name in ("load", "patch_model", "partially_load"):
        orig_meth = getattr(model_patcher, meth_name, None)
        if not callable(orig_meth) or getattr(orig_meth, "_h3_crystal_wrapped", False):
            continue

        def _make_wrapped(fn: Callable[..., Any]) -> Callable[..., Any]:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                _prepare_before_load(model_patcher)
                return fn(*args, **kwargs)

            _wrapped._h3_crystal_wrapped = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(model_patcher, meth_name, _make_wrapped(orig_meth))

    # Propagate automatically to every downstream clone (including built-in `LoraLoaderModelOnly` clones!)
    if hasattr(model_patcher, "add_callback_with_key"):
        model_patcher.remove_callbacks_with_key("on_clone", "h3_crystal_auto_intercept")
        model_patcher.add_callback_with_key(
            "on_clone",
            "h3_crystal_auto_intercept",
            lambda _src, dst: install_crystal_auto_intercept_hooks(dst),
        )
        # Clear any transient CUDA caches on detach/cleanup!
        def _clear_caches(patcher: Any, *_args: Any) -> None:
            root = _extract_diffusion_root(patcher)
            for mod in root.modules():
                if isinstance(mod, v03ops.AlphaV03CrystalLinear):
                    mod.clear_runtime_caches()

        model_patcher.remove_callbacks_with_key("on_detach_after", "h3_crystal_clear_caches")
        model_patcher.add_callback_with_key("on_detach_after", "h3_crystal_clear_caches", _clear_caches)
        model_patcher.remove_callbacks_with_key("on_cleanup", "h3_crystal_clear_caches")
        model_patcher.add_callback_with_key("on_cleanup", "h3_crystal_clear_caches", _clear_caches)

    model_patcher._h3_crystal_auto_hooks_installed = True


def apply_plan_to_model_patcher(
    model_patcher: Any,
    plan: CompiledCrystalLoRAPlan,
    *,
    clone: bool = True,
    compose_existing: bool = True,
) -> Any:
    """Attach `CompiledCrystalLoRAPlan` to a ComfyUI `ModelPatcher` with strict clone isolation,
    chained stack composition, eager `pad_rank` validation, and first-run `--lowvram` VRAM accounting.

    Invariants:
      1. Calls `model_patcher.clone()` by default -> ZERO duplication of the `8.25 GB` base crystal!
      2. When `compose_existing=True` and `model_patcher` already has an active `h3_crystal_lora_plan`,
         composes `existing_plan + plan` into a fresh plan on the new clone (leaving upstream untouched!).
      3. Eagerly validates `req_rank <= pad_rank` & tensor shapes NOW (at node execution, NOT sampler!).
      4. Immediately updates `cloned.size = base_bytes + overlay_bytes` so `load_models_gpu()` reserves
         exact first-run `--lowvram` VRAM BEFORE calling `patch_model()` / `partially_load()`.
      5. Registers reversible plan-unique `PatcherInjection(inject, eject)` + auto-interception hooks.
    """
    target = model_patcher.clone() if (clone and hasattr(model_patcher, "clone")) else model_patcher
    root = _extract_diffusion_root(target)

    # Compose with any existing upstream Crystal LoRA plan (fixes chained `ApplyLoRAStack`!)
    effective_plan = plan
    if compose_existing and hasattr(target, "model_options") and isinstance(target.model_options, dict):
        prev_plan = target.model_options.get("h3_crystal_lora_plan")
        if isinstance(prev_plan, CompiledCrystalLoRAPlan) and prev_plan.plan_id != plan.plan_id:
            effective_plan = compose_crystal_lora_plans(prev_plan, plan)

    # Eagerly validate shapes & explicit `pad_rank` right here at node execution!
    validate_plan_against_model(root, effective_plan)

    if hasattr(target, "model_options") and isinstance(target.model_options, dict):
        target.model_options["h3_crystal_lora_plan"] = effective_plan

    # Immediately reflect exact base + overlay VRAM bytes in `target.size` for first-run `--lowvram`!
    base_model_obj = getattr(target, "model", root)
    base_bytes = sum(t.nbytes for t in base_model_obj.state_dict().values()) if isinstance(base_model_obj, nn.Module) else 0
    overlay_extra = estimate_plan_overlay_bytes(root, effective_plan)
    if hasattr(target, "size"):
        target.size = base_bytes + overlay_extra

    def _inject(patcher: Any) -> None:
        r = _extract_diffusion_root(patcher)
        CrystalMultiLoRAEngine.apply_plan_direct(r, effective_plan)
        if hasattr(patcher, "size"):
            patcher.size = 0  # Force fresh exact `module_size()` accounting

    def _eject(patcher: Any) -> None:
        r = _extract_diffusion_root(patcher)
        CrystalMultiLoRAEngine.unapply_direct(r, release_buffers=False)
        if hasattr(patcher, "size"):
            patcher.size = 0

    # Use plan-unique injection key so ComfyUI's `ModelPatcher.clone_has_same_weights()`
    # (which compares `injections.keys()`) ALWAYS distinguishes distinct LoRA branches!
    inj_key = f"h3_crystal_lora:{effective_plan.plan_id}"
    injection = _make_patcher_injection(_inject, _eject)
    existing_injs = getattr(target, "injections", None)
    if isinstance(existing_injs, dict):
        for old_k in [k for k in list(existing_injs.keys()) if isinstance(k, str) and k.startswith("h3_crystal_lora")]:
            if hasattr(target, "remove_injections"):
                target.remove_injections(old_k)
            else:
                existing_injs.pop(old_k, None)
    if hasattr(target, "set_injections"):
        target.set_injections(inj_key, [injection])
    elif isinstance(existing_injs, dict):
        existing_injs[inj_key] = [injection]

    if hasattr(target, "add_callback_with_key"):
        target.remove_callbacks_with_key("on_pre_run", "h3_crystal_lora")
        # Idempotent safety net if a custom runner calls `pre_run()` directly without `patch_model()`
        target.add_callback_with_key("on_pre_run", "h3_crystal_lora", _inject)

    install_crystal_auto_intercept_hooks(target)

    if hasattr(target, "patches_uuid"):
        target.patches_uuid = uuid.uuid4()

    return target


def intercept_model_patcher_loras(
    model_patcher: Any,
    *,
    pad_rank: Union[str, int, None] = "auto",
    anatomy_guard: str = "off",
    pack_mode: str = "concat",
    target_rank: int = 64,
    clone: bool = True,
    compose_existing: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Intercept standard ComfyUI `LoraLoaderModelOnly` patches (BOTH low-rank LoRAs AND sparse `"diff"`
    adapters like `CCP6/DopeRef`!) targeting crystal modules in `model_patcher.patches` and route them
    into our zero-requantization `(V, U)` / additive diff residual fast paths!

    - NEVER triggers dense BF16 dequantization or `uint8` weight patching on `AlphaV03CrystalLinear` / `E8E2M1Linear`!
    - Preserves ALL non-crystal (BF16 spine / `token_refiner`) patches untouched in `cloned.patches`.
    - Returns `(patched_clone, telemetry)`.
    """
    cloned = model_patcher.clone() if (clone and hasattr(model_patcher, "clone")) else model_patcher
    root = _extract_diffusion_root(cloned)
    mod_map = CrystalMultiLoRAEngine._resolve_model_modules(root)
    causal_heads = v03ops.extract_causal_heads_from_model(root)

    patches_dict: Dict[str, List[Any]] = getattr(cloned, "patches", {})
    intercepted_keys: List[str] = []
    intercepted_diff_keys: List[str] = []
    remaining_spine_keys: List[str] = []
    per_layer_u: Dict[str, List[torch.Tensor]] = {}
    per_layer_v: Dict[str, List[torch.Tensor]] = {}
    per_layer_diff: Dict[str, torch.Tensor] = {}
    per_layer_guarded: Dict[str, int] = {}

    for key in list(patches_dict.keys()):
        if not isinstance(key, str) or not key.endswith(".weight"):
            remaining_spine_keys.append(str(key))
            continue
        canon = e8ops.strip_comfy_prefix(key[: -len(".weight")])
        mod = mod_map.get(canon)
        is_crystal = (
            (isinstance(mod, v03ops.AlphaV03CrystalLinear) and mod.is_crystal)
            or (isinstance(mod, e8ops.E8E2M1Linear) and mod.is_quantized)
        )
        if not is_crystal:
            remaining_spine_keys.append(key)
            continue

        plist = patches_dict[key]
        parsed = v03ops._extract_crystal_patches_from_patch_list(
            plist, int(getattr(mod, "out_features")), int(getattr(mod, "in_features"))
        )
        if parsed is None:
            raise ValueError(
                f"Unsupported dense/non-standard patch targeting packed crystal layer {key!r}. "
                "Only standard low-rank LoRAs and additive 'diff' adapters are supported on crystal weights."
            )

        lora_pairs, diff_pairs = parsed
        for up_t, down_t, sc in lora_pairs:
            if sc == 0.0:
                continue
            mag = math.sqrt(abs(sc))
            sgn = 1.0 if sc >= 0.0 else -1.0
            u_m = up_t.detach().to(device="cpu", dtype=torch.float32) * (sgn * mag)
            v_m = down_t.detach().to(device="cpu", dtype=torch.float32).t().contiguous() * mag
            u_m, v_m, n_g = apply_anatomy_guard_to_uv(
                canon, u_m, v_m, anatomy_guard=anatomy_guard, causal_heads_by_block=causal_heads
            )
            per_layer_u.setdefault(canon, []).append(u_m)
            per_layer_v.setdefault(canon, []).append(v_m)
            per_layer_guarded[canon] = max(per_layer_guarded.get(canon, 0), n_g)

        for diff_t, sc in diff_pairs:
            if sc == 0.0:
                continue
            scaled_d = diff_t.detach().to(device="cpu", dtype=torch.float32) * float(sc)
            if canon in per_layer_diff:
                per_layer_diff[canon] = per_layer_diff[canon] + scaled_d
            else:
                per_layer_diff[canon] = scaled_d
            if canon not in intercepted_diff_keys:
                intercepted_diff_keys.append(canon)

        patches_dict.pop(key)
        intercepted_keys.append(key)

    if not intercepted_keys:
        return cloned, {
            "intercepted_layers": 0,
            "intercepted_diff_layers": 0,
            "remaining_spine_patches": len(remaining_spine_keys),
            "plan_id": None,
        }

    compiled_layers: Dict[str, CompiledLayerUV] = {}
    energies: Dict[str, float] = {}
    for lk in sorted(per_layer_u.keys()):
        u_cat = torch.cat(per_layer_u[lk], dim=1)
        v_cat = torch.cat(per_layer_v[lk], dim=1)
        if pack_mode == "svd_compress" and int(u_cat.shape[1]) > int(target_rank):
            u_fin, v_fin, e_pct = compress_uv_qr_svd(u_cat, v_cat, int(target_rank), out_dtype=torch.bfloat16)
        else:
            u_fin = u_cat.to(dtype=torch.bfloat16).contiguous()
            v_fin = v_cat.to(dtype=torch.bfloat16).contiguous()
            e_pct = 100.0
        compiled_layers[lk] = CompiledLayerUV(
            u=u_fin, v=v_fin, energy_pct=e_pct, guarded_heads=per_layer_guarded.get(lk, 0)
        )
        energies[lk] = e_pct

    diff_residuals_bf16 = {
        dk: dt.to(dtype=torch.bfloat16).contiguous() for dk, dt in sorted(per_layer_diff.items())
    }
    guarded_total = sum(per_layer_guarded.values())

    plan = CompiledCrystalLoRAPlan(
        plan_id=str(uuid.uuid4()),
        pack_mode=pack_mode,
        target_rank=int(target_rank),
        pad_rank=parse_pad_rank(pad_rank),
        layers=compiled_layers,
        sources=[{"name": "comfyui_model_patcher_intercepted", "strength": 1.0, "anatomy_guard": anatomy_guard}],
        energy_summary={
            "layer_count": len(compiled_layers),
            "mean_energy_pct": round(sum(energies.values()) / max(1, len(energies)), 4),
            "min_energy_pct": round(min(energies.values()), 4) if energies else 100.0,
            "max_energy_pct": round(max(energies.values()), 4) if energies else 100.0,
            "guarded_heads_total": guarded_total,
            "per_layer_energy_pct": energies,
        },
        anatomy_guard_summary=anatomy_guard,
        diff_residuals=diff_residuals_bf16,
        guarded_heads_total=guarded_total,
    )
    cloned = apply_plan_to_model_patcher(cloned, plan, clone=False, compose_existing=compose_existing)
    return cloned, {
        "intercepted_layers": len(intercepted_keys),
        "intercepted_diff_layers": len(intercepted_diff_keys),
        "remaining_spine_patches": len(remaining_spine_keys),
        "plan_id": cloned.model_options["h3_crystal_lora_plan"].plan_id
        if isinstance(getattr(cloned, "model_options", None), dict) and "h3_crystal_lora_plan" in cloned.model_options
        else plan.plan_id,
    }
