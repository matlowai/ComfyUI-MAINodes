# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Block-`0..b-1` Text-Modality Manifold Propagation for `H3BrickDialStemProvider`.

Propagates a compact stem text sequence `[S_txt, D_model]` (`~50-80` tokens) through
MiniMax-H3 `blocks[0..max_needed]` using each block's native text-modality path:
  - Row-1 text AdaLN (`SEG_TAG["text"] == 1`: `shift/scale/gate` for MSA & MLP)
  - 1D text split-half partial RoPE (`pos = [0..S_txt-1, 0, 0]`, matching `PackedLayout`)
  - Exact text-only dense self-attention (`norm1 -> qkv_proj -> qk_norm+RoPE -> SDPA -> out_proj`)
  - Native SwiGLU MLP (`norm2 -> mlp`) + gated residuals

Bypasses `block.attn.forward` patches/hooks directly via leaf submodules so active
Brick Dials / Surgical Retake / sparse overrides never recurse or double-apply.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F


def _module_handles_device_cast(mod: Any) -> bool:
    if getattr(mod, "comfy_cast_weights", False) or getattr(mod, "comfy_force_forward", False):
        return True
    if hasattr(mod, "modules"):
        for sub in mod.modules():
            if getattr(sub, "comfy_cast_weights", False) or getattr(sub, "comfy_force_forward", False):
                return True
    return False


def _first_real_param(mod: Any) -> Optional[torch.Tensor]:
    if not hasattr(mod, "parameters"):
        return None
    for p in mod.parameters():
        if torch.is_tensor(p) and p.device.type != "meta" and p.numel() > 0:
            return p
    return None


def _clear_audio_slices(mod: Any) -> List[Tuple[Any, Any]]:
    saved: List[Tuple[Any, Any]] = []
    mods = list(mod.modules()) if hasattr(mod, "modules") else [mod]
    for sub in mods:
        if hasattr(sub, "_audio_token_slice"):
            cur = getattr(sub, "_audio_token_slice")
            if cur is not None:
                saved.append((sub, cur))
                setattr(sub, "_audio_token_slice", None)
    return saved


def _call_module_safe(
    mod: Any,
    x: torch.Tensor,
    target_device: torch.device,
    target_dtype: torch.dtype,
    *,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Invoke a linear/norm/refiner/MLP module across nn.Linear, ComfyUI ops, and AlphaV03CrystalLinear."""
    kw = extra_kwargs or {}
    saved_slices = _clear_audio_slices(mod)
    try:
        if _module_handles_device_cast(mod):
            out = mod(x.to(device=target_device, dtype=target_dtype), **kw)
            return out.to(device=target_device, dtype=target_dtype)
        p = _first_real_param(mod)
        if p is not None:
            run_dev = p.device
            run_dt = p.dtype if p.is_floating_point() else target_dtype
            out = mod(x.to(device=run_dev, dtype=run_dt), **kw)
            return out.to(device=target_device, dtype=target_dtype)
        out = mod(x.to(device=target_device, dtype=target_dtype), **kw)
        return out.to(device=target_device, dtype=target_dtype)
    finally:
        for sub, val in saved_slices:
            setattr(sub, "_audio_token_slice", val)


def build_text_rope_cos_sin(
    dm: Any, s_txt: int, device: torch.device
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Build exact MiniMax-H3 1D text RoPE `(cos_half, sin_half)` for `pos = [0..s_txt-1, 0, 0]`."""
    rope_mod = getattr(dm, "rope", None)
    inv_freq = getattr(rope_mod, "inv_freq", None) if rope_mod is not None else None
    if not torch.is_tensor(inv_freq) or inv_freq.device.type == "meta" or inv_freq.numel() == 0:
        return None
    with torch.no_grad():
        inv = inv_freq.detach().to(device=device, dtype=torch.float32).flatten()
        r = int(inv.shape[0])
        t_pos = torch.arange(int(s_txt), dtype=torch.float32, device=device)
        t_f = t_pos[:, None] * inv[None, :]
        zeros = torch.zeros((int(s_txt), 2 * r), dtype=torch.float32, device=device)
        half_ang = torch.cat((t_f, zeros), dim=-1)  # [S_txt, 3 * R] matching PackedLayout (t, h=0, w=0)
        return torch.cos(half_ang).unsqueeze(1), torch.sin(half_ang).unsqueeze(1)


def apply_split_half_partial_rope(
    x_3d: torch.Tensor, rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]]
) -> torch.Tensor:
    """Apply exact MiniMax-H3 split-half partial RoPE to `[S, H, D]` in float32."""
    if rope_cos_sin is None:
        return x_3d
    cos_h, sin_h = rope_cos_sin
    half = int(cos_h.shape[-1])
    rot_dim = 2 * half
    if rot_dim <= 0 or rot_dim > int(x_3d.shape[-1]):
        return x_3d
    xf = x_3d.float()
    c = cos_h.to(device=xf.device, dtype=torch.float32)
    s = sin_h.to(device=xf.device, dtype=torch.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half:rot_dim]
    tail = xf[..., rot_dim:]
    out = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c, tail), dim=-1)
    return out.to(dtype=x_3d.dtype)


def compute_text_t_emb(
    dm: Any, text_t: Optional[float], device: torch.device, dtype: torch.dtype
) -> Optional[torch.Tensor]:
    """Evaluate `dm._time_embedding([text_t], device, dtype)` once per denoising step."""
    if text_t is None:
        return None
    time_emb_fn = getattr(dm, "_time_embedding", None)
    if not callable(time_emb_fn):
        return None
    with torch.no_grad():
        return time_emb_fn([float(text_t)], device, dtype)


def compute_block_text_adaln(
    block: Any, t_emb: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype
) -> Optional[Tuple[Optional[torch.Tensor], ...]]:
    """Extract block text-modality (`SEG_TAG['text'] == 1`) AdaLN 6-tuple from precomputed `t_emb`."""
    if t_emb is None:
        return None
    adaln_proj = getattr(block, "adaln_proj", None)
    if adaln_proj is None:
        return None
    with torch.no_grad():
        p = _first_real_param(adaln_proj)
        if p is not None and not _module_handles_device_cast(adaln_proj):
            t_in = t_emb.to(device=p.device, dtype=p.dtype if p.is_floating_point() else dtype)
        else:
            t_in = t_emb.to(device=device)
        mods = adaln_proj(t_in)
        if not isinstance(mods, (tuple, list)) or len(mods) < 2:
            return None
        row_idx = 1 if int(mods[0].shape[0]) >= 3 else 0
        out: List[Optional[torch.Tensor]] = []
        for idx in range(6):
            if idx < len(mods):
                v = mods[idx][row_idx].to(device=device, dtype=dtype)
                if not bool(torch.isfinite(v).all().item()):
                    return None
                out.append(v)
            else:
                out.append(None)
        return tuple(out)


def _compute_text_adaln_shift_scale(
    dm: Any, block: Any, text_t: Optional[float], device: torch.device, dtype: torch.dtype
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compute block text-modality AdaLN `(shift_msa, scale_msa)` (SEG_TAG['text'] == 1) when exposed."""
    t_emb = compute_text_t_emb(dm, text_t, device, dtype)
    adaln = compute_block_text_adaln(block, t_emb, device, dtype)
    if adaln is None or adaln[0] is None or adaln[1] is None:
        return None
    return adaln[0], adaln[1]


def _project_block_stem_kv(
    block: Any,
    h_model: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    *,
    text_adaln: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project `[S_txt, D_model]` through `block.norm1` (+ optional text AdaLN) + `qkv_proj` + `k_norm` (+ optional 1D text RoPE)."""
    attn = block.attn
    heads, head_dim = int(attn.heads), int(attn.head_dim)
    inner = heads * head_dim
    s_txt = int(h_model.shape[0])
    with torch.no_grad():
        norm1 = getattr(block, "norm1", None)
        h_in = _call_module_safe(norm1, h_model, device, dtype) if norm1 is not None else h_model.to(device=device, dtype=dtype)
        if text_adaln is not None:
            shift_txt, scale_txt = text_adaln
            h_in = h_in * (1.0 + scale_txt) + shift_txt
        qkv = _call_module_safe(attn.qkv_proj, h_in, device, dtype)
        if int(qkv.shape[-1]) != 3 * inner:
            raise RuntimeError(
                f"Unexpected qkv_proj output width {int(qkv.shape[-1])} != 3 * heads({heads}) * head_dim({head_dim})"
            )
        _, k_flat, v_flat = qkv.split(inner, dim=-1)
        k_3d = k_flat.view(s_txt, heads, head_dim)
        v_3d = v_flat.view(s_txt, heads, head_dim)
        k_norm = getattr(attn, "k_norm", None)
        if k_norm is not None:
            k_3d = _call_module_safe(k_norm, k_3d, device, dtype)
        k_3d = apply_split_half_partial_rope(k_3d, rope_cos_sin)
        k_stem = k_3d.transpose(0, 1).unsqueeze(0).contiguous()
        v_stem = v_3d.transpose(0, 1).unsqueeze(0).contiguous()
    if int(k_stem.shape[2]) != int(v_stem.shape[2]) or tuple(k_stem.shape) != (1, heads, s_txt, head_dim):
        raise RuntimeError(f"Projected stem KV geometry mismatch: k={tuple(k_stem.shape)}, v={tuple(v_stem.shape)}")
    return k_stem, v_stem


def propagate_stem_text_blocks(
    dm: Any,
    h_0: torch.Tensor,
    needed_blocks: Iterable[int],
    *,
    text_t: Optional[float],
    device: torch.device,
    dtype: torch.dtype,
    return_hidden: bool = False,
) -> Any:
    """Propagate `[S_txt, D_model]` through `dm.blocks[0..max_needed]` via native text self-attn + SwiGLU MLP + row-1 AdaLN."""
    blocks = dm.blocks
    n_blocks = len(blocks)
    needed_set = {int(b) for b in needed_blocks if 0 <= int(b) < n_blocks}
    if not needed_set:
        return ({}, {}) if return_hidden else {}
    max_needed = max(needed_set)
    s_txt = int(h_0.shape[0])

    kv_by_block: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    h_by_block: Dict[int, torch.Tensor] = {}

    with torch.no_grad():
        t_emb = compute_text_t_emb(dm, text_t, device, dtype)
        rope_cos_sin = build_text_rope_cos_sin(dm, s_txt, device)
        h = h_0.to(device=device, dtype=dtype)

        for bi in range(max_needed + 1):
            block = blocks[bi]
            attn = block.attn
            heads, head_dim = int(attn.heads), int(attn.head_dim)
            inner = heads * head_dim
            adaln = compute_block_text_adaln(block, t_emb, device, dtype)

            if return_hidden and bi in needed_set:
                h_by_block[bi] = h.detach().clone()

            norm1 = getattr(block, "norm1", None)
            h_in = _call_module_safe(norm1, h, device, dtype) if norm1 is not None else h
            if adaln is not None and adaln[0] is not None and adaln[1] is not None:
                h_in = h_in * (1.0 + adaln[1]) + adaln[0]

            qkv = _call_module_safe(attn.qkv_proj, h_in, device, dtype)
            if int(qkv.shape[-1]) != 3 * inner:
                raise RuntimeError(
                    f"Unexpected qkv_proj output width {int(qkv.shape[-1])} != 3 * heads({heads}) * head_dim({head_dim})"
                )
            q_flat, k_flat, v_flat = qkv.split(inner, dim=-1)
            k_3d = k_flat.view(s_txt, heads, head_dim)
            v_3d = v_flat.view(s_txt, heads, head_dim)
            k_norm = getattr(attn, "k_norm", None)
            if k_norm is not None:
                k_3d = _call_module_safe(k_norm, k_3d, device, dtype)
            k_3d = apply_split_half_partial_rope(k_3d, rope_cos_sin)
            k_stem = k_3d.transpose(0, 1).unsqueeze(0).contiguous()
            v_stem = v_3d.transpose(0, 1).unsqueeze(0).contiguous()

            if bi in needed_set:
                kv_by_block[bi] = (k_stem, v_stem)
            if bi == max_needed:
                break

            q_3d = q_flat.view(s_txt, heads, head_dim)
            q_norm = getattr(attn, "q_norm", None)
            if q_norm is not None:
                q_3d = _call_module_safe(q_norm, q_3d, device, dtype)
            q_3d = apply_split_half_partial_rope(q_3d, rope_cos_sin)
            q_bhsd = q_3d.transpose(0, 1).unsqueeze(0).contiguous()

            attn_out = F.scaled_dot_product_attention(
                q_bhsd, k_stem, v_stem, scale=float(head_dim) ** -0.5
            )
            attn_2d = attn_out.squeeze(0).transpose(0, 1).reshape(s_txt, inner)
            out_proj = getattr(attn, "out_proj", None)
            if out_proj is not None:
                attn_proj = _call_module_safe(out_proj, attn_2d, device, dtype)
                if adaln is not None and adaln[2] is not None:
                    h = h + adaln[2] * attn_proj
                else:
                    h = h + attn_proj

            mlp = getattr(block, "mlp", None)
            if mlp is not None:
                norm2 = getattr(block, "norm2", None)
                h_mlp = _call_module_safe(norm2, h, device, dtype) if norm2 is not None else h
                if adaln is not None and adaln[3] is not None and adaln[4] is not None:
                    h_mlp = h_mlp * (1.0 + adaln[4]) + adaln[3]
                mlp_out = _call_module_safe(mlp, h_mlp, device, dtype)
                if adaln is not None and adaln[5] is not None:
                    h = h + adaln[5] * mlp_out
                else:
                    h = h + mlp_out

    return (kv_by_block, h_by_block) if return_hidden else kv_by_block
