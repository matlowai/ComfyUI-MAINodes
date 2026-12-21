# SPDX-License-Identifier: GPL-3.0-or-later
"""Real MiniMax-H3 Text & KVBrick Stem Projection Provider for `MAINodes_H3BrickDial`.

Projects inline CLIP text prompts (`source.kind == "text"`) and wired `KVDECK_TEXT_BRICK`
tensors (`source.kind == "brick"`) through the target model's exact text-input path
(`condition_proj` + `token_refiner`, or `txt_in`, or `preprocess_text_embeds`) and each
active block's actual `norm1` + `attn.qkv_proj` (supporting standard `nn.Linear`, quantized
ComfyUI `Linear`, and `AlphaV03CrystalLinear`) + `attn.k_norm` (exact `num_heads`, `head_dim`,
`Sv == Sk`, NO RoPE on stem text tokens).

All caches use `weakref.WeakKeyDictionary` keyed by model/block module objects (zero
`id(tensor)` aliasing and zero dangling VRAM on offload).
"""
from __future__ import annotations

import math
import weakref
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

from brick_dials.schema import BrickDialStack
from brick_dials_receipts import BRICK_DIALS_WRAPPER_KEY


def resolve_cfg_flags(topts: Mapping[str, Any]) -> Tuple[str, Optional[Tuple[bool, ...]]]:
    """Translate ComfyUI `cond_or_uncond` (`0`=pos, `1`=neg, `[1, 0]`=mixed) with legacy fallback."""
    raw_cou = topts.get("cond_or_uncond")
    if isinstance(raw_cou, (list, tuple)) and len(raw_cou) > 0:
        flags = tuple(int(c) == 0 for c in raw_cou)
        if all(flags):
            return "positive", flags
        if not any(flags):
            return "negative", flags
        return "mixed", flags
    wrap = topts.get(BRICK_DIALS_WRAPPER_KEY)
    if isinstance(wrap, Mapping) and wrap.get("cfg_mode") in ("positive", "negative", "mixed"):
        return str(wrap["cfg_mode"]), wrap.get("cfg_pos_flags")
    b = str(topts.get("cond_or_uncond_branch", "positive")).strip().lower()
    return ("positive", None) if b == "positive" else ("negative", None)


def expand_cfg_pos_flags(cfg_mode: str, cfg_pos_flags: Optional[Tuple[bool, ...]], batch_size: int) -> List[bool]:
    if cfg_mode == "negative":
        return [False] * batch_size
    if cfg_mode == "positive" or not cfg_pos_flags:
        return [True] * batch_size
    n_f = len(cfg_pos_flags)
    if batch_size % n_f != 0:
        raise ValueError(f"Batch size {batch_size} is not divisible by cond_or_uncond length {n_f}")
    rep = batch_size // n_f
    return [fl for fl in cfg_pos_flags for _ in range(rep)]


def project_qkv_for_block(self_attn: Any, xt: torch.Tensor, rope_freqs: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 2D `[S, D]` or 3D `[B, S, D]` block inputs to `[B, H, S, head_dim]` `(q, k, v)`."""
    if xt.ndim == 3:
        qs, ks, vs = [], [], []
        for bi in range(int(xt.shape[0])):
            qi, ki, vi = project_qkv_for_block(self_attn, xt[bi], rope_freqs)
            qs.append(qi)
            ks.append(ki)
            vs.append(vi)
        return torch.cat(qs, dim=0), torch.cat(ks, dim=0), torch.cat(vs, dim=0)
    try:
        from kvdeck_text_bricks import _project_minimax_h3_qkv
        return _project_minimax_h3_qkv(self_attn, xt, rope_freqs)
    except Exception:
        s_len, h, d = int(xt.shape[0]), int(self_attn.heads), int(self_attn.head_dim)
        q, k, v = self_attn.qkv_proj(xt).split(h * d, dim=-1)
        q = self_attn.q_norm(q.view(s_len, h, d)).transpose(0, 1).unsqueeze(0)
        k = self_attn.k_norm(k.view(s_len, h, d)).transpose(0, 1).unsqueeze(0)
        return q, k, v.view(s_len, h, d).transpose(0, 1).unsqueeze(0)


def _normalize_2d_embed(tensor: torch.Tensor, label: str) -> torch.Tensor:
    if not torch.is_tensor(tensor):
        raise ValueError(f"{label}: expected torch.Tensor, got {type(tensor).__name__}")
    t = tensor.detach()
    if t.ndim == 3:
        if int(t.shape[0]) < 1:
            raise ValueError(f"{label}: empty batch dimension in {tuple(t.shape)}")
        t = t[0]
    elif t.ndim != 2:
        raise ValueError(f"{label}: expected 2D [S_txt, D] or 3D [B, S_txt, D], got {tuple(t.shape)}")
    if int(t.shape[0]) <= 0 or int(t.shape[1]) <= 0:
        raise ValueError(f"{label}: empty token or feature dimension in {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{label}: text embedding contains non-finite values (NaN/Inf)")
    return t.to(device="cpu").contiguous()


def _encode_text_with_clip(clip: Any, text: str, row_id: str) -> torch.Tensor:
    """Encode an inline prompt string once via ComfyUI `CLIP` (or real-contract CPU stub)."""
    with torch.no_grad():
        if hasattr(clip, "tokenize") and hasattr(clip, "encode_from_tokens_scheduled"):
            tokens = clip.tokenize(text)
            cond_list = clip.encode_from_tokens_scheduled(tokens)
            if isinstance(cond_list, (list, tuple)) and len(cond_list) > 0:
                first = cond_list[0]
                raw = first[0] if isinstance(first, (list, tuple)) else first
            else:
                raw = cond_list
            return _normalize_2d_embed(raw, f"row[{row_id}].clip")
        if hasattr(clip, "tokenize") and hasattr(clip, "encode_from_tokens"):
            tokens = clip.tokenize(text)
            res = clip.encode_from_tokens(tokens, return_pooled=False)
            if isinstance(res, Mapping):
                raw = res["cond"]
            elif isinstance(res, (list, tuple)):
                raw = res[0]
            else:
                raw = res
            return _normalize_2d_embed(raw, f"row[{row_id}].clip")
        if hasattr(clip, "encode"):
            res = clip.encode(text)
            raw = res[0] if isinstance(res, (list, tuple)) else res
            return _normalize_2d_embed(raw, f"row[{row_id}].clip")
    raise RuntimeError(
        f"Active Brick Dial text row {row_id!r}: connected clip object ({type(clip).__name__}) "
        f"exposes neither tokenize+encode_from_tokens_scheduled, tokenize+encode_from_tokens, nor encode."
    )


def _extract_brick_embed(brick_obj: Any, *, clip: Any, row_id: str, socket_name: str) -> Optional[torch.Tensor]:
    """Extract `[S_txt, D_in]` text embeddings from a wired `KVDECK_TEXT_BRICK` (`KVBrick` or dict)."""
    if isinstance(brick_obj, Mapping):
        for key in ("hidden_out", "text_embeds", "cond", "embeddings"):
            val = brick_obj.get(key)
            if torch.is_tensor(val):
                return _normalize_2d_embed(val, f"row[{row_id}].{socket_name}.{key}")
        txt = brick_obj.get("text")
        if isinstance(txt, str) and txt.strip() and clip is not None:
            return _encode_text_with_clip(clip, txt, row_id)
        return None
    for attr in ("hidden_out", "text_embeds", "cond", "embeddings"):
        val = getattr(brick_obj, attr, None)
        if torch.is_tensor(val):
            return _normalize_2d_embed(val, f"row[{row_id}].{socket_name}.{attr}")
    txt = getattr(brick_obj, "text", None)
    if isinstance(txt, str) and txt.strip() and clip is not None:
        return _encode_text_with_clip(clip, txt, row_id)
    return None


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


def _call_module_safe(
    mod: Any,
    x: torch.Tensor,
    target_device: torch.device,
    target_dtype: torch.dtype,
    *,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Invoke a linear/norm/refiner module cleanly across nn.Linear, ComfyUI ops, and AlphaV03CrystalLinear."""
    kw = extra_kwargs or {}
    saved_audio_slice = None
    has_audio_slice = hasattr(mod, "_audio_token_slice")
    if has_audio_slice:
        saved_audio_slice = getattr(mod, "_audio_token_slice")
        if saved_audio_slice is not None:
            setattr(mod, "_audio_token_slice", None)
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
        if has_audio_slice and saved_audio_slice is not None:
            setattr(mod, "_audio_token_slice", saved_audio_slice)


def _infer_qkv_in_features(attn: Any, dm: Any) -> int:
    qkv = getattr(attn, "qkv_proj", None)
    in_f = getattr(qkv, "in_features", None)
    if isinstance(in_f, int) and in_f > 0:
        return in_f
    w = getattr(qkv, "weight", None)
    if torch.is_tensor(w) and w.ndim == 2 and int(w.shape[1]) > 0:
        return int(w.shape[1])
    hs = getattr(dm, "hidden_size", None)
    if isinstance(hs, int) and hs > 0:
        return hs
    return int(attn.heads) * int(attn.head_dim)


def _project_text_to_model_space(
    dm: Any,
    h_raw_cpu: torch.Tensor,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
    row_id: str,
) -> torch.Tensor:
    """Match MiniMax-H3 `condition_proj -> token_refiner` (or `txt_in` / `preprocess_text_embeds`)."""
    with torch.no_grad():
        if int(h_raw_cpu.shape[-1]) == int(d_model):
            return h_raw_cpu.to(device=device, dtype=dtype)
        cond_proj = getattr(dm, "condition_proj", None)
        if cond_proj is not None:
            h = _call_module_safe(cond_proj, h_raw_cpu, device, dtype)
            refiner = getattr(dm, "token_refiner", None)
            if refiner is not None:
                try:
                    h = _call_module_safe(refiner, h, device, dtype, extra_kwargs={"transformer_options": {}})
                except TypeError:
                    h = _call_module_safe(refiner, h, device, dtype)
            return h
        txt_in = getattr(dm, "txt_in", None)
        if txt_in is not None:
            return _call_module_safe(txt_in, h_raw_cpu, device, dtype)
        pre_fn = getattr(dm, "preprocess_text_embeds", None)
        if callable(pre_fn):
            out = pre_fn(h_raw_cpu.unsqueeze(0).to(device=device, dtype=dtype))
            return (out[0] if out.ndim == 3 else out).to(device=device, dtype=dtype)
    raise RuntimeError(
        f"Active Brick Dial row {row_id!r}: text embedding dim {int(h_raw_cpu.shape[-1])} != "
        f"block qkv_proj in_features {d_model}, and diffusion_model exposes no condition_proj/txt_in."
    )


def extract_text_t(timestep: Any) -> Optional[float]:
    """Convert ComfyUI MiniMax-H3 `timestep = sigma * 1000` to text-modality `t_v = 1 - sigma_v`."""
    if timestep is None:
        return None
    try:
        t0 = float(timestep.flatten()[0].float().item()) if torch.is_tensor(timestep) else float(timestep)
    except Exception:
        return None
    if not math.isfinite(t0):
        return None
    sigma_v = max(1e-6, min(1.0, t0 / 1000.0))
    return 1.0 - sigma_v


def _compute_text_adaln_shift_scale(
    dm: Any, block: Any, text_t: Optional[float], device: torch.device, dtype: torch.dtype
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compute block text-modality AdaLN `(shift_msa, scale_msa)` (SEG_TAG['text'] == 1) when exposed."""
    if text_t is None:
        return None
    adaln_proj = getattr(block, "adaln_proj", None)
    time_emb_fn = getattr(dm, "_time_embedding", None)
    if adaln_proj is None or not callable(time_emb_fn):
        return None
    with torch.no_grad():
        t_emb = time_emb_fn([float(text_t)], device, dtype)
        p = _first_real_param(adaln_proj)
        if p is not None and not _module_handles_device_cast(adaln_proj):
            t_in = t_emb.to(device=p.device, dtype=p.dtype if p.is_floating_point() else dtype)
        else:
            t_in = t_emb.to(device=device)
        mods = adaln_proj(t_in)
        if not isinstance(mods, (tuple, list)) or len(mods) < 2:
            return None
        shift_msa, scale_msa = mods[0], mods[1]
        row_idx = 1 if int(shift_msa.shape[0]) >= 3 else 0
        shift_txt = shift_msa[row_idx].to(device=device, dtype=dtype)
        scale_txt = scale_msa[row_idx].to(device=device, dtype=dtype)
        if not (bool(torch.isfinite(shift_txt).all().item()) and bool(torch.isfinite(scale_txt).all().item())):
            return None
        return shift_txt, scale_txt


def _project_block_stem_kv(
    block: Any,
    h_model: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    *,
    text_adaln: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project `[S_txt, D_model]` through `block.norm1` (+ optional text AdaLN) + `attn.qkv_proj` + `attn.k_norm` (NO RoPE)."""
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
        k_stem = k_3d.transpose(0, 1).unsqueeze(0).contiguous()
        v_stem = v_3d.transpose(0, 1).unsqueeze(0).contiguous()
    if int(k_stem.shape[2]) != int(v_stem.shape[2]) or tuple(k_stem.shape) != (1, heads, s_txt, head_dim):
        raise RuntimeError(f"Projected stem KV geometry mismatch: k={tuple(k_stem.shape)}, v={tuple(v_stem.shape)}")
    return k_stem, v_stem


class H3BrickDialStemProvider:
    """Real MiniMax-H3 `(K_stem, V_stem)` provider with `WeakKeyDictionary` model/block caches."""

    def __init__(
        self,
        model: Any,
        stack: BrickDialStack,
        raw_embeds_by_row: Dict[str, torch.Tensor],
        missing_errors_by_row: Dict[str, str],
    ) -> None:
        self._stack = stack
        dm = model.get_model_object("diffusion_model") if hasattr(model, "get_model_object") else getattr(model, "diffusion_model", None)
        if dm is None and hasattr(model, "model"):
            dm = getattr(model.model, "diffusion_model", None)
        self._dm_ref: Optional[weakref.ReferenceType[Any]] = None
        self._dm_fallback: Any = None
        if dm is not None:
            try:
                self._dm_ref = weakref.ref(dm)
            except TypeError:
                self._dm_fallback = dm
        self._model_ref: Optional[weakref.ReferenceType[Any]] = None
        self._model_fallback: Any = None
        if dm is None:
            try:
                self._model_ref = weakref.ref(model)
            except TypeError:
                self._model_fallback = model
        self._raw_embeds_by_row: Dict[str, torch.Tensor] = dict(raw_embeds_by_row)
        self._missing_errors_by_row: Dict[str, str] = dict(missing_errors_by_row)
        self._refined_cache: "weakref.WeakKeyDictionary[Any, Dict[Tuple[str, str, int], torch.Tensor]]" = (
            weakref.WeakKeyDictionary()
        )
        self._block_kv_cache: "weakref.WeakKeyDictionary[Any, Dict[Tuple[str, str, Any], Tuple[Optional[float], torch.Tensor, torch.Tensor]]]" = (
            weakref.WeakKeyDictionary()
        )
        self._current_text_t: Optional[float] = None

    def set_text_timestep(self, text_t: Optional[float]) -> None:
        self._current_text_t = None if text_t is None else float(text_t)

    def _get_diffusion_model(self) -> Any:
        dm = self._dm_ref() if self._dm_ref is not None else self._dm_fallback
        if dm is None:
            m = self._model_ref() if self._model_ref is not None else self._model_fallback
            if m is not None:
                dm = m.get_model_object("diffusion_model") if hasattr(m, "get_model_object") else getattr(m, "diffusion_model", None)
                if dm is None and hasattr(m, "model"):
                    dm = getattr(m.model, "diffusion_model", None)
        if dm is None or not hasattr(dm, "blocks"):
            raise RuntimeError("H3BrickDialStemProvider: diffusion_model.blocks is unavailable (model released or incompatible).")
        return dm

    def _get_refined_embed(
        self, dm: Any, row_id: str, d_model: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        cache_key = (row_id, str(dtype), int(d_model))
        dm_bucket: Optional[Dict[Tuple[str, str, int], torch.Tensor]] = None
        try:
            dm_bucket = self._refined_cache.get(dm)
            if dm_bucket is None:
                dm_bucket = {}
                self._refined_cache[dm] = dm_bucket
        except TypeError:
            dm_bucket = None
        if dm_bucket is not None and cache_key in dm_bucket:
            return dm_bucket[cache_key].to(device=device, dtype=dtype)
        h_model = _project_text_to_model_space(dm, self._raw_embeds_by_row[row_id], d_model, device, dtype, row_id)
        if dm_bucket is not None:
            dm_bucket[cache_key] = h_model.detach().to(device="cpu").contiguous()
        return h_model

    def __call__(
        self,
        block_idx: int,
        q: torch.Tensor,
        spans: Mapping[str, Any],
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        dm = self._get_diffusion_model()
        block = dm.blocks[int(block_idx)]
        attn = block.attn
        device, dtype = q.device, q.dtype
        batch_sz = int(q.shape[0])
        d_model = _infer_qkv_in_features(attn, dm)
        precision_tier = getattr(getattr(attn, "qkv_proj", None), "active_precision_tier", None)

        attn_bucket: Optional[Dict[Tuple[str, str, Any], Tuple[torch.Tensor, torch.Tensor]]] = None
        try:
            attn_bucket = self._block_kv_cache.get(attn)
            if attn_bucket is None:
                attn_bucket = {}
                self._block_kv_cache[attn] = attn_bucket
        except TypeError:
            attn_bucket = None

        from brick_dials.clock import resolve_band_eq_gain

        text_adaln = _compute_text_adaln_shift_scale(dm, block, self._current_text_t, device, dtype)
        t_key = round(self._current_text_t, 5) if (text_adaln is not None and self._current_text_t is not None) else None
        target_row_ids = [r.id for r in self._stack.active_rows if resolve_band_eq_gain(r.eq, int(block_idx)) > 0.0]
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for row_id in target_row_ids:
            if row_id in self._missing_errors_by_row:
                raise RuntimeError(self._missing_errors_by_row[row_id])
            if row_id not in self._raw_embeds_by_row:
                continue
            kv_key = (row_id, str(dtype), precision_tier)
            cached = attn_bucket.get(kv_key) if attn_bucket is not None else None
            if cached is not None and cached[0] == t_key:
                _, k_cpu, v_cpu = cached
                k_stem = k_cpu.to(device=device, dtype=dtype)
                v_stem = v_cpu.to(device=device, dtype=dtype)
            else:
                h_model = self._get_refined_embed(dm, row_id, d_model, device, dtype)
                k_stem, v_stem = _project_block_stem_kv(block, h_model, device, dtype, text_adaln=text_adaln)
                if attn_bucket is not None:
                    attn_bucket[kv_key] = (
                        t_key,
                        k_stem.detach().to(device="cpu").contiguous(),
                        v_stem.detach().to(device="cpu").contiguous(),
                    )
            if batch_sz > 1 and int(k_stem.shape[0]) == 1:
                k_stem = k_stem.expand(batch_sz, -1, -1, -1)
                v_stem = v_stem.expand(batch_sz, -1, -1, -1)
            out[row_id] = (k_stem, v_stem)
        return out


def build_h3_stem_provider(
    model: Any,
    stack: BrickDialStack,
    *,
    clip: Any = None,
    bricks_by_socket: Optional[Mapping[str, Any]] = None,
) -> Optional[H3BrickDialStemProvider]:
    """Compile active text/brick row embeddings once and return a real `H3BrickDialStemProvider`."""
    if not stack.active_rows:
        return None
    raw_embeds: Dict[str, torch.Tensor] = {}
    missing_errors: Dict[str, str] = {}
    text_dedup: Dict[str, torch.Tensor] = {}
    bricks = bricks_by_socket or {}

    for row in stack.active_rows:
        if row.source.kind == "text":
            if clip is None:
                missing_errors[row.id] = (
                    f"Active Brick Dial text row {row.id!r} requires a connected 'clip' socket on "
                    f"MAINodes_H3BrickDial (clip was None)."
                )
                continue
            key_txt = row.source.text
            if key_txt not in text_dedup:
                text_dedup[key_txt] = _encode_text_with_clip(clip, key_txt, row.id)
            raw_embeds[row.id] = text_dedup[key_txt]
        elif row.source.kind == "brick":
            sock = row.source.socket
            brick_obj = bricks.get(sock)
            emb = _extract_brick_embed(brick_obj, clip=clip, row_id=row.id, socket_name=sock)
            if emb is None:
                missing_errors[row.id] = (
                    f"Active Brick Dial brick row {row.id!r} on socket {sock!r} has no 'hidden_out' / "
                    f"text embedding tensor (pass a compiled KVBrick or dict with 'hidden_out')."
                )
            else:
                raw_embeds[row.id] = emb

    return H3BrickDialStemProvider(model, stack, raw_embeds, missing_errors)
