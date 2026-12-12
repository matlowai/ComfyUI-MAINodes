"""Dynamic FP32 Turbo LoRA unclamp, on-the-fly minimal Rank-1 pruning, and quality grafting.

Applies MOSS-Image and MiniMax H3 Turbo LoRAs as dynamic FP32 factored hooks rather than
merging them into quantized (e.g. int8_convrot) base weights, avoiding orthogonal
re-quantization noise while preserving exact bit-for-bit parity at default settings.

Key capabilities discovered in the Turbo Basins study:
  1. Single-scalar Step-1 AdaLN Mean Clamp (mean_clamp in [0, 1]):
     Splits the image/video token activation h entering AdaLN-modulated projections on
     Step 1 into three orthogonal components:
         h = S [shift(sigma)] + M [mean(h - shift)] + D [dev(h - shift)]
     Damping M (e.g. mean_clamp = 0.25 or 0.0) shatters few-step Turbo mode collapse at
     zero extra NFEs while keeping Step-1 denoising velocity (S) and local detail (D) intact.
  2. On-the-fly Rank & Block Pruning (max_rank, min_block, proj_mode):
     Truncates loaded LoRA layers via exact thin-QR SVD on the fly (e.g. Rank 1, blocks
     21-41 on MOSS or 28-49 on H3) for ~1.5x faster sampling with full fidelity.
  3. Step-Switching Quality Graft (optional graft_lora):
     Hot-swaps from a fast unclamped early-step adapter (e.g. 4-step R1 on Steps 1-2) to
     a higher-rank late-step refinement adapter (e.g. 8-step R4 on Steps 3+) inside a
     single sampler pass.
"""
from __future__ import annotations

import collections
import math
import os
import re
from typing import Any

import torch
from safetensors import safe_open

import folder_paths
from comfy.patcher_extension import WrappersMP


SAMPLER_WRAPPER_KEY = "mai_dial_turbo_unclamp_sampler"
FWD_WRAPPER_KEY = "mai_dial_turbo_unclamp_fwd"
SIGMAS_OPT_KEY = "mai_dial_turbo_sigmas"

_FACTOR_CACHE: collections.OrderedDict[tuple, dict] = collections.OrderedDict()
_FACTOR_CACHE_MAX = 4

MOSS_PROJS = ("q", "k", "v", "qkv", "o", "ffn_up_gate", "ffn_down")
MOSS_FFN_PROJS = ("ffn_up_gate", "ffn_down")
MOSS_ATTN_PROJS = ("q", "k", "v", "qkv", "o")
MOSS_ADALN_SLOT = {"q": 0, "k": 0, "v": 0, "qkv": 0, "ffn_up_gate": 3}

H3_PROJS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
H3_FFN_PROJS = ("mlp.fc1", "mlp.fc2")
H3_ATTN_PROJS = ("attn.qkv_proj", "attn.out_proj")
H3_ADALN_SLOT = {"attn.qkv_proj": 0, "mlp.fc1": 3}

KREA2_PROJS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate", "mlp.up", "mlp.gate", "mlp.down")
KREA2_FFN_PROJS = ("mlp.up", "mlp.gate", "mlp.down")
KREA2_ATTN_PROJS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate")
KREA2_ADALN_SLOT = {"attn.wq": 1, "attn.wk": 1, "attn.wv": 1, "attn.gate": 1, "mlp.up": 4, "mlp.gate": 4}

IG46_PROJS = (
    "adaln_modulation",
    "attention.qkv",
    "attention.to_q",
    "attention.to_k",
    "attention.to_v",
    "attention.o",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
)
IG46_FFN_PROJS = ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3")
IG46_ATTN_PROJS = ("adaln_modulation", "attention.qkv", "attention.to_q", "attention.to_k", "attention.to_v", "attention.o")
IG46_ADALN_PROJS = {"attention.qkv", "attention.to_q", "attention.to_k", "attention.to_v", "feed_forward.w1", "feed_forward.w3"}
NATIVE_BASE_GRAFT = "(native_base)"

_MOSS_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?layers\.(\d+)\.proj\."
    r"(q|k|v|qkv|o|ffn_up_gate|ffn_down)\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
_MOSS_KOHYA_RE = re.compile(
    r"^lora_unet_layers_(\d+)_proj_(q|k|v|qkv|o|ffn_up_gate|ffn_down)\.(lora_down|lora_up)\.weight$"
)
_H3_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?blocks\.(\d+)\."
    r"(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
_KREA2_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?blocks\.(\d+)\."
    r"(attn\.(?:wq|wk|wv|wo|gate)|mlp\.(?:up|gate|down))\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
_KREA2_AUX_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?"
    r"((?:txtfusion|txtmlp|tmlp|tproj)\.[A-Za-z0-9_.]+)\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
_KREA2_DIFF_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?([A-Za-z0-9_.]+)\.(diff|diff_b)$"
)
_IG46_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?layers\.(\d+)\."
    r"(adaln_modulation|attention\.(?:qkv|o|to_q|to_k|to_v|to_out\.0)|feed_forward\.w[123])\."
    r"(lora_down|lora_up|lora_A|lora_B)\.weight$"
)


TURBO_UNCLAMP_FAMILIES = ("MOSS-Image", "MiniMax H3", "Krea 2", "Ideogram 4.6")


def detect_family(model) -> str:
    dm = getattr(getattr(model, "model", model), "diffusion_model", model)
    cls_name = type(dm).__name__
    if cls_name == "MOSSImage":
        return "MOSS-Image"
    if cls_name in ("MiniMaxH3Model", "MiniMaxH3ImageModel", "HyperFlowModel"):
        return "MiniMax H3"
    if cls_name == "SingleStreamDiT":
        return "Krea 2"
    if cls_name in ("Ideogram4Transformer2DModel", "Ideogram4Transformer"):
        return "Ideogram 4.6"
    if cls_name == "NextDiT":
        return "Z-Image"
    if cls_name in ("LTXAVModel", "LTXModel"):
        return "LTX-2.5"
    if cls_name == "QwenImage21Transformer2DModel":
        return "Qwen-Image-2.1"
    if cls_name in ("Flux", "Flux2"):
        return "Flux"
    raise ValueError(
        "Supported DiT families are MOSS-Image, MiniMax H3, Krea 2, Ideogram 4.6, "
        f"Z-Image, LTX-2.5, Qwen-Image-2.1, and Flux, got {cls_name}"
    )


def qr_truncate_factors(B: torch.Tensor, A: torch.Tensor, scale: float, max_rank: int):
    """Exact rank-k SVD truncation of scale * (B @ A) via thin QR (CPU-fast even for r=384).

    Returns (B_eff, A_eff) in float32 such that B_eff @ A_eff == best rank-k approx of scale * (B @ A),
    with singular values split symmetrically sqrt(s) into B_eff and A_eff.
    """
    B_f = B.float()
    A_f = A.float()
    r = A_f.shape[0]
    if max_rank <= 0 or max_rank >= r:
        return (B_f * float(scale)).contiguous(), A_f.contiguous()
    qb, rb = torch.linalg.qr(B_f, mode="reduced")
    qa, ra = torch.linalg.qr(A_f.T, mode="reduced")
    core = (rb @ ra.T) * float(scale)
    u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
    k = min(int(max_rank), s.numel())
    sqrt_s = s[:k].clamp_min(0.0).sqrt()
    B_k = (qb @ u_c[:, :k]) * sqrt_s.unsqueeze(0)
    A_k = sqrt_s.unsqueeze(1) * (vh_c[:k, :] @ qa.T)
    return B_k.contiguous(), A_k.contiguous()


def _allowed_projs(family: str, proj_mode: str) -> set[str]:
    if family == "MOSS-Image":
        if proj_mode == "ffn_only":
            return set(MOSS_FFN_PROJS)
        if proj_mode == "attn_only":
            return set(MOSS_ATTN_PROJS)
        return set(MOSS_PROJS)
    if family == "Krea 2":
        if proj_mode == "ffn_only":
            return set(KREA2_FFN_PROJS)
        if proj_mode == "attn_only":
            return set(KREA2_ATTN_PROJS)
        return set(KREA2_PROJS)
    if family == "Ideogram 4.6":
        if proj_mode == "ffn_only":
            return set(IG46_FFN_PROJS)
        if proj_mode == "attn_only":
            return set(IG46_ATTN_PROJS)
        return set(IG46_PROJS)
    if proj_mode == "ffn_only":
        return set(H3_FFN_PROJS)
    if proj_mode == "attn_only":
        return set(H3_ATTN_PROJS)
    return set(H3_PROJS)


def _match_key(key: str, family: str):
    if family == "MOSS-Image":
        m = _MOSS_KEY_RE.match(key) or _MOSS_KOHYA_RE.match(key)
        if m:
            b, proj, kind = int(m.group(1)), m.group(2), m.group(3)
            return b, proj, ("A" if kind in ("lora_down", "lora_A") else "B")
        return None
    if family == "Krea 2":
        m = _KREA2_KEY_RE.match(key)
        if m:
            b, proj, kind = int(m.group(1)), m.group(2), m.group(3)
            return b, proj, ("A" if kind in ("lora_down", "lora_A") else "B")
        return None
    if family == "Ideogram 4.6":
        m = _IG46_KEY_RE.match(key)
        if m:
            b, proj, kind = int(m.group(1)), m.group(2), m.group(3)
            if proj == "attention.to_out.0":
                proj = "attention.o"
            return b, proj, ("A" if kind in ("lora_down", "lora_A") else "B")
        return None
    m = _H3_KEY_RE.match(key)
    if m:
        b, proj, kind = int(m.group(1)), m.group(2), m.group(3)
        return b, proj, ("A" if kind in ("lora_down", "lora_A") else "B")
    return None


def load_factored_lora(
    path: str,
    family: str,
    min_block: int = 0,
    max_block: int = -1,
    max_rank: int = 0,
    proj_mode: str = "all",
) -> dict[str, Any]:
    """Load, filter, and optionally QR-SVD-truncate a Turbo LoRA into FP32 CPU factors."""
    real = os.path.realpath(path)
    st = os.stat(real)
    cache_key = (real, st.st_mtime_ns, st.st_size, family, int(min_block), int(max_block), int(max_rank), proj_mode)
    cached = _FACTOR_CACHE.get(cache_key)
    if cached is not None:
        _FACTOR_CACHE.move_to_end(cache_key)
        return cached

    allowed = _allowed_projs(family, proj_mode)
    grouped: dict[tuple[int, str], dict[str, str]] = {}
    aux_grouped: dict[str, dict[str, str]] = {}
    small_deltas: dict[str, torch.Tensor] = {}
    total_lora_keys = 0
    with safe_open(real, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        key_set = set(keys)
        for k in keys:
            if any(tok in k for tok in (".lora_down.", ".lora_up.", ".lora_A.", ".lora_B.")):
                total_lora_keys += 1
            parsed = _match_key(k, family)
            if parsed is not None:
                b, proj, slot = parsed
                entry = grouped.setdefault((b, proj), {})
                entry[slot] = k
                prefix = k.rsplit(".", 2)[0]
                if f"{prefix}.alpha" in key_set:
                    entry["alpha"] = f"{prefix}.alpha"
                continue
            if family == "Krea 2":
                am = _KREA2_AUX_RE.match(k)
                if am is not None:
                    mpath, kind = am.group(1), am.group(2)
                    slot = "A" if kind in ("lora_down", "lora_A") else "B"
                    entry = aux_grouped.setdefault(mpath, {})
                    entry[slot] = k
                    prefix = k.rsplit(".", 2)[0]
                    if f"{prefix}.alpha" in key_set:
                        entry["alpha"] = f"{prefix}.alpha"
                    continue
                dm_m = _KREA2_DIFF_RE.match(k)
                if dm_m is not None:
                    pname, dkind = dm_m.group(1), dm_m.group(2)
                    attr_path = f"{pname}.bias" if dkind == "diff_b" else pname
                    small_deltas[attr_path] = f.get_tensor(k).float().contiguous()

        factors: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        aux_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        ranks_before: list[int] = []
        ranks_after: list[int] = []
        matched_pairs = 0
        for (b, proj), spec in sorted(grouped.items()):
            if "A" not in spec or "B" not in spec:
                continue
            matched_pairs += 1
            if b < min_block:
                continue
            if max_block >= 0 and b > max_block:
                continue
            if proj not in allowed:
                continue
            A = f.get_tensor(spec["A"]).float()
            B = f.get_tensor(spec["B"]).float()
            rank = int(A.shape[0])
            ranks_before.append(rank)
            scale = float(f.get_tensor(spec["alpha"]).item()) / rank if "alpha" in spec else 1.0
            B_eff, A_eff = qr_truncate_factors(B, A, scale, max_rank)
            ranks_after.append(int(A_eff.shape[0]))
            factors[(b, proj)] = (B_eff, A_eff)

        for mpath, spec in sorted(aux_grouped.items()):
            if "A" not in spec or "B" not in spec:
                continue
            A = f.get_tensor(spec["A"]).float()
            B = f.get_tensor(spec["B"]).float()
            rank = int(A.shape[0])
            scale = float(f.get_tensor(spec["alpha"]).item()) / rank if "alpha" in spec else 1.0
            B_eff, A_eff = qr_truncate_factors(B, A, scale, max_rank)
            aux_factors[mpath] = (B_eff, A_eff)

    if matched_pairs == 0:
        raise ValueError(
            f"{os.path.basename(path)} has no {family} DiT LoRA layers (found {total_lora_keys} LoRA weight keys)"
        )
    if not factors:
        raise ValueError(
            f"All {matched_pairs} {family} LoRA layers in {os.path.basename(path)} were filtered out "
            f"(min_block={min_block}, max_block={max_block}, proj_mode={proj_mode})"
        )

    param_count = (
        sum(B.numel() + A.numel() for B, A in factors.values())
        + sum(B.numel() + A.numel() for B, A in aux_factors.values())
        + sum(t.numel() for t in small_deltas.values())
    )
    bundle = {
        "name": os.path.basename(path),
        "family": family,
        "factors": factors,
        "aux_factors": aux_factors,
        "small_deltas": small_deltas,
        "matched_pairs": matched_pairs,
        "active_pairs": len(factors),
        "min_rank_in": min(ranks_before),
        "max_rank_in": max(ranks_before),
        "max_rank_out": max(ranks_after),
        "param_count": param_count,
        "fp32_mb": param_count * 4 / (1024 * 1024),
        "bf16_mb": param_count * 2 / (1024 * 1024),
    }
    _FACTOR_CACHE[cache_key] = bundle
    while len(_FACTOR_CACHE) > _FACTOR_CACHE_MAX:
        _FACTOR_CACHE.popitem(last=False)
    return bundle


def _factor_delta(x_f: torch.Tensor, B: torch.Tensor, A: torch.Tensor, gain: float) -> torch.Tensor:
    return ((x_f @ A.T) @ B.T) * float(gain)


def _apply_smd_decomposition(
    x_vis: torch.Tensor,
    shift: torch.Tensor | None,
    s_shift: float,
    s_mean: float,
    s_dev: float,
    token_dim: int,
) -> torch.Tensor:
    """Decompose visual tokens into h = S[shift] + M[mean(h - shift)] + D[dev(h - shift)] in FP32."""
    if shift is None:
        mu = x_vis.mean(dim=token_dim, keepdim=True)
        dev = x_vis - mu
        return s_mean * mu + s_dev * dev
    centered = x_vis - shift
    mu = centered.mean(dim=token_dim, keepdim=True)
    dev = centered - mu
    return s_shift * shift + s_mean * mu + s_dev * dev


def resolve_step_index(transformer_options: dict, timestep: torch.Tensor) -> int:
    """Return 0-indexed denoising step from sampler sigmas (handles CFG double-calls cleanly)."""
    sigmas = transformer_options.get(SIGMAS_OPT_KEY)
    if sigmas is None:
        raw_s = transformer_options.get("sample_sigmas")
        if raw_s is not None:
            sigmas = raw_s.detach().cpu().float().tolist() if isinstance(raw_s, torch.Tensor) else [float(v) for v in raw_s]

    t_sig = transformer_options.get("sigmas")
    if t_sig is not None:
        cur = float(t_sig.flatten()[0])
    else:
        t0 = float(timestep.flatten()[0])
        cur = t0 / 1000.0 if t0 > 1.5 else t0

    if sigmas is not None and len(sigmas) >= 2:
        step_sigmas = sigmas[:-1]
        return min(range(len(step_sigmas)), key=lambda i: abs(step_sigmas[i] - cur))
    return 0 if cur >= 0.99 else 1


def _h3_video_mod_row(dm, timestep: torch.Tensor, transformer_options: dict) -> int:
    """Modulation row index for the target video stream in MiniMax H3 (video tag = 0)."""
    if getattr(dm, "audio_latents_dim", None) is None:
        return 0
    sigma_v = float((timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6))
    shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", getattr(dm, "sigma_shift_video", 12.0)))
    shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", getattr(dm, "sigma_shift_audio", 3.0)))
    if shift_v >= shift_a:
        return 0  # sigma_v >= sigma_a => t_v <= t_a => t_v is always sorted index 0
    base = sigma_v / (shift_v + sigma_v * (1.0 - shift_v))
    sigma_a = shift_a * base / (1.0 + (shift_a - 1.0) * base)
    return 0 if sigma_v >= sigma_a else 3  # 1 * 3 + SEG_TAG["video"](0)


class TurboUnclampSampler:
    """Sampler wrapper: records the active sigma schedule in this sampler call's transformer_options."""

    def __call__(self, executor, model, sigmas, extra_args, *args, **kwargs):
        sig_list = sigmas.detach().cpu().float().tolist()
        opts = extra_args["model_options"]
        t_opts = dict(opts.get("transformer_options", {}))
        t_opts[SIGMAS_OPT_KEY] = sig_list
        opts["transformer_options"] = t_opts
        return executor(model, sigmas, extra_args, *args, **kwargs)


class TurboUnclampForward:
    """Diffusion-model wrapper applying dynamic FP32 factored Turbo LoRA hooks + Step-1 AdaLN unclamp."""

    def __init__(
        self,
        family: str,
        primary: dict[str, Any],
        strength: float = 1.0,
        mean_clamp: float = 0.25,
        step1_scale: float = 1.0,
        gate_steps: int = 1,
        clamp_mode: str = "adaln_projs",
        s_shift: float = 1.0,
        s_dev: float = 1.0,
        s_other: float = 1.0,
        graft: dict[str, Any] | None = None,
        graft_strength: float = 1.0,
        graft_start_step: int = 3,
    ):
        self.family = family
        self.primary = primary
        self.strength = float(strength)
        self.mean_clamp = float(mean_clamp)
        self.step1_scale = float(step1_scale)
        self.gate_steps = int(gate_steps)
        self.clamp_mode = clamp_mode
        self.s_shift = float(s_shift)
        self.s_dev = float(s_dev)
        self.s_other = float(s_other)
        self.graft = graft
        self.graft_strength = float(graft_strength)
        self.graft_start_step = int(graft_start_step)  # 1-indexed (e.g. 3 = Steps 3+)
        self._dev_cache: dict[tuple[int, str], dict] = {}

    def to(self, device_or_dtype):
        # Release cached device copies if moved to CPU/offload
        if isinstance(device_or_dtype, torch.device) and device_or_dtype.type == "cpu":
            self._dev_cache.clear()
        return self

    def _factors_on(self, bundle: dict[str, Any], device: torch.device) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
        key = (id(bundle), str(device))
        cached = self._dev_cache.get(key)
        if cached is not None:
            return cached
        moved = {k: (B.to(device=device, dtype=torch.float32), A.to(device=device, dtype=torch.float32))
                 for k, (B, A) in bundle["factors"].items()}
        # Keep cache bounded
        if len(self._dev_cache) > 4:
            self._dev_cache.clear()
        self._dev_cache[key] = moved
        return moved

    def _is_identity_smd(self) -> bool:
        return (
            self.s_shift == 1.0
            and self.mean_clamp == 1.0
            and self.s_dev == 1.0
            and self.s_other == 1.0
        )

    def __call__(self, executor, x, timestep, context, *args, **kwargs):
        dm = executor.class_obj
        if self.family == "Krea 2" and len(args) >= 3:
            transformer_options = args[2] if args[2] is not None else {}
        elif self.family == "Ideogram 4.6" and len(args) >= 2:
            transformer_options = args[1] if args[1] is not None else {}
        elif args:
            transformer_options = args[0] if args[0] is not None else {}
        else:
            transformer_options = kwargs.get("transformer_options") or {}

        step_idx = resolve_step_index(transformer_options, timestep)
        use_graft = self.graft is not None and (step_idx + 1) >= self.graft_start_step
        bundle = self.graft if use_graft else self.primary
        base_strength = self.graft_strength if use_graft else self.strength
        gated = (not use_graft) and (step_idx < self.gate_steps)

        if (use_graft and bundle.get("native_base")) or base_strength == 0.0 or (gated and self.step1_scale == 0.0):
            return executor(x, timestep, context, *args, **kwargs)

        if self.family == "MOSS-Image":
            return self._run_moss(executor, dm, x, timestep, context, transformer_options, bundle, base_strength, gated, **kwargs)
        if self.family == "Krea 2":
            return self._run_krea2(executor, dm, x, timestep, context, args, bundle, base_strength, gated, **kwargs)
        if self.family == "Ideogram 4.6":
            return self._run_ig46(executor, dm, x, timestep, context, args, bundle, base_strength, gated, **kwargs)
        return self._run_h3(executor, dm, x, timestep, context, transformer_options, bundle, base_strength, gated, **kwargs)

    def _run_moss(self, executor, dm, x, timestep, context, transformer_options, bundle, base_strength, gated, **kwargs):
        device = x.device
        hw = int(x.shape[-2] * x.shape[-1])
        factors = self._factors_on(bundle, device)
        eff_gain = base_strength * (self.step1_scale if gated else 1.0)
        do_smd = gated and (not self._is_identity_smd())

        # Capture exact mod[0] (shift1) and mod[3] (shift2) directly from MOSSImage._forward's own
        # shared_block_modulation call (locked when video_head_modulation fires, so preprocess_refs
        # and ref_vec calls at t=0 cannot overwrite the target timestep's modulation).
        live_shifts: dict[str, Any] = {"last": None, "locked": None}

        handles = []
        forced_restore: list[tuple[torch.nn.Module, bool, Any]] = []
        try:
            if do_smd and hasattr(dm, "shared_block_modulation"):
                def _cap_sbm(_m, _inp, out):
                    mod = out.detach().float().unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
                    live_shifts["last"] = (mod[0], mod[3])
                handles.append(dm.shared_block_modulation.register_forward_hook(_cap_sbm))
                if hasattr(dm, "video_head_modulation"):
                    def _lock_vhm(_m, _inp, _out):
                        if live_shifts["last"] is not None:
                            live_shifts["locked"] = live_shifts["last"]
                    handles.append(dm.video_head_modulation.register_forward_hook(_lock_vhm))

            for b, blk in enumerate(dm.layers):
                fused_qkv = bool(getattr(blk, "fused_qkv", False)) or ("qkv" in blk.proj)
                if fused_qkv:
                    qkv_mod = blk.proj["qkv"]
                    fused_f = factors.get((b, "qkv"))
                    split_f = [(idx, factors[(b, nm)]) for idx, nm in enumerate(("q", "k", "v")) if (b, nm) in factors]
                    if fused_f is not None or split_f:
                        handles.append(
                            qkv_mod.register_forward_hook(
                                self._make_moss_qkv_hook(fused_f, split_f, hw, eff_gain, do_smd, live_shifts)
                            )
                        )
                    iter_projs = ("o", "ffn_up_gate", "ffn_down")
                else:
                    fused_f = factors.get((b, "qkv"))
                    if fused_f is not None:
                        B_all, A_all = fused_f
                        dim = B_all.shape[0] // 3
                        for idx, nm in enumerate(("q", "k", "v")):
                            if nm in blk.proj and (b, nm) not in factors:
                                handles.append(
                                    blk.proj[nm].register_forward_hook(
                                        self._make_moss_linear_hook(
                                            B_all[idx * dim:(idx + 1) * dim], A_all, nm, hw, eff_gain, do_smd, live_shifts
                                        )
                                    )
                                )
                    iter_projs = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")

                for nm in iter_projs:
                    pair = factors.get((b, nm))
                    if pair is None or nm not in blk.proj:
                        continue
                    mod_lin = blk.proj[nm]
                    if nm == "ffn_down":
                        had = hasattr(mod_lin, "comfy_force_forward")
                        prev = getattr(mod_lin, "comfy_force_forward", None)
                        mod_lin.comfy_force_forward = True
                        forced_restore.append((mod_lin, had, prev))
                    handles.append(
                        mod_lin.register_forward_hook(
                            self._make_moss_linear_hook(pair[0], pair[1], nm, hw, eff_gain, do_smd, live_shifts)
                        )
                    )
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            for h in handles:
                h.remove()
            for mod_lin, had, prev in forced_restore:
                if had:
                    mod_lin.comfy_force_forward = prev
                elif hasattr(mod_lin, "comfy_force_forward"):
                    delattr(mod_lin, "comfy_force_forward")

    def _get_moss_shift(self, live_shifts: dict[str, Any], slot: int | None):
        if slot is None:
            return None
        pair = live_shifts["locked"] or live_shifts["last"]
        if pair is None:
            return None
        return pair[0] if slot == 0 else pair[1]

    def _make_moss_linear_hook(self, B, A, proj_name, hw, eff_gain, do_smd, live_shifts):
        slot = MOSS_ADALN_SLOT.get(proj_name)
        apply_smd = do_smd and (slot is not None or self.clamp_mode == "all_projs")
        s_shift, s_mean, s_dev, s_other = self.s_shift, self.mean_clamp, self.s_dev, self.s_other

        def hook(_mod, inp, out):
            x_in = inp[0].float()
            if not apply_smd:
                delta = _factor_delta(x_in, B, A, eff_gain)
            else:
                if x_in.shape[1] >= hw:
                    shift = self._get_moss_shift(live_shifts, slot)
                    h_img = _apply_smd_decomposition(x_in[:, :hw, :], shift, s_shift, s_mean, s_dev, token_dim=1)
                    d_img = _factor_delta(h_img, B, A, eff_gain)
                    if x_in.shape[1] > hw:
                        d_rest = _factor_delta(x_in[:, hw:, :], B, A, eff_gain * s_other)
                        delta = torch.cat((d_img, d_rest), dim=1)
                    else:
                        delta = d_img
                else:
                    delta = _factor_delta(x_in, B, A, eff_gain * s_other)
            return out + delta.to(dtype=out.dtype)

        return hook

    def _make_moss_qkv_hook(self, fused_f, split_f, hw, eff_gain, do_smd, live_shifts):
        s_shift, s_mean, s_dev, s_other = self.s_shift, self.mean_clamp, self.s_dev, self.s_other

        def hook(_mod, inp, out):
            x_in = inp[0].float()
            if do_smd and x_in.shape[1] >= hw:
                shift = self._get_moss_shift(live_shifts, 0)
                h_img = _apply_smd_decomposition(x_in[:, :hw, :], shift, s_shift, s_mean, s_dev, token_dim=1)
                x_eff = torch.cat((h_img, x_in[:, hw:, :] * s_other), dim=1) if x_in.shape[1] > hw else h_img
            elif do_smd:
                x_eff = x_in * s_other
            else:
                x_eff = x_in

            res = out
            if fused_f is not None:
                res = res + _factor_delta(x_eff, fused_f[0], fused_f[1], eff_gain).to(dtype=out.dtype)
            if split_f:
                if res is out:
                    res = out.clone()
                dim = res.shape[-1] // 3
                for idx, (B, A) in split_f:
                    d = _factor_delta(x_eff, B, A, eff_gain).to(dtype=out.dtype)
                    res[..., idx * dim:(idx + 1) * dim] = res[..., idx * dim:(idx + 1) * dim] + d
            return res

        return hook

    def _run_h3(self, executor, dm, x, timestep, context, transformer_options, bundle, base_strength, gated, **kwargs):
        vid_x = x[0] if isinstance(x, (list, tuple)) else x
        device = vid_x.device
        factors = self._factors_on(bundle, device)
        eff_gain = base_strength * (self.step1_scale if gated else 1.0)
        do_smd = gated and (not self._is_identity_smd())
        vid_mod_row = _h3_video_mod_row(dm, timestep, transformer_options) if do_smd else 0

        # Shared mutable state populated per-block by adaln_proj hook
        live_shifts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []
        forced_restore: list[tuple[torch.nn.Module, bool, Any]] = []
        try:
            for b, blk in enumerate(dm.blocks):
                block_has_any = any((b, p) in factors for p in H3_PROJS)
                if not block_has_any:
                    continue
                if do_smd and hasattr(blk, "adaln_proj"):
                    def _make_adaln_hook(bi: int):
                        def _cap(_m, _inp, out):
                            # out is (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
                            row = min(vid_mod_row, out[0].shape[0] - 1)
                            live_shifts[bi] = (out[0][row].detach().float().unsqueeze(0),
                                               out[3][row].detach().float().unsqueeze(0))
                        return _cap
                    handles.append(blk.adaln_proj.register_forward_hook(_make_adaln_hook(b)))

                for proj in H3_PROJS:
                    pair = factors.get((b, proj))
                    if pair is None:
                        continue
                    mod_lin = blk.get_submodule(proj)
                    if proj == "mlp.fc2":
                        had = hasattr(mod_lin, "comfy_force_forward")
                        prev = getattr(mod_lin, "comfy_force_forward", None)
                        mod_lin.comfy_force_forward = True
                        forced_restore.append((mod_lin, had, prev))
                    handles.append(
                        mod_lin.register_forward_hook(
                            self._make_h3_linear_hook(b, pair[0], pair[1], proj, eff_gain, do_smd, live_shifts, transformer_options)
                        )
                    )
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            for h in handles:
                h.remove()
            for mod_lin, had, prev in forced_restore:
                if had:
                    mod_lin.comfy_force_forward = prev
                elif hasattr(mod_lin, "comfy_force_forward"):
                    delattr(mod_lin, "comfy_force_forward")

    def _make_h3_linear_hook(self, b, B, A, proj_name, eff_gain, do_smd, live_shifts, transformer_options):
        slot = H3_ADALN_SLOT.get(proj_name)
        apply_smd = do_smd and (slot is not None or self.clamp_mode == "all_projs")
        s_shift, s_mean, s_dev, s_other = self.s_shift, self.mean_clamp, self.s_dev, self.s_other

        def hook(_mod, inp, out):
            x_in = inp[0].float()  # H3 packed sequence: [S, D]
            if not apply_smd:
                return out + _factor_delta(x_in, B, A, eff_gain).to(dtype=out.dtype)

            layout = transformer_options.get("minimax_h3_layout")
            va, vb = (0, x_in.shape[0])
            if layout is not None:
                seg = next((s for s in layout.segments if s[2] == "video"), None)
                if seg is not None:
                    va, vb = int(seg[0]), int(seg[1])

            sh_pair = live_shifts.get(b)
            shift = None
            if sh_pair is not None and slot is not None:
                shift = sh_pair[0] if slot == 0 else sh_pair[1]  # [1, D]

            # Build per-segment effective input
            x_vid = _apply_smd_decomposition(x_in[va:vb], shift, s_shift, s_mean, s_dev, token_dim=0)
            if va == 0 and vb == x_in.shape[0]:
                delta = _factor_delta(x_vid, B, A, eff_gain)
            else:
                parts = []
                if va > 0:
                    parts.append(_factor_delta(x_in[:va], B, A, eff_gain * s_other))
                parts.append(_factor_delta(x_vid, B, A, eff_gain))
                if vb < x_in.shape[0]:
                    parts.append(_factor_delta(x_in[vb:], B, A, eff_gain * s_other))
                delta = torch.cat(parts, dim=0)
            return out + delta.to(dtype=out.dtype)

        return hook

    def _aux_on(self, bundle: dict[str, Any], device: torch.device):
        key = ("aux", id(bundle), str(device))
        cached = self._dev_cache.get(key)
        if cached is not None:
            return cached
        aux = {k: (B.to(device=device, dtype=torch.float32), A.to(device=device, dtype=torch.float32))
               for k, (B, A) in bundle.get("aux_factors", {}).items()}
        small = {k: t.to(device=device, dtype=torch.float32) for k, t in bundle.get("small_deltas", {}).items()}
        self._dev_cache[key] = (aux, small)
        return aux, small

    def _run_krea2(self, executor, dm, x, timestep, context, extra_pos_args, bundle, base_strength, gated, **kwargs):
        device = x.device
        factors = self._factors_on(bundle, device)
        aux_factors, small_deltas = self._aux_on(bundle, device)
        eff_gain = base_strength * (self.step1_scale if gated else 1.0)
        do_smd = gated and (not self._is_identity_smd())
        txtlen = int(context.shape[1])

        live_shifts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []
        forced_restore: list[tuple[torch.nn.Module, bool, Any]] = []
        param_restore: list[tuple[torch.Tensor, torch.Tensor]] = []
        prev_graphs = getattr(dm, "diffusion_graphs", False)
        if hasattr(dm, "diffusion_graphs"):
            dm.diffusion_graphs = False
        try:
            for pname, delta in small_deltas.items():
                parts = pname.split(".")
                mod: Any = dm
                ok = True
                for seg in parts[:-1]:
                    if hasattr(mod, seg):
                        mod = getattr(mod, seg)
                    elif seg.isdigit():
                        mod = mod[int(seg)]
                    else:
                        ok = False
                        break
                if not ok:
                    continue
                param = getattr(mod, parts[-1], None)
                if isinstance(param, torch.Tensor) and param.shape == delta.shape:
                    orig = param.data
                    param.data = (orig.float() + delta.to(device=orig.device, dtype=torch.float32) * float(eff_gain)).to(dtype=orig.dtype)
                    param_restore.append((param, orig))

            for mpath, (B, A) in aux_factors.items():
                try:
                    mod_lin = dm.get_submodule(mpath)
                except AttributeError:
                    continue
                had = hasattr(mod_lin, "comfy_force_forward")
                prev = getattr(mod_lin, "comfy_force_forward", None)
                mod_lin.comfy_force_forward = True
                forced_restore.append((mod_lin, had, prev))

                def _mk_aux(Bt, At):
                    def _hk(_m, inp, out):
                        return out + _factor_delta(inp[0].float(), Bt, At, eff_gain).to(dtype=out.dtype)
                    return _hk
                handles.append(mod_lin.register_forward_hook(_mk_aux(B, A)))

            for b, blk in enumerate(dm.blocks):
                block_has_any = any((b, p) in factors for p in KREA2_PROJS)
                if not block_has_any:
                    continue
                if do_smd and hasattr(blk, "mod"):
                    def _make_mod_hook(bi: int):
                        def _cap(_m, _inp, out):
                            # Krea 2 mod(vec) -> (prescale, preshift, pregate, postscale, postshift, postgate)
                            live_shifts[bi] = (out[1].detach().float(), out[4].detach().float())
                        return _cap
                    handles.append(blk.mod.register_forward_hook(_make_mod_hook(b)))

                for proj in KREA2_PROJS:
                    pair = factors.get((b, proj))
                    if pair is None:
                        continue
                    try:
                        mod_lin = blk.get_submodule(proj)
                    except AttributeError:
                        continue
                    had = hasattr(mod_lin, "comfy_force_forward")
                    prev = getattr(mod_lin, "comfy_force_forward", None)
                    mod_lin.comfy_force_forward = True
                    forced_restore.append((mod_lin, had, prev))
                    handles.append(
                        mod_lin.register_forward_hook(
                            self._make_krea2_linear_hook(b, pair[0], pair[1], proj, txtlen, eff_gain, do_smd, live_shifts)
                        )
                    )
            return executor(x, timestep, context, *extra_pos_args, **kwargs)
        finally:
            if hasattr(dm, "diffusion_graphs"):
                dm.diffusion_graphs = prev_graphs
            for h in handles:
                h.remove()
            for mod_lin, had, prev in forced_restore:
                if had:
                    mod_lin.comfy_force_forward = prev
                elif hasattr(mod_lin, "comfy_force_forward"):
                    delattr(mod_lin, "comfy_force_forward")
            for param, orig in param_restore:
                param.data = orig

    def _make_krea2_linear_hook(self, b, B, A, proj_name, txtlen, eff_gain, do_smd, live_shifts):
        slot = KREA2_ADALN_SLOT.get(proj_name)
        apply_smd = do_smd and (slot is not None or self.clamp_mode == "all_projs")
        s_shift, s_mean, s_dev, s_other = self.s_shift, self.mean_clamp, self.s_dev, self.s_other

        def hook(_mod, inp, out):
            x_in = inp[0].float()  # [B, txtlen + img_tokens, D]
            if not apply_smd or x_in.shape[1] <= txtlen:
                return out + _factor_delta(x_in, B, A, eff_gain).to(dtype=out.dtype)
            sh_pair = live_shifts.get(b)
            shift = None
            if sh_pair is not None and slot is not None:
                shift = sh_pair[0] if slot == 1 else sh_pair[1]
            h_img = _apply_smd_decomposition(x_in[:, txtlen:, :], shift, s_shift, s_mean, s_dev, token_dim=1)
            d_img = _factor_delta(h_img, B, A, eff_gain)
            if txtlen > 0:
                d_txt = _factor_delta(x_in[:, :txtlen, :], B, A, eff_gain * s_other)
                delta = torch.cat((d_txt, d_img), dim=1)
            else:
                delta = d_img
            return out + delta.to(dtype=out.dtype)

        return hook

    def _run_ig46(self, executor, dm, x, timestep, context, extra_pos_args, bundle, base_strength, gated, **kwargs):
        device = x.device
        hw = int(x.shape[-2] * x.shape[-1])
        factors = self._factors_on(bundle, device)
        eff_gain = base_strength * (self.step1_scale if gated else 1.0)
        do_smd = gated and (not self._is_identity_smd())

        handles = []
        forced_restore: list[tuple[torch.nn.Module, bool, Any]] = []
        try:
            for b, blk in enumerate(dm.layers):
                fused_qkv = factors.get((b, "attention.qkv"))
                split_qkv = [
                    (idx, factors[(b, nm)])
                    for idx, nm in enumerate(("attention.to_q", "attention.to_k", "attention.to_v"))
                    if (b, nm) in factors
                ]
                if (fused_qkv is not None or split_qkv) and hasattr(blk, "attention") and hasattr(blk.attention, "qkv"):
                    qkv_mod = blk.attention.qkv
                    had = hasattr(qkv_mod, "comfy_force_forward")
                    prev = getattr(qkv_mod, "comfy_force_forward", None)
                    qkv_mod.comfy_force_forward = True
                    forced_restore.append((qkv_mod, had, prev))
                    handles.append(
                        qkv_mod.register_forward_hook(
                            self._make_ig46_qkv_hook(fused_qkv, split_qkv, hw, eff_gain, do_smd)
                        )
                    )

                for proj in ("adaln_modulation", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"):
                    pair = factors.get((b, proj))
                    if pair is None:
                        continue
                    try:
                        mod_lin = blk.get_submodule(proj)
                    except AttributeError:
                        continue
                    had = hasattr(mod_lin, "comfy_force_forward")
                    prev = getattr(mod_lin, "comfy_force_forward", None)
                    mod_lin.comfy_force_forward = True
                    forced_restore.append((mod_lin, had, prev))
                    handles.append(
                        mod_lin.register_forward_hook(
                            self._make_ig46_linear_hook(pair[0], pair[1], proj, hw, eff_gain, do_smd)
                        )
                    )
            return executor(x, timestep, context, *extra_pos_args, **kwargs)
        finally:
            for h in handles:
                h.remove()
            for mod_lin, had, prev in forced_restore:
                if had:
                    mod_lin.comfy_force_forward = prev
                elif hasattr(mod_lin, "comfy_force_forward"):
                    delattr(mod_lin, "comfy_force_forward")

    def _make_ig46_linear_hook(self, B, A, proj_name, hw, eff_gain, do_smd):
        apply_smd = do_smd and (proj_name in IG46_ADALN_PROJS or self.clamp_mode == "all_projs")
        s_shift, s_mean, s_dev, s_other = self.s_shift, self.mean_clamp, self.s_dev, self.s_other

        def hook(_mod, inp, out):
            x_in = inp[0].float()  # [B, L_cond + hw, D] (or [B, 1, adaln_dim] for adaln_modulation)
            if not apply_smd or x_in.ndim < 3 or x_in.shape[1] < hw:
                return out + _factor_delta(x_in, B, A, eff_gain).to(dtype=out.dtype)
            # Ideogram 4.6 has zero AdaLN shift (shift=None); image tokens occupy the trailing `hw` slice
            h_img = _apply_smd_decomposition(x_in[:, -hw:, :], None, s_shift, s_mean, s_dev, token_dim=1)
            d_img = _factor_delta(h_img, B, A, eff_gain)
            if x_in.shape[1] > hw:
                d_pre = _factor_delta(x_in[:, :-hw, :], B, A, eff_gain * s_other)
                delta = torch.cat((d_pre, d_img), dim=1)
            else:
                delta = d_img
            return out + delta.to(dtype=out.dtype)

        return hook

    def _make_ig46_qkv_hook(self, fused_f, split_f, hw, eff_gain, do_smd):
        s_shift, s_mean, s_dev, s_other = self.s_shift, self.mean_clamp, self.s_dev, self.s_other

        def hook(_mod, inp, out):
            x_in = inp[0].float()
            if do_smd and x_in.ndim >= 3 and x_in.shape[1] >= hw:
                h_img = _apply_smd_decomposition(x_in[:, -hw:, :], None, s_shift, s_mean, s_dev, token_dim=1)
                x_eff = torch.cat((x_in[:, :-hw, :] * s_other, h_img), dim=1) if x_in.shape[1] > hw else h_img
            elif do_smd:
                x_eff = x_in * s_other
            else:
                x_eff = x_in

            res = out
            if fused_f is not None:
                res = res + _factor_delta(x_eff, fused_f[0], fused_f[1], eff_gain).to(dtype=out.dtype)
            if split_f:
                if res is out:
                    res = out.clone()
                dim = res.shape[-1] // 3
                for idx, (B_s, A_s) in split_f:
                    d_s = _factor_delta(x_eff, B_s, A_s, eff_gain).to(dtype=res.dtype)
                    res[..., idx * dim:(idx + 1) * dim] = res[..., idx * dim:(idx + 1) * dim] + d_s
            return res

        return hook


def apply_turbo_unclamp(
    model,
    lora_path: str,
    strength: float = 1.0,
    mean_clamp: float = 0.25,
    min_block: int = 0,
    max_block: int = -1,
    max_rank: int = 0,
    proj_mode: str = "all",
    step1_scale: float = 1.0,
    gate_steps: int = 1,
    clamp_mode: str = "adaln_projs",
    s_shift: float = 1.0,
    s_dev: float = 1.0,
    s_other: float = 1.0,
    graft_lora_path: str | None = None,
    graft_strength: float = 1.0,
    graft_start_step: int = 3,
    graft_max_rank: int = 4,
    graft_min_block: int = 0,
) -> tuple[Any, str]:
    """Clone model, attach dynamic FP32 Turbo LoRA + Step-1 AdaLN Mean Clamp, and return (model, report)."""
    family = detect_family(model)
    if family not in TURBO_UNCLAMP_FAMILIES:
        raise ValueError(
            f"Turbo Unclamp weight-clamping supports {', '.join(TURBO_UNCLAMP_FAMILIES)}, got {family} "
            "(use MAIDialBasinRack for Step-1 residual basin steering on this architecture)"
        )
    primary = load_factored_lora(
        lora_path, family, min_block=min_block, max_block=max_block, max_rank=max_rank, proj_mode=proj_mode
    )
    graft = None
    if graft_lora_path == NATIVE_BASE_GRAFT:
        graft = {"name": NATIVE_BASE_GRAFT, "native_base": True}
    elif graft_lora_path:
        graft = load_factored_lora(
            graft_lora_path, family, min_block=graft_min_block, max_block=-1, max_rank=graft_max_rank, proj_mode="all"
        )

    m = model.clone()
    fwd = TurboUnclampForward(
        family=family,
        primary=primary,
        strength=strength,
        mean_clamp=mean_clamp,
        step1_scale=step1_scale,
        gate_steps=gate_steps,
        clamp_mode=clamp_mode,
        s_shift=s_shift,
        s_dev=s_dev,
        s_other=s_other,
        graft=graft,
        graft_strength=graft_strength,
        graft_start_step=graft_start_step,
    )
    m.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, SAMPLER_WRAPPER_KEY, TurboUnclampSampler())
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, FWD_WRAPPER_KEY, fwd)

    lines = [
        f"Turbo Unclamp ({family}): {primary['name']}",
        f"  active layers: {primary['active_pairs']}/{primary['matched_pairs']} "
        f"(blocks {min_block}..{'end' if max_block < 0 else max_block}, proj={proj_mode}, "
        f"rank {primary['max_rank_in']}->{primary['max_rank_out']})",
        f"  effective factor size: {primary['fp32_mb']:.2f} MB fp32 ({primary['bf16_mb']:.2f} MB bf16)",
        f"  strength={strength:g}, Step 1..{gate_steps}: mean_clamp={mean_clamp:g} "
        f"(S={s_shift:g}, M={mean_clamp:g}, D={s_dev:g}, other={s_other:g}, step1_scale={step1_scale:g}, mode={clamp_mode})",
    ]
    if graft is not None:
        if graft.get("native_base"):
            lines.append(f"  quality graft (Step {graft_start_step}+): native base (0 LoRA — drop Turbo after Step {graft_start_step - 1})")
        else:
            lines.append(
                f"  quality graft (Step {graft_start_step}+): {graft['name']} "
                f"(strength={graft_strength:g}, rank {graft['max_rank_in']}->{graft['max_rank_out']}, "
                f"{graft['active_pairs']} layers, {graft['fp32_mb']:.2f} MB fp32)"
            )
    return m, "\n".join(lines)


def resolve_lora_path(lora_name: str) -> str:
    if os.path.isfile(lora_name):
        return lora_name
    return folder_paths.get_full_path_or_raise("loras", lora_name)
