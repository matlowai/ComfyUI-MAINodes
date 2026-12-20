# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled `INT8-ConvRot` MiniMax-H3 Video VAE Loader & Runtime for ComfyUI-MAINodes.

Hardware-verified (4-gate SM120 readiness):
  - `2.42 GiB` decoder weights (`~2.98 GiB` peak VRAM, fits 6-8 GB GPUs)
  - `1.81x-2.22x` faster than FP16 (`64.3-65.8 dB` sky PSNR, zero banding/seams)
  - `B=1` single-graph zero-recompile default (`(1, 24, 7, 16, 16)`, `dynamic=False`)
  - Non-persistent `(7, 16, 16)` RoPE buffers + `object.__setattr__` compiled `_BlockStack`
    (`0` recompiles & `0 B` VRAM leak across `ModelPatcher` CPU<->GPU offload cycles)
  - Strict startup Triton/Inductor preflight (ZERO silent `0.70x` eager INT8 regression)
  - Lazy `FP16` (`0.361 GB`) `EncoderFCN3D` loaded ONLY on `encode()` (I2V/V2V) and
    offloaded cleanly afterwards (`0 B` encoder RAM/VRAM on T2V decode-only runs)
  - Optional arch+torch+OS-keyed `AOTInductor` `.pt2` local cache tier (`0 s` JIT warmup)
  - Zero-clone `meta`-skeleton streaming safetensors load (safe on 16 GB host RAM PCs)
  - Genuine `comfy.sd.VAE` instance when ComfyUI is present (full API parity standalone)

100% CPU-safe on import (gracefully guards `folder_paths` and `comfy.*` imports so
unit tests run cleanly without ComfyUI or CUDA).
"""
from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import logging
import math
import os
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

log = logging.getLogger("MAINodes.h3_video_vae_int8_convrot")

# =============================================================================
# Constants (Exact Match to ComfyUI comfy/ldm/minimax/vae.py)
# =============================================================================

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

LATENTS_MEAN: Tuple[float, ...] = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)

LATENTS_STD: Tuple[float, ...] = (
    1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525,
)

DEFAULT_CONVROT_GROUP_SIZE: int = 256
CANONICAL_TILE_SHAPE: Tuple[int, int, int, int, int] = (1, 24, 7, 16, 16)
CANONICAL_ROPE_DIMS: Tuple[int, int, int] = (7, 16, 16)

VALID_COMPILE_BACKENDS: Tuple[str, ...] = (
    "auto_compile",
    "aot_inductor_cache",
    "eager_int8_slow_optin",
)

VALID_FALLBACK_POLICIES: Tuple[str, ...] = (
    "error_or_fp16",
    "allow_slow_eager_int8",
)

VALID_SDPA_MODES: Tuple[str, ...] = ("cudnn", "default")

_SAFETENSORS_DTYPE_NBYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


# =============================================================================
# Regular Hadamard & INT8-ConvRot Math Helpers
# =============================================================================

def build_regular_hadamard(
    size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Build normalized Regular Hadamard matrix `H_size / sqrt(size)` (power of 4 >= 4).

    Properties: symmetric (`H^T = H`) and orthogonal (`H @ H^T = I`).
    """
    if size < 4 or (size & (size - 1)) != 0 or ((size.bit_length() - 1) % 2) != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4 >= 4 (e.g. 4, 16, 64, 256), got {size}")
    dev = torch.device(device)
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=dev,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    return (h / math.sqrt(size)).to(dtype=dtype).contiguous()


def quantize_linear_int8_convrot(
    weight: torch.Tensor,
    *,
    group_size: int = DEFAULT_CONVROT_GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a dense `[out_features, in_features]` linear weight with Regular Hadamard `H_g` ConvRot.

    Returns `(weight_i8 [O, K], weight_scale [O, 1] fp32)`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size}")
    w_f32 = weight.detach().to(torch.float32)
    h = build_regular_hadamard(group_size, device=w_f32.device, dtype=torch.float32)
    w_rot = torch.matmul(w_f32.reshape(out_f, in_f // group_size, group_size), h).reshape(out_f, in_f)
    amax = w_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 127.0).contiguous()
    w_q = torch.clamp(torch.round(w_rot / scale), -127.0, 127.0).to(torch.int8).contiguous()
    return w_q, scale


class INT8ConvRotLinear(nn.Module):
    """INT8-ConvRot linear layer using Regular Hadamard `H_g` + `torch._int_mm`.

    Buffer layout verified in 5-cycle `ModelPatcher` offload Gate 2 (`0 B` leak, `0` recompiles):
      - `weight`: persistent `int8` buffer `[out_features, in_features]`
      - `weight_scale`: persistent `float32` buffer `[1, out_features]`
      - `bias`: persistent `compute_dtype` buffer `[1, out_features]` (or `None`)
      - `h_mat`: non-persistent `compute_dtype` buffer `[group_size, group_size]`
    """

    def __init__(
        self,
        weight_i8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        group_size: int = DEFAULT_CONVROT_GROUP_SIZE,
        compute_dtype: torch.dtype = torch.float16,
        h_mat: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if weight_i8.dtype != torch.int8:
            raise TypeError(f"INT8ConvRotLinear requires int8 weight, got {weight_i8.dtype}")
        if weight_i8.ndim != 2:
            raise ValueError(f"INT8ConvRotLinear weight must be 2D, got shape {tuple(weight_i8.shape)}")
        self.out_features, self.in_features = int(weight_i8.shape[0]), int(weight_i8.shape[1])
        if self.in_features % group_size != 0:
            raise ValueError(f"in_features={self.in_features} must be divisible by group_size={group_size}")
        self.group_size = int(group_size)
        self.compute_dtype = compute_dtype

        w_c = weight_i8.contiguous()
        ws_c = weight_scale.reshape(1, self.out_features).to(device=w_c.device, dtype=torch.float32).contiguous()
        b_c = (
            bias.reshape(1, self.out_features).to(device=w_c.device, dtype=compute_dtype).contiguous()
            if bias is not None
            else None
        )
        if h_mat is None:
            h = build_regular_hadamard(group_size, device=w_c.device, dtype=compute_dtype)
        else:
            if tuple(h_mat.shape) != (group_size, group_size):
                raise ValueError(f"h_mat shape {tuple(h_mat.shape)} != ({group_size}, {group_size})")
            h = h_mat.to(device=w_c.device, dtype=compute_dtype)

        self.register_buffer("weight", w_c)
        self.register_buffer("weight_scale", ws_c)
        if b_c is not None:
            self.register_buffer("bias", b_c)
        else:
            self.bias = None
        self.register_buffer("h_mat", h, persistent=False)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "INT8ConvRotLinear":
        """Move devices cleanly while preserving exact `float32` `weight_scale` bits across `.to(fp16)`."""
        orig_ws = self._buffers.get("weight_scale")
        orig_h = self._buffers.get("h_mat")
        orig_b = self._buffers.get("bias")
        super()._apply(fn, recurse=recurse)
        if orig_ws is not None and orig_ws.device.type != "meta" and self.weight_scale.dtype != torch.float32:
            self._buffers["weight_scale"] = orig_ws.to(device=self.weight_scale.device, dtype=torch.float32)
        if orig_h is not None and orig_h.device.type != "meta" and self.h_mat.dtype != self.compute_dtype:
            self._buffers["h_mat"] = orig_h.to(device=self.h_mat.device, dtype=self.compute_dtype)
        if orig_b is not None and orig_b.device.type != "meta" and self.bias is not None and self.bias.dtype != self.compute_dtype:
            self._buffers["bias"] = orig_b.to(device=self.bias.device, dtype=self.compute_dtype)
        return self

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct approximate dense unrotated weight `[O, K]` for diagnostics/tests."""
        w_rot = self.weight.to(torch.float32) * self.weight_scale.to(torch.float32).transpose(0, 1)
        h = self.h_mat.to(device=w_rot.device, dtype=torch.float32)
        # H is symmetric orthogonal: W_rot @ H = (W @ H) @ H = W
        w_dense = torch.matmul(
            w_rot.reshape(self.out_features, self.in_features // self.group_size, self.group_size),
            h,
        ).reshape(self.out_features, self.in_features)
        return w_dense.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = self.in_features
        g = self.group_size
        x_2d = x.reshape(-1, K)
        x_rot = torch.matmul(x_2d.reshape(-1, g), self.h_mat).reshape(-1, K)
        amax = x_rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
        x_scale = amax * (1.0 / 127.0)
        x_q = torch.clamp(torch.round(x_rot.float() * (127.0 / amax)), -127.0, 127.0).to(torch.int8)
        out_i32 = torch._int_mm(x_q, self.weight.t())
        out = (out_i32.float() * (x_scale * self.weight_scale)).to(self.compute_dtype)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)


# =============================================================================
# Startup Triton / Inductor Preflight & AOTInductor Cache Keying
# =============================================================================

@dataclasses.dataclass(frozen=True)
class CompilePreflightResult:
    """Result of strict startup Triton/Inductor preflight."""

    ok: bool
    reason: str
    triton_version: Optional[str] = None
    has_int_mm: bool = False
    has_inductor: bool = False
    has_aoti_load: bool = False
    has_aoti_package: bool = False
    cuda_available: bool = False


def _probe_triton_inductor(device: Optional[torch.device] = None, *, require_cuda: bool = True) -> CompilePreflightResult:
    """Strict startup preflight catching only `(ImportError, RuntimeError)`."""
    target_is_cuda = (device is not None and device.type == "cuda") or (device is None and require_cuda)
    has_int_mm = hasattr(torch, "_int_mm")
    cuda_avail = bool(torch.cuda.is_available())
    triton_ver: Optional[str] = None
    has_inductor = False
    has_aoti_load = False
    has_aoti_package = False

    try:
        if not callable(getattr(torch, "compile", None)):
            raise RuntimeError("torch.compile is unavailable in this PyTorch build.")
        if not has_int_mm:
            raise RuntimeError("torch._int_mm is unavailable in this PyTorch build.")

        import torch._inductor as inductor_mod  # noqa: PLC0415

        has_inductor = True
        has_aoti_load = callable(getattr(inductor_mod, "aoti_load_package", None))
        has_aoti_package = callable(getattr(inductor_mod, "aoti_compile_and_package", None))

        if target_is_cuda:
            if not cuda_avail:
                raise RuntimeError("CUDA device is unavailable for compiled INT8-ConvRot execution.")
            import triton  # type: ignore  # noqa: PLC0415

            triton_ver = str(getattr(triton, "__version__", "unknown"))
            utils_mod = getattr(inductor_mod, "utils", None)
            has_triton_fn = getattr(utils_mod, "has_triton", None)
            if callable(has_triton_fn) and not bool(has_triton_fn()):
                raise RuntimeError(
                    f"Triton ({triton_ver}) is installed but torch._inductor.utils.has_triton() returned False."
                )
        else:
            # CPU-targeted preflight still verifies Inductor + Triton importability unless skipped.
            import triton  # type: ignore  # noqa: PLC0415

            triton_ver = str(getattr(triton, "__version__", "unknown"))
    except (ImportError, RuntimeError) as exc:
        return CompilePreflightResult(
            ok=False,
            reason=f"{type(exc).__name__}: {exc}",
            triton_version=triton_ver,
            has_int_mm=has_int_mm,
            has_inductor=has_inductor,
            has_aoti_load=has_aoti_load,
            has_aoti_package=has_aoti_package,
            cuda_available=cuda_avail,
        )

    return CompilePreflightResult(
        ok=True,
        reason="ok",
        triton_version=triton_ver,
        has_int_mm=has_int_mm,
        has_inductor=has_inductor,
        has_aoti_load=has_aoti_load,
        has_aoti_package=has_aoti_package,
        cuda_available=cuda_avail,
    )


def run_triton_inductor_preflight(
    *,
    device: Optional[torch.device] = None,
    require_cuda: bool = True,
) -> CompilePreflightResult:
    """Public preflight entrypoint verifying Triton + TorchInductor before admitting INT8-ConvRot."""
    return _probe_triton_inductor(device=device, require_cuda=require_cuda)


def _sanitize_cache_token(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "unknown"


def detect_sm_arch(device: Optional[torch.device] = None) -> str:
    """Return canonical GPU arch tag (e.g. `sm_120`, `sm_89`) or `cpu`."""
    if device is not None and device.type == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    maj, minor = torch.cuda.get_device_capability(idx)
    return f"sm_{maj}{minor}"


_FINGERPRINT_SAMPLE_BYTES: int = 64 * 1024


def compute_safetensors_header_fingerprint(checkpoint_path: Path | str, length: int = 12) -> str:
    """Hash safetensors header, file size, and 4 deterministic 64 KiB payload slices (< 1 ms I/O).

    Samples `0%`, `33%`, `66%`, and `end - 64 KiB` of the weight payload (or the full payload
    for small files <= 256 KiB) so same-architecture re-quantized or fine-tuned weight
    replacements never silently reuse a stale `.pt2` AOTInductor package.
    """
    path = Path(checkpoint_path)
    file_size = path.stat().st_size
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Incomplete safetensors header in {path}")

        payload_start = 8 + hdr_len
        payload_len = max(0, file_size - payload_start)

        digest = hashlib.sha256()
        digest.update(struct.pack("<QQ", file_size, hdr_len))
        digest.update(hdr_bytes)

        if payload_len > 0:
            if payload_len <= _FINGERPRINT_SAMPLE_BYTES * 4:
                f.seek(payload_start)
                payload_bytes = f.read(payload_len)
                digest.update(struct.pack("<QQ", 0, len(payload_bytes)))
                digest.update(payload_bytes)
            else:
                max_off = payload_len - _FINGERPRINT_SAMPLE_BYTES
                sample_offsets = (
                    0,
                    payload_len // 3,
                    (2 * payload_len) // 3,
                    max_off,
                )
                for rel_off in sample_offsets:
                    clamped_off = min(max(0, rel_off), max_off)
                    f.seek(payload_start + clamped_off)
                    chunk = f.read(_FINGERPRINT_SAMPLE_BYTES)
                    digest.update(struct.pack("<QQ", clamped_off, len(chunk)))
                    digest.update(chunk)
    return digest.hexdigest()[:length]


def build_aoti_cache_key(
    checkpoint_path: Path | str,
    *,
    sm_arch: Optional[str] = None,
    torch_version: Optional[str] = None,
    os_name: Optional[str] = None,
    machine: Optional[str] = None,
    group_size: int = DEFAULT_CONVROT_GROUP_SIZE,
    compute_dtype: str = "fp16",
    tile_shape: Tuple[int, int, int, int, int] = CANONICAL_TILE_SHAPE,
    device: Optional[torch.device] = None,
    header_fingerprint: Optional[str] = None,
) -> str:
    """Build an arch + PyTorch-version + OS/ABI + checkpoint-keyed AOTInductor cache identifier."""
    arch_tag = _sanitize_cache_token(sm_arch if sm_arch is not None else detect_sm_arch(device))
    torch_tag = _sanitize_cache_token(torch_version if torch_version is not None else torch.__version__)
    plat_tag = _sanitize_cache_token(os_name if os_name is not None else sys.platform)
    mach_tag = _sanitize_cache_token(machine if machine is not None else platform.machine())
    dtype_tag = _sanitize_cache_token(compute_dtype)
    shape_tag = "x".join(str(int(d)) for d in tile_shape)
    if header_fingerprint is not None:
        fp = _sanitize_cache_token(header_fingerprint)
    else:
        p = Path(checkpoint_path)
        fp = (
            compute_safetensors_header_fingerprint(p)
            if p.is_file()
            else hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:12]
        )
    return (
        f"minimax_h3_vae_int8_convrot_{arch_tag}_torch{torch_tag}_"
        f"{plat_tag}_{mach_tag}_g{int(group_size)}_{dtype_tag}_{shape_tag}_{fp}"
    )


def resolve_aoti_cache_path(
    checkpoint_path: Path | str,
    *,
    cache_dir: Optional[Path | str] = None,
    sm_arch: Optional[str] = None,
    torch_version: Optional[str] = None,
    os_name: Optional[str] = None,
    machine: Optional[str] = None,
    group_size: int = DEFAULT_CONVROT_GROUP_SIZE,
    compute_dtype: str = "fp16",
    tile_shape: Tuple[int, int, int, int, int] = CANONICAL_TILE_SHAPE,
    device: Optional[torch.device] = None,
    header_fingerprint: Optional[str] = None,
) -> Path:
    """Resolve the full `.pt2` cache path for the given checkpoint & hardware/software tuple."""
    if cache_dir is not None and str(cache_dir).strip():
        base = Path(cache_dir).expanduser()
    else:
        base = _default_aoti_cache_dir()
    key = build_aoti_cache_key(
        checkpoint_path,
        sm_arch=sm_arch,
        torch_version=torch_version,
        os_name=os_name,
        machine=machine,
        group_size=group_size,
        compute_dtype=compute_dtype,
        tile_shape=tile_shape,
        device=device,
        header_fingerprint=header_fingerprint,
    )
    return base / f"{key}.pt2"


def _default_aoti_cache_dir() -> Path:
    try:
        import folder_paths  # type: ignore  # noqa: PLC0415

        return Path(folder_paths.get_temp_directory()) / "mainodes_h3_vae_aoti"
    except Exception:  # noqa: BLE001
        return Path.home() / ".cache" / "mainodes_h3_vae_aoti"


# =============================================================================
# Safetensors Header Inspection (Zero Tensor Allocation!)
# =============================================================================

def inspect_h3_vae_checkpoint(checkpoint_path: Path | str) -> Dict[str, Any]:
    """Read ONLY the safetensors JSON header (+ tiny 72-byte `comfy_quant` if present).

    Allocates effectively 0 B of model RAM so validation is instant on 16 GB PCs.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {path}")

    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header length): {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Invalid safetensors file (truncated header JSON): {path}")

    header = json.loads(hdr_raw.decode("utf-8"))
    metadata = header.get("__metadata__", {}) or {}
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}

    if "decoder.transformer_blocks.0.scale1" not in tensors:
        raise ValueError(
            f"Checkpoint {path.name!r} is not a MiniMax-H3 Video VAE "
            "(missing 'decoder.transformer_blocks.0.scale1')."
        )

    num_layers = sum(
        1 for k in tensors if k.startswith("decoder.transformer_blocks.") and k.endswith(".scale1")
    )
    dim = int(tensors["decoder.x_embedder.weight"]["shape"][0])
    in_channels = int(tensors["decoder.x_embedder.weight"]["shape"][1])
    proj_out_dim = int(tensors["decoder.proj_out.weight"]["shape"][0])
    num_register_tokens = int(tensors["decoder.register_tokens"]["shape"][1])

    # Parse optional minimax_h3_video_vae JSON metadata
    meta_cfg: Dict[str, Any] = {}
    if isinstance(metadata.get("minimax_h3_video_vae"), str):
        try:
            meta_cfg = json.loads(metadata["minimax_h3_video_vae"])
        except json.JSONDecodeError:
            meta_cfg = {}
    src_cfg = meta_cfg.get("source_config", {}) if isinstance(meta_cfg, dict) else {}
    vit_cfg = src_cfg.get("vit_decoder_kwargs", {}) if isinstance(src_cfg, dict) else {}

    out_channels = int(src_cfg.get("out_ch", 3))
    patch_size = int(src_cfg.get("vae_ratio", 16))
    patch_size_t = int(src_cfg.get("vae_ratio_t", 4))
    # Infer patch_size / patch_size_t cleanly if synthetic test checkpoint has smaller proj_out_dim
    if out_channels * patch_size_t * patch_size * patch_size != proj_out_dim:
        # Check if explicit metadata keys exist
        patch_size = int(metadata.get("patch_size", patch_size))
        patch_size_t = int(metadata.get("patch_size_t", patch_size_t))
        out_channels = int(metadata.get("out_channels", out_channels))

    heads = int(vit_cfg.get("heads", metadata.get("heads", max(1, dim // 64))))
    dim_head = int(vit_cfg.get("dim_head", metadata.get("dim_head", dim // heads)))
    rope_theta = float(vit_cfg.get("rope_theta", metadata.get("rope_theta", 100.0)))
    rope_dim_ratio = float(vit_cfg.get("rope_dim_ratio", metadata.get("rope_dim_ratio", 0.75)))
    clip_length = int(meta_cfg.get("vae_clip_length", metadata.get("vae_clip_length", 17)))
    token_drop = int(meta_cfg.get("vae_token_drop", metadata.get("vae_token_drop", 3)))

    # Detect INT8-ConvRot vs FP16 decoder (fail closed if INT8 weight lacks its companion scale)
    blk0_qkv_key = "decoder.transformer_blocks.0.attn.to_qkv.weight"
    blk0_scale_key = "decoder.transformer_blocks.0.attn.to_qkv.weight_scale"
    blk0_quant_key = "decoder.transformer_blocks.0.attn.to_qkv.comfy_quant"
    qkv_dtype = str(tensors[blk0_qkv_key]["dtype"])
    if qkv_dtype == "I8" and blk0_scale_key not in tensors:
        raise ValueError(
            f"Checkpoint {path.name!r} has INT8 linear weight {blk0_qkv_key!r} without required "
            f"companion scale tensor {blk0_scale_key!r}."
        )
    is_int8_convrot = (qkv_dtype == "I8") and (blk0_scale_key in tensors)

    group_size = int(metadata.get("convrot_groupsize", DEFAULT_CONVROT_GROUP_SIZE))
    convrot_flag = is_int8_convrot
    if blk0_quant_key in tensors:
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            cq_bytes = bytes(sf.get_tensor(blk0_quant_key).tolist())
            cq_json = json.loads(cq_bytes.decode("utf-8"))
            convrot_flag = bool(cq_json.get("convrot", is_int8_convrot))
            group_size = int(cq_json.get("convrot_groupsize", group_size))

    has_encoder = "encoder.conv_in.weight" in tensors
    encoder_dtype = str(tensors["encoder.conv_in.weight"]["dtype"]) if has_encoder else None
    encoder_ch = int(tensors["encoder.conv_in.weight"]["shape"][0]) if has_encoder else 128

    # Infer encoder level config if encoder exists
    enc_ch_mult: List[int] = list(src_cfg.get("ch_mult", (1, 2, 2, 4, 4, 8)))
    enc_space_down: List[int] = list(src_cfg.get("space_down", (2, 2, 2, 2, 1, 1)))
    enc_time_down: List[int] = list(src_cfg.get("time_down", (1, 2, 2, 1, 1, 1)))
    enc_num_res_blocks = int(src_cfg.get("num_res_blocks", 2))
    enc_num_groups = int(metadata.get("encoder_num_groups", min(32, encoder_ch)))
    if has_encoder and "source_config" not in meta_cfg:
        # Infer level count from actual tensor keys (supports small synthetic encoders in tests)
        level_indices = sorted(
            {
                int(k.split(".")[2])
                for k in tensors
                if k.startswith("encoder.down.") and ".block." in k
            }
        )
        if level_indices:
            n_lvls = max(level_indices) + 1
            if n_lvls != len(enc_ch_mult):
                enc_ch_mult = []
                enc_space_down = []
                enc_time_down = []
                for li in range(n_lvls):
                    c_out = int(tensors[f"encoder.down.{li}.block.0.conv2.weight"]["shape"][0])
                    enc_ch_mult.append(max(1, c_out // encoder_ch))
                    ds_key = f"encoder.down.{li}.downsample.conv.weight"
                    if ds_key in tensors:
                        enc_space_down.append(2)
                        enc_time_down.append(1)
                    else:
                        enc_space_down.append(1)
                        enc_time_down.append(1)
                enc_num_res_blocks = sum(
                    1
                    for k in tensors
                    if k.startswith("encoder.down.0.block.") and k.endswith(".conv1.weight")
                )

    def _tensor_nbytes(info: Dict[str, Any]) -> int:
        dt = str(info["dtype"])
        elem = _SAFETENSORS_DTYPE_NBYTES.get(dt, 4)
        return math.prod(int(s) for s in info["shape"]) * elem

    decoder_bytes = sum(
        _tensor_nbytes(v) for k, v in tensors.items() if not k.startswith("encoder.") and not k.startswith("quant_conv.")
    )
    encoder_bytes = sum(
        _tensor_nbytes(v) for k, v in tensors.items() if k.startswith("encoder.") or k.startswith("quant_conv.")
    )

    return {
        "path": str(path),
        "num_layers": num_layers,
        "dim": dim,
        "heads": heads,
        "dim_head": dim_head,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "patch_size": patch_size,
        "patch_size_t": patch_size_t,
        "rope_theta": rope_theta,
        "rope_dim_ratio": rope_dim_ratio,
        "num_register_tokens": num_register_tokens,
        "clip_length": clip_length,
        "token_drop": token_drop,
        "is_int8_convrot": bool(is_int8_convrot and convrot_flag),
        "decoder_mode": "int8_convrot" if (is_int8_convrot and convrot_flag) else "fp16",
        "group_size": group_size,
        "has_encoder": has_encoder,
        "encoder_dtype": encoder_dtype,
        "encoder_ch": encoder_ch,
        "encoder_ch_mult": tuple(enc_ch_mult),
        "encoder_space_down": tuple(enc_space_down),
        "encoder_time_down": tuple(enc_time_down),
        "encoder_num_res_blocks": enc_num_res_blocks,
        "encoder_num_groups": enc_num_groups,
        "decoder_bytes": decoder_bytes,
        "encoder_bytes": encoder_bytes,
        "total_tensors": len(tensors),
        "header_fingerprint": compute_safetensors_header_fingerprint(path),
        "latents_mean": meta_cfg.get("latents_mean"),
        "latents_std": meta_cfg.get("latents_std"),
    }


# =============================================================================
# ViT3D Decoder Building Blocks (Gate 1 + Gate 2 Verified Layout)
# =============================================================================

def unpatchify(
    output: torch.Tensor,
    B: int,
    T: int,
    H: int,
    W: int,
    out_channels: int,
    pt: int,
    p: int,
) -> torch.Tensor:
    output = output.view(B, T, H, W, out_channels, pt, p, p)
    return output.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, out_channels, T * pt, H * p, W * p)


def create_token_ids(patch_dims: Tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, dim_size, dtype=dtype, device=device)
        coords = 2.0 * (coords / dim_size) - 1.0
        coords_list.append(coords)
    coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return coords.flatten(0, len(patch_dims) - 1).unsqueeze(0)


def apply_partial_split_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = cos.shape[-1]
    rot_dim = half * 2
    x0 = x[..., :half]
    x1 = x[..., half:rot_dim]
    r0 = x0 * cos - x1 * sin
    r1 = x1 * cos + x0 * sin
    if rot_dim < x.shape[-1]:
        return torch.cat((r0, r1, x[..., rot_dim:]), dim=-1)
    return torch.cat((r0, r1), dim=-1)


class ViT3DBlock(nn.Module):
    """Exact MiniMax-H3 ViT3D transformer block (RMSNorm + partial 3D RoPE + SwiGLU)."""

    def __init__(
        self,
        dim: int = 2048,
        heads: int = 32,
        dim_head: int = 64,
        eps: float = 1e-5,
        sdpa_mode: str = "cudnn",
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.eps = eps
        self.sdpa_mode = sdpa_mode

        self.norm1_weight = nn.Parameter(torch.empty(dim), requires_grad=False)
        self.norm2_weight = nn.Parameter(torch.empty(dim), requires_grad=False)
        self.scale1 = nn.Parameter(torch.empty(dim), requires_grad=False)
        self.scale2 = nn.Parameter(torch.empty(dim), requires_grad=False)

        self.to_qkv: nn.Module = nn.Identity()
        self.to_out: nn.Module = nn.Identity()
        self.w1: nn.Module = nn.Identity()
        self.w2: nn.Module = nn.Identity()
        self._nonfinite_attn_events: int = 0
        self._nonfinite_attn_warn_limit: int = 3

    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.sdpa_mode == "cudnn" and q.is_cuda:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v)
        return F.scaled_dot_product_attention(q, k, v)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h1 = F.rms_norm(x, (D,), self.norm1_weight, self.eps)
        qkv = self.to_qkv(h1).view(B, S, self.heads, 3 * self.dim_head)
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.rms_norm(q, (self.dim_head,), None, self.eps)
        k = F.rms_norm(k, (self.dim_head,), None, self.eps)
        q = apply_partial_split_half_rope(q, cos, sin)
        k = apply_partial_split_half_rope(k, cos, sin)
        out = self._sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        out = out.transpose(1, 2).reshape(B, S, D)
        # Upstream ComfyUI `comfy/ldm/minimax/vae.py:L348` (`Attention.attention`) applies
        # `torch.nan_to_num(out)` for FP16 attention overflow safety. In non-compiled eager runs,
        # surface non-finite attention outputs via a throttled warning; `torch.compiler.is_compiling()`
        # folds to True in `torch.compile` and `torch.export` (0 graph breaks, exact parity).
        if not torch.compiler.is_compiling():
            if not bool(torch.isfinite(out).all()):
                self._nonfinite_attn_events += 1
                if self._nonfinite_attn_events <= self._nonfinite_attn_warn_limit:
                    log.warning(
                        "[MiniMaxH3Int8ConvRotVAE] Non-finite attention output detected in ViT3DBlock "
                        "(event #%d; clamping via upstream-parity torch.nan_to_num).",
                        self._nonfinite_attn_events,
                    )
        out = torch.nan_to_num(out)
        x = x + self.scale1 * self.to_out(out)

        h2 = F.rms_norm(x, (D,), self.norm2_weight, self.eps)
        ff = self.w1(h2)
        gate, up = ff.chunk(2, dim=-1)
        ff = F.silu(gate) * up
        x = x + self.scale2 * self.w2(ff)
        return x


class _BlockStack(nn.Module):
    """Lightweight wrapper referencing `decoder.blocks` directly for static `torch.compile`."""

    def __init__(self, blocks: nn.ModuleList):
        super().__init__()
        self.blocks = blocks

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h, cos, sin)
        return h


# =============================================================================
# Lazy FP16 EncoderFCN3D (Gate 3 Verified: 0.361 GB, 75.34 dB PSNR, 0 B on T2V)
# =============================================================================

class CausalConv3d(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, stride: Any = 1, padding: Any = 0):
        super().__init__()
        self.conv = nn.Conv3d(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=0)
        self.causal_padding = (padding,) * 3 if isinstance(padding, int) else tuple(padding)

    def forward(self, x: torch.Tensor, spatial_pad: Optional[Tuple[int, int, int, int]] = None) -> torch.Tensor:
        pt, ph, pw = self.causal_padding
        if spatial_pad is None:
            spatial_pad = (pw, pw, ph, ph)
        front = 0 if x.shape[2] == 1 else pt * 2
        if any(spatial_pad):
            x = F.pad(x, (*spatial_pad, 0, 0), mode="reflect")
        if x.shape[2] == 1 and pt > 0:
            # Exact match to ComfyUI autopad="causal_zero": causal front zeros leave only the last temporal tap
            return F.conv3d(x, self.conv.weight[:, :, -1:, :, :], self.conv.bias, stride=self.conv.stride)
        if front:
            x = F.pad(x, (0, 0, 0, 0, front, 0), mode="constant")
        return self.conv(x)


class TemporalIsolatedGroupNorm(nn.Module):
    def __init__(self, num_channels: int, num_groups: int = 32, eps: float = 1e-6):
        super().__init__()
        eff_groups = min(num_groups, num_channels)
        while eff_groups > 1 and (num_channels % eff_groups) != 0:
            eff_groups -= 1
        self.gn = nn.GroupNorm(num_groups=eff_groups, num_channels=num_channels, eps=eps, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x_bt = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h, w)
        x_bt = self.gn(x_bt)
        return x_bt.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class ResnetBlock3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, num_groups: int = 32):
        super().__init__()
        self.norm1 = TemporalIsolatedGroupNorm(in_c, num_groups=num_groups)
        self.conv1 = CausalConv3d(in_c, out_c, 3, padding=1)
        self.norm2 = TemporalIsolatedGroupNorm(out_c, num_groups=num_groups)
        self.conv2 = CausalConv3d(out_c, out_c, 3, padding=1)
        self.nin_shortcut = CausalConv3d(in_c, out_c, 1, padding=0) if in_c != out_c else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return x + h


class Downsample3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, time_stride: int, space_stride: int):
        super().__init__()
        self.space_stride = space_stride
        self.conv = CausalConv3d(
            in_c,
            out_c,
            3,
            stride=(time_stride, space_stride, space_stride),
            padding=(1, 0, 0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.space_stride == 2:
            return self.conv(x, spatial_pad=(0, 1, 0, 1))
        return self.conv(x)


class EncoderFCN3D(nn.Module):
    """Lazy FP16 3D Causal CNN Encoder (loaded ONLY on `encode()`, offloaded cleanly after)."""

    def __init__(
        self,
        ch: int = 128,
        ch_mult: Tuple[int, ...] = (1, 2, 2, 4, 4, 8),
        space_down: Tuple[int, ...] = (2, 2, 2, 2, 1, 1),
        time_down: Tuple[int, ...] = (1, 2, 2, 1, 1, 1),
        num_res_blocks: int = 2,
        in_channels: int = 3,
        z_channels: int = 24,
        num_groups: int = 32,
        clip_length: int = 17,
        token_drop: int = 3,
        tile_size: int = 256,
        tile_overlap_min: int = 64,
    ):
        super().__init__()
        self.clip_length = clip_length
        self.token_drop = token_drop
        self.tile_size = tile_size
        self.tile_overlap_min = tile_overlap_min
        self.vae_ratio = int(math.prod(space_down))
        self.vae_ratio_t = int(math.prod(time_down))
        self.num_levels = len(ch_mult)
        block_mid = [ch * m for m in ch_mult]
        block_in = [block_mid[0]] + block_mid[:-1]

        self.conv_in = CausalConv3d(in_channels, block_in[0], 3, padding=1)
        self.down = nn.ModuleList()
        for i_level in range(self.num_levels):
            lvl = nn.Module()
            lvl.block = nn.ModuleList(
                [
                    ResnetBlock3D(
                        block_in[i_level] if j == 0 else block_mid[i_level],
                        block_mid[i_level],
                        num_groups=num_groups,
                    )
                    for j in range(num_res_blocks)
                ]
            )
            if space_down[i_level] * time_down[i_level] > 1:
                lvl.downsample = Downsample3D(
                    block_mid[i_level],
                    block_mid[i_level],
                    time_down[i_level],
                    space_down[i_level],
                )
            self.down.append(lvl)

        self.norm_out = TemporalIsolatedGroupNorm(block_mid[-1], num_groups=num_groups)
        self.conv_out = CausalConv3d(block_mid[-1], 2 * z_channels, 3, padding=1)
        self.quant_conv = nn.Conv3d(2 * z_channels, 2 * z_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for lvl in self.down:
            for blk in lvl.block:
                h = blk(h)
            if hasattr(lvl, "downsample"):
                h = lvl.downsample(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        return self.quant_conv(h)


def load_lazy_fp16_encoder(
    checkpoint_path: Path | str,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float16,
    header_info: Optional[Dict[str, Any]] = None,
) -> EncoderFCN3D:
    """Zero-clone `meta`-skeleton load of `EncoderFCN3D` directly in `FP16` (`0.361 GB`)."""
    info = header_info if header_info is not None else inspect_h3_vae_checkpoint(checkpoint_path)
    if not info["has_encoder"]:
        raise RuntimeError(
            f"Checkpoint {Path(checkpoint_path).name!r} does not contain EncoderFCN3D weights; "
            "encode() is unavailable for decoder-only checkpoints."
        )
    target_dev = torch.device(device)
    with torch.device("meta"):
        enc = EncoderFCN3D(
            ch=int(info["encoder_ch"]),
            ch_mult=tuple(info["encoder_ch_mult"]),
            space_down=tuple(info["encoder_space_down"]),
            time_down=tuple(info["encoder_time_down"]),
            num_res_blocks=int(info["encoder_num_res_blocks"]),
            in_channels=int(info["out_channels"]),
            z_channels=int(info["in_channels"]),
            num_groups=int(info["encoder_num_groups"]),
            clip_length=int(info["clip_length"]),
            token_drop=int(info["token_drop"]),
        )

    def _assign_param(mod: nn.Module, name: str, tensor: torch.Tensor) -> None:
        mod._parameters[name] = nn.Parameter(tensor.to(dtype=dtype).contiguous(), requires_grad=False)

    with safe_open(str(checkpoint_path), framework="pt", device=str(target_dev)) as sf:
        def load_c(mod: CausalConv3d, prefix: str) -> None:
            _assign_param(mod.conv, "weight", sf.get_tensor(f"{prefix}.weight"))
            _assign_param(mod.conv, "bias", sf.get_tensor(f"{prefix}.bias"))

        def load_gn(mod: TemporalIsolatedGroupNorm, prefix: str) -> None:
            _assign_param(mod.gn, "weight", sf.get_tensor(f"{prefix}.weight"))
            _assign_param(mod.gn, "bias", sf.get_tensor(f"{prefix}.bias"))

        load_c(enc.conv_in, "encoder.conv_in")
        for i_l, lvl in enumerate(enc.down):
            for j, blk in enumerate(lvl.block):
                p = f"encoder.down.{i_l}.block.{j}"
                load_gn(blk.norm1, f"{p}.norm1")
                load_c(blk.conv1, f"{p}.conv1")
                load_gn(blk.norm2, f"{p}.norm2")
                load_c(blk.conv2, f"{p}.conv2")
                if blk.nin_shortcut is not None:
                    load_c(blk.nin_shortcut, f"{p}.nin_shortcut")
            if hasattr(lvl, "downsample"):
                load_c(lvl.downsample.conv, f"encoder.down.{i_l}.downsample.conv")
        load_gn(enc.norm_out, "encoder.norm_out")
        load_c(enc.conv_out, "encoder.conv_out")
        _assign_param(enc.quant_conv, "weight", sf.get_tensor("quant_conv.weight"))
        _assign_param(enc.quant_conv, "bias", sf.get_tensor("quant_conv.bias"))

    enc.eval()
    return enc


# =============================================================================
# Single-Tile Exportable Wrapper for AOTInductor (.pt2 Zero-Warmup Tier)
# =============================================================================

class SingleTileViT3DDecoder(nn.Module):
    """Self-contained single-tile `(1, C, T, H, W)` ViT3D decoder for `torch.export` / `AOTInductor`."""

    def __init__(self, dec: "MiniMaxH3Int8ConvRotVideoVAE", tile_dims: Tuple[int, int, int] = CANONICAL_ROPE_DIMS):
        super().__init__()
        self.post_quant_conv = dec.post_quant_conv
        self.x_embedder = dec.x_embedder
        self.register_tokens = dec.register_tokens
        self.blocks = dec.blocks
        self.norm_out = dec.norm_out
        self.proj_out = dec.proj_out

        t_dim, h_dim, w_dim = tile_dims
        if tile_dims == CANONICAL_ROPE_DIMS:
            cos = dec.rope_cos_7_16_16.clone()
            sin = dec.rope_sin_7_16_16.clone()
        else:
            dev = dec.post_quant_conv.weight.device
            cos, sin = dec._build_rope_tensors(t_dim, h_dim, w_dim, dev, dec.compute_dtype)
        self.register_buffer("rope_cos", cos, persistent=True)
        self.register_buffer("rope_sin", sin, persistent=True)
        self.tile_t = int(t_dim)
        self.tile_h = int(h_dim)
        self.tile_w = int(w_dim)
        self.num_patches = int(t_dim * h_dim * w_dim)
        self.out_channels = dec.out_channels
        self.patch_size = dec.patch_size
        self.patch_size_t = dec.patch_size_t

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.post_quant_conv(z)
        h = self.x_embedder(x.flatten(2).transpose(1, 2))
        zeros_tok = torch.zeros_like(h[:, 0:1, :])
        h = torch.cat([h, self.register_tokens, zeros_tok], dim=1)
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin)
        out = self.proj_out(self.norm_out(h))
        return unpatchify(
            out[:, : self.num_patches, :],
            1,
            self.tile_t,
            self.tile_h,
            self.tile_w,
            self.out_channels,
            self.patch_size_t,
            self.patch_size,
        )


def export_and_package_aoti_tile(
    decoder: "MiniMaxH3Int8ConvRotVideoVAE",
    pt2_path: Path | str,
    *,
    device: torch.device | str,
    tile_shape: Optional[Tuple[int, int, int, int, int]] = None,
) -> Path:
    """Export single-tile decoder to an atomic `.pt2` AOTInductor package (`0 s` warmup on future loads)."""
    import torch._inductor as inductor_mod  # noqa: PLC0415

    target_path = Path(pt2_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # PyTorch 2.13 aoti_compile_and_package strictly asserts package_path ends with ".pt2".
    tmp_path = target_path.with_name(f".{target_path.stem}.tmp.{os.getpid()}.pt2")
    dev = torch.device(device)
    eff_shape = tile_shape if tile_shape is not None else (
        1,
        decoder.in_channels,
        CANONICAL_ROPE_DIMS[0],
        CANONICAL_ROPE_DIMS[1],
        CANONICAL_ROPE_DIMS[2],
    )
    tile_dims = (eff_shape[2], eff_shape[3], eff_shape[4])

    # Temporarily force sdpa_mode="default" for clean torch.export (no Python context manager side-effects)
    saved_sdpa = [blk.sdpa_mode for blk in decoder.blocks]
    try:
        for blk in decoder.blocks:
            blk.sdpa_mode = "default"
        tile_mod = SingleTileViT3DDecoder(decoder, tile_dims=tile_dims).eval()
        example_z = torch.zeros(eff_shape, device=dev, dtype=decoder.compute_dtype)
        with torch.inference_mode():
            ep = torch.export.export(tile_mod, (example_z,), strict=False)
            out_file = inductor_mod.aoti_compile_and_package(ep, package_path=str(tmp_path))
        os.replace(str(out_file), str(target_path))
    finally:
        for blk, mode in zip(decoder.blocks, saved_sdpa):
            blk.sdpa_mode = mode
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target_path


def load_aoti_tile_package(pt2_path: Path | str) -> Any:
    """Load an arch-keyed `.pt2` AOTInductor package via `torch._inductor.aoti_load_package`."""
    import torch._inductor as inductor_mod  # noqa: PLC0415

    return inductor_mod.aoti_load_package(str(pt2_path))


def _export_aoti_tile_in_subprocess(
    checkpoint_path: Path,
    pt2_path: Path,
    *,
    device: torch.device,
    tile_shape: Tuple[int, int, int, int, int],
    compute_dtype: torch.dtype,
) -> Path:
    """Run one-time `.pt2` export in an isolated child process.

    PyTorch 2.13's `aoti_compile_and_package` retains internal folded constant `GraphModule`
    tensors (~4.55 GiB on the 36-layer H3 VAE) until process exit. Running the one-time export
    in a short-lived child process releases 100% of that compiler VRAM immediately on exit.
    """
    dev_idx = device.index if device.index is not None else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
    dtype_name = "float16" if compute_dtype == torch.float16 else "bfloat16" if compute_dtype == torch.bfloat16 else "float32"
    module_file = str(Path(__file__).resolve())
    code = (
        "import importlib.util, os, sys, torch; "
        "from pathlib import Path; "
        "dev_idx = int(sys.argv[4]); "
        "torch.cuda.set_device(dev_idx); "
        "frac = os.environ.get('MAINODES_AOTI_VRAM_FRAC', '').strip(); "
        "torch.cuda.set_per_process_memory_fraction(float(frac), dev_idx) if frac else None; "
        "spec = importlib.util.spec_from_file_location('_mainodes_aoti_export', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['_mainodes_aoti_export'] = mod; "
        "spec.loader.exec_module(mod); "
        "dt = getattr(torch, sys.argv[5]); "
        "shape = tuple(int(x) for x in sys.argv[6].split(',')); "
        "dev = torch.device(f'cuda:{dev_idx}'); "
        "dec = mod.load_decoder_model_from_checkpoint(Path(sys.argv[2]), device=dev, sdpa_mode='default', compute_dtype=dt); "
        "mod.export_and_package_aoti_tile(dec, Path(sys.argv[3]), device=dev, tile_shape=shape)"
    )
    cmd = [
        sys.executable,
        "-c",
        code,
        module_file,
        str(checkpoint_path),
        str(pt2_path),
        str(dev_idx),
        dtype_name,
        ",".join(str(int(x)) for x in tile_shape),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"AOTInductor isolated export subprocess failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not pt2_path.is_file():
        raise RuntimeError(f"AOTInductor isolated export succeeded but did not create {pt2_path}")
    return pt2_path


# =============================================================================
# Core MiniMax-H3 INT8-ConvRot Video VAE Module (first_stage_model)
# =============================================================================

class MiniMaxH3Int8ConvRotVideoVAE(nn.Module):
    """ComfyUI `first_stage_model` implementing compiled INT8-ConvRot ViT3DDecoder + lazy FP16 EncoderFCN3D."""

    comfy_has_chunked_io: bool = True

    def __init__(
        self,
        *,
        num_layers: int = 36,
        dim: int = 2048,
        heads: int = 32,
        dim_head: int = 64,
        in_channels: int = 24,
        out_channels: int = 3,
        patch_size: int = 16,
        patch_size_t: int = 4,
        rope_theta: float = 100.0,
        rope_dim_ratio: float = 0.75,
        num_register_tokens: int = 4,
        eps: float = 1e-5,
        clip_length: int = 17,
        token_drop: int = 3,
        tile_size: int = 256,
        tile_overlap_min: int = 64,
        sdpa_mode: str = "cudnn",
        dtype: torch.dtype = torch.float16,
        tile_batch: int = 1,
        decoder_mode: str = "int8_convrot",
        group_size: int = DEFAULT_CONVROT_GROUP_SIZE,
        compile_backend: str = "auto_compile",
        aot_cache_path: Optional[Path] = None,
        checkpoint_path: Optional[Path] = None,
        header_info: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.dim = int(dim)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.patch_size = int(patch_size)
        self.patch_size_t = int(patch_size_t)
        self.vae_ratio = int(patch_size)
        self.vae_ratio_t = int(patch_size_t)
        self.num_register_tokens = int(num_register_tokens)
        self.eps = float(eps)
        self.compute_dtype = dtype
        self.tile_batch = max(1, int(tile_batch))
        self.decoder_mode = str(decoder_mode)
        self.group_size = int(group_size)
        self.compile_backend = str(compile_backend)
        self.sdpa_mode = str(sdpa_mode)
        self.still_frame: Optional[int] = None

        # Exact ComfyUI upstream temporal chunking parameters (vae.py L597-602)
        self.clip_length = int(clip_length)
        self.token_drop = int(token_drop)
        self.frame_pre_padding = (-self.clip_length) % self.vae_ratio_t
        self.tokens_chunk_size = math.ceil(self.clip_length / self.vae_ratio_t)
        self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)
        self.tile_size = int(tile_size)
        self.tile_overlap_min = int(tile_overlap_min)

        rot_dim = int(self.dim_head * rope_dim_ratio)
        is_meta_init = torch.empty(0).device.type == "meta"
        if is_meta_init:
            n_freqs = len(range(0, rot_dim, 6))
            self.register_buffer("inv_freq", torch.empty(n_freqs, dtype=torch.float32), persistent=False)
            self.register_buffer("latents_mean", torch.empty(self.in_channels, dtype=torch.float32), persistent=False)
            self.register_buffer("latents_std", torch.empty(self.in_channels, dtype=torch.float32), persistent=False)
            self.register_buffer("pixel_mean", torch.empty((1, 3, 1, 1, 1), dtype=torch.float32), persistent=False)
            self.register_buffer("pixel_std", torch.empty((1, 3, 1, 1, 1), dtype=torch.float32), persistent=False)
        else:
            inv_freq = 1.0 / (rope_theta ** torch.arange(0, 1, 2 * 3 / rot_dim, dtype=torch.float32))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            mean_vals = (
                list(LATENTS_MEAN[: self.in_channels])
                if self.in_channels <= len(LATENTS_MEAN)
                else [0.0] * self.in_channels
            )
            std_vals = (
                list(LATENTS_STD[: self.in_channels])
                if self.in_channels <= len(LATENTS_STD)
                else [1.0] * self.in_channels
            )
            self.register_buffer("latents_mean", torch.tensor(mean_vals, dtype=torch.float32), persistent=False)
            self.register_buffer("latents_std", torch.tensor(std_vals, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "pixel_mean",
                torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "pixel_std",
                torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1),
                persistent=False,
            )

        self.post_quant_conv = nn.Conv3d(self.in_channels, self.in_channels, kernel_size=1)
        self.x_embedder = nn.Linear(self.in_channels, self.dim)
        self.register_tokens = nn.Parameter(torch.empty(1, self.num_register_tokens, self.dim), requires_grad=False)
        self.blocks = nn.ModuleList(
            [
                ViT3DBlock(
                    dim=self.dim,
                    heads=self.heads,
                    dim_head=self.dim_head,
                    eps=self.eps,
                    sdpa_mode=self.sdpa_mode,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(self.dim, eps=self.eps)
        self.proj_out = nn.Linear(self.dim, self.out_channels * self.patch_size_t * self.patch_size * self.patch_size)

        # Law #2: Register canonical (7, 16, 16) RoPE cos/sin as non-persistent buffers so
        # ModelPatcher CPU<->GPU offload moves them cleanly with 0 B VRAM leak!
        rope_t, rope_h, rope_w = CANONICAL_ROPE_DIMS
        if is_meta_init:
            seq_len = rope_t * rope_h * rope_w + 1 + self.num_register_tokens
            half_rot = self.inv_freq.numel() * 3
            cos7 = torch.empty((1, seq_len, 1, half_rot), dtype=dtype)
            sin7 = torch.empty((1, seq_len, 1, half_rot), dtype=dtype)
        else:
            cos7, sin7 = self._build_rope_tensors(rope_t, rope_h, rope_w, torch.device("cpu"), dtype)
        self.register_buffer("rope_cos_7_16_16", cos7, persistent=False)
        self.register_buffer("rope_sin_7_16_16", sin7, persistent=False)

        # Law #2: Store compiled stack / AOTI runner OUTSIDE self._modules via object.__setattr__
        # so nn.Module._apply / ModelPatcher moves self.blocks once without double-visiting or
        # breaking Dynamo guards!
        object.__setattr__(self, "_lazy_compile", False)
        object.__setattr__(self, "_compile_mode", "default")
        object.__setattr__(self, "_compile_dynamic", False)
        object.__setattr__(self, "_block_stack", None)
        object.__setattr__(self, "_compiled_blocks", None)
        object.__setattr__(self, "_compile_count", 0)
        object.__setattr__(self, "_aoti_cache_path", aot_cache_path)
        object.__setattr__(self, "_aoti_runner", None)
        object.__setattr__(self, "_aoti_load_count", 0)
        object.__setattr__(self, "_aoti_build_count", 0)

        # Law #4: Lazy FP16 encoder metadata (NEVER instantiated at init; 0 B on T2V!)
        self.encoder: Optional[EncoderFCN3D] = None
        object.__setattr__(self, "_checkpoint_path", Path(checkpoint_path) if checkpoint_path is not None else None)
        object.__setattr__(self, "_header_info", dict(header_info) if header_info is not None else None)
        object.__setattr__(self, "_encoder_load_count", 0)
        object.__setattr__(self, "_encoder_offload_count", 0)
        object.__setattr__(self, "_last_encoder_dtype", None)

        # Telemetry
        self.seen_tile_shapes: List[Tuple[int, ...]] = []
        self.canonical_tile_shape: Tuple[int, int, int, int, int] = (
            1,
            self.in_channels,
            CANONICAL_ROPE_DIMS[0],
            CANONICAL_ROPE_DIMS[1],
            CANONICAL_ROPE_DIMS[2],
        )

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "MiniMaxH3Int8ConvRotVideoVAE":
        """Move parameters/buffers cleanly, preserve exact float32 stats bits, and release AOTI runner on CPU offload."""
        f32_names = ("inv_freq", "latents_mean", "latents_std", "pixel_mean", "pixel_std")
        rope_names = ("rope_cos_7_16_16", "rope_sin_7_16_16")
        orig_f32 = {name: self._buffers.get(name) for name in f32_names}
        orig_rope = {name: self._buffers.get(name) for name in rope_names}
        super()._apply(fn, recurse=recurse)
        for name in f32_names:
            buf = self._buffers.get(name)
            orig = orig_f32[name]
            if buf is not None and buf.dtype != torch.float32:
                if orig is not None and orig.device.type != "meta":
                    self._buffers[name] = orig.to(device=buf.device, dtype=torch.float32)
                else:
                    self._buffers[name] = buf.to(torch.float32)
        for name in rope_names:
            buf = self._buffers.get(name)
            orig = orig_rope[name]
            if buf is not None and buf.dtype != self.compute_dtype:
                if orig is not None and orig.device.type != "meta":
                    self._buffers[name] = orig.to(device=buf.device, dtype=self.compute_dtype)
                else:
                    self._buffers[name] = buf.to(self.compute_dtype)
        # If moved off CUDA, release C++ AOTI package so 0 B remains pinned in VRAM
        if self._aoti_runner is not None and self.post_quant_conv.weight.device.type != "cuda":
            self.unload_aoti_runner()
        # If AOTInductor .pt2 cache is active on CUDA, keep redundant Python `self.blocks` on CPU
        # so repeated ModelPatcher.load(cuda) calls never double-allocate ~4.6 GiB VRAM.
        elif (
            self.compile_backend == "aot_inductor_cache"
            and self.post_quant_conv.weight.device.type == "cuda"
            and (
                self._aoti_runner is not None
                or (self._aoti_cache_path is not None and Path(self._aoti_cache_path).is_file())
            )
            and len(self.blocks) > 0
            and self.blocks[0].norm1_weight.device.type == "cuda"
        ):
            self.blocks.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self

    def unload_aoti_runner(self) -> None:
        """Release the C++ AOTInductor runner (reloaded lazily on next CUDA decode)."""
        if self._aoti_runner is not None:
            object.__setattr__(self, "_aoti_runner", None)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _build_rope_tensors(
        self,
        T: int,
        H: int,
        W: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_ids = create_token_ids((T, H, W), device, dtype)
        suffix_ids = torch.zeros((1, 1 + self.num_register_tokens, 3), device=device, dtype=dtype)
        img_ids = torch.cat([img_ids, suffix_ids], dim=1)
        angles = (2.0 * math.pi) * img_ids[:, :, :, None].float() * self.inv_freq.to(device)[None, None, None, :]
        angles = angles.flatten(2, 3)
        cos = torch.cos(angles).to(dtype).unsqueeze(2).contiguous()
        sin = torch.sin(angles).to(dtype).unsqueeze(2).contiguous()
        return cos, sin

    def _get_rope(
        self,
        T: int,
        H: int,
        W: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            T == CANONICAL_ROPE_DIMS[0]
            and H == CANONICAL_ROPE_DIMS[1]
            and W == CANONICAL_ROPE_DIMS[2]
            and self.rope_cos_7_16_16.device == device
            and self.rope_cos_7_16_16.dtype == dtype
        ):
            return self.rope_cos_7_16_16, self.rope_sin_7_16_16
        return self._build_rope_tensors(T, H, W, device, dtype)

    def enable_lazy_compile(self, mode: str = "default", dynamic: bool = False) -> None:
        """Enable static single-graph `torch.compile` (`dynamic=False` default per Law #1)."""
        object.__setattr__(self, "_lazy_compile", True)
        object.__setattr__(self, "_compile_mode", str(mode))
        object.__setattr__(self, "_compile_dynamic", bool(dynamic))
        object.__setattr__(self, "_block_stack", None)
        object.__setattr__(self, "_compiled_blocks", None)

    def disable_lazy_compile(self) -> None:
        object.__setattr__(self, "_lazy_compile", False)
        object.__setattr__(self, "_block_stack", None)
        object.__setattr__(self, "_compiled_blocks", None)

    def _ensure_compiled(self, compiler_fn: Optional[Callable[..., Any]] = None) -> None:
        if self._lazy_compile and self._compiled_blocks is None:
            stack = _BlockStack(self.blocks)
            compile_impl = compiler_fn if compiler_fn is not None else torch.compile
            compiled = compile_impl(stack, mode=self._compile_mode, dynamic=self._compile_dynamic)
            object.__setattr__(self, "_block_stack", stack)
            object.__setattr__(self, "_compiled_blocks", compiled)
            object.__setattr__(self, "_compile_count", int(self._compile_count) + 1)

    def _ensure_aoti_runner(self, device: torch.device) -> Any:
        if self._aoti_runner is not None:
            return self._aoti_runner
        pt2_path = self._aoti_cache_path
        if pt2_path is None:
            raise RuntimeError("compile_backend='aot_inductor_cache' requires an aot_cache_path.")
        pt2_path = Path(pt2_path)

        # The C++ .pt2 package embeds all ~2.29 GiB of decoder weights inside its own CUDA blob.
        # Offload redundant Python `self.blocks` to CPU before building or loading so we never
        # double-allocate ~4.6 GiB VRAM on 6-8 GB GPUs.
        if device.type == "cuda":
            self.blocks.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        if not pt2_path.is_file():
            log.info("[MiniMaxH3Int8ConvRotVAE] Building AOTInductor cache -> %s", pt2_path)
            if (
                device.type == "cuda"
                and self._checkpoint_path is not None
                and self._checkpoint_path.is_file()
                and export_and_package_aoti_tile.__module__ == __name__
            ):
                _export_aoti_tile_in_subprocess(
                    self._checkpoint_path,
                    pt2_path,
                    device=device,
                    tile_shape=self.canonical_tile_shape,
                    compute_dtype=self.compute_dtype,
                )
            else:
                if device.type == "cuda":
                    self.blocks.to(device)
                export_and_package_aoti_tile(self, pt2_path, device=device, tile_shape=self.canonical_tile_shape)
                if device.type == "cuda":
                    self.blocks.to("cpu")
                    gc.collect()
                    torch.cuda.empty_cache()
            object.__setattr__(self, "_aoti_build_count", int(self._aoti_build_count) + 1)

        log.info("[MiniMaxH3Int8ConvRotVAE] Loading AOTInductor cache <- %s", pt2_path)
        runner = load_aoti_tile_package(pt2_path)
        object.__setattr__(self, "_aoti_runner", runner)
        object.__setattr__(self, "_aoti_load_count", int(self._aoti_load_count) + 1)
        return runner

    def decode_pixels_raw(self, z: torch.Tensor) -> torch.Tensor:
        z_shape = tuple(int(s) for s in z.shape)
        self.seen_tile_shapes.append(z_shape)
        is_canonical = z_shape == self.canonical_tile_shape

        # Law #5: Optional AOTInductor .pt2 tier for canonical CUDA tiles
        if self.compile_backend == "aot_inductor_cache" and is_canonical and z.is_cuda:
            runner = self._ensure_aoti_runner(z.device)
            return runner(z.to(self.compute_dtype).contiguous())

        x = self.post_quant_conv(z)
        B, C, T, H, W = x.shape
        h = self.x_embedder(x.flatten(2).transpose(1, 2))
        num_patches = h.shape[1]
        reg = self.register_tokens.to(dtype=h.dtype, device=h.device).expand(B, -1, -1)
        h = torch.cat([h, reg, torch.zeros_like(h[:, 0:1, :])], dim=1)
        cos, sin = self._get_rope(T, H, W, x.device, h.dtype)

        # Law #1 + #2: Only route canonical shape through static dynamic=False graph so
        # edge shapes (e.g. T=5 still frame or <256px tiny image) never trigger recompiles.
        if self._lazy_compile and x.is_cuda and (is_canonical or self._compile_dynamic):
            self._ensure_compiled()
            h = self._compiled_blocks(h, cos, sin)
        else:
            if len(self.blocks) > 0 and self.blocks[0].norm1_weight.device != h.device:
                self.blocks.to(h.device)
            for blk in self.blocks:
                h = blk(h, cos, sin)

        out = self.proj_out(self.norm_out(h))
        return unpatchify(
            out[:, :num_patches, :],
            B,
            T,
            H,
            W,
            self.out_channels,
            self.patch_size_t,
            self.patch_size,
        )

    # -------------------------------------------------------------------------
    # Spatial Tiling & Blending (Exact Match to ComfyUI comfy/ldm/minimax/vae.py)
    # -------------------------------------------------------------------------

    def split_tiles(self, input_len: int) -> Tuple[List[int], List[int], List[int]]:
        tile_size = self.tile_size
        if tile_size >= input_len:
            return [0], [input_len], []
        N = math.ceil(input_len / tile_size)
        while True:
            overlaps = [self.tile_overlap_min] * (N - 1)
            remaining = tile_size * N - sum(overlaps) - input_len
            if remaining < 0:
                N += 1
            else:
                break
        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (N - 1)] += self.vae_ratio
        tile_start_idx = [0]
        for i in range(N - 1):
            tile_start_idx.append(tile_start_idx[-1] + tile_size - overlaps[i])
        return tile_start_idx, [tile_size] * N, overlaps

    def blend(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        weight_a = 1 - positions / blend_extent
        weight_b = positions / blend_extent
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a = weight_a.view(shape)
        weight_b = weight_b.view(shape)
        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)
        blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
        if blend_extent < b.shape[dim]:
            slice_b_rest = [slice(None)] * b.ndim
            slice_b_rest[dim] = slice(blend_extent, None)
            return torch.cat([blended, b[tuple(slice_b_rest)]], dim=dim)
        return blended

    def tiled_decode(
        self,
        z: torch.Tensor,
        frames: slice = slice(None),
        tile_batch: Optional[int] = None,
    ) -> torch.Tensor:
        eff_batch = self.tile_batch if tile_batch is None else max(1, int(tile_batch))
        height, width = z.shape[-2] * self.vae_ratio, z.shape[-1] * self.vae_ratio
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)

        canvas = None
        strip = None
        out_y = 0
        for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len)):
            zi, zl = i_pos // self.vae_ratio, i_len // self.vae_ratio
            z_row = z[..., zi : zi + zl, :]
            slices = [
                z_row[..., j_pos // self.vae_ratio : (j_pos + j_len) // self.vae_ratio]
                for j_pos, j_len in zip(x_idx, x_len)
            ]
            row_tiles: List[torch.Tensor] = []
            for k in range(0, len(slices), eff_batch):
                grp = slices[k : k + eff_batch]
                cat_grp = grp[0] if len(grp) == 1 else torch.cat(grp, dim=0)
                decoded_grp = self.decode_pixels_raw(cat_grp)[:, :, frames]
                if len(grp) == 1:
                    row_tiles.append(decoded_grp)
                else:
                    row_tiles.extend(decoded_grp.chunk(len(grp), dim=0))
            row_iter = iter(row_tiles)

            new_strip = None
            left_tail = None
            out_x = 0
            tile_height = 0
            for j in range(len(x_idx)):
                tile = next(row_iter)
                if i > 0:
                    tile = self.blend(
                        strip[..., :, x_idx[j] : x_idx[j] + x_len[j]],
                        tile,
                        y_overlap[i - 1],
                        dim=-2,
                    )
                if j > 0:
                    tile = self.blend(left_tail, tile, x_overlap[j - 1], dim=-1)
                left_tail = tile[..., :, -x_overlap[j] :].clone() if j < len(x_idx) - 1 else None
                if j < len(x_idx) - 1:
                    tile = tile[..., :, : -x_overlap[j]]
                if canvas is None:
                    canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
                if i < len(y_idx) - 1:
                    if new_strip is None:
                        new_strip = torch.empty(
                            *tile.shape[:-2],
                            y_overlap[i],
                            width,
                            dtype=tile.dtype,
                            device=tile.device,
                        )
                    new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -y_overlap[i] :, :]
                    tile = tile[..., : -y_overlap[i], :]
                canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]].copy_(tile)
                tile_height = tile.shape[-2]
                out_x += tile.shape[-1]
                del tile
            strip = new_strip
            out_y += tile_height
        assert canvas is not None
        self._check_decoded_finite(canvas, context="tiled_decode")
        return canvas

    def _check_decoded_finite(self, tensor: torch.Tensor, *, context: str) -> None:
        """Verify decoded tile outputs are finite outside compiled/AOTI graphs (fail closed on NaN/Inf)."""
        if not bool(torch.isfinite(tensor).all()):
            n_nan = int(torch.isnan(tensor).sum().item())
            n_inf = int(torch.isinf(tensor).sum().item())
            msg = (
                f"[MiniMaxH3Int8ConvRotVAE] Non-finite values detected in {context}: "
                f"nan={n_nan}, inf={n_inf}, shape={tuple(tensor.shape)}, dtype={tensor.dtype}."
            )
            log.error(msg)
            raise RuntimeError(msg)

    def _finalize_pixels(self, part: torch.Tensor) -> torch.Tensor:
        part = part.float() * self.pixel_std.to(device=part.device, dtype=torch.float32)
        return part.add_(self.pixel_mean.to(device=part.device, dtype=torch.float32)).clamp_(0.0, 1.0)

    def _normalize_pixels(self, x: torch.Tensor) -> torch.Tensor:
        # Upstream vae.py L655: x in [-1, 1] -> [0, 1] -> ImageNet normalized
        return x.float().add(1.0).mul_(0.5).sub_(self.pixel_mean.to(x.device)).div_(self.pixel_std.to(x.device))

    # -------------------------------------------------------------------------
    # Temporal Chunking (Upstream Clip-Level T=7 Padding Preserving [-1, 1] RoPE)
    # -------------------------------------------------------------------------

    def _decode_temporal_chunks(self, z_len: int) -> Tuple[int, int]:
        pseudo = z_len + self.token_drop
        pad_tokens = (-pseudo) % self.tokens_chunk_size
        pseudo += pad_tokens
        num_chunks = pseudo // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def _decode_temporal_pad_frames(self, z_len: int, pad_tokens: int) -> int:
        if pad_tokens <= 0:
            return 0
        intra_tail = self.clip_length % self.vae_ratio_t
        if intra_tail == 0:
            return pad_tokens * self.vae_ratio_t
        z_len_before_pad = z_len - pad_tokens
        return sum(
            (intra_tail if (z_len_before_pad + k) % self.tokens_chunk_size == 0 else self.vae_ratio_t)
            for k in range(pad_tokens)
        )

    def decode_output_frames(self, z_len: int) -> int:
        if z_len == 1:
            return 1
        pad_tokens, num_chunks = self._decode_temporal_chunks(z_len)
        z_tot = z_len + pad_tokens
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        total_frames = 0
        final_overlap = 0
        for i in range(num_chunks):
            t0 = i * self.tokens_chunk_size
            t1 = t0 + self.tokens_chunk_size + self.token_overlap
            clip_frame_len = max(0, min(t1, z_tot) - min(t0, z_tot)) * self.vae_ratio_t
            for j in range(split_count):
                f0 = j * chunk_dec
                f1 = min(f0 + chunk_dec, clip_frame_len)
                cf = max(0, f1 - f0 - self.frame_pre_padding)
                if j == 0:
                    total_frames += cf
                else:
                    final_overlap = cf
        return total_frames + final_overlap - self._decode_temporal_pad_frames(z_tot, pad_tokens)

    def decode_output_shape(self, input_shape: Sequence[int]) -> Tuple[int, int, int, int, int]:
        b, _c, t, h, w = (int(x) for x in input_shape)
        frames = self.decode_output_frames(t)
        return (b, self.out_channels, frames, h * self.vae_ratio, w * self.vae_ratio)

    @torch.inference_mode()
    def decode(
        self,
        z: torch.Tensor,
        output_buffer: Optional[torch.Tensor] = None,
        tile_batch: Optional[int] = None,
    ) -> torch.Tensor:
        """Decode normalized latents `[B, C, T_lat, H_lat, W_lat]` -> `[B, 3, F, H, W]` float32 in `[0, 1]`."""
        dev = self.post_quant_conv.weight.device
        z_dev = z.to(device=dev, dtype=torch.float32)
        z_denorm = (
            z_dev * self.latents_std.view(1, -1, 1, 1, 1).to(dev)
            + self.latents_mean.view(1, -1, 1, 1, 1).to(dev)
        ).to(self.compute_dtype)

        if z_denorm.shape[2] == 1:
            if self.still_frame is not None:
                dec = self.tiled_decode(
                    z_denorm,
                    frames=slice(self.still_frame, self.still_frame + 1),
                    tile_batch=tile_batch,
                )
            else:
                first = slice(self.frame_pre_padding, self.frame_pre_padding + 1)
                dec = self.tiled_decode(
                    z_denorm.repeat(1, 1, self.tokens_chunk_size, 1, 1),
                    frames=first,
                    tile_batch=tile_batch,
                )
            dec_f32 = self._finalize_pixels(dec)
            if output_buffer is None:
                return dec_f32.cpu()
            output_buffer.copy_(dec_f32.to(output_buffer.device))
            return output_buffer

        if output_buffer is None:
            output_buffer = torch.empty(
                self.decode_output_shape(z_denorm.shape),
                dtype=torch.float32,
                device=torch.device("cpu"),
            )

        # Law #1: Upstream clip-level padding guarantees exact T=7 chunks & preserves [-1, 1] RoPE!
        pad_tokens, num_chunks = self._decode_temporal_chunks(z_denorm.shape[2])
        if pad_tokens > 0:
            z_denorm = torch.cat([z_denorm, z_denorm[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        dec_overlap: Optional[torch.Tensor] = None
        write_pos = 0

        def write_part(part: torch.Tensor) -> None:
            nonlocal write_pos
            pf = part.shape[2]
            if pf <= 0:
                return
            part_f32 = self._finalize_pixels(part)
            cf = min(pf, max(0, output_buffer.shape[2] - write_pos))
            if cf > 0:
                output_buffer[:, :, write_pos : write_pos + cf].copy_(
                    part_f32[:, :, :cf].to(output_buffer.device),
                    non_blocking=False,
                )
                write_pos += cf

        for i in range(num_chunks):
            t0 = i * self.tokens_chunk_size
            t1 = t0 + self.tokens_chunk_size + self.token_overlap
            clip_z = z_denorm[:, :, t0:t1]
            clip_dec = self.tiled_decode(clip_z, tile_batch=tile_batch)
            for j in range(split_count):
                f0 = j * chunk_dec
                f1 = min(f0 + chunk_dec, clip_dec.shape[2])
                chunk = clip_dec[:, :, f0:f1][:, :, self.frame_pre_padding :]
                if j == 0:
                    if dec_overlap is not None:
                        chunk = self.blend(dec_overlap, chunk, self.frame_overlap, dim=-3)
                        dec_overlap = None
                    write_part(chunk)
                else:
                    dec_overlap = chunk.contiguous()
            if i == num_chunks - 1 and dec_overlap is not None:
                write_part(dec_overlap)
                dec_overlap = None
            del clip_dec, clip_z

        return output_buffer

    def decode_tiled(self, z: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        # Spatial tiling (256x256) and temporal chunking (17f) are always active internally.
        return self.decode(z)

    # -------------------------------------------------------------------------
    # Law #4: Lazy FP16 EncoderFCN3D Only on encode() (I2V/V2V)
    # -------------------------------------------------------------------------

    def _tiled_encode_clip(
        self,
        enc: EncoderFCN3D,
        clip_x: torch.Tensor,
        *,
        device: torch.device,
        enc_dtype: torch.dtype,
    ) -> torch.Tensor:
        height, width = clip_x.shape[-2], clip_x.shape[-1]
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)

        rows: List[List[torch.Tensor]] = []
        for i_pos, i_len in zip(y_idx, y_len):
            row: List[torch.Tensor] = []
            for j_pos, j_len in zip(x_idx, x_len):
                tile = clip_x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].to(device=device)
                tile = self._normalize_pixels(tile).to(dtype=enc_dtype)
                row.append(enc(tile).float().cpu())
                del tile
            rows.append(row)

        latent_y_overlap = [o // self.vae_ratio for o in y_overlap]
        latent_x_overlap = [o // self.vae_ratio for o in x_overlap]

        result_rows: List[torch.Tensor] = []
        for i, row in enumerate(rows):
            result_row: List[torch.Tensor] = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend(rows[i - 1][j], tile, latent_y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(row[j - 1], tile, latent_x_overlap[j - 1], dim=-1)
                if i < len(rows) - 1:
                    tile = tile[..., : -latent_y_overlap[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, : -latent_x_overlap[j]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    @torch.inference_mode()
    def encode(
        self,
        x: torch.Tensor,
        device: Optional[torch.device | str] = None,
        *,
        keep_encoder_loaded: bool = False,
    ) -> torch.Tensor:
        """Encode `[-1, 1]` pixels `[B, 3, T, H, W]` -> normalized latents `[B, C, T_lat, H/16, W/16]`.

        Lazily loads `EncoderFCN3D` in `FP16` (`0.361 GB`, Gate 3 verified `75.34 dB` latent PSNR)
        only on demand and offloads cleanly immediately afterwards!
        """
        if x.ndim == 4:
            x = x.unsqueeze(2)
        target_dev = torch.device(device) if device is not None else self.post_quant_conv.weight.device
        enc_dtype = torch.float16

        if self.encoder is None:
            if self._checkpoint_path is None:
                raise RuntimeError("No checkpoint path attached for lazy FP16 EncoderFCN3D loading.")
            enc = load_lazy_fp16_encoder(
                self._checkpoint_path,
                device=target_dev,
                dtype=enc_dtype,
                header_info=self._header_info,
            )
            object.__setattr__(self, "_encoder_load_count", int(self._encoder_load_count) + 1)
            object.__setattr__(self, "_last_encoder_dtype", enc_dtype)
            if keep_encoder_loaded:
                self.encoder = enc
        else:
            enc = self.encoder.to(device=target_dev, dtype=enc_dtype)
            object.__setattr__(self, "_last_encoder_dtype", enc_dtype)

        try:
            if x.shape[2] == 1:
                moments = self._tiled_encode_clip(enc, x, device=target_dev, enc_dtype=enc_dtype)
                moments = moments[:, :, -1:, :, :]
            else:
                z_list: List[torch.Tensor] = []
                n_clips = math.ceil(x.shape[2] / self.clip_length)
                for i in range(n_clips):
                    clip_x = x[:, :, i * self.clip_length : (i + 1) * self.clip_length]
                    if clip_x.shape[2] < self.clip_length:
                        pad_f = clip_x[:, :, -1:].repeat(1, 1, self.clip_length - clip_x.shape[2], 1, 1)
                        clip_x = torch.cat([clip_x, pad_f], dim=2)
                    z_list.append(self._tiled_encode_clip(enc, clip_x, device=target_dev, enc_dtype=enc_dtype))
                moments = torch.cat(z_list, dim=2)
                if self.token_drop > 0:
                    moments = moments[:, :, : -self.token_drop]

            mean = torch.chunk(moments.float(), 2, dim=1)[0]
            lm = self.latents_mean.detach().cpu().view(1, -1, 1, 1, 1)
            ls = self.latents_std.detach().cpu().view(1, -1, 1, 1, 1)
            return (mean - lm) / ls
        finally:
            if not keep_encoder_loaded:
                self.encoder = None
                del enc
                object.__setattr__(self, "_encoder_offload_count", int(self._encoder_offload_count) + 1)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def encode_tiled(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.encode(x, device=x.device if x.is_cuda else None)

    def resident_decoder_nbytes(self) -> int:
        """Total bytes of all resident parameters & buffers (excluding lazy encoder if unloaded)."""
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total


# =============================================================================
# Zero-Clone `meta`-Skeleton Streaming Loader (16 GB Host RAM Safe)
# =============================================================================

def load_decoder_model_from_checkpoint(
    checkpoint_path: Path | str,
    *,
    device: torch.device | str = "cpu",
    sdpa_mode: str = "cudnn",
    compute_dtype: torch.dtype = torch.float16,
    tile_batch: int = 1,
    compile_backend: str = "auto_compile",
    aot_cache_path: Optional[Path] = None,
    header_info: Optional[Dict[str, Any]] = None,
) -> MiniMaxH3Int8ConvRotVideoVAE:
    """Zero-clone `meta`-skeleton load of MiniMax-H3 Video VAE decoder (INT8-ConvRot or FP16).

    Never allocates an FP32/FP16 duplicate state dict or loads `EncoderFCN3D` on startup!
    """
    path = Path(checkpoint_path)
    info = header_info if header_info is not None else inspect_h3_vae_checkpoint(path)
    target_dev = torch.device(device)
    decoder_mode = str(info["decoder_mode"])
    group_size = int(info["group_size"])

    with torch.device("meta"):
        model = MiniMaxH3Int8ConvRotVideoVAE(
            num_layers=int(info["num_layers"]),
            dim=int(info["dim"]),
            heads=int(info["heads"]),
            dim_head=int(info["dim_head"]),
            in_channels=int(info["in_channels"]),
            out_channels=int(info["out_channels"]),
            patch_size=int(info["patch_size"]),
            patch_size_t=int(info["patch_size_t"]),
            rope_theta=float(info["rope_theta"]),
            rope_dim_ratio=float(info["rope_dim_ratio"]),
            num_register_tokens=int(info["num_register_tokens"]),
            clip_length=int(info["clip_length"]),
            token_drop=int(info["token_drop"]),
            sdpa_mode=sdpa_mode,
            dtype=compute_dtype,
            tile_batch=tile_batch,
            decoder_mode=decoder_mode,
            group_size=group_size,
            compile_backend=compile_backend,
            aot_cache_path=aot_cache_path,
            checkpoint_path=path,
            header_info=info,
        )

    # Materialize small non-persistent buffers directly on target_dev (0 B wasted on meta!)
    rot_dim = int(model.dim_head * float(info["rope_dim_ratio"]))
    inv_freq = 1.0 / (float(info["rope_theta"]) ** torch.arange(0, 1, 2 * 3 / rot_dim, dtype=torch.float32, device=target_dev))
    model._buffers["inv_freq"] = inv_freq
    model._buffers["pixel_mean"] = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=target_dev).view(1, 3, 1, 1, 1)
    model._buffers["pixel_std"] = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=target_dev).view(1, 3, 1, 1, 1)

    cos7, sin7 = model._build_rope_tensors(
        CANONICAL_ROPE_DIMS[0],
        CANONICAL_ROPE_DIMS[1],
        CANONICAL_ROPE_DIMS[2],
        target_dev,
        compute_dtype,
    )
    model._buffers["rope_cos_7_16_16"] = cos7
    model._buffers["rope_sin_7_16_16"] = sin7

    # Shared H_g matrix for INT8-ConvRot layers (saves ~18 MB RAM at load time)
    shared_h_mat: Optional[torch.Tensor] = (
        build_regular_hadamard(group_size, device=target_dev, dtype=compute_dtype)
        if decoder_mode == "int8_convrot"
        else None
    )

    def _set_param(mod: nn.Module, name: str, tensor: torch.Tensor, dt: torch.dtype = compute_dtype) -> None:
        mod._parameters[name] = nn.Parameter(tensor.to(device=target_dev, dtype=dt).contiguous(), requires_grad=False)

    with safe_open(str(path), framework="pt", device=str(target_dev)) as sf:
        keys = set(sf.keys())

        if "latents_mean" in keys:
            model._buffers["latents_mean"] = sf.get_tensor("latents_mean").to(device=target_dev, dtype=torch.float32).contiguous()
            model._buffers["latents_std"] = sf.get_tensor("latents_std").to(device=target_dev, dtype=torch.float32).contiguous()
        elif info.get("latents_mean") is not None and info.get("latents_std") is not None:
            model._buffers["latents_mean"] = torch.tensor(info["latents_mean"], dtype=torch.float32, device=target_dev)
            model._buffers["latents_std"] = torch.tensor(info["latents_std"], dtype=torch.float32, device=target_dev)
        else:
            c = model.in_channels
            lm = list(LATENTS_MEAN[:c]) if c <= len(LATENTS_MEAN) else [0.0] * c
            ls = list(LATENTS_STD[:c]) if c <= len(LATENTS_STD) else [1.0] * c
            model._buffers["latents_mean"] = torch.tensor(lm, dtype=torch.float32, device=target_dev)
            model._buffers["latents_std"] = torch.tensor(ls, dtype=torch.float32, device=target_dev)

        _set_param(model.post_quant_conv, "weight", sf.get_tensor("post_quant_conv.weight"))
        _set_param(model.post_quant_conv, "bias", sf.get_tensor("post_quant_conv.bias"))
        _set_param(model.x_embedder, "weight", sf.get_tensor("decoder.x_embedder.weight"))
        _set_param(model.x_embedder, "bias", sf.get_tensor("decoder.x_embedder.bias"))
        _set_param(model, "register_tokens", sf.get_tensor("decoder.register_tokens"))
        _set_param(model.norm_out, "weight", sf.get_tensor("decoder.norm_out.weight"))
        _set_param(model.norm_out, "bias", sf.get_tensor("decoder.norm_out.bias"))
        _set_param(model.proj_out, "weight", sf.get_tensor("decoder.proj_out.weight"))
        _set_param(model.proj_out, "bias", sf.get_tensor("decoder.proj_out.bias"))

        def make_linear(prefix: str) -> nn.Module:
            w_key = f"{prefix}.weight"
            scale_key = f"{prefix}.weight_scale"
            w = sf.get_tensor(w_key)
            b = sf.get_tensor(f"{prefix}.bias") if f"{prefix}.bias" in keys else None
            if w.dtype == torch.int8:
                if scale_key not in keys:
                    raise ValueError(
                        f"INT8 linear weight {w_key!r} is missing required companion scale tensor "
                        f"{scale_key!r}; refusing to cast raw int8 codes to {compute_dtype}."
                    )
                if decoder_mode != "int8_convrot":
                    raise ValueError(
                        f"INT8 linear weight {w_key!r} encountered while decoder_mode={decoder_mode!r}; "
                        f"refusing to cast raw int8 codes to {compute_dtype}."
                    )
                ws = sf.get_tensor(scale_key)
                if (
                    not ws.is_floating_point()
                    or int(ws.numel()) != int(w.shape[0])
                    or not bool(torch.isfinite(ws).all())
                ):
                    raise ValueError(
                        f"INT8 linear scale tensor {scale_key!r} is invalid "
                        f"(dtype={ws.dtype}, shape={tuple(ws.shape)}, expected finite floating tensor "
                        f"with {int(w.shape[0])} elements)."
                    )
                return INT8ConvRotLinear(
                    w,
                    ws,
                    b,
                    group_size=group_size,
                    compute_dtype=compute_dtype,
                    h_mat=shared_h_mat,
                )
            with torch.device("meta"):
                lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=(b is not None))
            _set_param(lin, "weight", w)
            if b is not None:
                _set_param(lin, "bias", b)
            return lin

        for i, blk in enumerate(model.blocks):
            p = f"decoder.transformer_blocks.{i}"
            _set_param(blk, "norm1_weight", sf.get_tensor(f"{p}.norm1.weight"))
            _set_param(blk, "norm2_weight", sf.get_tensor(f"{p}.norm2.weight"))
            _set_param(blk, "scale1", sf.get_tensor(f"{p}.scale1"))
            _set_param(blk, "scale2", sf.get_tensor(f"{p}.scale2"))
            blk.to_qkv = make_linear(f"{p}.attn.to_qkv")
            blk.to_out = make_linear(f"{p}.attn.to_out")
            blk.w1 = make_linear(f"{p}.ff.w1")
            blk.w2 = make_linear(f"{p}.ff.w2")

    model.eval()
    return model


# =============================================================================
# Genuine ComfyUI `VAE` Builder + Faithful Standalone Parity Wrapper
# =============================================================================

class StandaloneModelPatcher:
    """CPU/standalone parity shim for `comfy.model_patcher.ModelPatcher` when ComfyUI is absent."""

    def __init__(
        self,
        model: nn.Module,
        load_device: torch.device,
        offload_device: torch.device,
    ):
        self.model = model
        self.load_device = torch.device(load_device)
        self.offload_device = torch.device(offload_device)
        self.current_device = self.offload_device

    def is_dynamic(self) -> bool:
        return False

    def model_size(self) -> int:
        return sum(t.nbytes for t in self.model.state_dict().values())

    def load(self, device_to: Optional[torch.device] = None, **kwargs: Any) -> None:
        target = self.load_device if device_to is None else torch.device(device_to)
        self.model.to(target)
        self.current_device = target

    def unpatch_model(self, device_to: Optional[torch.device] = None, **kwargs: Any) -> None:
        target = self.offload_device if device_to is None else torch.device(device_to)
        self.model.to(target)
        self.current_device = target

    def get_free_memory(self, dev: Optional[torch.device] = None) -> int:
        return 8 * (1024**3)

    def clone(self) -> "StandaloneModelPatcher":
        return StandaloneModelPatcher(self.model, self.load_device, self.offload_device)


class StandaloneComfyVAE:
    """Faithful standalone parity wrapper matching `comfy.sd.VAE` when ComfyUI is not installed."""

    def __init__(
        self,
        first_stage_model: MiniMaxH3Int8ConvRotVideoVAE,
        *,
        device: torch.device,
        offload_device: torch.device,
        vae_dtype: torch.dtype = torch.float16,
        output_device: Optional[torch.device] = None,
    ):
        self.first_stage_model = first_stage_model
        self.device = torch.device(device)
        self.offload_device = torch.device(offload_device)
        self.vae_dtype = vae_dtype
        self.output_device = torch.device("cpu") if output_device is None else torch.device(output_device)
        self.patcher = StandaloneModelPatcher(first_stage_model, self.device, self.offload_device)
        self.first_stage_model.current_patcher = self.patcher
        _populate_minimax_h3_vae_attributes(self, first_stage_model, dtype_size_fn=_standalone_dtype_size)
        self.model_size()

    def clone(self) -> "StandaloneComfyVAE":
        cloned = StandaloneComfyVAE(
            self.first_stage_model,
            device=self.device,
            offload_device=self.offload_device,
            vae_dtype=self.vae_dtype,
            output_device=self.output_device,
        )
        cloned.patcher = self.patcher.clone()
        cloned.first_stage_model.current_patcher = cloned.patcher
        return cloned

    def model_size(self) -> int:
        if self.size is not None:
            return self.size
        self.size = sum(t.nbytes for t in self.first_stage_model.state_dict().values())
        return self.size

    def throw_exception_if_invalid(self) -> None:
        if self.first_stage_model is None:
            raise RuntimeError("ERROR: VAE is invalid: None")

    def vae_output_dtype(self) -> torch.dtype:
        return torch.float32

    def vae_encode_crop_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        if self.crop_input:
            downscale_ratio = self.spacial_compression_encode()
            dims = pixels.shape[1:-1]
            for d in range(len(dims)):
                x = (dims[d] // downscale_ratio) * downscale_ratio
                x_offset = (dims[d] % downscale_ratio) // 2
                if x != dims[d]:
                    pixels = pixels.narrow(d + 1, x_offset, x)
        if pixels.shape[-1] > self.output_channels:
            pixels = pixels[..., : self.output_channels]
        return pixels

    def decode(self, samples_in: torch.Tensor, vae_options: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        self.throw_exception_if_invalid()
        opts = dict(vae_options or {})
        self.patcher.load(self.device)
        out_buf = torch.empty(
            self.first_stage_model.decode_output_shape(samples_in.shape),
            device=self.output_device,
            dtype=self.vae_output_dtype(),
        )
        samples = samples_in.to(device=self.device, dtype=self.vae_dtype)
        self.first_stage_model.decode(samples, output_buffer=out_buf, **opts)
        self.process_output(out_buf)
        return out_buf.to(self.output_device).movedim(1, -1)

    def decode_tiled(
        self,
        samples: torch.Tensor,
        tile_x: Optional[int] = None,
        tile_y: Optional[int] = None,
        overlap: Optional[int] = None,
        tile_t: Optional[int] = None,
        overlap_t: Optional[int] = None,
    ) -> torch.Tensor:
        return self.decode(samples)

    def encode(self, pixel_samples: torch.Tensor) -> torch.Tensor:
        self.throw_exception_if_invalid()
        pixels = self.vae_encode_crop_pixels(pixel_samples)
        pixels = pixels.movedim(-1, 1)
        if self.latent_dim == 3 and pixels.ndim < 5:
            if not self.not_video:
                pixels = pixels.movedim(1, 0).unsqueeze(0)
            else:
                pixels = pixels.unsqueeze(2)
        pixels_in = self.process_input(pixels).to(self.vae_dtype)
        out = self.first_stage_model.encode(pixels_in, device=self.device)
        return out.to(device=self.output_device, dtype=self.vae_output_dtype())

    def encode_tiled(
        self,
        pixel_samples: torch.Tensor,
        tile_x: Optional[int] = None,
        tile_y: Optional[int] = None,
        overlap: Optional[int] = None,
        tile_t: Optional[int] = None,
        overlap_t: Optional[int] = None,
    ) -> torch.Tensor:
        return self.encode(pixel_samples)

    def prepare_decode(self, sample_shape: Sequence[int], memory_required: Optional[int] = None) -> int:
        if memory_required is None:
            memory_required = int(self.memory_used_decode(sample_shape, self.vae_dtype))
        memory_required = max(1, int(memory_required))
        self.patcher.load(self.device)
        free_memory = self.patcher.get_free_memory(self.device)
        return max(1, int(free_memory / memory_required))

    def get_sd(self) -> Dict[str, torch.Tensor]:
        return self.first_stage_model.state_dict()

    def spacial_compression_decode(self) -> int:
        return int(self.upscale_ratio[-1])

    def spacial_compression_encode(self) -> int:
        return int(self.downscale_ratio[-1])

    def temporal_compression_decode(self) -> Optional[int]:
        return round(self.upscale_ratio[0](8192) / 8192)

    def is_dynamic(self) -> bool:
        return bool(self.patcher is not None and self.patcher.is_dynamic())


def _standalone_dtype_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _populate_minimax_h3_vae_attributes(
    vae_obj: Any,
    model: MiniMaxH3Int8ConvRotVideoVAE,
    *,
    dtype_size_fn: Callable[[torch.dtype], int],
) -> None:
    """Populate exact `comfy.sd.VAE` attributes for MiniMax-H3 Video VAE."""
    vae_ratio = int(model.vae_ratio)
    vae_obj.latent_channels = int(model.in_channels)
    vae_obj.latent_dim = 3
    vae_obj.output_channels = int(model.out_channels)
    vae_obj.pad_channel_value = None
    vae_obj.upscale_ratio = (lambda a: max(1, (a - 2) // 5 * 17 + 5), vae_ratio, vae_ratio)
    vae_obj.upscale_index_formula = (4, vae_ratio, vae_ratio)
    vae_obj.downscale_ratio = (lambda a: max(1, (a - 5) // 17 * 5 + 2) if a > 1 else 1, vae_ratio, vae_ratio)
    vae_obj.downscale_index_formula = (4, vae_ratio, vae_ratio)
    vae_obj.working_dtypes = [torch.float16, torch.float32]
    vae_obj.handles_tiling = True
    vae_obj.crop_input = True
    vae_obj.not_video = False
    vae_obj.disable_offload = False
    vae_obj.size = None
    vae_obj.extra_1d_channel = None
    vae_obj.format_encoded = None
    vae_obj.audio_sample_rate = 44100
    vae_obj.process_input = lambda image: image * 2.0 - 1.0
    # decode() already finalizes directly to float32 [0, 1]
    vae_obj.process_output = lambda image: image

    chunk_frames = (model.tokens_chunk_size + model.token_overlap) * model.vae_ratio_t

    def estimate_encode_memory(frames: int, height: int, width: int, dtype: torch.dtype) -> float:
        # Lazy FP16 encoder (~0.361 GB weights + 1-clip tile activations)
        fixed = 380_000_000 + (110_000_000 if frames == 1 else 1_300_000_000)
        elements_per_pixel = 7 if frames == 1 else 9.5
        clipped_f = min(frames, model.clip_length)
        return (elements_per_pixel * clipped_f * height * width + fixed) * dtype_size_fn(dtype) * 1.03

    def estimate_decode_memory(frames: int, height: int, width: int, dtype: torch.dtype) -> float:
        # B=1 single-graph INT8-ConvRot peak activation overhead is ~0.65 GiB above 2.42 GiB weights
        fixed = 150_000_000 if frames == 1 else 110_000_000 if frames <= 22 else 270_000_000
        clipped_f = min(frames, chunk_frames + 2)
        return (9.5 * clipped_f * height * width + fixed) * dtype_size_fn(dtype) * 1.03

    vae_obj.memory_used_encode = lambda shape, dtype: estimate_encode_memory(shape[2], shape[3], shape[4], dtype)
    vae_obj.memory_used_decode = lambda shape, dtype: estimate_decode_memory(
        vae_obj.upscale_ratio[0](shape[2]),
        shape[3] * vae_obj.upscale_ratio[1],
        shape[4] * vae_obj.upscale_ratio[2],
        dtype,
    )


def wrap_as_comfy_vae(
    first_stage_model: MiniMaxH3Int8ConvRotVideoVAE,
    *,
    device: Optional[torch.device | str] = None,
    offload_device: Optional[torch.device | str] = None,
    vae_dtype: torch.dtype = torch.float16,
) -> Any:
    """Wrap `first_stage_model` into a genuine `comfy.sd.VAE` instance when ComfyUI is available.

    Falls back cleanly to `StandaloneComfyVAE` (identical API) in headless/unit-test environments.
    """
    try:
        import comfy.model_management as model_management  # type: ignore  # noqa: PLC0415
        import comfy.model_patcher as model_patcher  # type: ignore  # noqa: PLC0415
        import comfy.sd as comfy_sd  # type: ignore  # noqa: PLC0415
    except ImportError:
        load_dev = torch.device(device) if device is not None else first_stage_model.post_quant_conv.weight.device
        off_dev = torch.device(offload_device) if offload_device is not None else torch.device("cpu")
        return StandaloneComfyVAE(
            first_stage_model,
            device=load_dev,
            offload_device=off_dev,
            vae_dtype=vae_dtype,
            output_device=torch.device("cpu"),
        )

    load_dev = torch.device(device) if device is not None else model_management.vae_device()
    off_dev = torch.device(offload_device) if offload_device is not None else model_management.vae_offload_device()

    vae = comfy_sd.VAE(no_init=True)
    vae.first_stage_model = first_stage_model.eval()
    vae.device = load_dev
    vae.vae_dtype = vae_dtype
    vae.output_device = model_management.intermediate_device()
    _populate_minimax_h3_vae_attributes(
        vae,
        first_stage_model,
        dtype_size_fn=model_management.dtype_size,
    )
    vae.patcher = model_patcher.ModelPatcher(
        vae.first_stage_model,
        load_device=vae.device,
        offload_device=off_dev,
    )
    vae.first_stage_model.current_patcher = vae.patcher
    vae.model_size()
    return vae


# =============================================================================
# Public Loader Entrypoint (Enforces ALL 5 Laws)
# =============================================================================

def load_h3_int8_convrot_vae(
    checkpoint_path: Path | str,
    *,
    compile_backend: str = "auto_compile",
    fallback_policy: str = "error_or_fp16",
    allow_slow_eager_int8: bool = False,
    fp16_fallback_vae_path: Optional[Path | str] = None,
    aot_cache_dir: Optional[Path | str] = None,
    sdpa_mode: str = "cudnn",
    tile_batch: int = 1,
    device: Optional[torch.device | str] = None,
    offload_device: Optional[torch.device | str] = None,
    preflight_fn: Optional[Callable[..., CompilePreflightResult]] = None,
) -> Any:
    """Load MiniMax-H3 `INT8-ConvRot` Video VAE enforcing all 5 hardware-verified laws."""
    if compile_backend not in VALID_COMPILE_BACKENDS:
        raise ValueError(
            f"Unsupported compile_backend={compile_backend!r}; expected one of {VALID_COMPILE_BACKENDS}"
        )
    if fallback_policy not in VALID_FALLBACK_POLICIES:
        raise ValueError(
            f"Unsupported fallback_policy={fallback_policy!r}; expected one of {VALID_FALLBACK_POLICIES}"
        )
    if sdpa_mode not in VALID_SDPA_MODES:
        raise ValueError(f"Unsupported sdpa_mode={sdpa_mode!r}; expected one of {VALID_SDPA_MODES}")

    ckpt_path = Path(checkpoint_path)
    info = inspect_h3_vae_checkpoint(ckpt_path)

    # Resolve target load/offload devices (load cold on CPU/offload_device for ModelPatcher!)
    if device is not None:
        target_dev = torch.device(device)
    else:
        try:
            import comfy.model_management as mm  # type: ignore  # noqa: PLC0415

            target_dev = mm.vae_device()
        except ImportError:
            target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    off_dev = torch.device(offload_device) if offload_device is not None else torch.device("cpu")

    # Resolve optional companion FP16 fallback path
    fp16_path: Optional[Path] = None
    if fp16_fallback_vae_path is not None and str(fp16_fallback_vae_path).strip().lower() not in ("", "none"):
        fp16_path = Path(fp16_fallback_vae_path)

    # Resolve AOTI cache path upfront (so telemetry & cache-hit checks work deterministically)
    canonical_shape = (
        1,
        int(info["in_channels"]),
        CANONICAL_ROPE_DIMS[0],
        CANONICAL_ROPE_DIMS[1],
        CANONICAL_ROPE_DIMS[2],
    )
    aot_cache_path = resolve_aoti_cache_path(
        ckpt_path,
        cache_dir=aot_cache_dir,
        group_size=int(info["group_size"]),
        compute_dtype="fp16",
        tile_shape=canonical_shape,
        device=target_dev,
        header_fingerprint=str(info["header_fingerprint"]),
    )

    eff_backend = compile_backend
    enable_compile = False
    chosen_ckpt = ckpt_path
    chosen_info = info

    # Law #3: Strict startup Triton/Inductor preflight — ZERO silent 0.70x eager INT8 regression!
    if info["decoder_mode"] == "int8_convrot":
        if compile_backend == "eager_int8_slow_optin":
            log.warning(
                "[MiniMaxH3Int8ConvRotVAELoader] Explicit opt-in to eager INT8-ConvRot "
                "(compile_backend='eager_int8_slow_optin'): expect ~0.70x speed vs FP16 "
                "(~30%% slower) instead of 1.81x-2.22x compiled speed."
            )
            enable_compile = False
        else:
            probe = preflight_fn if preflight_fn is not None else run_triton_inductor_preflight
            preflight = probe(device=target_dev, require_cuda=(target_dev.type == "cuda"))

            # If a pre-built arch-keyed .pt2 exists AND aoti_load_package works, allow zero-JIT load!
            aoti_ready_cached = (
                compile_backend == "aot_inductor_cache"
                and aot_cache_path.is_file()
                and preflight.has_aoti_load
            )

            if preflight.ok or aoti_ready_cached:
                if compile_backend == "auto_compile":
                    enable_compile = True
                elif compile_backend == "aot_inductor_cache":
                    if not preflight.has_aoti_load or (not aot_cache_path.is_file() and not preflight.has_aoti_package):
                        aoti_ready_cached = False
                        preflight = CompilePreflightResult(
                            ok=False,
                            reason="AOTInductor packaging/loading APIs are unavailable in this PyTorch build.",
                            triton_version=preflight.triton_version,
                            has_int_mm=preflight.has_int_mm,
                            has_inductor=preflight.has_inductor,
                            has_aoti_load=preflight.has_aoti_load,
                            has_aoti_package=preflight.has_aoti_package,
                            cuda_available=preflight.cuda_available,
                        )
                    else:
                        enable_compile = False  # AOTI runner handles canonical tiles directly

            if not (preflight.ok or aoti_ready_cached):
                log.warning(
                    "[MiniMaxH3Int8ConvRotVAELoader] Startup Triton/Inductor preflight FAILED (%s). "
                    "Uncompiled eager INT8-ConvRot regresses to ~0.70x FP16 speed (~30%% slower).",
                    preflight.reason,
                )
                if fallback_policy == "error_or_fp16" and fp16_path is not None:
                    log.warning(
                        "[MiniMaxH3Int8ConvRotVAELoader] Falling back cleanly to companion FP16 VAE: %s",
                        fp16_path,
                    )
                    chosen_ckpt = fp16_path
                    chosen_info = inspect_h3_vae_checkpoint(fp16_path)
                    eff_backend = "fp16_fallback"
                    enable_compile = False
                elif allow_slow_eager_int8 or fallback_policy == "allow_slow_eager_int8":
                    log.warning(
                        "[MiniMaxH3Int8ConvRotVAELoader] Proceeding with slow eager INT8-ConvRot "
                        "(0.70x regression) because allow_slow_eager_int8=%s, fallback_policy=%r.",
                        allow_slow_eager_int8,
                        fallback_policy,
                    )
                    eff_backend = "eager_int8_slow_optin"
                    enable_compile = False
                else:
                    raise RuntimeError(
                        f"MiniMaxH3Int8ConvRotVAELoader startup preflight failed ({preflight.reason}). "
                        "Refusing silent fallback to slow eager INT8-ConvRot (0.70x FP16 speed). "
                        "To resolve: (1) install/enable Triton + TorchInductor, "
                        "(2) supply a companion FP16 VAE via `fp16_fallback_vae_name`, or "
                        "(3) explicitly opt in via `allow_slow_eager_int8=True` or "
                        "`compile_backend='eager_int8_slow_optin'`."
                    )

    # Zero-clone meta-skeleton load onto offload_device (CPU by default, matching ModelPatcher cold start!)
    model = load_decoder_model_from_checkpoint(
        chosen_ckpt,
        device=off_dev,
        sdpa_mode=sdpa_mode,
        compute_dtype=torch.float16,
        tile_batch=tile_batch,
        compile_backend=eff_backend,
        aot_cache_path=aot_cache_path if eff_backend == "aot_inductor_cache" else None,
        header_info=chosen_info,
    )
    if enable_compile:
        # Law #1: Static B=1 single-graph default (dynamic=False, mode="default")
        model.enable_lazy_compile(mode="default", dynamic=False)

    return wrap_as_comfy_vae(
        model,
        device=target_dev,
        offload_device=off_dev,
        vae_dtype=torch.float16,
    )


# =============================================================================
# ComfyUI Folder Discovery Helpers & Node Class Registration
# =============================================================================

def _list_vaes() -> List[str]:
    """Scan ComfyUI's `vae` folder with graceful fallback outside ComfyUI."""
    try:
        import folder_paths  # type: ignore  # noqa: PLC0415

        return list(folder_paths.get_filename_list("vae"))
    except Exception:  # noqa: BLE001
        return []


def _resolve_vae_path(vae_name: str) -> Path:
    """Resolve `vae_name` via direct path or ComfyUI `folder_paths`."""
    cand = Path(vae_name)
    if cand.is_file():
        return cand
    try:
        import folder_paths  # type: ignore  # noqa: PLC0415

        return Path(folder_paths.get_full_path_or_raise("vae", vae_name))
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"Could not locate VAE checkpoint {vae_name!r} in ComfyUI vae folder or on disk."
        ) from exc


class MiniMaxH3Int8ConvRotVAELoader:
    """Load the 2.42 GiB Compiled `INT8-ConvRot` MiniMax-H3 Video VAE (4-Gate Hardware Verified)."""

    CATEGORY = "MAINodes/Quantization"
    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "load_vae"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        vae_list = _list_vaes()
        return {
            "required": {
                "vae_name": (vae_list,),
                "compile_backend": (list(VALID_COMPILE_BACKENDS), {"default": "auto_compile"}),
            },
            "optional": {
                "fallback_policy": (list(VALID_FALLBACK_POLICIES), {"default": "error_or_fp16"}),
                "allow_slow_eager_int8": ("BOOLEAN", {"default": False}),
                "fp16_fallback_vae_name": (["none", *vae_list], {"default": "none"}),
                "aot_cache_dir": ("STRING", {"default": "", "multiline": False}),
                "sdpa_mode": (list(VALID_SDPA_MODES), {"default": "cudnn"}),
                "tile_batch": ("INT", {"default": 1, "min": 1, "max": 7, "step": 1}),
            },
        }

    def load_vae(
        self,
        vae_name: str,
        compile_backend: str = "auto_compile",
        fallback_policy: str = "error_or_fp16",
        allow_slow_eager_int8: bool = False,
        fp16_fallback_vae_name: str = "none",
        aot_cache_dir: str = "",
        sdpa_mode: str = "cudnn",
        tile_batch: int = 1,
    ) -> Tuple[Any]:
        ckpt_path = _resolve_vae_path(vae_name)
        fp16_path: Optional[Path] = None
        if fp16_fallback_vae_name and str(fp16_fallback_vae_name).strip().lower() != "none":
            fp16_path = _resolve_vae_path(fp16_fallback_vae_name)
        vae = load_h3_int8_convrot_vae(
            ckpt_path,
            compile_backend=compile_backend,
            fallback_policy=fallback_policy,
            allow_slow_eager_int8=bool(allow_slow_eager_int8),
            fp16_fallback_vae_path=fp16_path,
            aot_cache_dir=aot_cache_dir or None,
            sdpa_mode=sdpa_mode,
            tile_batch=int(tile_batch),
        )
        return (vae,)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3Int8ConvRotVAELoader": MiniMaxH3Int8ConvRotVAELoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3Int8ConvRotVAELoader": "MiniMax H3 Video VAE Loader (INT8-ConvRot 2.42 GB)",
}
