# SPDX-License-Identifier: GPL-3.0-or-later
"""Arc 3 Multi-Shot MiniMax-H3 Prior-Scene World-Memory Bridge ComfyUI Nodes.

Implements the verified Table 219aa (`GO_P06`) SM120 native-BF16 interface contract
for the 3 Arc 3 prior-scene memory nodes under `CATEGORY = "MAINodes/WorldMemory"`:

  1. `MAINodes_PlatoReadR512Projector`
     - Loads `platoread_stage1b_b30_svd_v1` (`43.16 MB`, 16 keys `{h}__A/B/mu_x/mu_y`).
     - Projects H3 Block-30 DiT features `[T, 5376]` -> 4-head `[T, 5120]` world-memory
       embeddings (`vit_emb`, `vit_ds0`, `vit_ds1`, `vit_ds2`, plus `concat_4head`).
  2. `MAINodes_PlatoKeyVLV4Bridge`
     - Loads `platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1` (`88.70 MB`, 41 keys).
     - Modes: `polish_5120 | vision_12816_plus_polish | text_12288 | mm_suffix_12288`.
  3. `MAINodes_Step4HolonomyGate`
     - Computes exact cosine distance + L2 distance between prior-scene reference
       `z_ref [N, 5120]` and Step-4 latent readout `z_step4 [N, 5120]`, returning
       `(cos_dist, l2_dist, pass_gate, status_json)` (Table 219aa AUROC = `0.9987`).

Safety & Lifecycle Guarantees:
  - Native `BF16` compute strictly enforced (with `FP32` 1D means/norms/biases/scales).
    `FP16` is explicitly forbidden because real MiniMax-H3 Block-30 features reach
    empirical kurtosis `kappa = 2,107` and `max|x| = 164,155 > 65,504` (FP16 max).
  - Fail-closed safetensors metadata `schema` and tensor inventory validation on load.
  - Zero-leak lifecycle: `keep_loaded=False` by default (`with torch.no_grad():`,
    explicit `del` + `gc.collect()` + `torch.cuda.empty_cache()` when CUDA is active).
  - 100% CPU-safe on import (gracefully guards `folder_paths` / `comfy.*` imports).
"""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

log = logging.getLogger("MAINodes.h3_world_memory_bridge")

# =============================================================================
# Constants & Verified Table 219aa Schema Contracts
# =============================================================================

CATEGORY_WORLD_MEMORY = "MAINodes/WorldMemory"

PLATOREAD_SCHEMA = "platoread_stage1b_b30_svd_v1"
PLATOREAD_DEFAULT_FILENAME = "platoread_stage1b_b30_h3_svd_r512.safetensors"
PLATOREAD_HEADS: Tuple[str, ...] = ("vit_emb", "vit_ds0", "vit_ds1", "vit_ds2")
PLATOREAD_HEAD_CHOICES: Tuple[str, ...] = ("all",) + PLATOREAD_HEADS
PLATOREAD_PROD_DIMS: Tuple[int, int, int] = (5376, 512, 5120)

PLATOKEY_V4_SCHEMA = "platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1"
PLATOKEY_V4_DEFAULT_FILENAME = "platokey_vl_v4_riemannian_qwen4_to_h3.safetensors"
PLATOKEY_V4_MODES: Tuple[str, ...] = (
    "polish_5120",
    "vision_12816_plus_polish",
    "text_12288",
    "mm_suffix_12288",
)

PLATOKEY_V4_TEXT_KEYS: Tuple[str, ...] = (
    "text.content_down.weight",
    "text.content_up.weight",
    "text.content_x_mean",
    "text.content_y_bias",
    "text.pos0_down.weight",
    "text.pos0_up.weight",
    "text.pos0_x_mean",
    "text.pos0_y_bias",
    "text.res_down.weight",
    "text.res_gate.weight",
    "text.res_norm.weight",
    "text.res_scale",
    "text.res_up.weight",
)

PLATOKEY_V4_VISION_KEYS: Tuple[str, ...] = (
    "vision.vision_end_vec",
    "vision.vision_start_vec",
    "vision.w_down",
    "vision.w_gate",
    "vision.w_out",
    "vision.w_up",
    "vision.w_val",
    "vision.x_inv_std",
    "vision.x_mean",
    "vision.y_mean",
)

PLATOKEY_V4_MM_SUFFIX_KEYS: Tuple[str, ...] = (
    "mm_suffix.w_down",
    "mm_suffix.w_gate",
    "mm_suffix.w_out",
    "mm_suffix.w_up",
    "mm_suffix.w_val",
    "mm_suffix.x_inv_std",
    "mm_suffix.x_mean",
    "mm_suffix.y_res_mean",
)

PLATOKEY_V4_POLISH_KEYS: Tuple[str, ...] = (
    "vision_polish.attn_norm_w",
    "vision_polish.ffn_norm_w",
    "vision_polish.in_norm_w",
    "vision_polish.w_ao",
    "vision_polish.w_down",
    "vision_polish.w_ffn_out",
    "vision_polish.w_gate",
    "vision_polish.w_qkv",
    "vision_polish.w_up",
    "vision_polish.w_val",
)

PLATOKEY_V4_REQUIRED_KEYS: Tuple[str, ...] = (
    PLATOKEY_V4_TEXT_KEYS
    + PLATOKEY_V4_VISION_KEYS
    + PLATOKEY_V4_MM_SUFFIX_KEYS
    + PLATOKEY_V4_POLISH_KEYS
)

HOLONOMY_POOL_MODES: Tuple[str, ...] = ("mean", "tokenwise_mean")
HOLONOMY_T219AA_AUROC_REF: float = 0.998724

SNAP_WORLD_MEMORY_SCHEMA: str = "snap_world_h3_memory_record_v1"
SNAP_WORLD_RECORD_KINDS: Tuple[str, ...] = (
    "set_snapshot",
    "location",
    "cast",
    "card",
    "production",
)
SNAP_WORLD_RECORD_MODES: Tuple[str, ...] = ("save", "load", "verify")
SNAP_WORLD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

FP16_MAX_VALUE: float = 65504.0
H3_B30_OBSERVED_KAPPA: float = 2107.19
H3_B30_OBSERVED_MAX_ABS: float = 164155.0

_CACHE_LOCK = threading.Lock()
_PLATOREAD_CACHE: Dict[Tuple[str, str], "PlatoReadR512Module"] = {}
_PLATOKEY_CACHE: Dict[Tuple[str, str], "PlatoKeyVLV4Module"] = {}


# =============================================================================
# Guardrails: Strict BF16 Enforcement, FP16 Refusal, Path & Cleanup Helpers
# =============================================================================

def ensure_bf16_compute_dtype(compute_dtype: str | torch.dtype = "bf16") -> torch.dtype:
    """Enforce native BF16 compute and explicitly forbid FP16 (H3 Block-30 κ=2,107 overflow)."""
    if compute_dtype is torch.float16 or (
        isinstance(compute_dtype, str) and compute_dtype.strip().lower() in ("fp16", "float16", "f16", "half")
    ):
        raise ValueError(
            "FP16 compute is explicitly forbidden for Arc 3 H3 world-memory nodes: "
            f"real MiniMax-H3 Block-30 features reach kappa={H3_B30_OBSERVED_KAPPA:.0f} and "
            f"max|x|={H3_B30_OBSERVED_MAX_ABS:.0f} > FP16 max ({FP16_MAX_VALUE:.0f}), causing Inf/NaN overflow. "
            "Use native BF16 ('bf16' / torch.bfloat16)."
        )
    if compute_dtype is torch.bfloat16 or (
        isinstance(compute_dtype, str) and compute_dtype.strip().lower() in ("bf16", "bfloat16")
    ):
        return torch.bfloat16
    raise ValueError(
        f"Unsupported compute_dtype={compute_dtype!r}; Arc 3 H3 world-memory nodes require native 'bf16'."
    )


def ensure_no_fp16_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    expected_last_dim: Optional[int] = None,
    allowed_ndims: Sequence[int] = (2, 3),
) -> torch.Tensor:
    """Validate an input tensor: forbid FP16, enforce finiteness and shape."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype == torch.float16:
        raise ValueError(
            f"{name} has dtype=torch.float16, which is forbidden for Arc 3 H3 world-memory nodes "
            f"(real H3 Block-30 features exceed FP16 max {FP16_MAX_VALUE:.0f} with kappa={H3_B30_OBSERVED_KAPPA:.0f}). "
            "Pass torch.bfloat16 (or torch.float32)."
        )
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor (BF16/FP32), got dtype={tensor.dtype}")
    if tensor.ndim not in allowed_ndims:
        raise ValueError(f"{name} must have ndim in {tuple(allowed_ndims)}, got shape={tuple(tensor.shape)}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty, got shape={tuple(tensor.shape)}")
    if expected_last_dim is not None and int(tensor.shape[-1]) != int(expected_last_dim):
        raise ValueError(
            f"{name} trailing dimension mismatch: expected {expected_last_dim}, got {int(tensor.shape[-1])} "
            f"(shape={tuple(tensor.shape)})"
        )
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf); refusing to propagate.")
    return tensor


def _resolve_checkpoint_path(path_or_name: str | Path, folder_candidates: Sequence[str] = ()) -> Path:
    """Resolve a direct file path or look it up via ComfyUI folder_paths if available."""
    cand = Path(path_or_name)
    if cand.is_file():
        return cand
    try:
        import folder_paths  # type: ignore

        for folder_name in folder_candidates:
            try:
                resolved = folder_paths.get_full_path(folder_name, str(path_or_name))
                if resolved and Path(resolved).is_file():
                    return Path(resolved)
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    raise FileNotFoundError(
        f"Could not locate checkpoint {str(path_or_name)!r} on disk or in ComfyUI folders {tuple(folder_candidates)}."
    )


def _release_device_memory() -> None:
    """Explicit zero-leak memory cleanup matching MAINodes low-VRAM lifecycle."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clear_world_memory_caches() -> Dict[str, int]:
    """Evict all cached PlatoRead and PlatoKey models and release memory."""
    with _CACHE_LOCK:
        pr_count = len(_PLATOREAD_CACHE)
        pk_count = len(_PLATOKEY_CACHE)
        _PLATOREAD_CACHE.clear()
        _PLATOKEY_CACHE.clear()
    _release_device_memory()
    return {"platoread_evicted": pr_count, "platokey_evicted": pk_count}


def get_world_memory_cache_stats() -> Dict[str, int]:
    """Return current number of cached models (used for zero-leak verification)."""
    with _CACHE_LOCK:
        return {
            "platoread_cached": len(_PLATOREAD_CACHE),
            "platokey_cached": len(_PLATOKEY_CACHE),
        }


# =============================================================================
# Fail-Closed Safetensors Header Inspectors (Meta/Header-Only, < 5 MB RAM)
# =============================================================================

def inspect_platoread_r512_checkpoint(
    path: str | Path,
    *,
    expected_dims: Optional[Tuple[int, int, int]] = None,
) -> Dict[str, Any]:
    """Validate `platoread_stage1b_b30_svd_v1` safetensors header without loading tensor data."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PlatoRead checkpoint not found: {p}")

    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        schema = meta.get("schema", "")
        if schema != PLATOREAD_SCHEMA:
            raise ValueError(
                f"Invalid PlatoRead schema={schema!r}; expected {PLATOREAD_SCHEMA!r} ({p.name})."
            )
        factor_dtype = meta.get("factor_dtype", "").strip().lower()
        if factor_dtype in ("fp16", "f16", "float16"):
            raise ValueError(
                f"PlatoRead checkpoint {p.name} declares forbidden factor_dtype={factor_dtype!r}; "
                "native 'bf16' is mandatory."
            )
        if factor_dtype != "bf16":
            raise ValueError(
                f"PlatoRead checkpoint {p.name} has factor_dtype={factor_dtype!r}; expected 'bf16'."
            )
        try:
            rank_meta = int(meta.get("rank", "0"))
        except ValueError as exc:
            raise ValueError(f"Invalid PlatoRead metadata rank={meta.get('rank')!r}") from exc
        if rank_meta <= 0:
            raise ValueError(f"PlatoRead metadata rank must be positive, got {rank_meta}")

        keys = set(f.keys())
        required_keys = {
            f"{h}__{suffix}"
            for h in PLATOREAD_HEADS
            for suffix in ("A", "B", "mu_x", "mu_y")
        }
        missing = sorted(required_keys - keys)
        if missing:
            raise ValueError(f"PlatoRead checkpoint {p.name} missing required keys: {missing}")

        d_in: Optional[int] = None
        d_out: Optional[int] = None
        inventory: Dict[str, Dict[str, Any]] = {}
        for h in PLATOREAD_HEADS:
            sl_a = f.get_slice(f"{h}__A")
            sl_b = f.get_slice(f"{h}__B")
            sl_mx = f.get_slice(f"{h}__mu_x")
            sl_my = f.get_slice(f"{h}__mu_y")

            dt_a = str(sl_a.get_dtype())
            dt_b = str(sl_b.get_dtype())
            if dt_a != "BF16" or dt_b != "BF16":
                raise ValueError(
                    f"PlatoRead head {h!r} factor dtypes must be BF16, got A={dt_a}, B={dt_b} "
                    "(FP16 is forbidden)."
                )
            if str(sl_mx.get_dtype()) == "F16" or str(sl_my.get_dtype()) == "F16":
                raise ValueError(f"PlatoRead head {h!r} mean vectors must not be F16.")

            sh_a = list(sl_a.get_shape())
            sh_b = list(sl_b.get_shape())
            sh_mx = list(sl_mx.get_shape())
            sh_my = list(sl_my.get_shape())

            if len(sh_a) != 2 or len(sh_b) != 2 or len(sh_mx) != 1 or len(sh_my) != 1:
                raise ValueError(
                    f"PlatoRead head {h!r} invalid tensor ranks: A={sh_a}, B={sh_b}, mu_x={sh_mx}, mu_y={sh_my}"
                )
            if sh_a[1] != rank_meta or sh_b[0] != rank_meta:
                raise ValueError(
                    f"PlatoRead head {h!r} rank mismatch: meta rank={rank_meta}, A={sh_a}, B={sh_b}"
                )
            if sh_mx[0] != sh_a[0] or sh_my[0] != sh_b[1]:
                raise ValueError(
                    f"PlatoRead head {h!r} mean/factor dim mismatch: A={sh_a}, B={sh_b}, mu_x={sh_mx}, mu_y={sh_my}"
                )

            if d_in is None:
                d_in, d_out = sh_a[0], sh_b[1]
            elif (sh_a[0], sh_b[1]) != (d_in, d_out):
                raise ValueError(
                    f"PlatoRead head {h!r} dims {(sh_a[0], sh_b[1])} != expected {(d_in, d_out)}"
                )

            inventory[f"{h}__A"] = {"shape": sh_a, "dtype": dt_a}
            inventory[f"{h}__B"] = {"shape": sh_b, "dtype": dt_b}
            inventory[f"{h}__mu_x"] = {"shape": sh_mx, "dtype": str(sl_mx.get_dtype())}
            inventory[f"{h}__mu_y"] = {"shape": sh_my, "dtype": str(sl_my.get_dtype())}

    assert d_in is not None and d_out is not None
    if expected_dims is not None and (d_in, rank_meta, d_out) != tuple(expected_dims):
        raise ValueError(
            f"PlatoRead dims {(d_in, rank_meta, d_out)} != expected_dims {tuple(expected_dims)}"
        )

    return {
        "path": str(p),
        "schema": schema,
        "rank": rank_meta,
        "factor_dtype": factor_dtype,
        "d_in": d_in,
        "d_out": d_out,
        "heads": list(PLATOREAD_HEADS),
        "n_keys": len(keys),
        "file_size_bytes": p.stat().st_size,
        "metadata": meta,
        "inventory": inventory,
    }


def inspect_platokey_vl_v4_checkpoint(
    path: str | Path,
    *,
    expected_dims: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Validate `platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1` header without loading weights."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PlatoKey-VL v4 checkpoint not found: {p}")

    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        schema = meta.get("schema", "")
        if schema != PLATOKEY_V4_SCHEMA:
            raise ValueError(
                f"Invalid PlatoKey-VL v4 schema={schema!r}; expected {PLATOKEY_V4_SCHEMA!r} ({p.name})."
            )

        keys = set(f.keys())
        missing = sorted(set(PLATOKEY_V4_REQUIRED_KEYS) - keys)
        if missing:
            raise ValueError(f"PlatoKey-VL v4 checkpoint {p.name} missing {len(missing)} required keys: {missing[:8]}")

        inventory: Dict[str, Dict[str, Any]] = {}
        for k in PLATOKEY_V4_REQUIRED_KEYS:
            sl = f.get_slice(k)
            dt = str(sl.get_dtype())
            if dt == "F16":
                raise ValueError(
                    f"PlatoKey-VL v4 tensor {k!r} has forbidden dtype F16; native BF16/F32 is required."
                )
            inventory[k] = {"shape": list(sl.get_shape()), "dtype": dt}

    # Verify cross-group dimensional consistency
    text_d_in = int(inventory["text.content_down.weight"]["shape"][1])
    text_d_out = int(inventory["text.content_up.weight"]["shape"][0])
    vision_d_in = int(inventory["vision.w_down"]["shape"][0])
    vision_d_out = int(inventory["vision.w_up"]["shape"][1])
    mm_d_in = int(inventory["mm_suffix.w_down"]["shape"][0])
    mm_d_out = int(inventory["mm_suffix.w_up"]["shape"][1])
    polish_d_model = int(inventory["vision_polish.w_down"]["shape"][0])
    polish_bottleneck = int(inventory["vision_polish.w_down"]["shape"][1])
    polish_num_heads = int(meta.get("polish_num_heads", "4"))

    if len({text_d_out, vision_d_out, mm_d_out, polish_d_model}) != 1:
        raise ValueError(
            "PlatoKey-VL v4 output dim mismatch across groups: "
            f"text={text_d_out}, vision={vision_d_out}, mm_suffix={mm_d_out}, polish={polish_d_model}"
        )
    if polish_num_heads <= 0 or polish_bottleneck % polish_num_heads != 0:
        raise ValueError(
            f"Invalid polish attention config: bottleneck={polish_bottleneck}, num_heads={polish_num_heads}"
        )
    qkv_out = int(inventory["vision_polish.w_qkv"]["shape"][1])
    if qkv_out != 3 * polish_bottleneck:
        raise ValueError(
            f"vision_polish.w_qkv trailing dim {qkv_out} != 3 * bottleneck ({3 * polish_bottleneck})"
        )

    dims = {
        "text_d_in": text_d_in,
        "vision_d_in": vision_d_in,
        "mm_suffix_d_in": mm_d_in,
        "d_out": polish_d_model,
        "polish_bottleneck": polish_bottleneck,
        "polish_num_heads": polish_num_heads,
    }
    if expected_dims is not None:
        for k, v in expected_dims.items():
            if dims.get(k) != v:
                raise ValueError(f"PlatoKey-VL v4 dim {k!r}={dims.get(k)} != expected {v}")

    return {
        "path": str(p),
        "schema": schema,
        "n_keys": len(keys),
        "file_size_bytes": p.stat().st_size,
        "dims": dims,
        "metadata": meta,
        "inventory": inventory,
    }


# =============================================================================
# Pure PyTorch Native-BF16 Modules (Exact Table 219aa Math)
# =============================================================================

class PlatoReadR512Module(nn.Module):
    """Native-BF16 SVD r=512 PlatoRead projector (`platoread_stage1b_b30_svd_v1`)."""

    def __init__(
        self,
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
        compute_dtype: str | torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.compute_dtype = ensure_bf16_compute_dtype(compute_dtype)
        self.device = torch.device(device)
        info = inspect_platoread_r512_checkpoint(path)
        self.meta: Dict[str, str] = dict(info["metadata"])
        self.d_in: int = int(info["d_in"])
        self.rank: int = int(info["rank"])
        self.d_out: int = int(info["d_out"])
        self.heads: Tuple[str, ...] = PLATOREAD_HEADS

        self.A: Dict[str, torch.Tensor] = {}
        self.B: Dict[str, torch.Tensor] = {}
        self.mu_x: Dict[str, torch.Tensor] = {}
        self.mu_y: Dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for h in self.heads:
                self.A[h] = f.get_tensor(f"{h}__A").to(device=self.device, dtype=self.compute_dtype).contiguous()
                self.B[h] = f.get_tensor(f"{h}__B").to(device=self.device, dtype=self.compute_dtype).contiguous()
                self.mu_x[h] = f.get_tensor(f"{h}__mu_x").to(device=self.device, dtype=self.compute_dtype).contiguous()
                self.mu_y[h] = f.get_tensor(f"{h}__mu_y").to(device=self.device, dtype=self.compute_dtype).contiguous()

    def forward_head(self, x: torch.Tensor, head: str) -> torch.Tensor:
        if head not in self.A:
            raise ValueError(f"Unknown PlatoRead head={head!r}; expected one of {self.heads}")
        ensure_no_fp16_tensor(x, "dit_b30_tokens", expected_last_dim=self.d_in, allowed_ndims=(2, 3))
        xd = x.to(device=self.device, dtype=self.compute_dtype)
        xc = xd - self.mu_x[head]
        y = (xc @ self.A[head]) @ self.B[head] + self.mu_y[head]
        if not bool(torch.isfinite(y).all().item()):
            raise RuntimeError(f"Non-finite output detected in PlatoRead head {head!r}.")
        return y

    def forward_heads(self, x: torch.Tensor, heads: Sequence[str] = PLATOREAD_HEADS) -> Dict[str, torch.Tensor]:
        ensure_no_fp16_tensor(x, "dit_b30_tokens", expected_last_dim=self.d_in, allowed_ndims=(2, 3))
        xd = x.to(device=self.device, dtype=self.compute_dtype)
        out: Dict[str, torch.Tensor] = {}
        for h in heads:
            if h not in self.A:
                raise ValueError(f"Unknown PlatoRead head={h!r}; expected one of {self.heads}")
            y = ((xd - self.mu_x[h]) @ self.A[h]) @ self.B[h] + self.mu_y[h]
            if not bool(torch.isfinite(y).all().item()):
                raise RuntimeError(f"Non-finite output detected in PlatoRead head {h!r}.")
            out[h] = y
        return out


class PlatoKeyVLV4Module(nn.Module):
    """Native-BF16 Unified PlatoKey-VL v4 Bridge (`platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1`)."""

    def __init__(
        self,
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
        compute_dtype: str | torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.compute_dtype = ensure_bf16_compute_dtype(compute_dtype)
        self.device = torch.device(device)
        info = inspect_platokey_vl_v4_checkpoint(path)
        self.meta: Dict[str, str] = dict(info["metadata"])
        self.dims: Dict[str, int] = dict(info["dims"])
        self.polish_num_heads: int = int(self.dims["polish_num_heads"])
        self.polish_bottleneck: int = int(self.dims["polish_bottleneck"])
        self.polish_head_dim: int = self.polish_bottleneck // self.polish_num_heads

        self.tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in PLATOKEY_V4_REQUIRED_KEYS:
                t = f.get_tensor(k)
                if t.ndim >= 2:
                    self.tensors[k] = t.to(device=self.device, dtype=self.compute_dtype).contiguous()
                else:
                    # Keep 1D means, inv_stds, norms, scales, biases, and vision markers in FP32.
                    self.tensors[k] = t.to(device=self.device, dtype=torch.float32).contiguous()

    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True).clamp_min(eps)) * w.float()
        return y.to(x.dtype)

    def forward_text(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen pure-text PlatoKey v2 core: `[L, D_text]` or `[B, L, D_text]` -> `[..., D_out]`."""
        ensure_no_fp16_tensor(x, "features", expected_last_dim=self.dims["text_d_in"], allowed_ndims=(2, 3))
        dt = self.compute_dtype
        squeeze = x.ndim == 2
        xb = x.unsqueeze(0) if squeeze else x
        xb = xb.to(device=self.device)

        x0 = (xb[:, 0:1, :].float() - self.tensors["text.pos0_x_mean"]).to(dt)
        y0 = F.linear(
            F.linear(x0, self.tensors["text.pos0_down.weight"]),
            self.tensors["text.pos0_up.weight"],
        ).float()
        y0 = y0 + self.tensors["text.pos0_y_bias"]

        if xb.shape[1] == 1:
            out = y0.to(dt)
            return out.squeeze(0) if squeeze else out

        xc = (xb[:, 1:, :].float() - self.tensors["text.content_x_mean"]).to(dt)
        z = F.linear(xc, self.tensors["text.content_down.weight"])
        y_lin = F.linear(z, self.tensors["text.content_up.weight"]).float() + self.tensors["text.content_y_bias"]
        zn = self._rms(z, self.tensors["text.res_norm.weight"])
        h = F.silu(F.linear(zn, self.tensors["text.res_gate.weight"])) * F.linear(
            zn, self.tensors["text.res_up.weight"]
        )
        y_res = F.linear(h, self.tensors["text.res_down.weight"]).float() * self.tensors["text.res_scale"]
        yc = y_lin + y_res
        out = torch.cat([y0, yc], dim=1).to(dt)
        return out.squeeze(0) if squeeze else out

    def forward_vision(self, x: torch.Tensor) -> torch.Tensor:
        """PlatoKey-VL v4 Riemannian Visual Bridge: `[N, D_vis]` or `[B, N, D_vis]` -> `[..., D_out]`."""
        ensure_no_fp16_tensor(x, "features", expected_last_dim=self.dims["vision_d_in"], allowed_ndims=(2, 3))
        dt = self.compute_dtype
        xd = x.to(device=self.device)
        xn = ((xd.float() - self.tensors["vision.x_mean"]) * self.tensors["vision.x_inv_std"]).to(dt)
        lin = (xn @ self.tensors["vision.w_down"]) @ self.tensors["vision.w_up"]
        mlp = (
            F.silu(xn @ self.tensors["vision.w_gate"]) * (xn @ self.tensors["vision.w_val"])
        ) @ self.tensors["vision.w_out"]
        return (lin.float() + mlp.float() + self.tensors["vision.y_mean"]).to(dt)

    def forward_mm_suffix(self, x: torch.Tensor) -> torch.Tensor:
        """PlatoKey-VL v4 MM-Suffix Residual: `[L, D_suf]` or `[B, L, D_suf]` -> `[..., D_out]`."""
        ensure_no_fp16_tensor(x, "features", expected_last_dim=self.dims["mm_suffix_d_in"], allowed_ndims=(2, 3))
        dt = self.compute_dtype
        xd = x.to(device=self.device)
        xn = ((xd.float() - self.tensors["mm_suffix.x_mean"]) * self.tensors["mm_suffix.x_inv_std"]).to(dt)
        lin = (xn @ self.tensors["mm_suffix.w_down"]) @ self.tensors["mm_suffix.w_up"]
        mlp = (
            F.silu(xn @ self.tensors["mm_suffix.w_gate"]) * (xn @ self.tensors["mm_suffix.w_val"])
        ) @ self.tensors["mm_suffix.w_out"]
        return (lin.float() + mlp.float() + self.tensors["mm_suffix.y_res_mean"]).to(dt)

    def forward_polish(self, c0: torch.Tensor) -> torch.Tensor:
        """PlatoKeyPolishV4 1-Step Self-Correcting Bottleneck Transformer: `[N, D_out]` -> `[N, D_out]`."""
        ensure_no_fp16_tensor(c0, "features", expected_last_dim=self.dims["d_out"], allowed_ndims=(2, 3))
        dt = self.compute_dtype
        squeeze = c0.ndim == 2
        x = c0.unsqueeze(0) if squeeze else c0
        x = x.to(device=self.device)
        bsz, seq_len, _ = x.shape

        h = self._rms(x, self.tensors["vision_polish.in_norm_w"]).to(dt) @ self.tensors["vision_polish.w_down"]
        ha = self._rms(h, self.tensors["vision_polish.attn_norm_w"]).to(dt)
        qkv = ha @ self.tensors["vision_polish.w_qkv"]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.polish_num_heads, self.polish_head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.polish_num_heads, self.polish_head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.polish_num_heads, self.polish_head_dim).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k, v)
        ao = ao.transpose(1, 2).contiguous().view(bsz, seq_len, self.polish_bottleneck)
        h = h + ao @ self.tensors["vision_polish.w_ao"]

        hf = self._rms(h, self.tensors["vision_polish.ffn_norm_w"]).to(dt)
        h = h + (
            F.silu(hf @ self.tensors["vision_polish.w_gate"]) * (hf @ self.tensors["vision_polish.w_val"])
        ) @ self.tensors["vision_polish.w_ffn_out"]

        delta = h @ self.tensors["vision_polish.w_up"]
        out = (x.float() + delta.float()).to(dt)
        return out.squeeze(0) if squeeze else out

    def wrap_vision_markers(self, tokens: torch.Tensor) -> torch.Tensor:
        """Prepend `vision_start_vec` and append `vision_end_vec` along sequence dim (-2)."""
        start_v = self.tensors["vision.vision_start_vec"].to(device=tokens.device, dtype=self.compute_dtype)
        end_v = self.tensors["vision.vision_end_vec"].to(device=tokens.device, dtype=self.compute_dtype)
        if tokens.ndim == 2:
            return torch.cat([start_v.unsqueeze(0), tokens, end_v.unsqueeze(0)], dim=0)
        if tokens.ndim == 3:
            bsz = tokens.shape[0]
            s = start_v.view(1, 1, -1).expand(bsz, 1, -1)
            e = end_v.view(1, 1, -1).expand(bsz, 1, -1)
            return torch.cat([s, tokens, e], dim=1)
        raise ValueError(f"Expected 2D or 3D tokens for marker wrapping, got shape={tuple(tokens.shape)}")


def compute_step4_holonomy(
    z_ref: torch.Tensor,
    z_step4: torch.Tensor,
    *,
    cos_dist_threshold: float = 0.05,
    l2_dist_threshold: float = 0.0,
    pool_mode: str = "mean",
) -> Tuple[float, float, bool, str]:
    """Compute exact Step-4 Holonomy cosine distance + L2 distance and gate verdict."""
    ensure_no_fp16_tensor(z_ref, "z_ref", allowed_ndims=(1, 2, 3))
    ensure_no_fp16_tensor(z_step4, "z_step4", allowed_ndims=(1, 2, 3))
    if int(z_ref.shape[-1]) != int(z_step4.shape[-1]):
        raise ValueError(
            f"Feature dimension mismatch between z_ref ({z_ref.shape[-1]}) and z_step4 ({z_step4.shape[-1]})."
        )
    if pool_mode not in HOLONOMY_POOL_MODES:
        raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected one of {HOLONOMY_POOL_MODES}")

    with torch.no_grad():
        a = z_ref.detach().float()
        b = z_step4.detach().to(device=a.device, dtype=torch.float32)

        if pool_mode == "mean":
            a_pool = a.unsqueeze(0) if a.ndim == 1 else (a.mean(dim=0, keepdim=True) if a.ndim == 2 else a.mean(dim=1))
            b_pool = b.unsqueeze(0) if b.ndim == 1 else (b.mean(dim=0, keepdim=True) if b.ndim == 2 else b.mean(dim=1))
            if a_pool.shape != b_pool.shape:
                raise ValueError(
                    f"Pooled batch shape mismatch: z_ref pooled={tuple(a_pool.shape)} vs z_step4 pooled={tuple(b_pool.shape)}"
                )
            l2_vec = torch.linalg.norm(b_pool - a_pool, dim=-1)
            cos_sim_vec = F.cosine_similarity(a_pool, b_pool, dim=-1).clamp(-1.0, 1.0)
            cos_dist_vec = 1.0 - cos_sim_vec
            cos_dist = float(cos_dist_vec.mean().item())
            l2_dist = float(l2_vec.mean().item())
            cos_sim = float(cos_sim_vec.mean().item())
        else:
            if a.shape != b.shape:
                raise ValueError(
                    f"tokenwise_mean requires identical shapes, got z_ref={tuple(a.shape)} vs z_step4={tuple(b.shape)}"
                )
            l2_vec = torch.linalg.norm(b - a, dim=-1)
            cos_sim_vec = F.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0)
            cos_dist_vec = 1.0 - cos_sim_vec
            cos_dist = float(cos_dist_vec.mean().item())
            l2_dist = float(l2_vec.mean().item())
            cos_sim = float(cos_sim_vec.mean().item())

    pass_cos = cos_dist <= float(cos_dist_threshold)
    pass_l2 = (float(l2_dist_threshold) <= 0.0) or (l2_dist <= float(l2_dist_threshold))
    pass_gate = bool(pass_cos and pass_l2)

    status = {
        "pass_gate": pass_gate,
        "cos_dist": round(cos_dist, 6),
        "cos_sim": round(cos_sim, 6),
        "l2_dist": round(l2_dist, 6),
        "cos_dist_threshold": float(cos_dist_threshold),
        "l2_dist_threshold": float(l2_dist_threshold),
        "pool_mode": pool_mode,
        "z_ref_shape": list(z_ref.shape),
        "z_step4_shape": list(z_step4.shape),
        "auroc_ref_t219aa": HOLONOMY_T219AA_AUROC_REF,
    }
    return cos_dist, l2_dist, pass_gate, json.dumps(status, sort_keys=True)


# =============================================================================
# ComfyUI Node 1: MAINodes_PlatoReadR512Projector
# =============================================================================

class MAINodes_PlatoReadR512Projector:
    """Project MiniMax-H3 Block-30 DiT features `[T, 5376]` -> 4-head `[T, 5120]` world memory."""

    CATEGORY = CATEGORY_WORLD_MEMORY
    FUNCTION = "project"
    RETURN_TYPES = ("PLATO_READ_EMB", "TENSOR", "TENSOR")
    RETURN_NAMES = ("plato_read_emb", "vit_emb", "concat_4head")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "platoread_path": (
                    "STRING",
                    {"default": PLATOREAD_DEFAULT_FILENAME, "multiline": False},
                ),
                "dit_b30_tokens": ("H3_DIT_TOKENS",),
                "heads": (list(PLATOREAD_HEAD_CHOICES), {"default": "all"}),
                "keep_loaded": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "compute_dtype": (["bf16"], {"default": "bf16"}),
            },
        }

    def project(
        self,
        platoread_path: str,
        dit_b30_tokens: torch.Tensor,
        heads: str = "all",
        keep_loaded: bool = False,
        compute_dtype: str = "bf16",
    ) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
        dt = ensure_bf16_compute_dtype(compute_dtype)
        ensure_no_fp16_tensor(dit_b30_tokens, "dit_b30_tokens", allowed_ndims=(2, 3))
        if heads not in PLATOREAD_HEAD_CHOICES:
            raise ValueError(f"Invalid heads={heads!r}; expected one of {PLATOREAD_HEAD_CHOICES}")

        ckpt_path = _resolve_checkpoint_path(
            platoread_path, folder_candidates=("diffusion_models", "checkpoints", "clip_vision")
        )
        target_device = dit_b30_tokens.device
        cache_key = (str(ckpt_path.resolve()), str(target_device))

        model: Optional[PlatoReadR512Module] = None
        try:
            with _CACHE_LOCK:
                if keep_loaded and cache_key in _PLATOREAD_CACHE:
                    model = _PLATOREAD_CACHE[cache_key]
                elif not keep_loaded and cache_key in _PLATOREAD_CACHE:
                    _PLATOREAD_CACHE.pop(cache_key, None)

            if model is None:
                model = PlatoReadR512Module(ckpt_path, device=target_device, compute_dtype=dt)
                if keep_loaded:
                    with _CACHE_LOCK:
                        _PLATOREAD_CACHE[cache_key] = model

            selected_heads = PLATOREAD_HEADS if heads == "all" else (heads,)
            with torch.no_grad():
                head_outputs = model.forward_heads(dit_b30_tokens, selected_heads)
                if heads == "all":
                    concat_4head = torch.cat([head_outputs[h] for h in PLATOREAD_HEADS], dim=-1)
                    primary_vit = head_outputs["vit_emb"]
                else:
                    primary_vit = head_outputs[heads]
                    concat_4head = primary_vit

            payload: Dict[str, Any] = {
                "schema": PLATOREAD_SCHEMA,
                "heads": dict(head_outputs),
                "vit_emb": primary_vit,
                "concat_4head": concat_4head,
                "selected_heads": list(selected_heads),
                "dtype": "bf16",
                "rank": model.rank,
            }
            return (payload, primary_vit, concat_4head)
        finally:
            if not keep_loaded:
                if model is not None:
                    del model
                _release_device_memory()


# =============================================================================
# ComfyUI Node 2: MAINodes_PlatoKeyVLV4Bridge
# =============================================================================

class MAINodes_PlatoKeyVLV4Bridge:
    """Unified PlatoKey-VL v4 Riemannian conditioning bridge for next-shot MiniMax-H3."""

    CATEGORY = CATEGORY_WORLD_MEMORY
    FUNCTION = "bridge"
    RETURN_TYPES = ("CONDITIONING_5120",)
    RETURN_NAMES = ("conditioning_5120",)

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "platokey_path": (
                    "STRING",
                    {"default": PLATOKEY_V4_DEFAULT_FILENAME, "multiline": False},
                ),
                "mode": (list(PLATOKEY_V4_MODES), {"default": "polish_5120"}),
                "features": ("TENSOR",),
                "wrap_vision_markers": ("BOOLEAN", {"default": False}),
                "keep_loaded": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "compute_dtype": (["bf16"], {"default": "bf16"}),
            },
        }

    def bridge(
        self,
        platokey_path: str,
        mode: str,
        features: torch.Tensor,
        wrap_vision_markers: bool = False,
        keep_loaded: bool = False,
        compute_dtype: str = "bf16",
    ) -> Tuple[torch.Tensor]:
        dt = ensure_bf16_compute_dtype(compute_dtype)
        ensure_no_fp16_tensor(features, "features", allowed_ndims=(2, 3))
        if mode not in PLATOKEY_V4_MODES:
            raise ValueError(f"Invalid mode={mode!r}; expected one of {PLATOKEY_V4_MODES}")

        ckpt_path = _resolve_checkpoint_path(
            platokey_path, folder_candidates=("diffusion_models", "checkpoints", "clip")
        )
        target_device = features.device
        cache_key = (str(ckpt_path.resolve()), str(target_device))

        model: Optional[PlatoKeyVLV4Module] = None
        try:
            with _CACHE_LOCK:
                if keep_loaded and cache_key in _PLATOKEY_CACHE:
                    model = _PLATOKEY_CACHE[cache_key]
                elif not keep_loaded and cache_key in _PLATOKEY_CACHE:
                    _PLATOKEY_CACHE.pop(cache_key, None)

            if model is None:
                model = PlatoKeyVLV4Module(ckpt_path, device=target_device, compute_dtype=dt)
                if keep_loaded:
                    with _CACHE_LOCK:
                        _PLATOKEY_CACHE[cache_key] = model

            with torch.no_grad():
                if mode == "polish_5120":
                    out = model.forward_polish(features)
                elif mode == "vision_12816_plus_polish":
                    c0 = model.forward_vision(features)
                    out = model.forward_polish(c0)
                elif mode == "text_12288":
                    out = model.forward_text(features)
                elif mode == "mm_suffix_12288":
                    out = model.forward_mm_suffix(features)
                else:
                    raise ValueError(f"Unsupported mode={mode!r}")

                if wrap_vision_markers:
                    out = model.wrap_vision_markers(out)

                if not bool(torch.isfinite(out).all().item()):
                    raise RuntimeError(f"Non-finite output detected in PlatoKey-VL v4 mode {mode!r}.")

            return (out,)
        finally:
            if not keep_loaded:
                if model is not None:
                    del model
                _release_device_memory()


# =============================================================================
# ComfyUI Node 3: MAINodes_Step4HolonomyGate
# =============================================================================

class MAINodes_Step4HolonomyGate:
    """Step-4 Holonomy continuity gate comparing prior-scene `z_ref` vs Step-4 `z_step4`."""

    CATEGORY = CATEGORY_WORLD_MEMORY
    FUNCTION = "evaluate"
    RETURN_TYPES = ("FLOAT", "FLOAT", "BOOLEAN", "STRING")
    RETURN_NAMES = ("cos_dist", "l2_dist", "pass_gate", "status_json")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "z_ref": ("TENSOR",),
                "z_step4": ("TENSOR",),
                "cos_dist_threshold": (
                    "FLOAT",
                    {"default": 0.05, "min": 0.0, "max": 2.0, "step": 0.001},
                ),
            },
            "optional": {
                "l2_dist_threshold": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1_000_000.0, "step": 0.1},
                ),
                "pool_mode": (list(HOLONOMY_POOL_MODES), {"default": "mean"}),
            },
        }

    def evaluate(
        self,
        z_ref: torch.Tensor,
        z_step4: torch.Tensor,
        cos_dist_threshold: float = 0.05,
        l2_dist_threshold: float = 0.0,
        pool_mode: str = "mean",
    ) -> Tuple[float, float, bool, str]:
        return compute_step4_holonomy(
            z_ref,
            z_step4,
            cos_dist_threshold=cos_dist_threshold,
            l2_dist_threshold=l2_dist_threshold,
            pool_mode=pool_mode,
        )


# =============================================================================
# Snap World Memory Record Helpers (snap_world.py-compatible, CPU-only, Atomic)
# =============================================================================

def snap_world_canonical_digest(body: Dict[str, Any]) -> str:
    """SHA-256 of canonical JSON body, bit-identical to `snap_world.digest(body)`."""
    if not isinstance(body, dict):
        raise TypeError(f"snap_world record body must be a dict, got {type(body).__name__}")
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_bf16_tensor_summary(tensor: torch.Tensor, name: str = "vit_emb") -> Dict[str, Any]:
    """Summarize and SHA-256 hash a BF16/FP32 world-memory tensor (FP16 strictly forbidden)."""
    ensure_no_fp16_tensor(tensor, name, allowed_ndims=(1, 2, 3))
    with torch.no_grad():
        t_bf16 = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        raw_bytes = t_bf16.view(torch.uint8).numpy().tobytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        t_f32 = t_bf16.float()
        return {
            "sha256": sha256_hex,
            "shape": [int(d) for d in t_bf16.shape],
            "dtype": "bf16",
            "numel": int(t_bf16.numel()),
            "l2_norm": round(float(torch.linalg.norm(t_f32).item()), 6),
            "mean_abs": round(float(t_f32.abs().mean().item()), 6),
            "max_abs": round(float(t_f32.abs().max().item()), 6),
        }


def normalize_identity_hash(value: str, label: str = "identity") -> str:
    """Normalize a snap_faces / snap_voice / snap_iris hash or JSON/text payload to SHA-256 hex."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")
    s = value.strip()
    if not s:
        return ""
    if _SHA256_HEX_RE.fullmatch(s):
        return s.lower()
    # Canonicalize if JSON so key ordering does not alter the digest.
    try:
        parsed = json.loads(s)
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except Exception:  # noqa: BLE001
        canonical = s
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_scene_bank_ref(
    scene_bank: Any = None,
    room_brick_report: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Duck-typed extraction of KVDeckSceneBank + H3DynamicRoomBrick metadata (zero heavy imports)."""
    bank_ref: Dict[str, Any] = {
        "present": scene_bank is not None,
        "active_location_id": None,
        "pinned_t0_names": [],
        "location_slots": [],
    }
    if scene_bank is not None:
        active_loc = getattr(scene_bank, "active_location_id", None)
        bank_ref["active_location_id"] = str(active_loc) if active_loc is not None else None
        pinned_t0 = getattr(scene_bank, "pinned_t0", None) or []
        bank_ref["pinned_t0_names"] = [
            str(getattr(b, "name", getattr(b, "brick_name", f"t0_{idx}")))
            for idx, b in enumerate(pinned_t0)
        ]
        locs = getattr(scene_bank, "locations_t1", None) or {}
        if isinstance(locs, dict):
            slot_entries: List[Dict[str, Any]] = []
            for slot_name in sorted(locs.keys()):
                slot = locs[slot_name]
                brick = getattr(slot, "text_brick", None)
                has_latent = getattr(slot, "visual_latent", None) is not None
                ref_meta = getattr(slot, "ref_metadata", None) or {}
                slot_entries.append(
                    {
                        "slot_name": str(slot_name),
                        "brick_name": str(getattr(brick, "name", "")) if brick is not None else "",
                        "has_visual_latent": bool(has_latent),
                        "ref_metadata_sha256": (
                            snap_world_canonical_digest(ref_meta)
                            if isinstance(ref_meta, dict) and ref_meta
                            else ""
                        ),
                    }
                )
            bank_ref["location_slots"] = slot_entries

    room_ref: Dict[str, Any] = {
        "present": bool(room_brick_report and room_brick_report.strip()),
        "report_sha256": normalize_identity_hash(room_brick_report, "room_brick_report"),
        "report_excerpt": room_brick_report.strip()[:240] if room_brick_report else "",
    }
    return bank_ref, room_ref


def _validate_snap_world_record_id(record_kind: str, record_id: str) -> None:
    if record_kind not in SNAP_WORLD_RECORD_KINDS:
        raise ValueError(
            f"Unsupported record_kind={record_kind!r}; expected one of {SNAP_WORLD_RECORD_KINDS}."
        )
    if not isinstance(record_id, str) or not SNAP_WORLD_ID_RE.fullmatch(record_id):
        raise ValueError(
            f"Invalid record_id={record_id!r}; must match {SNAP_WORLD_ID_RE.pattern!r}."
        )


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def verify_snap_world_memory_record(
    record: Dict[str, Any],
    *,
    version_n: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fail-closed SHA-256 + schema + BF16 verification of a versioned snap_world memory record.

    Verifies every version in `record["versions"]` so silent tampering of any historical version
    or the active head immediately raises `ValueError`.
    Returns `(selected_version_entry, record)`.
    """
    if not isinstance(record, dict):
        raise ValueError("snap_world memory record must be a JSON object.")
    kind = record.get("kind")
    rid = record.get("id")
    _validate_snap_world_record_id(str(kind), str(rid))

    versions = record.get("versions")
    if not isinstance(versions, list) or not versions:
        raise ValueError(f"snap_world record {kind}:{rid} has no versions.")

    by_n: Dict[int, Dict[str, Any]] = {}
    for v in versions:
        if not isinstance(v, dict):
            raise ValueError(f"snap_world record {kind}:{rid} contains non-dict version entry.")
        vn = v.get("n")
        vhash = v.get("hash")
        vbody = v.get("body")
        if not isinstance(vn, int) or vn <= 0:
            raise ValueError(f"snap_world record {kind}:{rid} has invalid version number {vn!r}.")
        if vn in by_n:
            raise ValueError(f"snap_world record {kind}:{rid} has duplicate version number {vn}.")
        if not isinstance(vhash, str) or not _SHA256_HEX_RE.fullmatch(vhash):
            raise ValueError(f"snap_world record {kind}:{rid}@{vn} has invalid SHA-256 hash {vhash!r}.")
        if not isinstance(vbody, dict):
            raise ValueError(f"snap_world record {kind}:{rid}@{vn} body must be a JSON object.")

        actual_hash = snap_world_canonical_digest(vbody)
        if actual_hash != vhash.lower():
            raise ValueError(
                f"SHA-256 integrity mismatch on {kind}:{rid}@{vn}: "
                f"expected {vhash.lower()}, computed {actual_hash} (tamper detected)."
            )

        schema = vbody.get("schema")
        if schema != SNAP_WORLD_MEMORY_SCHEMA:
            raise ValueError(
                f"Invalid snap_world memory schema on {kind}:{rid}@{vn}: "
                f"got {schema!r}, expected {SNAP_WORLD_MEMORY_SCHEMA!r}."
            )
        cdtype = str(vbody.get("compute_dtype", "")).strip().lower()
        ensure_bf16_compute_dtype(cdtype)
        if vbody.get("fp16_forbidden") is not True:
            raise ValueError(
                f"snap_world record {kind}:{rid}@{vn} missing mandatory fp16_forbidden=True metadata."
            )
        by_n[vn] = v

    target_n = int(version_n) if int(version_n) > 0 else int(record.get("head", 0))
    if target_n not in by_n:
        raise ValueError(
            f"snap_world record {kind}:{rid} has no version {target_n} (available: {sorted(by_n)})."
        )
    return by_n[target_n], record


# =============================================================================
# ComfyUI Node 4: MAINodes_SnapWorldMemoryRecord
# =============================================================================

class MAINodes_SnapWorldMemoryRecord:
    """Atomic, versioned snap_world JSON record binding Shot-1 scene/world/identity memory.

    Zero-GPU, CPU-only node that bridges `KVDeckSceneBank` / `H3DynamicRoomBrick` +
    `PlatoRead r=512` `vit_emb` summary hash + `Step-4 Holonomy` gate status +
    `snap_faces` / `snap_voice` / `snap_iris` identity hashes into a `snap_world.py`-compatible
    versioned JSON record, and reloads/verifies it fail-closed for Shot 2 & Shot 3.
    """

    CATEGORY = CATEGORY_WORLD_MEMORY
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("record_json", "record_ref", "version_hash", "verified_ok", "record_path")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mode": (list(SNAP_WORLD_RECORD_MODES), {"default": "save"}),
                "record_dir": ("STRING", {"default": "snap/world_memory", "multiline": False}),
                "record_kind": (list(SNAP_WORLD_RECORD_KINDS), {"default": "set_snapshot"}),
                "record_id": ("STRING", {"default": "scene_room_a", "multiline": False}),
            },
            "optional": {
                "scene_bank": ("KVDECK_SCENE_BANK",),
                "room_brick_report": ("STRING", {"default": "", "multiline": True}),
                "plato_read_emb": ("PLATO_READ_EMB",),
                "vit_emb": ("TENSOR",),
                "holonomy_status_json": ("STRING", {"default": "", "multiline": True}),
                "snap_faces_hash": ("STRING", {"default": "", "multiline": False}),
                "snap_voice_hash": ("STRING", {"default": "", "multiline": False}),
                "snap_iris_hash": ("STRING", {"default": "", "multiline": False}),
                "shot_label": ("STRING", {"default": "shot_1", "multiline": False}),
                "note": ("STRING", {"default": "", "multiline": False}),
                "version_n": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
                "compute_dtype": (["bf16"], {"default": "bf16"}),
            },
        }

    def execute(
        self,
        mode: str,
        record_dir: str,
        record_kind: str,
        record_id: str,
        scene_bank: Any = None,
        room_brick_report: str = "",
        plato_read_emb: Optional[Dict[str, Any]] = None,
        vit_emb: Optional[torch.Tensor] = None,
        holonomy_status_json: str = "",
        snap_faces_hash: str = "",
        snap_voice_hash: str = "",
        snap_iris_hash: str = "",
        shot_label: str = "shot_1",
        note: str = "",
        version_n: int = 0,
        compute_dtype: str = "bf16",
    ) -> Tuple[str, str, str, bool, str]:
        ensure_bf16_compute_dtype(compute_dtype)
        if mode not in SNAP_WORLD_RECORD_MODES:
            raise ValueError(f"Unsupported mode={mode!r}; expected one of {SNAP_WORLD_RECORD_MODES}.")
        _validate_snap_world_record_id(record_kind, record_id)

        base_dir = Path(record_dir)
        record_path = base_dir / record_kind / f"{record_id}.json"

        if mode in ("load", "verify"):
            if not record_path.is_file():
                raise FileNotFoundError(
                    f"snap_world memory record not found: {record_path} ({record_kind}:{record_id})."
                )
            with open(record_path, "r", encoding="utf-8") as f:
                raw_record = json.load(f)
            selected_ver, verified_rec = verify_snap_world_memory_record(raw_record, version_n=version_n)
            ref = f"{verified_rec['kind']}:{verified_rec['id']}@{selected_ver['n']}"
            return (
                json.dumps(selected_ver["body"], sort_keys=True),
                ref,
                selected_ver["hash"],
                True,
                str(record_path),
            )

        # mode == "save": build canonical BF16-only body and append version atomically
        scene_bank_ref, room_brick_ref = extract_scene_bank_ref(scene_bank, room_brick_report)

        # Resolve vit_emb from explicit tensor or PLATO_READ_EMB dict
        vit_tensor = vit_emb
        platoread_meta: Dict[str, Any] = {}
        if isinstance(plato_read_emb, dict):
            if vit_tensor is None and isinstance(plato_read_emb.get("vit_emb"), torch.Tensor):
                vit_tensor = plato_read_emb["vit_emb"]
            platoread_meta = {
                "schema": str(plato_read_emb.get("schema", "")),
                "rank": int(plato_read_emb.get("rank", 0)) if plato_read_emb.get("rank") is not None else 0,
                "selected_heads": list(plato_read_emb.get("selected_heads", [])),
                "dtype": str(plato_read_emb.get("dtype", "bf16")),
            }
            if platoread_meta["dtype"].lower() in ("fp16", "float16", "f16", "half"):
                raise ValueError("PLATO_READ_EMB declares forbidden FP16 dtype; native BF16 is required.")

        vit_summary: Optional[Dict[str, Any]] = None
        if vit_tensor is not None:
            vit_summary = compute_bf16_tensor_summary(vit_tensor, name="vit_emb")

        holonomy_obj: Optional[Dict[str, Any]] = None
        if holonomy_status_json and holonomy_status_json.strip():
            parsed_hol = json.loads(holonomy_status_json)
            if not isinstance(parsed_hol, dict):
                raise ValueError("holonomy_status_json must decode to a JSON object.")
            holonomy_obj = parsed_hol

        identity_hashes = {
            "snap_faces_sha256": normalize_identity_hash(snap_faces_hash, "snap_faces_hash"),
            "snap_voice_sha256": normalize_identity_hash(snap_voice_hash, "snap_voice_hash"),
            "snap_iris_sha256": normalize_identity_hash(snap_iris_hash, "snap_iris_hash"),
        }

        body: Dict[str, Any] = {
            "schema": SNAP_WORLD_MEMORY_SCHEMA,
            "compute_dtype": "bf16",
            "fp16_forbidden": True,
            "shot_label": str(shot_label or "shot_1"),
            "scene_bank_ref": scene_bank_ref,
            "room_brick_ref": room_brick_ref,
            "platoread_meta": platoread_meta,
            "platoread_vit_summary": vit_summary,
            "step4_holonomy": holonomy_obj,
            "identity_hashes": identity_hashes,
        }
        body_hash = snap_world_canonical_digest(body)
        now_ms = int(time.time() * 1000)

        if record_path.is_file():
            with open(record_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            # Fail-closed verification of existing file before appending a new version
            head_ver, record = verify_snap_world_memory_record(existing, version_n=0)
            if head_ver["hash"] == body_hash:
                ref = f"{record['kind']}:{record['id']}@{head_ver['n']}"
                return (
                    json.dumps(head_ver["body"], sort_keys=True),
                    ref,
                    head_ver["hash"],
                    True,
                    str(record_path),
                )
            next_n = max(v["n"] for v in record["versions"]) + 1
        else:
            record = {
                "id": record_id,
                "kind": record_kind,
                "created": now_ms,
                "by": "mainodes_h3_world_memory",
                "head": 0,
                "archived": None,
                "versions": [],
            }
            next_n = 1

        new_ver = {
            "n": next_n,
            "hash": body_hash,
            "at": now_ms,
            "by": "mainodes_h3_world_memory",
            "note": str(note or ""),
            "body": body,
        }
        record["versions"].append(new_ver)
        record["head"] = next_n
        record["updated"] = now_ms
        _atomic_write_json(record_path, record)

        ref = f"{record['kind']}:{record['id']}@{next_n}"
        return (
            json.dumps(body, sort_keys=True),
            ref,
            body_hash,
            True,
            str(record_path),
        )


# =============================================================================
# ComfyUI Registration Mappings
# =============================================================================

NODE_CLASS_MAPPINGS: Dict[str, type] = {
    "MAINodes_PlatoReadR512Projector": MAINodes_PlatoReadR512Projector,
    "MAINodes_PlatoKeyVLV4Bridge": MAINodes_PlatoKeyVLV4Bridge,
    "MAINodes_Step4HolonomyGate": MAINodes_Step4HolonomyGate,
    "MAINodes_SnapWorldMemoryRecord": MAINodes_SnapWorldMemoryRecord,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "MAINodes_PlatoReadR512Projector": "MAINodes PlatoRead r=512 Projector (H3 World Memory)",
    "MAINodes_PlatoKeyVLV4Bridge": "MAINodes PlatoKey-VL v4 Bridge (H3 World Memory)",
    "MAINodes_Step4HolonomyGate": "MAINodes Step-4 Holonomy Gate (H3 World Memory)",
    "MAINodes_SnapWorldMemoryRecord": "MAINodes Snap World Memory Record (H3 World Memory)",
}
