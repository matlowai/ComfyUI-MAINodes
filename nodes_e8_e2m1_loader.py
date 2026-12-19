# SPDX-License-Identifier: GPL-3.0-or-later
"""ComfyUI Loader Node for `6.25 GB` `E8 ∩ E2M1 18b` Quantized MiniMax-H3 Checkpoints.

Registers `MAINodes_H3E8E2M1Loader` under `CATEGORY = "MAINodes/Quantization"`.
100% CPU-safe on import (gracefully guards `folder_paths` and `comfy.*` imports so
unit tests run cleanly without ComfyUI or CUDA).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

try:
    from .e8_e2m1_ops import (
        DEFAULT_GROUP_SIZE,
        DEFAULT_RHT_SEED,
        E8E2M1Linear,
        FORMAT_VERSION,
        VALID_UNPACK_BACKENDS,
        inspect_e8_e2m1_checkpoint,
        load_e8_e2m1_state_dict,
        make_e8_e2m1_ops,
    )
except ImportError:
    from e8_e2m1_ops import (  # type: ignore[no-redef]
        DEFAULT_GROUP_SIZE,
        DEFAULT_RHT_SEED,
        E8E2M1Linear,
        FORMAT_VERSION,
        VALID_UNPACK_BACKENDS,
        inspect_e8_e2m1_checkpoint,
        load_e8_e2m1_state_dict,
        make_e8_e2m1_ops,
    )

log = logging.getLogger("MAINodes.e8_e2m1_loader")

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def _list_diffusion_models() -> List[str]:
    """Scan ComfyUI's `diffusion_models` folder with graceful fallback outside ComfyUI."""
    try:
        import folder_paths  # type: ignore

        return list(folder_paths.get_filename_list("diffusion_models"))
    except Exception:  # noqa: BLE001
        return []


def _resolve_checkpoint_path(unet_name: str) -> Path:
    """Resolve `unet_name` via ComfyUI `folder_paths`, falling back to direct path if present."""
    candidate = Path(unet_name)
    if candidate.is_file():
        return candidate
    try:
        import folder_paths  # type: ignore

        resolved = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        return Path(resolved)
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"Could not locate diffusion model {unet_name!r} in ComfyUI diffusion_models or on disk."
        ) from exc


def audit_loaded_e8_e2m1_module(root_module: nn.Module) -> Dict[str, Any]:
    """Audit all `E8E2M1Linear` layers in a loaded model for bit-exact `E2M1` parity & VRAM bytes."""
    quant_layers = 0
    spine_linear_layers = 0
    quant_bytes = 0
    spine_linear_bytes = 0
    max_e2m1_err = 0.0

    for mod in root_module.modules():
        if isinstance(mod, E8E2M1Linear):
            nbytes = mod.resident_nbytes()
            if mod.is_quantized:
                quant_layers += 1
                quant_bytes += nbytes
                err = mod.verify_e2m1_parity()
                if err > max_e2m1_err:
                    max_e2m1_err = err
            else:
                spine_linear_layers += 1
                spine_linear_bytes += nbytes

    total_bytes = sum(p.numel() * p.element_size() for p in root_module.parameters()) + sum(
        b.numel() * b.element_size() for b in root_module.buffers()
    )
    return {
        "quantized_layers": quant_layers,
        "spine_linear_layers": spine_linear_layers,
        "quantized_bytes": quant_bytes,
        "spine_linear_bytes": spine_linear_bytes,
        "total_resident_bytes": total_bytes,
        "total_resident_gb": round(total_bytes / 1e9, 4),
        "max_abs_e2m1_cast_err": max_e2m1_err,
    }


def load_h3_e8_e2m1_checkpoint(
    checkpoint_path: Path | str,
    *,
    compute_dtype: str = "bf16",
    use_triton_if_available: bool = True,
    verify_e2m1_parity: bool = False,
    unpack_backend: str = "auto",
) -> Any:
    """Load a `mainodes_e8_e2m1_18b_v1` safetensors checkpoint into a ComfyUI `ModelPatcher`."""
    if compute_dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}; expected one of {tuple(_DTYPE_MAP)}")
    if unpack_backend not in VALID_UNPACK_BACKENDS:
        raise ValueError(f"Unsupported unpack_backend={unpack_backend!r}; expected one of {VALID_UNPACK_BACKENDS}")

    torch_dtype = _DTYPE_MAP[compute_dtype]
    path = Path(checkpoint_path)

    header_info = inspect_e8_e2m1_checkpoint(path)
    if not header_info["is_valid_e8_e2m1_v1"]:
        raise ValueError(
            f"Checkpoint {path.name!r} has format={header_info['format']!r}, expected {FORMAT_VERSION!r}."
        )

    sd, metadata = load_e8_e2m1_state_dict(path, device="cpu", require_format=True)
    group_size = int(metadata.get("group_size", DEFAULT_GROUP_SIZE))
    rht_seed = int(metadata.get("rht_seed", DEFAULT_RHT_SEED))

    # Import ComfyUI ops/sd lazily so module import stays 100% CPU-safe outside ComfyUI
    try:
        import comfy.ops  # type: ignore  # noqa: F401
        import comfy.sd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "ComfyUI runtime (`comfy.sd`) is not available in this Python environment. "
            "Use `load_e8_e2m1_state_dict` and `E8E2M1Ops` directly for standalone loading."
        ) from exc

    ops_cls = make_e8_e2m1_ops(
        compute_dtype=torch_dtype,
        use_triton_if_available=bool(use_triton_if_available),
        unpack_backend=unpack_backend,
        group_size=group_size,
        rht_seed=rht_seed,
    )

    model_options: Dict[str, Any] = {
        "custom_operations": ops_cls,
        "dtype": torch_dtype,
    }
    model_patcher = comfy.sd.load_diffusion_model_state_dict(
        sd,
        model_options=model_options,
        metadata=metadata,
    )
    if model_patcher is None:
        raise RuntimeError(f"ComfyUI could not detect diffusion model architecture for {path.name!r}.")

    if verify_e2m1_parity:
        root_mod = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
        if root_mod is None:
            root_mod = getattr(model_patcher, "model", model_patcher)
        if isinstance(root_mod, nn.Module):
            audit = audit_loaded_e8_e2m1_module(root_mod)
            if audit["max_abs_e2m1_cast_err"] != 0.0:
                raise RuntimeError(
                    f"E8 ∩ E2M1 bit-exact parity audit FAILED: max_abs_e2m1_cast_err={audit['max_abs_e2m1_cast_err']}"
                )
            log.info(
                "[MAINodes_H3E8E2M1Loader] Verified %d quantized layers + %d spine linears "
                "(%.3f GB resident, max |E2M1 cast err| = %.8f)",
                audit["quantized_layers"],
                audit["spine_linear_layers"],
                audit["total_resident_gb"],
                audit["max_abs_e2m1_cast_err"],
            )

    return model_patcher


class MAINodes_H3E8E2M1Loader:
    """Load a `6.25 GB` `E8 ∩ E2M1 18b` (`mainodes_e8_e2m1_18b_v1`) MiniMax-H3 diffusion model."""

    CATEGORY = "MAINodes/Quantization"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "unet_name": (_list_diffusion_models(),),
                "compute_dtype": (["bf16", "fp16"], {"default": "bf16"}),
                "use_triton_if_available": ("BOOLEAN", {"default": True}),
                "verify_e2m1_parity": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "unpack_backend": (list(VALID_UNPACK_BACKENDS), {"default": "auto"}),
            },
        }

    def load_model(
        self,
        unet_name: str,
        compute_dtype: str = "bf16",
        use_triton_if_available: bool = True,
        verify_e2m1_parity: bool = False,
        unpack_backend: str = "auto",
    ) -> Tuple[Any]:
        ckpt_path = _resolve_checkpoint_path(unet_name)
        model_patcher = load_h3_e8_e2m1_checkpoint(
            ckpt_path,
            compute_dtype=compute_dtype,
            use_triton_if_available=use_triton_if_available,
            verify_e2m1_parity=verify_e2m1_parity,
            unpack_backend=unpack_backend,
        )
        return (model_patcher,)


NODE_CLASS_MAPPINGS = {
    "MAINodes_H3E8E2M1Loader": MAINodes_H3E8E2M1Loader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAINodes_H3E8E2M1Loader": "H3 E8∩E2M1 18b Loader (6.25 GB)",
}
