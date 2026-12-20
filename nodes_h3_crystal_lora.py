# SPDX-License-Identifier: GPL-3.0-or-later
"""ComfyUI Nodes for Alpha v0.3 Surgical Crystal Loading & Multi-LoRA Stack/Pack/Bake.

Registers 5 nodes under `CATEGORY = "MAINodes/Quantization"`:
  - `MAINodes_H3AlphaV03Loader`
  - `MAINodes_H3CrystalLoRAStack`
  - `MAINodes_H3ApplyLoRAStack`
  - `MAINodes_H3BakeLoRAPack`
  - `MAINodes_H3LoadLoRAPack`

100% CPU-safe on import (gracefully guards `folder_paths` and `comfy.*` imports so
unit tests run cleanly without ComfyUI or CUDA).
"""
from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
import threading
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

try:
    from . import h3_alpha_v03_ops as v03ops
    from . import h3_crystal_lora_pack as pack_eng
except ImportError:
    import h3_alpha_v03_ops as v03ops  # type: ignore[no-redef]
    import h3_crystal_lora_pack as pack_eng  # type: ignore[no-redef]

log = logging.getLogger("MAINodes.h3_crystal_lora")

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


# =============================================================================
# 1. Safe ComfyUI Folder Discovery Helpers (Graceful Outside ComfyUI)
# =============================================================================

def _list_diffusion_models() -> List[str]:
    try:
        import folder_paths  # type: ignore

        return list(folder_paths.get_filename_list("diffusion_models"))
    except Exception:  # noqa: BLE001
        return []


def _list_loras() -> List[str]:
    try:
        import folder_paths  # type: ignore

        return list(folder_paths.get_filename_list("loras"))
    except Exception:  # noqa: BLE001
        return []


def _list_lora_packs() -> List[str]:
    loras = _list_loras()
    packs = [f for f in loras if f.endswith(pack_eng.LORA_PACK_SUFFIX)]
    try:
        import folder_paths  # type: ignore

        out_dir = Path(folder_paths.get_output_directory()) / "h3_lora_packs"
        if out_dir.is_dir():
            for p in sorted(out_dir.glob(f"*{pack_eng.LORA_PACK_SUFFIX}")):
                if p.name not in packs:
                    packs.append(str(p))
    except Exception:  # noqa: BLE001
        pass
    return packs


def _resolve_diffusion_path(unet_name: str) -> Path:
    cand = Path(unet_name)
    if cand.is_file():
        return cand
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_full_path_or_raise("diffusion_models", unet_name))
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"Could not locate diffusion model {unet_name!r} in ComfyUI diffusion_models or on disk."
        ) from exc


def _resolve_lora_path(lora_name: str) -> Path:
    cand = Path(lora_name)
    if cand.is_file():
        return cand
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_full_path_or_raise("loras", lora_name))
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"Could not locate LoRA {lora_name!r} in ComfyUI loras or on disk."
        ) from exc


def _resolve_pack_path(pack_name: str) -> Path:
    cand = Path(pack_name)
    if cand.is_file():
        return cand
    try:
        import folder_paths  # type: ignore

        p = folder_paths.get_full_path("loras", pack_name)
        if p and Path(p).is_file():
            return Path(p)
        out_cand = Path(folder_paths.get_output_directory()) / "h3_lora_packs" / pack_name
        if out_cand.is_file():
            return out_cand
    except Exception:  # noqa: BLE001
        pass
    raise FileNotFoundError(
        f"Could not locate Crystal LoRA pack {pack_name!r} in ComfyUI loras, output/h3_lora_packs, or on disk."
    )


def _default_pack_output_dir(output_dir: str = "") -> Path:
    if output_dir and str(output_dir).strip():
        return Path(output_dir).expanduser()
    try:
        import folder_paths  # type: ignore

        lora_dirs = folder_paths.get_folder_paths("loras")
        if lora_dirs:
            return Path(lora_dirs[0])
        return Path(folder_paths.get_output_directory()) / "h3_lora_packs"
    except Exception:  # noqa: BLE001
        return Path.cwd() / "h3_lora_packs"


# =============================================================================
# 2. Alpha v0.3 Checkpoint Loader Helper (`comfy.sd` + Step Precision Hook)
# =============================================================================

_DETECT_UNET_INT8_ALIAS_LEAVES: Tuple[str, ...] = (
    "blocks.0.attn.qkv_proj",
    "blocks.0.mlp.fc1",
    "blocks.0.attn.to_gate_compress",
)
_DETECT_UNET_PATCH_LOCK = threading.Lock()


def _build_detect_unet_int8_alias_view(
    state_dict: Mapping[str, Any],
    key_prefix: str = "",
) -> Mapping[str, Any]:
    """Return a zero-copy shallow dict view aliasing `blocks.0.*.weight -> *.weight_i8`
    strictly for `comfy.model_detection.detect_unet_config`.

    Returns `state_dict` untouched when no alias is needed; never mutates `state_dict` and
    never copies or clones any tensor storage.
    """
    needed: List[Tuple[str, str]] = []
    for leaf in _DETECT_UNET_INT8_ALIAS_LEAVES:
        w_key = f"{key_prefix}{leaf}.weight"
        i8_key = f"{key_prefix}{leaf}.weight_i8"
        if w_key not in state_dict and i8_key in state_dict:
            needed.append((w_key, i8_key))
    if not needed:
        return state_dict
    sd_view = dict(state_dict)
    for w_key, i8_key in needed:
        sd_view[w_key] = state_dict[i8_key]
    return sd_view


@contextlib.contextmanager
def _scoped_detect_unet_config_int8_alias(model_detection_mod: Any) -> Iterator[None]:
    """Temporarily wrap `comfy.model_detection.detect_unet_config` with a zero-copy
    `weight -> weight_i8` detection-time alias so `Alpha v0.4-Surgical` checkpoints
    (where `blocks.0` is Co-Rotated INT8) pass stock ComfyUI config detection without
    duplicating tensors or leaking aliased keys into `load_model_weights`.
    """
    orig_detect = getattr(model_detection_mod, "detect_unet_config", None)
    if not callable(orig_detect):
        yield
        return

    with _DETECT_UNET_PATCH_LOCK:
        orig_detect = model_detection_mod.detect_unet_config

        def _detect_with_int8_alias(
            state_dict: Any,
            key_prefix: str,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            sd_view = _build_detect_unet_int8_alias_view(state_dict, key_prefix)
            return orig_detect(sd_view, key_prefix, *args, **kwargs)

        model_detection_mod.detect_unet_config = _detect_with_int8_alias
        try:
            yield
        finally:
            model_detection_mod.detect_unet_config = orig_detect


def attach_alpha_v03_runtime_controller(
    model_patcher: Any,
    *,
    runtime_mode: str = "balanced_w4a8_early_sigma",
    early_sigma_steps: int = 4,
    early_sigma_cutoff: float = 0.965,
    metadata: Optional[Dict[str, str]] = None,
    audio_w4a8_split: Optional[bool] = None,
    audio_w4a8_split_fail_closed: bool = True,
) -> v03ops.AlphaV03StepPrecisionController:
    """Attach `AlphaV03StepPrecisionController`, optional dynamic `_run_blocks` `layout.segments`
    `Aud=W4A8` audio-slice hook (with fail-closed `audio_w4a8_split_calls` telemetry and zero-leak
    detach/cleanup), and automatic crystal LoRA/diff interception hooks onto `model_patcher`
    (with per-clone controller isolation via `ON_CLONE`)."""
    root_mod = pack_eng._extract_diffusion_root(model_patcher)
    if audio_w4a8_split is not None:
        v03ops.set_model_audio_token_slice(root_mod, None, enable_split=bool(audio_w4a8_split))
    ctrl = v03ops.AlphaV03StepPrecisionController.from_model(
        root_mod,
        runtime_mode=runtime_mode,
        early_sigma_steps=early_sigma_steps,
        early_sigma_cutoff=early_sigma_cutoff,
        audio_w4a8_split=audio_w4a8_split,
        audio_w4a8_split_fail_closed=audio_w4a8_split_fail_closed,
    )
    if ctrl.audio_w4a8_split:
        v03ops.install_dynamic_audio_slice_hook(
            root_mod,
            ctrl,
            fail_closed=ctrl.audio_w4a8_split_fail_closed,
        )
    else:
        v03ops.detach_dynamic_audio_slice_hook(root_mod)

    if metadata is not None:
        object.__setattr__(root_mod, "_h3_alpha_v03_metadata", dict(metadata))
    if hasattr(model_patcher, "model_options") and isinstance(model_patcher.model_options, dict):
        model_patcher.model_options["h3_alpha_v03_controller"] = ctrl
        model_patcher.model_options["h3_alpha_v03_runtime_mode"] = runtime_mode
        model_patcher.model_options["h3_alpha_v03_audio_w4a8_split"] = bool(ctrl.audio_w4a8_split)
        if metadata is not None:
            model_patcher.model_options["h3_alpha_v03_metadata"] = dict(metadata)

    def _on_pre_run(patcher: Any) -> None:
        opts = getattr(patcher, "model_options", None)
        c = opts.get("h3_alpha_v03_controller") if isinstance(opts, dict) else None
        if c is not None:
            c.reset_sampling_state()
            if c.audio_w4a8_split:
                v03ops.install_dynamic_audio_slice_hook(
                    pack_eng._extract_diffusion_root(patcher),
                    c,
                    fail_closed=c.audio_w4a8_split_fail_closed,
                )

    def _on_prepare_state(patcher: Any, timestep: Any, _model_options: Any) -> None:
        opts = getattr(patcher, "model_options", None)
        c = opts.get("h3_alpha_v03_controller") if isinstance(opts, dict) else None
        if c is not None:
            c.update_from_timestep(timestep)
            if c.audio_w4a8_split:
                v03ops.install_dynamic_audio_slice_hook(
                    pack_eng._extract_diffusion_root(patcher),
                    c,
                    fail_closed=c.audio_w4a8_split_fail_closed,
                )

    def _on_clone(src: Any, dst: Any) -> None:
        src_opts = getattr(src, "model_options", None)
        dst_opts = getattr(dst, "model_options", None)
        if isinstance(src_opts, dict) and isinstance(dst_opts, dict):
            src_ctrl = src_opts.get("h3_alpha_v03_controller")
            if src_ctrl is not None and hasattr(src_ctrl, "clone"):
                dst_opts["h3_alpha_v03_controller"] = src_ctrl.clone()

    def _on_detach_or_cleanup(patcher: Any, *_args: Any) -> None:
        v03ops.detach_dynamic_audio_slice_hook(pack_eng._extract_diffusion_root(patcher))

    if hasattr(model_patcher, "add_callback_with_key"):
        model_patcher.remove_callbacks_with_key("on_pre_run", "h3_alpha_v03_precision")
        model_patcher.add_callback_with_key(
            "on_pre_run",
            "h3_alpha_v03_precision",
            _on_pre_run,
        )
        model_patcher.remove_callbacks_with_key("on_prepare_state", "h3_alpha_v03_precision")
        model_patcher.add_callback_with_key(
            "on_prepare_state",
            "h3_alpha_v03_precision",
            _on_prepare_state,
        )
        model_patcher.remove_callbacks_with_key("on_clone", "h3_alpha_v03_controller_clone")
        model_patcher.add_callback_with_key(
            "on_clone",
            "h3_alpha_v03_controller_clone",
            _on_clone,
        )
        model_patcher.remove_callbacks_with_key("on_detach_after", "h3_alpha_v03_audio_slice_hook")
        model_patcher.add_callback_with_key(
            "on_detach_after",
            "h3_alpha_v03_audio_slice_hook",
            _on_detach_or_cleanup,
        )
        model_patcher.remove_callbacks_with_key("on_cleanup", "h3_alpha_v03_audio_slice_hook")
        model_patcher.add_callback_with_key(
            "on_cleanup",
            "h3_alpha_v03_audio_slice_hook",
            _on_detach_or_cleanup,
        )

    # Auto-intercept standard ComfyUI `LoraLoaderModelOnly` & sparse `"diff"` adapters
    # in BOTH high-VRAM (`patch_model`/`load`) AND `--lowvram` (`partially_load`) modes!
    pack_eng.install_crystal_auto_intercept_hooks(model_patcher)
    return ctrl


def load_h3_alpha_v03_checkpoint(
    checkpoint_path: Path | str,
    *,
    runtime_mode: str = "balanced_w4a8_early_sigma",
    compute_dtype: str = "bf16",
    use_triton_if_available: bool = True,
    early_sigma_steps: int = 4,
    early_sigma_cutoff: float = 0.965,
    verify_crystal_integrity: bool = False,
    preunpack_fp4: str | bool = "auto",
    use_kconcat_nvfp4: bool = True,
    w4a8_n_strip: int = v03ops.DEFAULT_W4A8_N_STRIP,
    int8_w8a8_n_strip: Optional[int | str] = "auto",
    audio_w4a8_split: bool = False,
) -> Any:
    """Load an `8.25 GB` Alpha v0.3 `.safetensors` checkpoint into a ComfyUI `ModelPatcher`."""
    if compute_dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}; expected one of {tuple(_DTYPE_MAP)}")
    if runtime_mode not in v03ops.VALID_RUNTIME_MODES:
        raise ValueError(
            f"Unsupported runtime_mode={runtime_mode!r}; expected one of {v03ops.VALID_RUNTIME_MODES}"
        )
    v03ops.resolve_int8_w8a8_n_strip(int8_w8a8_n_strip)

    torch_dtype = _DTYPE_MAP[compute_dtype]
    path = Path(checkpoint_path)
    header_info = v03ops.inspect_alpha_v03_checkpoint(path)
    if not header_info["is_valid_alpha_v03"]:
        raise ValueError(
            f"Checkpoint {path.name!r} has format={header_info['format']!r}, "
            f"expected one of {v03ops.SUPPORTED_ALPHA_V03_FORMATS}."
        )

    sd, metadata = v03ops.load_alpha_v03_state_dict(path, device="cpu", require_format=True)

    full_int8_modes = json.loads(metadata.get("full_int8_layers_json", "{}") or "{}")
    qkv_head_patches = json.loads(metadata.get("qkv_head_patches_json", "{}") or "{}")
    out_head_patches = json.loads(metadata.get("out_head_patches_json", "{}") or "{}")
    bits = int(metadata.get("bits_per_16d", str(v03ops.DEFAULT_BITS)))
    algo = str(metadata.get("unpacker_algo", v03ops.DEFAULT_ALGO))
    group_size = int(metadata.get("group_size", str(v03ops.DEFAULT_GROUP_SIZE)))
    seed_in = int(metadata.get("rht_seed_in", str(v03ops.DEFAULT_RHT_SEED)))
    seed_out = int(metadata.get("rht_seed_out", str(v03ops.DEFAULT_OUT_RHT_SEED)))

    try:
        import comfy.ops  # type: ignore  # noqa: F401
        import comfy.sd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "ComfyUI runtime (`comfy.sd`) is not available in this Python environment. "
            "Use `load_alpha_v03_state_dict` and `make_alpha_v03_ops` directly for standalone loading."
        ) from exc

    try:
        import comfy.model_detection as comfy_model_detection  # type: ignore
    except ImportError:
        comfy_model_detection = None

    ops_cls = v03ops.make_alpha_v03_ops(
        compute_dtype=torch_dtype,
        runtime_mode=runtime_mode,
        use_triton_if_available=bool(use_triton_if_available),
        bits=bits,
        algo=algo,
        group_size=group_size,
        rht_seed_in=seed_in,
        rht_seed_out=seed_out,
        full_int8_modes=full_int8_modes,
        qkv_head_patches=qkv_head_patches,
        out_head_patches=out_head_patches,
        preunpack_fp4=preunpack_fp4,
        use_kconcat_nvfp4=use_kconcat_nvfp4,
        w4a8_n_strip=w4a8_n_strip,
        int8_w8a8_n_strip=int8_w8a8_n_strip,
        audio_w4a8_split=bool(audio_w4a8_split),
    )

    model_options: Dict[str, Any] = {
        "custom_operations": ops_cls,
        "dtype": torch_dtype,
    }
    try:
        with _scoped_detect_unet_config_int8_alias(comfy_model_detection):
            model_patcher = comfy.sd.load_diffusion_model_state_dict(
                sd,
                model_options=model_options,
                metadata=metadata,
            )
    finally:
        # Immediately release caller `sd` references to eliminate 2x host-RAM spikes on 16 GB PCs.
        sd.clear()
        del sd
    if model_patcher is None:
        raise RuntimeError(f"ComfyUI could not detect diffusion model architecture for {path.name!r}.")

    attach_alpha_v03_runtime_controller(
        model_patcher,
        runtime_mode=runtime_mode,
        early_sigma_steps=early_sigma_steps,
        early_sigma_cutoff=early_sigma_cutoff,
        metadata=metadata,
        audio_w4a8_split=bool(audio_w4a8_split),
    )

    if verify_crystal_integrity:
        root_mod = pack_eng._extract_diffusion_root(model_patcher)
        audit = v03ops.audit_loaded_alpha_v03_module(root_mod, metadata=metadata)
        log.info(
            "[MAINodes_H3AlphaV03Loader] Loaded %d Lambda-16 + %d head-patched + %d INT8 + %d dense layers (%.3f GB)",
            audit["lambda16_layers"],
            audit["head_patch_layers"],
            audit["corotated_int8_layers"],
            audit["dense_linear_layers"],
            audit["total_resident_gb"],
        )

    return model_patcher


# =============================================================================
# 3. ComfyUI Nodes (5 Nodes under `MAINodes/Quantization`)
# =============================================================================

class MAINodes_H3AlphaV03Loader:
    """Load an `8.25 GB` Alpha v0.3 Surgical Crystal (`Λ_16 ∩ E2M1` + Co-Rotated `INT8`) checkpoint."""

    CATEGORY = "MAINodes/Quantization"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "unet_name": (_list_diffusion_models(),),
                "runtime_mode": (list(v03ops.VALID_RUNTIME_MODES), {"default": "balanced_w4a8_early_sigma"}),
                "compute_dtype": (["bf16", "fp16"], {"default": "bf16"}),
                "use_triton_if_available": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "early_sigma_steps": ("INT", {"default": 4, "min": 0, "max": 20, "step": 1}),
                "early_sigma_cutoff": ("FLOAT", {"default": 0.965, "min": 0.0, "max": 1.0, "step": 0.005}),
                "verify_crystal_integrity": ("BOOLEAN", {"default": False}),
                "audio_w4a8_split": ("BOOLEAN", {"default": False}),
                "int8_w8a8_n_strip": (list(v03ops.VALID_INT8_W8A8_N_STRIP_MODES), {"default": "auto"}),
            },
        }

    def load_model(
        self,
        unet_name: str,
        runtime_mode: str = "balanced_w4a8_early_sigma",
        compute_dtype: str = "bf16",
        use_triton_if_available: bool = True,
        early_sigma_steps: int = 4,
        early_sigma_cutoff: float = 0.965,
        verify_crystal_integrity: bool = False,
        audio_w4a8_split: bool = False,
        int8_w8a8_n_strip: str = "auto",
    ) -> Tuple[Any]:
        ckpt_path = _resolve_diffusion_path(unet_name)
        model_patcher = load_h3_alpha_v03_checkpoint(
            ckpt_path,
            runtime_mode=runtime_mode,
            compute_dtype=compute_dtype,
            use_triton_if_available=use_triton_if_available,
            early_sigma_steps=early_sigma_steps,
            early_sigma_cutoff=early_sigma_cutoff,
            verify_crystal_integrity=verify_crystal_integrity,
            int8_w8a8_n_strip=int8_w8a8_n_strip,
            audio_w4a8_split=audio_w4a8_split,
        )
        return (model_patcher,)


class MAINodes_H3CrystalLoRAStack:
    """Chainable Multi-LoRA stack builder with independent strengths, block/target scopes, and anatomy guard."""

    CATEGORY = "MAINodes/Quantization"
    RETURN_TYPES = ("H3_LORA_STACK",)
    RETURN_NAMES = ("lora_stack",)
    FUNCTION = "append_lora"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "lora_name": (_list_loras(),),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "block_scope": (list(pack_eng.VALID_BLOCK_SCOPES), {"default": "all"}),
                "target_scope": (list(pack_eng.VALID_TARGET_SCOPES), {"default": "all"}),
                "anatomy_guard": (list(pack_eng.VALID_ANATOMY_GUARDS), {"default": "soft"}),
            },
            "optional": {
                "prev_stack": ("H3_LORA_STACK",),
                "custom_block_ranges": ("STRING", {"default": "", "multiline": False}),
                "enabled": ("BOOLEAN", {"default": True}),
            },
        }

    def append_lora(
        self,
        lora_name: str,
        strength: float = 1.0,
        block_scope: str = "all",
        target_scope: str = "all",
        anatomy_guard: str = "soft",
        prev_stack: Optional[Sequence[pack_eng.LoRAStackItem]] = None,
        custom_block_ranges: str = "",
        enabled: bool = True,
    ) -> Tuple[Tuple[pack_eng.LoRAStackItem, ...]]:
        items: List[pack_eng.LoRAStackItem] = list(prev_stack or ())
        resolved_path: Optional[str] = None
        if enabled:
            try:
                resolved_path = str(_resolve_lora_path(lora_name))
            except FileNotFoundError:
                resolved_path = lora_name
        item = pack_eng.LoRAStackItem(
            name=Path(lora_name).name,
            strength=float(strength),
            block_scope=str(block_scope),
            target_scope=str(target_scope),
            anatomy_guard=str(anatomy_guard),
            custom_block_ranges=str(custom_block_ranges or ""),
            path=resolved_path,
            enabled=bool(enabled),
        )
        items.append(item)
        return (tuple(items),)


class MAINodes_H3ApplyLoRAStack:
    """Apply a Multi-LoRA stack to a crystal model with zero requantization, clone isolation, and padded rank buffers."""

    CATEGORY = "MAINodes/Quantization"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "summary")
    FUNCTION = "apply_stack"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "lora_stack": ("H3_LORA_STACK",),
                "pack_mode": (list(pack_eng.VALID_PACK_MODES), {"default": "concat"}),
                "target_rank": ([str(r) for r in pack_eng.VALID_TARGET_RANKS], {"default": "64"}),
                "pad_rank": (list(pack_eng.VALID_PAD_RANK_CHOICES), {"default": "auto"}),
            },
            "optional": {
                "global_strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "anatomy_guard_override": (["per_lora", *pack_eng.VALID_ANATOMY_GUARDS], {"default": "per_lora"}),
            },
        }

    def apply_stack(
        self,
        model: Any,
        lora_stack: Sequence[pack_eng.LoRAStackItem],
        pack_mode: str = "concat",
        target_rank: str = "64",
        pad_rank: str = "auto",
        global_strength: float = 1.0,
        anatomy_guard_override: str = "per_lora",
    ) -> Tuple[Any, str]:
        root_mod = pack_eng._extract_diffusion_root(model)
        meta = (
            model.model_options.get("h3_alpha_v03_metadata")
            if hasattr(model, "model_options") and isinstance(model.model_options, dict)
            else None
        )
        causal_heads = v03ops.extract_causal_heads_from_model(root_mod, metadata=meta)
        inferred_hd = v03ops.infer_head_dim_from_model(root_mod, metadata=meta)
        plan = pack_eng.CrystalMultiLoRAEngine.compile_stack(
            lora_stack,
            pack_mode=str(pack_mode),
            target_rank=int(target_rank),
            pad_rank=pad_rank,
            global_strength=float(global_strength),
            anatomy_guard_override=str(anatomy_guard_override),
            causal_heads_by_block=causal_heads,
            head_dim=inferred_hd,
        )
        patched_clone = pack_eng.apply_plan_to_model_patcher(model, plan, clone=True)
        eff_plan = (
            patched_clone.model_options.get("h3_crystal_lora_plan", plan)
            if hasattr(patched_clone, "model_options") and isinstance(patched_clone.model_options, dict)
            else plan
        )
        return (patched_clone, eff_plan.summary_text())


class MAINodes_H3BakeLoRAPack:
    """Bake a Multi-LoRA stack into a single reusable `.h3lorapack.safetensors` preset with provenance & energy summary."""

    CATEGORY = "MAINodes/Quantization"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("pack_path", "summary")
    FUNCTION = "bake_pack"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "lora_stack": ("H3_LORA_STACK",),
                "output_name": ("STRING", {"default": "h3_crystal_lora_preset", "multiline": False}),
                "pack_mode": (["svd_compress", "concat"], {"default": "svd_compress"}),
                "target_rank": ([str(r) for r in pack_eng.VALID_TARGET_RANKS], {"default": "64"}),
            },
            "optional": {
                "model": ("MODEL",),
                "anatomy_guard": (["per_lora", *pack_eng.VALID_ANATOMY_GUARDS], {"default": "per_lora"}),
                "output_dir": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def bake_pack(
        self,
        lora_stack: Sequence[pack_eng.LoRAStackItem],
        output_name: str = "h3_crystal_lora_preset",
        pack_mode: str = "svd_compress",
        target_rank: str = "64",
        model: Optional[Any] = None,
        anatomy_guard: str = "per_lora",
        output_dir: str = "",
    ) -> Tuple[str, str]:
        causal_heads: Dict[int, List[int]] = {}
        inferred_hd: Optional[int] = None
        if model is not None:
            root_mod = pack_eng._extract_diffusion_root(model)
            meta = (
                model.model_options.get("h3_alpha_v03_metadata")
                if hasattr(model, "model_options") and isinstance(model.model_options, dict)
                else None
            )
            causal_heads = v03ops.extract_causal_heads_from_model(root_mod, metadata=meta)
            inferred_hd = v03ops.infer_head_dim_from_model(root_mod, metadata=meta)

        # Fail-closed guard check: never emit dishonest `anatomy_guard="lock"/"soft"` metadata with 0 guarded heads!
        guard_override = str(anatomy_guard or "per_lora").strip().lower()
        wants_guard = guard_override in ("soft", "lock") or (
            guard_override == "per_lora"
            and any(
                bool(item.enabled) and str(item.anatomy_guard or "off").strip().lower() in ("soft", "lock")
                for item in lora_stack
            )
        )
        if wants_guard and not causal_heads:
            if model is None:
                raise ValueError(
                    f"MAINodes_H3BakeLoRAPack requires an Alpha v0.3 `model` input when anatomy_guard is active "
                    f"(anatomy_guard={anatomy_guard!r}); refusing to bake misleading guarded metadata with 0 guarded "
                    f"heads. Connect the Alpha v0.3 `model` or explicitly set anatomy_guard='off'."
                )
            raise ValueError(
                f"MAINodes_H3BakeLoRAPack found no causal anatomy head metadata on the connected model for "
                f"anatomy_guard={anatomy_guard!r}; refusing to bake misleading guarded metadata with 0 guarded heads. "
                f"Connect an Alpha v0.3 model with causal head patches or set anatomy_guard='off'."
            )

        plan = pack_eng.CrystalMultiLoRAEngine.compile_stack(
            lora_stack,
            pack_mode=str(pack_mode),
            target_rank=int(target_rank),
            pad_rank="auto",
            anatomy_guard_override=guard_override,
            causal_heads_by_block=causal_heads,
            head_dim=inferred_hd,
            require_causal_heads_when_guarded=True,
        )
        out_base = _default_pack_output_dir(output_dir)
        safe_name = Path(output_name).name or "h3_crystal_lora_preset"
        out_path = out_base / safe_name
        baked = pack_eng.bake_lora_pack(plan, out_path)
        es = baked["energy_summary"]
        summary = (
            f"Baked {baked['source_count']} LoRAs -> {Path(baked['path']).name} "
            f"({baked['layer_count']} layers, {baked['size_bytes'] / (1024.0 * 1024.0):.2f} MiB, "
            f"guard={plan.anatomy_guard_summary}, guarded_heads={plan.guarded_heads_total}, "
            f"mean energy {es.get('mean_energy_pct', 100.0):.2f}%, min {es.get('min_energy_pct', 100.0):.2f}%)"
        )
        return (baked["path"], summary)


class MAINodes_H3LoadLoRAPack:
    """1-click `< 15 ms` hot-swap loader for baked `.h3lorapack.safetensors` Multi-LoRA presets."""

    CATEGORY = "MAINodes/Quantization"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "summary")
    FUNCTION = "load_pack"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "pack_name": (_list_lora_packs(),),
                "pack_strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "anatomy_guard": (["inherit", *pack_eng.VALID_ANATOMY_GUARDS], {"default": "inherit"}),
            },
            "optional": {
                "pad_rank": (list(pack_eng.VALID_PAD_RANK_CHOICES), {"default": "auto"}),
            },
        }

    def load_pack(
        self,
        model: Any,
        pack_name: str,
        pack_strength: float = 1.0,
        anatomy_guard: str = "inherit",
        pad_rank: str = "auto",
    ) -> Tuple[Any, str]:
        pack_path = _resolve_pack_path(pack_name)
        root_mod = pack_eng._extract_diffusion_root(model)
        meta = (
            model.model_options.get("h3_alpha_v03_metadata")
            if hasattr(model, "model_options") and isinstance(model.model_options, dict)
            else None
        )
        causal_heads = v03ops.extract_causal_heads_from_model(root_mod, metadata=meta)
        inferred_hd = v03ops.infer_head_dim_from_model(root_mod, metadata=meta)
        plan = pack_eng.load_lora_pack(
            pack_path,
            pack_strength=float(pack_strength),
            anatomy_guard=str(anatomy_guard),
            pad_rank=pad_rank,
            causal_heads_by_block=causal_heads,
            head_dim=inferred_hd,
        )
        patched_clone = pack_eng.apply_plan_to_model_patcher(model, plan, clone=True)
        eff_plan = (
            patched_clone.model_options.get("h3_crystal_lora_plan", plan)
            if hasattr(patched_clone, "model_options") and isinstance(patched_clone.model_options, dict)
            else plan
        )
        return (patched_clone, f"{pack_path.name} @ {pack_strength:+.2f}x | {eff_plan.summary_text()}")


NODE_CLASS_MAPPINGS = {
    "MAINodes_H3AlphaV03Loader": MAINodes_H3AlphaV03Loader,
    "MAINodes_H3CrystalLoRAStack": MAINodes_H3CrystalLoRAStack,
    "MAINodes_H3ApplyLoRAStack": MAINodes_H3ApplyLoRAStack,
    "MAINodes_H3BakeLoRAPack": MAINodes_H3BakeLoRAPack,
    "MAINodes_H3LoadLoRAPack": MAINodes_H3LoadLoRAPack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAINodes_H3AlphaV03Loader": "H3 Alpha v0.3 Crystal Loader (8.25 GB)",
    "MAINodes_H3CrystalLoRAStack": "H3 Crystal LoRA Stack",
    "MAINodes_H3ApplyLoRAStack": "H3 Apply Crystal LoRA Stack",
    "MAINodes_H3BakeLoRAPack": "H3 Bake Crystal LoRA Pack",
    "MAINodes_H3LoadLoRAPack": "H3 Load Crystal LoRA Pack",
}
