# MiniMax-H3 `E8 ∩ E2M1` & `Alpha v0.3 / v0.4-Surgical` Crystal Loaders + Multi-LoRA Pack

> ⚠️ **EXPERIMENTAL / ALPHA — NOT FULLY TESTED.** These quantization loaders and Crystal LoRA pack nodes live on the experimental `feat/h3-e8-e2m1-loader` branch. Core tensor math, `blocks.0` INT8 detection aliasing, dynamic `Aud=W4A8` slice hook, and multi-LoRA stacking are covered by zero-GPU CPU tests and limited Blackwell (`SM120`) renders; broad multi-GPU, Windows, ROCm, and long-clip production coverage has **not** been completed. Interfaces and checkpoint formats may change.

**Category:** `MAINodes/Quantization` · **Modules:** [`nodes_e8_e2m1_loader.py`](../nodes_e8_e2m1_loader.py), [`e8_e2m1_ops.py`](../e8_e2m1_ops.py), [`nodes_h3_crystal_lora.py`](../nodes_h3_crystal_lora.py), [`h3_alpha_v03_ops.py`](../h3_alpha_v03_ops.py), [`h3_crystal_lora_pack.py`](../h3_crystal_lora_pack.py) · **Index:** [`ALPHA.md`](../ALPHA.md)

**Example Workflows:**
- Drag-and-drop ComfyUI Web UI: [`examples/experimental/h3_e8_e2m1_alpha_loader.json`](../examples/experimental/h3_e8_e2m1_alpha_loader.json)
- ComfyUI API (`/prompt`): [`examples/experimental/h3_e8_e2m1_alpha_loader_api.json`](../examples/experimental/h3_e8_e2m1_alpha_loader_api.json)

---

## 1. Overview & Hardware-Tier Guidance

This suite provides two ultra-compact quantized MiniMax-H3 DiT checkpoint loaders plus a Crystal-aware multi-LoRA stack/bake/load pipeline:

| Loader Node | Checkpoint Family | Approximate Footprint | Primary Target |
|---|---|---:|---|
| `MAINodes_H3E8E2M1Loader` | `mainodes_e8_e2m1_18b_v1` (`E8 ∩ E2M1 18b` + optional Rank-32 BF16 residual + `0.37%` spine) | **`6.25 GB`** | Extreme VRAM compression, `E2M1` bit-exact lattice study |
| `MAINodes_H3AlphaV03Loader` | `Alpha v0.3` (`8.25 GB`) & **`Alpha v0.4-Surgical` (`9.14 GB`)** (`Λ_16 ∩ E2M1` + Co-Rotated `RHT-256`/`ConvRot` `INT8` + Top-2% causal head protection) | **`8.25–9.14 GB`** | **`16–24 GB` VRAM cards** needing multi-shot headroom + Crystal LoRA stacking |

### Honest Hardware-Tier Scope (Stock-Core Baseline)

- **`16–24 GB` VRAM GPUs (e.g., RTX 4090 / 5080 / 5090 laptop):** `Alpha v0.4-Surgical` (`9.14 GB`) and `E8 ∩ E2M1` (`6.25 GB`) save ~11–14 GB of weight VRAM compared to Stock-Core `INT8 ConvRot` (`20.97 GB`), letting MiniMax-H3 + multi-shot buffers stay resident without heavy host-RAM thrashing.
- **`48–96 GB` VRAM GPUs (e.g., RTX PRO 6000 Blackwell `96 GiB`):** Stock-Core ComfyUI **`INT8 ConvRot` (`20.97 GB`)** paired with stock `comfy_kitchen` Video VAE and built-in **`comfy_kitchen_int8` / `comfy_kitchen_spark`** attention kernels is already VRAM-comfortable and remains the reference speed/quality baseline. Use these experimental loaders on large cards only when testing low-VRAM parity or Crystal LoRA packs.

---

## 2. Key Mechanisms

### `MAINodes_H3E8E2M1Loader` (`6.25 GB` `E8 ∩ E2M1 18b`)
- **Bit-Exact `E2M1` Lattice Codebook:** `257,649` points across `41` signed-permutation orbits (`max_norm2 = 22`) where every coordinate is an exact Blackwell `SM120` FP4 `E2M1` value (`max |E2M1 cast err| == 0.0`).
- **Zero-Padding 18-Bit Storage:** Packs `4 × 18 = 72` bits into `9` bytes per 32-dim chunk (`2.3125 bpw` with FP16 per-256-group scales) while keeping `weight.shape[0] == out_features` so ComfyUI's native `detect_unet_config` detects MiniMax-H3 geometry without core patches.
- **Activation-Side `RHT-256`:** Rotates activations `x_rot = (x_pad_blk * signs) @ H` instead of inverse-rotating weights per forward pass.
- **`unpack_backend` Options:** `auto`, `pytorch_bf16`, `triton_bf16`, `nvfp4_e2m1_direct`.

### `MAINodes_H3AlphaV03Loader` (`Alpha v0.3` `8.25 GB` & `Alpha v0.4-Surgical` `9.14 GB`)
- **Three Runtime Precision Modes (zero weight reload):**
  - `fast_w4a4_w8a8`: Native SM120 `W4A4` FP4 Tensor Cores (`Λ_16`) + `W8A8` (`torch._int_mm`) INT8 Tensor Cores.
  - `balanced_w4a8_early_sigma` *(default)*: Runs early denoising steps (`early_sigma_steps=4`, `early_sigma_cutoff=0.965`) in `W4A16 + W8A16` for structural lock, then switches cleanly to `W4A8 + W8A8` for late steps.
  - `max_w4a16_w8a16`: Full `W4A16 + W8A16` BF16-activation precision on every step.
- **Zero-Copy `blocks.0` INT8 Detection Alias:** In `Alpha v0.4-Surgical` (`9.14 GB`), `blocks.0` layers are Co-Rotated `INT8` (`*.weight_i8`). The loader wraps `comfy.model_detection.detect_unet_config` inside a thread-safe context manager (`_scoped_detect_unet_config_int8_alias`) that exposes a zero-copy shallow dict alias (`blocks.0.{attn.qkv_proj,mlp.fc1,attn.to_gate_compress}.weight -> *.weight_i8`) strictly during config detection without duplicating tensors or leaking keys into `load_model_weights`.
- **Automatic Dynamic `Aud=W4A8` Slice Hook (`audio_w4a8_split`):** When `audio_w4a8_split=True` (or requested by checkpoint metadata), installs a dynamic `_run_blocks` `layout.segments` hook that isolates audio tokens onto the `W4A8` path with fail-closed `audio_w4a8_split_calls` telemetry and zero-leak cleanup on clone/detach.
- **Pairing with `comfy_kitchen_int8` / `comfy_kitchen_spark`:** Output `MODEL` is a standard ComfyUI `ModelPatcher` compatible with stock `comfy_kitchen` Video VAE and `comfy_kitchen_int8` / `comfy_kitchen_spark` attention acceleration (e.g., `H3SparkAttn` / `H3AccelPreset`).

### Crystal Multi-LoRA Stack, Bake & Load (`nodes_h3_crystal_lora.py`)
- **`MAINodes_H3CrystalLoRAStack`**: Chain multiple LoRAs with per-LoRA `strength`, `block_scope` (`all`, `early_0_24`, `late_25_49`, `mid_15_37`, `no_cliff_0_47`, `custom`), `target_scope` (`all`, `attn_only`, `mlp_only`, `qkv_only`, `down_proj_only`), and `anatomy_guard` (`off`, `soft`, `lock`).
- **`MAINodes_H3ApplyLoRAStack`**: Applies a chained `H3_LORA_STACK` via `concat` or `svd_compress` (`target_rank` `32..128`, `pad_rank` `auto|64|96|128`) using zero-recapture padded residual buffers.
- **`MAINodes_H3BakeLoRAPack` / `MAINodes_H3LoadLoRAPack`**: Pre-bake a multi-LoRA stack into a single `.h3lorapack.safetensors` preset file on disk and reload it in one node.

---

## 3. Requirements, SM120 vs Non-SM120 Fallback & Known Limits

- **Requirements:** ComfyUI with MiniMax-H3 support, PyTorch (`bf16` recommended), `safetensors`, and an `E8 ∩ E2M1` (`mainodes_e8_e2m1_18b_v1`) or `Alpha v0.3 / v0.4-Surgical` (`mainodes_lambda16_corotated_int8_v1`) checkpoint placed in `ComfyUI/models/diffusion_models/`.
- **SM120 (Blackwell) vs Non-SM120 Fallback:**
  - On **Blackwell (`SM120`)** with Triton 3.5+ and PyTorch FP4 `torch._scaled_mm`, `unpack_backend="auto"` and `fast_w4a4_w8a8` engage native FP4/INT8 Tensor Core paths.
  - On **non-SM120 GPUs (Ada/Ampere/Hopper)** or **CPU**, Triton/FP4 fast paths fall back cleanly to PyTorch `BF16` (`pytorch_bf16` / `max_w4a16_w8a16`), preserving mathematical correctness at higher compute cost. Set `use_triton_if_available=False` to force pure PyTorch for debugging.
- **Tested vs Untested:**
  - **Tested:** Pure-CPU unit & real-contract tests (`tests/test_e8_e2m1_comfy_node.py`, `tests/test_h3_alpha_v03_lora_pack.py`), `blocks.0` INT8 alias detection, `E2M1` bit-exact parity audit, and single-machine Blackwell (`SM120`) Linux renders.
  - **Untested:** Multi-GPU setups, Windows, ROCm, non-Blackwell GPU speed benchmarks, and long multi-segment chains under `--lowvram`.
- **Known Limits:**
  - Requires checkpoints serialized specifically in `mainodes_e8_e2m1_18b_v1` or `mainodes_lambda16_corotated_int8_v1` format; standard ComfyUI `INT8 ConvRot` checkpoints should use stock `UNETLoader`.
  - `verify_e2m1_parity=True` / `verify_crystal_integrity=True` add startup verification overhead; keep `False` for routine renders after validating a newly downloaded checkpoint once.
