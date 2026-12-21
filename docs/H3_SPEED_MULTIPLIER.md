# MiniMax-H3 True-24fps Speed Multiplier (`0.5x` Slow / `1.0x` Normal / `2.0x+` Fast)

> ⚠️ **EXPERIMENTAL / ALPHA — NOT FULLY TESTED.** `MAINodes_H3SpeedRetimePrewarp` and `MAINodes_H3SpeedDeRoPEPatch` live on the experimental `feat/h3-e8-e2m1-loader` branch. Grid arithmetic, `1.0x` exact identity bypass, DIS optical-flow pre-warp + PyTorch fallback, 32 kHz audio resampling, and block-stratified DeRoPE patching are verified by zero-GPU real-contract CPU tests and single-machine Linux GPU trials (`0.5x` G2, `1.0x`, `2.0x` D2), but broad content diversity (dialogue lip-sync, extreme `0.25x`/`4.0x` ratios, anime vs live-action, multi-GPU/Windows/ROCm) is **not** yet fully tested. Parameters may change.

**Category:** `MAINodes/MiniMax-H3 Motion` · **Module:** [`h3_true_clock_speed.py`](../h3_true_clock_speed.py) · **Index:** [`ALPHA.md`](../ALPHA.md)

**Example Workflows:**
- Drag-and-drop ComfyUI Web UI: [`examples/experimental/h3_speed_multiplier_slow_normal_fast.json`](../examples/experimental/h3_speed_multiplier_slow_normal_fast.json) *(also mirrored at [`examples/h3_speed_multiplier_slow_normal_fast.json`](../examples/h3_speed_multiplier_slow_normal_fast.json))*
- ComfyUI API (`/prompt`): [`examples/experimental/h3_speed_multiplier_slow_normal_fast_api.json`](../examples/experimental/h3_speed_multiplier_slow_normal_fast_api.json) *(also mirrored at [`examples/h3_speed_multiplier_slow_normal_fast_api.json`](../examples/h3_speed_multiplier_slow_normal_fast_api.json))*

---

## 1. Overview & Nodes

Instead of frame-blending or post-hoc optical-flow interpolation alone, the **True-24fps Speed Multiplier** pair retimes a Stage-1 MiniMax-H3 clip at pixel level with occlusion-aware flow and then runs a lightweight Stage-2 MiniMax-H3 refinement pass with **Block-Stratified `TrueClock YaRN` / `DeRoPE` temporal RoPE scaling**, so slowed or sped-up motion renders natively at 24 fps with coherent cloth, water, hair, and lighting physics.

| Node ID | Display Name | Role |
|---|---|---|
| `MAINodes_H3SpeedRetimePrewarp` | `H3 Speed Multiplier Pre-Warp (0.5x / 1x / 2x)` | Single numeric `speed_multiplier` widget (`0.25–4.0`, step `0.5`, or click to type any custom value like `0.75`, `1.5`, `3.0`). Computes the legal MiniMax-H3 `17*k + 5` frame count, runs bidirectional DIS optical-flow pre-warp + exact 32 kHz audio resampling, and outputs auto-tuned Stage-2 parameters (`inject_strength`, `block_end`, `k_lo`, `k_hi`). |
| `MAINodes_H3SpeedDeRoPEPatch` | `H3 Speed Multiplier DeRoPE Patch` | Clones `model` and installs block-stratified temporal RoPE scaling on `blocks[0 .. block_end - 1]`. At `speed_multiplier == 1.0`, returns exact object identity (`out_model is model`) with zero patches. |

---

## 2. Key Mechanisms

### Single Numeric `speed_multiplier` & Auto-Tuned Presets (`G2`, `G3`, `D2`)
`resolve_speed_params(speed_multiplier, full_band_rope)` automatically selects the measured operating point:

| Regime | `speed_multiplier` | `full_band_rope` | `inject_strength` | `block_end` | `k_lo .. k_hi` | Notes |
|---|---:|---|---:|---:|---|---|
| **Exact Bypass** | `1.0` | any | `0.0` | `0` | `1.0 .. 5.0` | **Strict identity** (`out_images is images`, `out_audio is audio`, `out_model is model`) |
| **`G2` Slow-Mo *(recommended)*** | `< 1.0` (e.g., `0.5`) | `False` | `0.38` | `42` (`b0..41`) | `1.0 .. 5.0` | Preserves late blocks `b42..49` and lowest temporal band `k0` for natural texture & detail |
| **`G3` Full-Band Slow-Mo** | `< 1.0` (e.g., `0.5`) | `True` | `0.38` | `50` (`b0..49`) | `0.0 .. 5.0` | Scales all 50 blocks and band `k0..5` for maximum temporal clock lock |
| **`D2` Fast-Mo** | `> 1.0` (e.g., `2.0`, `3.0`, `4.0`) | `False` | `0.28` | `42` (`b0..41`) | `1.0 .. 5.0` | Lower inject (`0.28`) preserves fast-forward choreography without over-hallucinating |

### Legal MiniMax-H3 `17*k + 5` Frame Grid
- MiniMax-H3's causal Video VAE `(1, 4, 4, 4, 4)` + audio clock aligns cleanly on **`17*k + 5`** frames (`k >= 2`, minimum **`39f`**): e.g., `39, 56, 73, 90, 107, 124, 141, 158, ...`.
- Examples from `legal_h3_target_frames`:
  - `73f` @ `0.5x` -> **`158f`** · `73f` @ `0.75x` -> **`107f`** · `73f` @ `1.0x` -> **`73f`** · `73f` @ `2.0x` -> **`39f`**
  - `158f` @ `2.0x` -> **`73f`** · `158f` @ `3.0x` -> **`56f`** · `158f` @ `4.0x` -> **`39f`**

### Bidirectional Occlusion-Aware DIS Pixel-Flow Pre-Warp
- Computes uniform fractional timestamps `u(t) = t * (src_frames - 1) / (dst_frames - 1)` so motion never stutters on uneven frame holds.
- When `opencv-python` (`cv2`) is installed, runs `cv2.DISOpticalFlow` (`PRESET_MEDIUM`, `finestScale=0`, `variationalRefinementIterations=5`) forward & backward, computes Brox/Sundaram forward-backward visibility maps, and performs foreground-priority Z-splatting (`_splat_flow_to_time`) to eliminate ghosting around moving silhouettes.
- **Audio Resampling:** Resamples ComfyUI `AUDIO` dicts to exact `round(target_frames / fps * sample_rate)` samples with NaN/Inf sanitization and `[-1, 1]` clamping.

---

## 3. Requirements, Fallback & Known Limits

- **Requirements:** ComfyUI with MiniMax-H3 support, PyTorch, NumPy. Optional `opencv-python` (`cv2`) for DIS optical-flow pre-warp.
- **No-`cv2` / Non-SM120 Fallback:**
  - If `cv2` is absent, `MAINodes_H3SpeedRetimePrewarp` falls back automatically to pure-PyTorch uniform-`Δu` linear temporal resampling (`method="torch_linear_fallback"`).
  - `MAINodes_H3SpeedDeRoPEPatch` is 100% pure PyTorch and runs identically on Blackwell (`SM120`), Ada/Ampere/Hopper GPUs, and CPU.
- **Tested vs Untested:**
  - **Tested:** Zero-GPU CPU contract tests (`tests/test_h3_speed_multiplier.py`), legal `17*k + 5` grid checks, `1.0x` identity checks, `cv2`-absent fallback, block-stratified DeRoPE hook shapes, and single-machine Linux GPU renders (`73f -> 158f` `0.5x G2` and `73f -> 39f` `2.0x D2`).
  - **Untested:** Spoken dialogue lip-sync under `0.5x`/`2.0x`, extreme `0.25x` / `4.0x` ratios on long clips, anime/cel-shaded footage, Windows/ROCm, and non-Euler samplers.
- **Known Limits:**
  - Audio resampling uses time-domain linear interpolation (pitch shifts with speed); for speech/dialogue preservation, pair with an external pitch-preserving time-stretcher or mute audio during Stage 2.
  - Very short inputs clamp to the `39f` minimum legal MiniMax-H3 grid (`k = 2`).
