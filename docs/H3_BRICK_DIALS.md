# MiniMax-H3 Brick Dials, Attention Couplers & Audio-Reactive 3D Masks

> ⚠️ **EXPERIMENTAL / ALPHA — NOT FULLY TESTED.** `MAINodes_H3BrickDial`, `MAINodes_H3AttentionCoupler`, and `MAINodes_H3AudioReactiveDialMask` live on the experimental `feat/h3-e8-e2m1-loader` branch. All math operators, tiled online LSE kernels, causal `(1,4,4,4,4)` SAM2/SAM3 mask adaptation, and fail-closed `sol_attn` / `spark_attn` guards are verified by zero-GPU real-contract CPU tests, but end-to-end multi-scene GPU renders across diverse prompts, audio genres, and SAM2/SAM3 masks are **not** yet exhaustively tested. JSON schemas and defaults may change.

**Category:** `MAINodes/KVDeck Text Bricks` · **Modules:** [`brick_dials_nodes.py`](../brick_dials_nodes.py), [`brick_dials_audio_reactive.py`](../brick_dials_audio_reactive.py), [`brick_dials_ops.py`](../brick_dials_ops.py), [`brick_dials_runtime.py`](../brick_dials_runtime.py), [`brick_dials_receipts.py`](../brick_dials_receipts.py) · **Index:** [`ALPHA.md`](../ALPHA.md)

**Example Workflows:**
- Drag-and-drop ComfyUI Web UI: [`examples/experimental/h3_brick_dials_audio_reactive_mask.json`](../examples/experimental/h3_brick_dials_audio_reactive_mask.json)
- ComfyUI API (`/prompt`): [`examples/experimental/h3_brick_dials_audio_reactive_mask_api.json`](../examples/experimental/h3_brick_dials_audio_reactive_mask_api.json)

---

## 1. Overview & Nodes

The **Brick Dials** subsystem injects localized, time-varying, and audio-reactive text-brick steering directly inside MiniMax-H3's self-attention blocks (pre-`out_proj`), preserving exact softmax mass conservation (`sum(w) == 1`) and exact neutral-path identity (`out_model is model`, zero clones when disabled or all rows are neutral).

| Node ID | Display Name | Role |
|---|---|---|
| `MAINodes_H3AudioReactiveDialMask` | `H3 Audio-Reactive Dial & Mask` | Pure NumPy/PyTorch STFT/FFT DSP (`< 5 ms` CPU, zero `librosa`/`scipy`) extracting frequency-band envelopes/onsets from `AUDIO` and shaping a 2D/3D SAM2/SAM3 `MASK` + injecting a `TemporalCurve` into the Brick Dials `rack` JSON. |
| `MAINodes_H3AttentionCoupler` | `H3 Attention Coupler` | Data-only coupler planner (`Beat`, `Pair`, `Viscosity` rules) with zero model cloning; merges upstream `H3_ATTENTION_COUPLERS` plans and rejects duplicate rule IDs. |
| `MAINodes_H3BrickDial` | `H3 Brick Dials` | Single-owner pre-`out_proj` runtime patcher combining up to 5 text-only `KVDECK_TEXT_BRICK` sockets (`brick_1..brick_5`), optional `couplers`, optional `retake_latent` (`R(q)` receiver gating), and optional `spatial_mask`. |

---

## 2. Key Mechanisms

### 2D/3D SAM2/SAM3 Causal `(1,4,4,4,4)` `MASK` Auto-Adaptation
- `MAINodes_H3AudioReactiveDialMask` accepts any standard ComfyUI/SAM2/SAM3/Kijai `MASK` tensor shape (`[H, W]`, `[1, H, W]`, `[T_pix, H, W]`, or `[T_pix, 1, H, W]`), applies optional morphological dilation/erosion (`dilate_px`), Gaussian feathering (`feather_px`), temporal windowing (`temporal_start_frame`, `temporal_end_frame`, `fade_frames`), and spatial shaping (`auto_base_or_full`, `full_frame`, `base_mask_multiply`, `base_mask_invert`, `radial_center`, `radial_edge_vignette`, `bottom_up_eq`, `horizontal_sweep`).
- Inside `brick_dials_ops.adapt_spatial_temporal_mask_to_video_tokens`, pixel-frame masks `[F_pix, H, W]` are automatically mapped onto MiniMax-H3's exact causal Video VAE token lattice **`(1, 4, 4, 4, 4)`** (first token covers frame `0`, each subsequent token averages its exact 4-frame causal bin) and downsampled to latent `(lt, latent_h, latent_w)` patch tokens.
- Audio DSP supports 7 bands (`full`, `sub_bass` 20–80 Hz, `bass` 60–250 Hz, `mid` 250–2000 Hz, `vocal` 300–3400 Hz, `high` 4–12 kHz, `onset_flux`) and 5 curve modes (`envelope`, `onset_pulse`, `gate_binary`, `invert`, `constant_one`) with configurable `attack_ms`, `release_ms`, `threshold`, `gamma`, `floor`, and `ceiling`.

### Tiled Online LSE (`Q=512 / K=1024`)
- `torch_group_lse_and_output` computes exact `(O_g, L_g)` in FP32/FP64 using **query/key-tiled online log-sum-exp (`Q_TILE_BLOCK_SIZE = 512`, `K_TILE_BLOCK_SIZE = 1024`)**, avoiding `O(S^2)` attention matrix materialization on `720p` / long-sequence MiniMax-H3 runs (`S = 17k..48k`).
- Exact RAMP LSE stem mixing (`torch_mix_lse_stems`) guarantees `sum(w) == 1`, `w_0 >= p_0`, and bit-exact bypass when strength `s == 0`.
- When wired alongside `MAINodes_H3SurgicalRetake` (`retake_latent`), `torch_compose_retake` applies `O_final = O_U + R(q) * (O_mix - O_U)` without double-multiplying the receiver gate `R(q)`.

### Fail-Closed `sol_attn` / Output-Only Sparse Attention Boundary
- Because Brick Dials requires exact pre-`out_proj` log-sum-exp (`LSE`) statistics to merge stems and couplers without norm distortion, `brick_dials_receipts.detect_output_only_backend` inspects the model's attention override chain for output-only sparse backends (`sol_attn`, `spark_attn`, `sparse`, `sla_`, `_sla`, `vsa`).
- If an active Brick Dials / Coupler configuration encounters an output-only sparse attention backend (`sol_attn`, `spark_attn`, etc.) or a duplicate Brick Dials owner, it **fails closed** with a clear diagnostic error rather than silently corrupting attention weights. Disable `H3SparkAttn` / `sol_attn` on active Brick Dials blocks, or keep the Brick Dials rack neutral/disabled (`enabled: false`).

---

## 3. Requirements, Non-SM120 Fallback & Known Limits

- **Requirements:** ComfyUI with MiniMax-H3 support, PyTorch, NumPy. Zero `librosa`, `scipy`, or SAM dependency required (SAM2/SAM3 masks are optional `MASK` inputs).
- **Non-SM120 / CPU Fallback:** 100% pure PyTorch + NumPy; runs identically on Blackwell (`SM120`), Ada/Ampere/Hopper GPUs, and CPU without custom CUDA/Triton kernels.
- **Tested vs Untested:**
  - **Tested:** Zero-GPU real-contract CPU fixtures (`tests/test_h3_cpu_real_contract_pipeline.py`), tiled LSE equivalence vs dense FP64, 2D/3D causal `(1,4,4,4,4)` mask alignment, audio-reactive envelope/onset extraction, and fail-closed `sol_attn` / `spark_attn` boundary checks.
  - **Untested:** Wide multi-seed GPU visual/audio A/B benchmarks across diverse music tracks, live SAM2/SAM3 video segmentation chains, and complex multi-coupler (`Beat` + `Pair` + `Viscosity`) stacks.
- **Known Limits:**
  - `brick_1..brick_5` accept **text-only** `KVDECK_TEXT_BRICK` objects in v1; visual/multimodal reference bricks are rejected fail-closed.
  - Pairwise dense coupling (`Pair` / `Viscosity`) enforces `MAX_PAIRWISE_DENSE_TOKENS = 2048` to prevent `O(S^2)` VRAM spikes.
  - Incompatible with output-only sparse attention overrides (`sol_attn`, `spark_attn`) on active blocks.
