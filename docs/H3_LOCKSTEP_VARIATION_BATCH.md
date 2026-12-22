# MiniMax-H3 Lockstep 1-Block Sparse-ROI Multi-Variation Batch

> **Status:** Live-verified on single-machine Linux (`NVIDIA RTX PRO 6000 Blackwell`, `ComfyUI-MAINodes` + stock `comfy_kitchen` Video VAE + `32 kHz` Audio VAE) and covered by zero-GPU real-contract CPU fixtures (`< 2 s`, `pytest -W error`). Multi-GPU, Windows, ROCm, and broad non-Blackwell GPU speed sweeps are still pending; see [Section 5](#5-honest-limits--non-sm120-fallback) and [`ALPHA.md`](../ALPHA.md).

**Category:** `MAINodes/KVDeck Text Bricks` · **Module:** [`h3_lockstep_variation_batch.py`](../h3_lockstep_variation_batch.py) · **Tests:** [`tests/test_h3_lockstep_variation_batch.py`](../tests/test_h3_lockstep_variation_batch.py)

**Ready-to-Run Penguin Story Workflows (`1 Base + 3 Variations`):**
- Interactive 2×2 Video Demo Page: [matlowai.github.io/ComfyUI-MAINodes/lockstep-batch.html](https://matlowai.github.io/ComfyUI-MAINodes/lockstep-batch.html) ([`docs/lockstep-batch.html`](lockstep-batch.html))
- Drag-and-drop ComfyUI Web UI: [`examples/h3_penguin_story_fast_variations_batch.json`](../examples/h3_penguin_story_fast_variations_batch.json)
- ComfyUI API (`/prompt`): [`examples/h3_penguin_story_fast_variations_batch_api.json`](../examples/h3_penguin_story_fast_variations_batch_api.json)

---

## 1. What It Does

Generate **`1 Base + K` (`1..4`) pixel-locked MiniMax-H3 video+audio variations simultaneously in ONE pass**:

- **Time depends on how much of the frame you edit and on `seam_mode`, so there is no fixed speedup.** One measured example with `20%` of the frame edited, timed before `auto_clean` became the default: **`54.14 s`** for **4 simultaneous `864×480 × 73f` (`24 fps`, `3.04 s` + `32 kHz` stereo audio) AV clips** vs `119.22 s` for 4 warm independent runs (`29.81 s` each after a discarded `32.95 s` warmup; `+7.79 s` for Var 1, `+8.27 s/var` marginal slope, `R-BENCH-001 ratio = 0.942 >= 0.70 PASS`).
- **`11.84 GiB` peak VRAM (`+1.90 GiB` over a single clip):** Fits comfortably on **12–16 GB consumer GPUs** when paired with `Alpha v0.5b` (`minimax_h3_alpha_v05b_clean_audio.safetensors`) and the stock `INT8 ConvRot` Video VAE.
- **Exact `0.0` background & stereo audio lock:** Outside the ROI mask, latent drift is `0.0` (`outside_roi_ssim = 0.9991–0.9993` on Batch-4, `0.9997` on Batch-2; `47.7×–57.4×` inside/outside ROI selectivity after VAE decode) and `32 kHz` stereo audio stays bit-exact `0.0` locked to Base (`audio_max_abs_err = 0.0`).
- **Zero cross-variation bleed:** Every variation runs its own isolated asymmetric Sparse-Query SDPA against the shared Base background `(K_bg, V_bg)` plus its own active ROI+text tokens.

---

## 2. Engineering Evolution (How We Got Here)

Running `4` independent MiniMax-H3 clips naively either OOMs a consumer card (batching `B=4` full sequences across 50 DiT blocks) or pays `4×` warm serial wall-clock (`119.22 s`). Rather than approximating away the background or burning VRAM on a 50-block KV cache, we stacked five orthogonal mechanisms directly onto MiniMax-H3's real `diffusion_model.blocks[i]` (`attn` + `mlp`) runtime:

1. **Baseline (`4×` Warm Serial / Naive `B=4` OOM):** `1` standalone warm `864×480 × 73f` clip takes `29.81 s` (`9.94 GiB` peak VRAM, after discarding a `32.95 s` warmup); running `4` warm serial clips costs `119.22 s`.
2. **Phase 1 — `H3DiffBranchCache` Prefix-Fork & Outside-Mask Lock (`h3_diff_branch_alpha.py`):** Steps `0 .. fork_step - 1` (`fork_step=6` default) run Base **once** to establish shared layout, camera, and motion choreography, then fork all `K` variations from `x_base`. Outside `roi_mask`, velocities are locked exact `0.0` to Base (`torch.where(m == 0.0, v_base, ...)`), with optional `step_stride > 1` `Diff-TeaCache` reuse.
3. **Phase 2 — Active-Token FFN Packing (`T246`):** Instead of pushing frozen background & audio tokens through `blocks[i].mlp` (`fc1`/`fc2`), the engine packs **only** active ROI (+halo) video tokens and variation text tokens across all `K` variations into one dense GEMM. In our live Batch-4 run (`20.0%` ROI / `29.88%` halo-dilated), this saved **`13,633,200` FFN tokens** across `2,100` packed calls (`~5.10×` FFN reduction on the active fraction).
4. **Phase 3 — 1-Block Lockstep `(K_bg, V_bg)` Sparse-ROI Streaming (`T322` / `T327`):** For each block `i`, Base (`k=0`) runs full attention and caches **only block `i`'s** `(K_base, V_base)`. All `K` variations immediately run lockstep on block `i` with fused active-token `qkv_proj` / `out_proj` and strictly isolated per-variation asymmetric SDPA (`Q_act_v -> [K_bg, K_act_v]`). Block `i`'s `(K_base, V_base)` is freed in `finally:` **before** moving to block `i+1` (`max_live_kv_blocks = 1`, `live_kv_blocks_after = 0`, `700` blocks freed — `50×` smaller than persistent 50-block caching).
5. **Phase 4 — Design B `Λ16` 1-Block `w_i8` Weight Reuse (`T329`):** On `Alpha v0.5b / v0.4` `W4A8` (`AlphaV03CrystalLinear`), `_LockstepBlockWeightReuseGuard` decodes block `i`'s `w_i8` weights **once** during Base and reuses them across all `K` variations before discarding them on block exit (`4,900` weight reuses in the live Batch-4 run, zero persistent weight bloat).
6. **Phase 5 — Real-Contract CPU Fixtures + Live Penguin Story Proof:** Before touching a GPU, `tests/test_h3_lockstep_variation_batch.py` verifies `NestedTensor` AV containers, `0.0` outside-ROI & audio locks, `0.0` cross-variation bleed, `max_live_kv_blocks == 1`, `try/finally` block restoration on exceptions, and Web UI / API schema + layout (`< 2 s` under `CUDA_VISIBLE_DEVICES="" pytest -W error`). On GPU, all `16/16` Stage A `K=1` sniff gates passed before scaling to the full `Batch-4` Penguin Story run.

---

## 3. Live Measured Benchmarks (Penguin Story)

Measured on `NVIDIA RTX PRO 6000 Blackwell` (`450 W`, shipped ComfyUI code path, zero mocks):
- **Checkpoint:** `MAINodes_H3AlphaV03Loader` (`minimax_h3/minimax_h3_alpha_v05b_clean_audio.safetensors`, `balanced_w4a8_early_sigma`, `bf16`, `use_triton_if_available=True`)
- **VAEs:** Stock `comfy_kitchen` Video VAE (`minimax_h3_video_vae_int8_convrot.safetensors`, `ck_int8_attention=True`) + `32 kHz` Audio VAE (`minimax_h3_audio_vae_fp32.safetensors`)
- **Canvas & Schedule:** `864×480 × 73f` (`24 fps`, `3.04 s` + `32 kHz` stereo audio), `20` steps (`BasicScheduler`, `simple`), disjoint warm seeds (`Run 0` throwaway warmup `32.95 s`; `Run 1` Base `310001`; `Run 2` `Base+1` `320002`; `Run 3` `Base+3` `330003`), `fork_step=6`, `step_stride=1`, `halo_hops=1`, `reuse_lambda16_w_i8=True`, `lock_audio_to_base=True`, centered ROI `[288:576, 128:416]` (`20.0%` active pixels, `29.88%` halo-dilated tokens).

### Wall-Clock & Peak VRAM (`Batch-1` vs `Batch-2` vs `Batch-4`, Warm-vs-Warm)

Timed before `auto_clean` became the default `seam_mode`. These are one scene's numbers, not a general speedup.

| Mode | Clips | Wall Time | Same Clips Rendered Separately (Warm) | Peak VRAM | VRAM Delta vs 1-Clip | Outside-ROI Latent Drift |
|---|---:|---:|---:|---:|---:|---|
| **Standalone 1-Clip (`Base`, warm)** | 1 | **`29.81 s`** | `29.81 s` | **`9.94 GiB`** | `+0.00 GiB` | Reference (after `32.95 s` warmup) |
| **Lockstep Batch-2 (`Base + Var 1`)** | 2 | **`37.59 s`** | `59.61 s` | **`10.84 GiB`** | `+0.90 GiB` | `0.000000` (`SSIM 0.9997`) |
| **Naive 4× Serial (`4 × Base`, warm)** | 4 | `119.22 s` | `119.22 s` | `9.94 GiB` | `+0.00 GiB` | N/A |
| **Lockstep Batch-4 (`Base + 3 Vars`)** | **4** | **`54.14 s`** | `119.22 s` | **`11.84 GiB`** | **`+1.90 GiB`** | **`0.000000` (`SSIM 0.9991–0.9993`)** |

- **Marginal-Slope Audit (`R-BENCH-001`):** `Δ(K=1) = +7.79 s`, marginal slope `K=1 -> K=3 = +8.27 s/var`, `ratio = 0.942 >= 0.70 PASS`.

### Current Defaults on a Harder Shot (`1344×768 × 73f`, `8` steps, one scene, one seed)

| Clips | `auto_fast` (no rewind) | `auto_clean` (default) | Rendered Separately (Warm) |
|---:|---:|---:|---:|
| 2 | `59.4 s` | `77.8 s` | `73.5 s` |
| 4 | `100.6 s` | `130.7 s` | `147.0 s` |

Here the rewind triggered and removed a stray fragment that `auto_fast` left beside the subject. With one variation, `auto_clean` took longer than two separate renders. Use `auto_fast` for previews and `auto_clean` for finals.

### Kernel Telemetry (`Batch-4`, ONE Lockstep Pass)

| Metric | Measured Value | Meaning |
|---|---:|---|
| `ffn_packed_calls` / `ffn_packed_tokens_saved` | `2,100` / `13,633,200` | Active-token FFN packing active on every lockstep block |
| `sparse_roi_calls` / `dense_variation_calls` | `2,100` / `0` | 100% sparse asymmetric ROI attention |
| `w_i8_reuses` | `4,900` | Design B 1-block `Λ16` `w_i8` weight reuse across all 3 variations |
| `max_live_kv_blocks` / `live_kv_blocks_after` | `1` / `0` (`700` freed) | Strictly bounded 1-block transient KV cache, zero leak |
| `outside_bg_max_abs_err` / `audio_max_abs_err` | `0.0` / `0.0` | Bit-exact latent background & `32 kHz` stereo audio lock |
| `blocks_restored` | `True` | All 50 DiT blocks cleanly restored on exit |

### Decoded Video & `32 kHz` Stereo Audio Quality (`Batch-4`, Warm `seed=330003`)

| Clip | Frozen Frames | `4f_staircase` | `17f_seam` | `outside_roi_ssim` | `inside_roi_l1` | `outside_roi_l1` | Selectivity (`in/out`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base Penguin** | `0` | `1.0012×` | `1.2175×` | Reference | — | — | — |
| **Var 1: Royal Crown** | `0` | `1.0101×` | `1.2245×` | **`0.99934`** | `0.04295` | `0.00075` | **`57.35×`** |
| **Var 2: Frost Crystal** | `0` | `1.0143×` | `1.2376×` | **`0.99914`** | `0.04807` | `0.00101` | **`47.66×`** |
| **Var 3: Explorer Pack** | `0` | `1.0077×` | `1.2216×` | **`0.99922`** | `0.04965` | `0.00089` | **`56.07×`** |

- **Shared `32 kHz` Stereo Audio:** `2 ch`, `97,600` samples (`3.05 s`), `clip_count = 0`, `is_finite = True`, exact `0.0` latent drift (`audio_max_abs_err = 0.0`) across all 4 clips.

---

## 4. Node Reference & Practical Tuning

### `MAINodes_H3VariationPromptStack` (`H3 Variation Prompt Stack (1-4)`)

Bundles `1..4` variation `CONDITIONING` inputs with human-readable labels, per-variation strength multipliers, and optional per-variation `MASK` overrides into a single `H3_VARIATION_STACK` wire.

| Input | Type | Default | Notes |
|---|---|---|---|
| `var1_label` .. `var4_label` | `STRING` | `"Variation 1..4"` | Labels recorded in `summary_json` and `telemetry_json`. |
| `var1_strength` .. `var4_strength` | `FLOAT` | `1.0` (`0.0–10.0`) | Multiplies global `variation_strength` inside that variation's ROI. |
| `positive_var_1` .. `positive_var_4` *(opt.)* | `CONDITIONING` | `None` | Connect `1..4` `CLIPTextEncode` nodes; unconnected slots are skipped cleanly. |
| `mask_var_1` .. `mask_var_4` *(opt.)* | `MASK` | `None` | Optional per-variation ROI mask overriding the sampler's shared `roi_mask`. |

**Outputs:** `variation_stack` (`H3_VARIATION_STACK`), `summary_json` (`STRING`).

### `MAINodes_H3LockstepVariationBatchSampler` (`H3 Lockstep Sparse-ROI Variation Batch Sampler`)

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | `MODEL` | — | MiniMax-H3 model (`Alpha v0.5b/v0.6b Λ16`, Stock `INT8 ConvRot`, or `BF16`). |
| `positive_base` | `CONDITIONING` | — | Base scene prompt (drives steps `0..fork_step-1`, background K/V, and audio). |
| `latent_image` | `LATENT` | — | Initial MiniMax-H3 AV latent (`NestedTensor` `[video_5d, audio_4d]` or 5D video). |
| `sigmas` | `SIGMAS` | — | Sigma schedule from `BasicScheduler` (e.g., `simple`, `20` or `25` steps). |
| `seed` | `INT` | `242731` | Shared noise seed across Base and all `1..4` variations. |
| `fork_step` | `INT` | `6` | Steps `< fork_step` run Base once; variations fork at `fork_step`. |
| `step_stride` | `INT` | `1` | `1` = lockstep every post-fork step (highest fidelity); `2` = Base-anchored `Δv` reuse on alternate steps for extra speed. |
| `halo_hops` | `INT` | `1` (`0–2`) | Spatial `3×3` patch dilation hops around ROI for seamless lighting/shadow context (final velocity lock crops strictly back to the un-dilated ROI!). |
| `dense_fallback_threshold` | `FLOAT` | `0.78` | Automatically falls back to dense block forward if `halo_active_token_frac` exceeds this threshold. |
| `reuse_lambda16_w_i8` | `BOOLEAN` | `True` | Enables Design B 1-block `w_i8` weight reuse on `AlphaV03CrystalLinear` (`W4A8`). Safe no-op on non-`Λ16` models. |
| `use_spark_kv_compress` | `BOOLEAN` | `False` | Optional Spark-25% coarse-pooled top-K background KV compression for asymmetric SDPA. |
| `lock_audio_to_base` | `BOOLEAN` | `True` | Locks 4D stereo `(B, 32, 2, T_a)` audio exact `0.0` to Base across all variations. |
| `variation_strength` | `FLOAT` | `1.0` | Global multiplier on variation velocity inside ROI. |
| `auto_mask_box` | `STRING` | `"0.20,0.20,0.80,0.85"` | Fallback normalized `'x0,y0,x1,y1'` ROI box used **only** when `roi_mask` is unconnected. |
| `roi_mask` *(opt.)* | `MASK` | `None` | Shared 2D `[H, W]` or 3D `[F_pix, H, W]` ROI mask (e.g., `SolidMask`+`MaskComposite` or SAM2/SAM3). |
| `variation_stack` *(opt.)* | `H3_VARIATION_STACK` | `None` | Output from `MAINodes_H3VariationPromptStack` (or wire `positive_var_1..4` directly). |
| `negative` / `cfg` *(opt.)* | `CONDITIONING` / `FLOAT` | `None` / `1.0` | `cfg=1.0` uses native MiniMax-H3 single-branch sampling; `cfg > 1.0` with `negative` enables CFG. |
| `fork_schedule_mode` *(opt.)* | `COMBO` | `"step_index"` | How to pick the fork step: `step_index`, `sigma_auto` (shift-invariant across 4/8/20/50-step schedules), or `step_fraction`. |
| `fork_sigma` / `fork_fraction` *(opt.)* | `FLOAT` | `0.88` / `0.25` | Target unshifted sigma (`sigma_auto`) or step fraction (`step_fraction`). |
| `sampler_step_mode` *(opt.)* | `COMBO` | `"euler_flow_match"` | Step integrator: `euler_flow_match` (default), `heun_2nd_order`, or `lcm_ancestral` (distilled/low-step schedules). |
| `seam_mode` *(opt.)* | `COMBO` | `"auto_clean"` | Clean 4-mode ROI boundary solver: `auto_clean` *(default)*, `auto_fast`, `soft_feather`, or `strict_box`. |
| `boundary_context_tokens` *(opt.)* | `INT` | `1` (`0–4`) | Clean static background ring in DiT tokens (`1` token = `32 px` = `2` latent cells) for seamless H3 self-attention. |
| `feather_cells` *(opt.)* | `FLOAT` | `0.0` (`0.0–12.0`) | Optional `C¹` smooth velocity feather width in latent cells (`0.0` = zero feather with exact `2×2` DiT token snapping). |

**Outputs:** `base_latent`, `var1_latent`, `var2_latent`, `var3_latent`, `var4_latent` (`LATENT`), `telemetry_json` (`STRING`).

### Practical Tuning Notes

- **Clean 3-Dial Boundary Controls (`seam_mode`, `boundary_context_tokens`, `feather_cells`):**
  - **`auto_clean`** *(Default — recommended for almost all shots)*: Zero feather (`feather_cells = 0.0`), exact `2×2` DiT token-grid snapping (`partial_dit_token_count = 0`), `1` DiT token (`32 px`) of clean static background context (`boundary_context_tokens = 1`), Base 3D motion silhouette tracking, and automatic mid-step differential check with clean RNG-restored rewind (`0` extra steps on calm shots; automatically catches wide moving limbs/props without ghosting or visible seams).
  - **`auto_fast`**: Same zero-feather `1` DiT token + Base-motion scout with **zero rewind** (`0` extra steps, still logs `rewind_recommended` & `seam_motion_diff_ratio` in `telemetry_json`).
  - **`soft_feather`**: Same auto-clean envelope plus `C¹` raised-cosine velocity feathering (`feather_cells` auto-defaults to `4.0` if left at `0.0`, or uses your explicit value) for heavy glow, smoke, or light-cast edges.
  - **`strict_box`**: Rigid user-drawn ROI box (zero expansion, zero rewind, fastest raw throughput).
- **Choosing `fork_step` (`4–8` sweet spot, `6` default):**
  - `fork_step = 4–5`: Gives variations more room to reshape silhouettes (bigger hats, backpacks, wings, props) while still keeping global camera & timing synced.
  - `fork_step = 6` *(default)*: Best balance of crisp prop/costume changes (`selectivity 47.7–57.4×`) and rock-solid pose/motion lockstep.
  - `fork_step = 7–8`: Tighter pose lock for material/texture/color swaps (e.g., frost-crystal plumage, metallic armor, fabric recolors).
- **Sizing the ROI Mask (`15%–30%` active area is the sweet spot):**
  - Quick static box: Use `SolidMask (0.0)` + `SolidMask (1.0)` + `MaskComposite (add)` (as in the Penguin Story workflow).
  - Moving subjects: Wire a tracked 3D `[F_pix, H, W]` SAM2/SAM3 `MASK` directly into `roi_mask` — the sampler auto-adapts pixel frames onto MiniMax-H3's causal `(1,4,4,4,4)` latent lattice.
  - Keep `halo_hops = 1` so lighting and shadows blend naturally across the mask border; the final velocity lock still guarantees `0.0` drift outside the un-dilated ROI.
  - If your ROI covers `> 60%` of the frame (`halo_active_token_frac > dense_fallback_threshold`), the sampler automatically falls back to dense block execution so sparse packing overhead never hurts you.
- **Resolution & VRAM Tiers (`864×480` vs `1344×768`):**
  - **`864×480 × 73f`, `20` steps (Shipped Workflow Default):** **`54.14 s`**, **`11.84 GiB` peak VRAM** for all 4 clips — runs out of the box on **12–16 GB GPUs** (`ROI = 288×288` at `x=288, y=128`, `20.0%` active).
  - **`1344×768 × 73f` (`720p`), `25` steps (`24–96 GB` GPUs):** Change Node #5 (`MiniMaxH3ImageToVideo`) to `1344 × 768`, Node #9 (`ROI Canvas`) to `1344 × 768`, Node #10 (`Subject Patch`) to `480 × 448`, Node #11 (`MaskComposite`) to `x=432, y=224` (`~20.8%` active), and Node #13 (`BasicScheduler`) to `25` steps.
- **Model Pairing (`Alpha v0.5b / v0.6b` vs Stock `INT8 ConvRot` vs `BF16`):**
  - **Recommended (12–16 GB & fastest batching):** `MAINodes_H3AlphaV03Loader` with `minimax_h3/minimax_h3_alpha_v05b_clean_audio.safetensors` (`Alpha v0.5b` or `v0.6b`), `runtime_mode="balanced_w4a8_early_sigma"`, `reuse_lambda16_w_i8=True` (unlocks Design B 1-block `w_i8` reuse).
  - **Stock `INT8 ConvRot` or `BF16`:** Swap Node #1 for a standard `UNETLoader` (`minimax_h3_fl2va_pruned_int8_convrot.safetensors` or `BF16`) with zero graph rewiring — Phase-1 Prefix-Fork, Phase-2 Active-Token FFN Packing, and Phase-3 1-Block Sparse-ROI Attention all work identically.

---

## 5. Honest Limits & Non-SM120 Fallback

- **Requirements:** ComfyUI with MiniMax-H3 support and PyTorch. Works with `MAINodes_H3AlphaV03Loader` (`Alpha v0.5b / v0.6b / v0.4`), Stock `INT8 ConvRot`, or `BF16` checkpoints, plus stock `INT8 ConvRot` or `FP16` Video VAE and `FP32` Audio VAE.
- **Non-SM120 / Pure-PyTorch Fallback:**
  - `h3_lockstep_variation_batch.py` has **zero** hard SM120 or Triton dependencies: when `comfy_kitchen` / Triton fused kernels are unavailable (e.g., older CUDA GPUs, CPU tests, or non-Blackwell cards), it falls back cleanly to PyTorch `F.scaled_dot_product_attention`, `F.rms_norm`, and eager split-half RoPE.
  - On `MAINodes_H3AlphaV03Loader`, set `use_triton_if_available=False` if troubleshooting a non-Blackwell driver, or use a Stock `INT8 ConvRot` / `BF16` checkpoint.
- **Tested vs Untested:**
  - **Tested:** Full zero-GPU real-contract CPU suite (`tests/test_h3_lockstep_variation_batch.py`) and live Blackwell (`SM120`) Linux `Batch-1` / `Batch-2` / `Batch-4` Penguin Story runs with full visual, temporal (`4f_staircase`, `17f_seam`), ROI selectivity, and `32 kHz` audio verification.
  - **Untested:** Multi-GPU, Windows, ROCm, non-Blackwell GPU wall-clock sweeps, `use_spark_kv_compress=True` visual quality sweeps, `step_stride >= 2` visual sweeps, and `cfg > 1.0` with negative prompts on live GPU renders.
- **Known Limits:**
  - **Shared `32 kHz` audio & base composition:** All variations inherit Base's camera movement, framing, and `32 kHz` stereo soundtrack (`lock_audio_to_base=True`); this node is designed for synchronized subject/prop/style variations, not completely unrelated scenes or different spoken dialogue per variation.
  - **Variations stay inside the ROI mask:** Anything outside `roi_mask` is mathematically locked (`0.0` latent delta) to Base. If a variation tries to add a large prop extending far outside the mask, widen the ROI mask or use a tracked SAM2/SAM3 mask.
  - **Single-pass Euler driver:** The sampler uses exact float32 Euler updates (`CONST` flow) over the provided `sigmas` tensor; third-party multi-stage ODE samplers are not wired into the lockstep loop.
