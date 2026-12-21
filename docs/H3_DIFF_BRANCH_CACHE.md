# MiniMax-H3 Same-Seed Diff-Branch Cache (`Diff-TeaCache` + Prefix-Fork + 3D Active-Mask Lock)

> ⚠️ **EXPERIMENTAL / ALPHA — NOT FULLY TESTED.** `MAINodes_H3DiffBranchCache` (`H3 Same-Seed Diff-Branch Cache (Alpha)`) lives on the experimental `feat/h3-e8-e2m1-loader` branch. Recording, strided `Diff-TeaCache` replay, `fork_step` prefix snapshots, native `NestedTensor` + packed-3D `latent_shapes` AV handling, and 3D `active_mask` outside-locking are verified by zero-GPU real-contract CPU tests, but full multi-clip GPU visual quality, CFG interaction, and sampler-schedule coverage are **not** yet exhaustively tested. Defaults and cache layout may change.

**Category:** `MAINodes/KVDeck Text Bricks` · **Module:** [`h3_diff_branch_alpha.py`](../h3_diff_branch_alpha.py) · **Index:** [`ALPHA.md`](../ALPHA.md)

**Example Workflows:**
- Drag-and-drop ComfyUI Web UI: [`examples/experimental/h3_diff_branch_same_seed_cache.json`](../examples/experimental/h3_diff_branch_same_seed_cache.json)
- ComfyUI API (`/prompt`): [`examples/experimental/h3_diff_branch_same_seed_cache_api.json`](../examples/experimental/h3_diff_branch_same_seed_cache_api.json)

---

## 1. Overview

When iterating on a MiniMax-H3 clip with the **same seed** (e.g., swapping a prop, tweaking a dial, or re-blocking a masked region while keeping the rest of the scene identical), running a full 25-step diffusion pass from scratch wastes compute recomputing nearly identical base velocities.

**`MAINodes_H3DiffBranchCache`** caches per-step base predictions `v_base[(branch, step)]` during a reference render (`mode="record_base"`) and accelerates subsequent same-seed branch renders (`mode="replay_diff_branch"`) via **Base-Anchored `Diff-TeaCache`**:

- **`mode="bypass"` (or `enabled=False`):** Strict object identity (`out_model is model`), zero model clones, zero hooks installed.
- **`mode="record_base"`:** Chains `set_model_unet_function_wrapper`, records `v_base[(branch, step)]` for each CFG branch (`positive` / `negative`), and optionally snapshots the noisy input latent `x_fork` when `fork_step >= 0`.
- **`mode="replay_diff_branch"`:** Runs full model evaluations on `warmup_steps`, `tail_steps`, and every `stride`-th intermediate step (`stride=2` default), updating the cached velocity delta `Δv = v_pred - v_base` (with optional `delta_ema` smoothing). On skipped steps, reconstructs `v_out = v_base + Δv_cached` with zero DiT forward pass.

---

## 2. Key Mechanisms

### Strided `Diff-TeaCache` (`stride=2`, `warmup_steps=4`, `tail_steps=2`)
- Steps `0 .. warmup_steps - 1` and the final `tail_steps` steps always execute a full DiT pass so global layout and fine high-frequency details stay sharp.
- Intermediate steps compute every `stride` steps (`(step_idx - warmup_steps) % stride == 0`) and reuse `v_base + Δv_cached` on skipped steps, cutting DiT step count substantially while anchoring every skipped step to the exact recorded `v_base`.
- If a branch/step entry is missing from `base_cache` or shapes do not match, the wrapper **falls back cleanly** to a full model evaluation and increments `replay_fallback_calls` in the JSON receipt.

### `fork_step` Prefix Snapshot
- Setting `fork_step >= 0` during `record_base` snapshots the incoming noisy latent `x_fork` (plus `x_fork_step` and `x_fork_sigma`) once at that step so downstream prefix-fork workflows can inspect or branch directly from the exact intermediate state.

### 3D `active_mask` Outside-Lock (Exact `0.0` Drift Outside Mask)
- Wire an optional 2D/3D/4D SAM2/SAM3 `MASK` (`[H, W]`, `[1, H, W]`, `[T_pix, H, W]`, or `[T_pix, 1, H, W]`) into `active_mask` during `replay_diff_branch`.
- The mask is automatically adapted to MiniMax-H3's causal `(1,4,4,4,4)` latent video lattice via `adapt_spatial_temporal_mask_to_video_tokens`, and velocity predictions are blended via:
  `torch.where(m == 0.0, v_base, v_base + m * (v_pred - v_base))`
  guaranteeing **exact `0.0` drift vs Base** wherever `m == 0.0`, while reporting `active_token_fraction`, `active_token_count`, `total_video_tokens`, and `active_mask_indices_ready` in the receipt.

### Native `NestedTensor` + Packed-3D `latent_shapes` AV Support & `offload_to_cpu=True`
- **Native `NestedTensor` AV Latents:** Unbinds video and audio parts cleanly (never calling `.detach()` directly on a `NestedTensor`), applies `active_mask` strictly to 4D/5D video tensors while leaving audio parts intact, and rebuilds the exact `NestedTensor` container.
- **Packed-3D `latent_shapes` Support:** When ComfyUI packs video + audio into a flat 3D `[B, 1, N_total]` tensor with `c["latent_shapes"]`, slices out the 4D/5D video segment, applies the 3D `active_mask` lock, and re-concatenates all segments seamlessly.
- **`offload_to_cpu=True` (Default):** Stores recorded `v_base` and `x_fork` tensors on CPU RAM in FP16/BF16 so recording a 25-step render adds zero persistent GPU VRAM overhead.

---

## 3. Requirements, Non-SM120 Fallback & Known Limits

- **Requirements:** ComfyUI with MiniMax-H3 support and PyTorch. Base and diff-branch passes must use the **same seed, resolution, frame count, and sampler step schedule** (`total_steps_hint` should match your scheduler's step count).
- **Non-SM120 / CPU Fallback:** 100% pure PyTorch; runs identically across Blackwell (`SM120`), Ada/Ampere/Hopper GPUs, and CPU.
- **Tested vs Untested:**
  - **Tested:** Zero-GPU real-contract CPU suites (`tests/test_h3_diff_branch_alpha.py`, `tests/test_h3_cpu_real_contract_pipeline.py`) covering bypass identity, `record_base` -> `replay_diff_branch` striding, CFG `[1, 0]` branches, `NestedTensor` AV latents, packed-3D `latent_shapes`, `fork_step` capture, and exact `0.0` outside-mask lock.
  - **Untested:** Large-scale GPU visual A/B sweeps across `stride=2..4`, `delta_ema < 1.0`, multi-step/higher-order samplers (`res_multistep`, `gradient_estimation`), and long `192f+` clips under `--lowvram`.
- **Known Limits:**
  - `H3_DIFF_BRANCH_CACHE` lives in process memory; restarting ComfyUI clears recorded caches.
  - Changing resolution, frame length, or sampler step count between `record_base` and `replay_diff_branch` triggers automatic shape-mismatch fallback to full evaluation.
  - Higher-order multi-call samplers that invoke the UNet multiple times per step may shift step indices relative to `total_steps_hint`; `euler` is the safest starting point.
