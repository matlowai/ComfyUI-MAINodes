# Multi-Shot Prior-Scene World-Memory Workflow (Arc 3 `P06`)

Drag and drop [`kvdeck_multishot_prior_scene_memory.json`](kvdeck_multishot_prior_scene_memory.json) directly into ComfyUI to inspect and run the 3-shot MiniMax-H3 prior-scene world-memory loop.

## 3-Shot Architecture

1. **Shot 1 — Establish Room + Character + Voice & Save Canonical World Record**
   - Compiles pinned T0 World/Cast bricks and T1 Location (`room_a_study`) via `MAINodes_H3TextBrickCompile` and stores them in `MAINodes_H3SceneBankStore` alongside the established Shot-1 room latent.
   - Attaches the read-only `MAINodes_H3XAttnSalienceTap` collector on Top-8 strided blocks (`16,20,24,28,32,36,40,44`).
   - Projects Shot-1 MiniMax-H3 Block-30 DiT features (`[T, 5376]`) through `MAINodes_PlatoReadR512Projector` (`platoread_stage1b_b30_svd_v1`, `43.16 MB`, native `BF16`) into 4-head `[T, 5120]` world-memory embeddings (`vit_emb`, `vit_ds0`, `vit_ds1`, `vit_ds2`).
   - Persists an atomic, versioned `snap_world`-compatible JSON record (`set_snapshot:room_a_study@1`) via `MAINodes_SnapWorldMemoryRecord` binding the `KVDeckSceneBank` reference, `PlatoRead r=512` `vit_emb` SHA-256 summary, and optional `snap_faces` / `snap_voice` / `snap_iris` identity hashes.

2. **Shot 2 — Cut / Return to Room with OOD Guard**
   - Locks Room A static geometry while auto-shearing the moving subject via `MAINodes_H3DynamicRoomBrick`.
   - Bridges Shot-1 `vit_emb` (`[T, 5120]`) into polished next-shot conditioning via `MAINodes_PlatoKeyVLV4Bridge` (`platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1`, `88.70 MB`, `mode="polish_5120"`, native `BF16`).
   - Compares Shot-1 `z_ref` against Shot-2 Step-4 readout `z_step4` through `MAINodes_Step4HolonomyGate` (zero-label OOD continuity guard; Table 219aa AUROC = `0.9987`).
   - Appends verified version `@2` (including `H3DynamicRoomBrick` report + Step-4 Holonomy status) to the `snap_world` JSON record.

3. **Shot 3 — Surgical Retake Prop/Action Edit**
   - Runs `MAINodes_SnapWorldMemoryRecord` in `mode="verify"` for fail-closed SHA-256 integrity verification of the canonical `snap_world` record before editing.
   - Applies `MAINodes_H3SurgicalRetake` (`preset="surgical_retake"`) using the Shot-1 `salience_handle`, `room_a` keyframe latent, and locked room model to edit props/actions while preserving Shot-1 room and character continuity.

## Standing Rule #9 Baseline & Honest `Alpha v0.4` Hardware-Tier Scope

- **Stock-Core ComfyUI Baseline (Standing Rule #9):** This workflow ships wired to Stock-Core ComfyUI's `UNETLoader` (`INT8 ConvRot 20.97 GB`), stock `comfy_kitchen` Video VAE (`VAELoader`), and built-in `comfy_kitchen_int8` / `comfy_kitchen_spark` kernels. Do not replace the Video VAE with obsolete standalone FP16/BF16 or retired custom INT8-ConvRot VAE wrappers.
- **Honest `Alpha v0.4` Hardware-Tier Scope:** If you want to swap `UNETLoader` for `MAINodes_H3AlphaV03Loader` (`Alpha v0.4` mixed W4A8/INT8 checkpoint), keep hardware-tier expectations explicit:
  - **`16–24 GB` VRAM GPUs (e.g., RTX 4090 / 5080 / 5090 laptop):** `Alpha v0.4` provides real VRAM savings over `20.97 GB` INT8 ConvRot so multi-shot buffers fit comfortably without host-RAM thrashing.
  - **`48–96 GB` VRAM GPUs (e.g., RTX PRO 6000 Blackwell `96 GiB`):** Stock `INT8 ConvRot` (`20.97 GB`) + stock `comfy_kitchen` / `comfy_kitchen_spark` is already VRAM-comfortable and remains the reference speed/quality baseline; use `Alpha v0.4` only when explicitly targeting low-VRAM parity or Crystal-LoRA pack testing.

## Safety & Precision Mandate (`BF16` Only)

- **Native `BF16` is mandatory** on `MAINodes_PlatoReadR512Projector`, `MAINodes_PlatoKeyVLV4Bridge`, `MAINodes_Step4HolonomyGate`, and `MAINodes_SnapWorldMemoryRecord`.
- **`FP16` is explicitly forbidden** and rejected fail-closed: real MiniMax-H3 Block-30 activations exhibit empirical kurtosis `κ = 2,107` and `max|x| = 164,155 > 65,504` (FP16 max), causing immediate `Inf/NaN` overflow.
- **`keep_loaded=False` default:** `PlatoRead` and `PlatoKey` evict weights after each call (`gc.collect()` + `torch.cuda.empty_cache()`) for zero-leak low-VRAM operation.
