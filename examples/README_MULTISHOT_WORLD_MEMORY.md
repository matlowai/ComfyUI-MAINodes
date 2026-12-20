# Multi-Shot Prior-Scene World-Memory Workflow (Arc 3 `P06`)

Drag and drop [`kvdeck_multishot_prior_scene_memory.json`](kvdeck_multishot_prior_scene_memory.json) directly into ComfyUI to inspect and run the true **3-Shot Prior-Scene World-Memory Loop** (`Room A + Prop Mutation & Exit -> Completely Different Room B -> Return to Mutated Room A` with optional Shot-3b intra-clip surgical retake).

## 3-Shot Architecture

1. **Shot 1 — Room A (Alchemy Sanctum) Establish + Prop Mutation & Exit (`v1`)**
   - Compiles pinned T0 World/Cast bricks and T1 Location (`room_a_alchemy_sanctum`) via `MAINodes_H3TextBrickCompile` and stores them in `MAINodes_H3SceneBankStore` alongside the Shot-1 post-pickup clip latent.
   - Attaches the read-only `MAINodes_H3XAttnSalienceTap` collector on Top-8 strided blocks (`16,20,24,28,32,36,40,44`) to capture subject/prop salience with zero external masks.
   - Projects Shot-1 MiniMax-H3 Block-30 DiT features (`[T, 5376]`) through `MAINodes_PlatoReadR512Projector` (`platoread_stage1b_b30_svd_v1`, `43.16 MB`, native `BF16`) into 4-head `[T, 5120]` world-memory embeddings (`vit_emb`, `vit_ds0`, `vit_ds1`, `vit_ds2`).
   - Persists an atomic, versioned `snap_world`-compatible JSON record (`set_snapshot:room_a_alchemy_sanctum@1`) via `MAINodes_SnapWorldMemoryRecord`.

2. **Shot 2 — Room B Detour (Clown Gift-Wrap Room · Completely Different Scene)**
   - Compiles T1 Room B (`room_b_clown_giftwrap`) and stores it into `MAINodes_H3SceneBankStore`, automatically yoinking Room A's KV brick to CPU RAM so Shot 2 generates cleanly with zero Room-A bleed.

3. **Shot 3 — Return to Mutated Room A (`RetconShear` + `H3ClownKeyframe` + `H3DynamicRoomBrick` + `Holonomy` -> `v2`)**
   - Runs `MAINodes_H3RetconShear` to excise the picked-up prop (`glowing golden chalice`) via true omission (zero pink-elephant negative phrasing) and select the post-pickup empty-pedestal exit latent (`lat_post`).
   - **Critical Keystone Wiring:** Wires **`H3ClownKeyframe` (`placement="keystone front"`)** directly BEFORE **`MAINodes_H3DynamicRoomBrick` (`preset="wide_lock_free_subject"`)** using Shot 1's post-pickup `lat_post` anchor as `keyframe`. Without `H3ClownKeyframe` populating `clown_keyframe_slots` ahead of `MAINodes_H3DynamicRoomBrick`, the room brick falls back to passthrough.
   - Bridges Shot-1 `vit_emb` (`[T, 5120]`) via `MAINodes_PlatoKeyVLV4Bridge` (`platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1`, `88.70 MB`, `mode="polish_5120"`, native `BF16`).
   - Guards Step 4 with `MAINodes_PlatoReadR512Projector` -> `MAINodes_Step4HolonomyGate` (zero-label OOD continuity guard; Table 219aa AUROC = `0.9987`) and appends verified version `@2` to `MAINodes_SnapWorldMemoryRecord`.

4. **Shot 3b (Optional) — Fail-Closed Verify + Intra-Clip Director Surgical Retake**
   - Runs `MAINodes_SnapWorldMemoryRecord` (`mode="verify"`) for fail-closed SHA-256 integrity verification, followed by optional `MAINodes_H3SurgicalRetake` (`preset="surgical_retake"`) for intra-clip director prop/action retakes.

## Standing Rule #9 Baseline & Honest `Alpha v0.4` Hardware-Tier Scope

- **Stock-Core ComfyUI Baseline (Standing Rule #9):** This workflow ships wired to Stock-Core ComfyUI's `UNETLoader` (`INT8 ConvRot 20.97 GB`), stock `comfy_kitchen` Video VAE (`VAELoader`), and built-in `comfy_kitchen_int8` / `comfy_kitchen_spark` kernels. Do not replace the Video VAE with obsolete standalone FP16/BF16 or retired custom INT8-ConvRot VAE wrappers.
- **Honest `Alpha v0.4` Hardware-Tier Scope:** If you want to swap `UNETLoader` for `MAINodes_H3AlphaV03Loader` (`Alpha v0.4` mixed W4A8/INT8 checkpoint), keep hardware-tier expectations explicit:
  - **`16–24 GB` VRAM GPUs (e.g., RTX 4090 / 5080 / 5090 laptop):** `Alpha v0.4` provides real VRAM savings over `20.97 GB` INT8 ConvRot so multi-shot buffers fit comfortably without host-RAM thrashing.
  - **`48–96 GB` VRAM GPUs (e.g., RTX PRO 6000 Blackwell `96 GiB`):** Stock `INT8 ConvRot` (`20.97 GB`) + stock `comfy_kitchen` / `comfy_kitchen_spark` is already VRAM-comfortable and remains the reference speed/quality baseline; use `Alpha v0.4` only when explicitly targeting low-VRAM parity or Crystal-LoRA pack testing.

## Safety & Precision Mandate (`BF16` Only)

- **Native `BF16` is mandatory** on `MAINodes_PlatoReadR512Projector`, `MAINodes_PlatoKeyVLV4Bridge`, `MAINodes_Step4HolonomyGate`, and `MAINodes_SnapWorldMemoryRecord`.
- **`FP16` is explicitly forbidden** and rejected fail-closed: real MiniMax-H3 Block-30 activations exhibit empirical kurtosis `κ = 2,107` and `max|x| = 164,155 > 65,504` (FP16 max), causing immediate `Inf/NaN` overflow.
- **`keep_loaded=False` default:** `PlatoRead` and `PlatoKey` evict weights after each call (`gc.collect()` + `torch.cuda.empty_cache()`) for zero-leak low-VRAM operation.
