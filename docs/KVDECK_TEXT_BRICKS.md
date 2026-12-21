# KVDeck Text Bricks, `RetconShear` *(B10)*, Dynamic Subject Room Brick, Surgical Re-Take, `PRO-KV E8P` & World-Memory Bridge for MiniMax-H3 (`Qwen3-VL-32B`)

> ⚠️ **EXPERIMENTAL / ALPHA — NOT FULLY TESTED.** The `kvdeck-text-bricks` suite and the newer `feat/h3-e8-e2m1-loader` additions (`H3ProKvE8pBrickCodec` `brick_compression="prokv_e8p"`, `MAINodes_SnapWorldMemoryRecord`, `PlatoRead r=512`, `PlatoKey-VL v4`, and `Step-4 Holonomy Gate`) are **experimental / alpha** and have **not** been exhaustively tested across all hardware tiers, multi-GPU setups, Windows/ROCm, or diverse production scenes. Core text-brick/room-brick receipts were measured on single-machine Linux Blackwell (`SM120`) runs; `prokv_e8p` compression and the Arc 3 World-Memory bridge are verified by real-contract CPU tests and targeted Blackwell runs. Interfaces and disk formats may change.

**Example Workflows:**
- Multi-Shot World Memory + `PRO-KV E8P` + Surgical Re-Take (Web UI): [`examples/experimental/h3_world_memory_prokv_retake.json`](../examples/experimental/h3_world_memory_prokv_retake.json)
- Multi-Shot World Memory + `PRO-KV E8P` + Surgical Re-Take (API): [`examples/experimental/h3_world_memory_prokv_retake_api.json`](../examples/experimental/h3_world_memory_prokv_retake_api.json)
- Full v2 Multi-Room Stack (Web UI): [`examples/kvdeck_retconshear_world_workflow.json`](../examples/kvdeck_retconshear_world_workflow.json) · API: [`examples/h3_kvdeck_text_bricks_storyboard_api.json`](../examples/h3_kvdeck_text_bricks_storyboard_api.json)

Instead of re-encoding your entire `[World] + [Cast] + [Location] + [Camera] + [Shot Action]` prompt (and reference blocks) from scratch every time you iterate on a shot or walk a character between sets, **KVDeck Text Bricks** compiles reusable prompt blocks into cached `KVDECK_TEXT_BRICK` objects (`.kvb.safetensors`), manages them on a **3-Lane Storyboard Memory Bus (`T0 / T1 / T2`)**, excises picked-up/deleted world props cleanly with **`RetconShear` *(B10)***, and stitches them with exact interleaved MRoPE key-rotation and chain-safe **`Top-8` DiT Dual-Keystone** weighting.

---

## 1. The 3-Lane Storyboard Memory Bus (`T0 / T1 / T2`)

### Walkthrough: *"Room A (Pickup Prop) -> Hallway B -> Return to Room A"* With Zero Ghost Respawns

```text
  Lane T0 (Pinned across all shots)
    ├── [World Bible .kvb]   (rainy Kyoto night, warm tungsten lanterns, 35mm anamorphic)
    └── [Cast Sheet .kvb]    (woman in burgundy coat, leather satchel, clear umbrella)

  Lane T1 (Named Location Bank — inactive sets yoinked cleanly to CPU RAM)
    ├── "room_a"    -> [RetconShear (B10) Post-Pickup Brick .kvb] + post-mutation exit LATENT (lat_post)
    └── "hallway_b" -> [Hallway B Text Brick .kvb]                + optional Hallway B keyframe LATENT

  Lane T2 (Live per-shot suffix — encoded fresh every take)
    └── [Shot Action] ("She steps back through the cedar doorway and looks across the clear desk.")
```

1. **Compile once (`MAINodes_H3TextBrickCompile`):** Compile `[World]`, `[Cast]`, `[Room A]`, and `[Hallway B]` into `KVDECK_TEXT_BRICK` objects.
   - Standalone middle bricks (`[Room A]`, `[Hallway B]`) automatically compile with a short **`T0` sink primer** that is stripped cleanly on save — preventing secondary position-0 attention-sink explosion when mounted after `[World] + [Cast]`.
   - Store in **FP8 (`fp8_e4m3fn`)** (`27.5 MiB` per 256 tokens: `25.0 MiB` FP8 KV + `2.5 MiB` BF16 `H_50`) or **BF16** (`52.5 MiB` per 256 tokens), with pre-RoPE `k_raw` caching and an automatic RAM LRU cache.
2. **Excise mutated props (`MAINodes_H3RetconShear` — `RetconShear` *(B10)*):** When a character picks up or removes a prop in Room A before leaving for Hallway B, pass the room prompt, `retconned_entities`, optional `added_entities`, `S1` `doorway_geometry`, and the pickup clip's `video_latent` through `MAINodes_H3RetconShear`:
   - Strips tombstoned props via **true entity omission** (never injecting pink-elephant negative phrasing like `"no apple"` or `"without flask"`).
   - Selects the **post-mutation exit anchor (`lat_post`, `exit_frame_index=-1`)** instead of naive `lat=0`, runs an eye-safe connected-component residual check, and emits a deterministic SHA-256 `retconshear_receipt` for `SceneBank`.
3. **Store & swap sets (`MAINodes_H3SceneBankStore`):**
   - `action="pin_t0"` pins `[World]` and `[Cast]` into Lane `T0`.
   - `action="store_location_t1"` stores `"room_a"`'s post-pickup brick alongside its `lat_post` exit anchor and `retconshear_receipt` in Lane `T1`.
   - When the character walks into `"hallway_b"`, `store_location_t1` automatically **yoinks `"room_a"` to CPU RAM** (`0` VRAM held by inactive sets).
   - When the character walks **back into `"room_a"`**, `action="select_location"` (`slot_name="room_a"`) reloads the exact post-pickup `"room_a"` brick and `lat_post` straight from RAM — **zero re-encode, zero background drift, zero ghost respawn**.
4. **Assemble conditioning (`MAINodes_H3TextBrickAssemble`):**
   - Mounts `T0` + selected `T1` + optional `brick_1..4`, applies exact uniform-`Δ` interleaved MRoPE K-shift, runs only the live `T2` `[Shot Action]` suffix (plus optional `10%` CacheBlend boundary refresh in `mode2b_cacheblend_10pct`), and emits a standard ComfyUI `CONDITIONING` with exact concatenated `minimax_token_tags`, merged `minimax_refs`, and `kvdeck_brick_spans`.
5. **Persist across restarts (`MAINodes_H3TextBrickSaveLoad`):**
   - Saves any Character, World, or Location brick as safe **`.kvb.safetensors` + `.kvb.json`** (zero pickle!) under `output/kvdeck_bricks/` (or a custom `cache_dir`).

---

## 2. Live-Verified MiniMax-H3 `Qwen3-VL-32B` & DiT Receipts

All numbers below were measured live on real **MiniMax-H3 `Qwen3-VL-32B NVFP4 AWQ` (50 layers) + MiniMax-H3 DiT** against a full single-pass Oracle (`tok(S0)+tok(S1)+tok(S2)+tok(S3) == tok(full)`, stock ComfyUI parity `cos=1.0000000`, `rel_L2=2e-7`):

### Headline Verified Gains

| Capability | Measured Result | Baseline / Reference |
|---|---|---|
| **Long-Context Brick Speedup (`4,096t` prompt)** | **`3.40×` faster** text-encoder prefill | Full single-pass `4,096t` Oracle (`1.00×`) |
| **Edit A — Trailing `S3` Shot-Action Lock (`Mode 2A`)** | **`1.90×` faster**, **`H_50 cos = 1.0000000`**, `rel_L2 = 0.0000003` | `250t` full Oracle (`514.54 ms` -> `270.83 ms`, `80.4%` tokens skipped) |
| **`RetconShear` *(B10)* Post-Pickup Exit Anchor (`lat_post`)** | **`-99.1%` ghost-prop respawn reduction** (`p = 0.000081`) | Naive pre-pickup `lat=0` anchor (`0%` reduction) |
| **`Top-8` Strided DiT Dual-Keystone (`16,20,24,28,32,36,40,44`)** | **`1.14×–1.29×` DiT cost** (`1.71×` faster than All-50), **`100%` Room-A lock** | All-50 DiT Dual-Keystone (`2.81×` DiT cost) |
| **Chain-Safe Additive DiT Keystone + `GeiruKeystoneAttention`** | Preserves **`13/13` `KA(20)` lighting blocks** (`9/13` disjoint + `4/13` additive compose) | Naive `attn.forward` overwrite (`-0.121` SSIM drop) |
| **Dynamic Subject Room Brick (`wide_lock_free_subject` / `arm3`)** | **`SSIM = 0.594`** wide room lock, **`2.321×`** freedom (**`4.75×`** vs `arm0`), **`8×↓`** doorway yank (`0.0108` vs `0.0861`) | Always-on `KA(20)` `arm0` (`0.489×` freedom, `0.0861` doorway yank); zero SAM/DINO/manual masks |

### Edit B — Middle `S1` Wardrobe/Block Swap (`Δ=+8` tokens forcing real MRoPE shift on `S2`)

| Arm | `H_50` Cos (`ALL` / `S1` / `S2` / `S3`) | `H_50` Rel-L2 (`ALL`) | Post-Refiner Cos (`ALL`) | Time (`ms`) | Speedup | DINOv2 Cos | Luma `ΔY` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Oracle (Full Encode)** | `1.00000` / `1.00000` / `1.00000` / `1.00000` | `0.00000` | `1.00000` | `680.98` | `1.00×` | `1.0000` | `0.00%` |
| **`mode2a_prefix_lock`** | **`1.00000`** / `1.00000` / `1.00000` / `1.00000` | `0.00000` | `0.99999` | `468.26` | **`1.45×`** | `0.9064` | `3.70%` |
| **`mode1b_mid_swap_0pct`** | `0.98895` / `0.96316` / `0.99814` / `0.99409` | `0.04306` | `0.98601` | `281.35` | **`2.42×`** | `0.8943` | `2.67%` |
| **`mode2b_cacheblend_10pct`** | **`0.99362`** / `0.97964` / `0.99822` / `0.99612` | **`0.03319`** | **`0.99080`** | `304.23` | **`2.24×`** | `0.8553` | **`1.97%`** |
| *Neg Control (Unshifted RoPE)* | `0.98770` / `0.96316` / `0.99814` / `0.98769` | `0.04556` | `0.98440` | `273.03` | `2.49×` | `0.8554` | `4.24%` |

### Verified Causal Mechanisms

- **`T0` Sink-Primer Stripping (`21.5×–400×` Error Cure):** Compiling standalone middle bricks with a short `T0` primer and stripping it cuts `Mode 1B` `ALL` `rel_L2` by **`21.5×`** (`0.92396 -> 0.04306`), `S1` `rel_L2` by **`22.8×`** (`6.04978 -> 0.26560`), and `max_abs` by **`400.6×`** (`14816.88 -> 36.99`).
- **Exact Interleaved MRoPE Link Fix (`-37.6%` Downstream Error):** Applying the `Δ=+8` uniform-scalar MRoPE K-shift on `S2` cuts downstream `S3` `H_50` `rel_L2` by **`-37.6%`** (`0.14732 -> 0.09196`), raises `DINOv2` (`0.8554 -> 0.8943`), and reduces luma drift (`4.24% -> 2.67%`).
- **Brick Footprint (`Qwen3-VL-32B`, 50L, `H_kv=8`, `D=128`):** **`27.5 MiB`** per 256-token brick in FP8 KV (`25.0 MiB` FP8 KV + `2.5 MiB` BF16 `H_50`) or `52.5 MiB` in BF16. `8 GiB` of host RAM holds **~297 FP8 bricks**.

### Which Assemble Mode Should I Pick?

| Mode | Best For | Fidelity |
|---|---|---|
| **`mode2a_prefix_lock`** | Exact trailing shot-action iteration (`T2` changes) or sequential parent-brick chains | Bit-exact (`H_50 cos = 1.0000000`, `1.90×` faster at `250t`, **`3.40×`** at `4,096t`) |
| **`mode2b_cacheblend_10pct`** | Mid-prompt swaps (`T1` location/wardrobe swaps with cross-references to `T0`) | `H_50 cos = 0.9936` (`-22.9%` rel-L2 vs 0%), `2.24×` faster |
| **`mode1b_mid_swap_0pct`** | Fast preview swaps of decoupled bricks (`Lighting`, `Camera`, standalone sets) | `H_50 cos = 0.9890`, `2.42×` faster |

---

## 3. `RetconShear` *(B10)* — World-State Entity Excision & Zero-Ghost Gate

When a character picks up, moves, or removes a prop in Room A, leaves for Hallway B, and later returns to Room A, two failure modes cause **ghost respawns**:

1. **Pink-Elephant Negative Prompting:** Writing `"no red apple"` or `"without the green flask"` in the return prompt actively boosts the visual token representation of the removed object inside `Qwen3-VL-32B` and MiniMax-H3 DiT.
2. **Stale Pre-Mutation Visual Anchor (`lat=0`):** Saving frame 0 of the Room A shot into `SceneBank` / `Geiru Keystone` grafts a clean picture of the *still-present* prop onto every return shot.

**`MAINodes_H3RetconShear`** (*`RetconShear` (B10)*) eliminates both causes in one node:

- **True Entity Omission (Anti-Pink-Elephant):** Cleanly strips tombstoned prop clauses and list items from `room_prompt` without ever injecting negative presence phrases, while preserving Doorway-Framing Geometry (`S1`, via `doorway_geometry`) verbatim.
- **Bidirectional `ADD -> DELETE` Lifecycle:** Pass newly placed props in `added_entities` and picked-up/deleted props in `retconned_entities`. If a previously added prop is later picked up and added to `retconned_entities`, the tombstone wins automatically so the prop is cleanly excised instead of re-appended.
- **Post-Pickup Exit Anchor Selector (`select_exit_frame` -> `lat_post`):** Defaults to `exit_frame_index = -1` (the final post-mutation frame `lat_post`), cutting ghost prop respawns by **`-99.1%`** vs naive `lat=0` (`p = 0.000081`), and warns immediately if `exit_frame_index` resolves to `0` while entities are tombstoned.
- **Eye-Safe Connected-Component Residual Gate (`verify_zero_residual`):** Filters isolated compression speckles (`< min_cluster_pixels`) and low-chroma shimmer while flagging any contiguous residual ghost cluster and embedding a deterministic SHA-256 `retconshear_receipt` into `ref_metadata_json` for `MAINodes_H3SceneBankStore`.
- **`ContextNoise × KeystoneAttention` Cross-Room Safety Warning:** `GeiruKeystoneAttention` treats only held frames with `denoise_mask < 0.50` as donor frames. Pairing high-mask `Geiru Context Noise` (`mask >= 0.60`, or any `mask >= 0.50`) on cross-room returns excludes noisy held latents and halves the `KA` donor pool. `MAINodes_H3RetconShear` inspects both `video_latent["noise_mask"]` and `context_noise_strength` and emits a clear diagnostic warning whenever `effective_mask >= 0.50` on a cross-room return (recommended safe ceiling: `<= 0.45` or off).

---

## 4. Chain-Safe `Top-8` DiT Dual-Keystone (`geiru_context_suite` Interop)

MiniMax-H3 disables traditional `(word:1.4)` prompt weighting (`disable_weights=True`). **`MAINodes_H3DiTBrickKeystone`** gives you continuous per-brick semantic knobs (`weight` on each brick or `brick_weights_json={"cast_protagonist": 1.25, "room_a_post_pickup": 1.15}`) without norm distortion:

- **Pie-Preserving Multi-Brick Math:** Inside MiniMax-H3's joint self-attention blocks, `MAINodes_H3DiTBrickKeystone` reads `transformer_options["minimax_h3_layout"]` and re-splits **only** the total `"text"` attention probability mass $S_{\text{text}} = \sum_m p_m$ across the brick spans `B_1..B_M`:
  $$p'_m = \frac{S_{\text{text}} \cdot w_m p_m}{\sum_k w_k p_k}, \qquad \Delta_{\text{text}} = \sum_{m=1}^{M} (p'_m - p_m)\, o_m$$
- **Default `block_mode = "top8_strided"` (`16, 20, 24, 28, 32, 36, 40, 44`):** Cuts DiT overhead from **`2.81×`** (`all_50`) down to **`1.14×–1.29×`** (**`1.71×` faster** than All-50) while preserving **`9/13`** of `GeiruKeystoneAttention`'s lighting blocks completely untouched and maintaining **`100%` Room-A lock**. Also supports `"top16_strided"` (`14..44` stride 2), `"all_50"`, and `"custom"`.
- **Chain-Safe Additive Composition (Zero `KA(20)` Overwrite):** Wire `MAINodes_H3DiTBrickKeystone` **after** `GeiruKeystoneAttention`. Because `"text"` key rows and `"video"` key rows are strictly disjoint, on any overlapping block (`{32, 36, 40, 44}` under `top8_strided`) `MAINodes_H3DiTBrickKeystone` executes the upstream `GeiruKeystoneAttention` forward intact (`y_prev = W_o(out_base + Δ_video) + b_o`) and adds ONLY the exact linear projection of the text delta (`+ W_o Δ_text`, without double-adding `out_proj.bias`), producing the mathematically exact joint attention output and eliminating the `-0.121` SSIM drop caused by naive `attn.forward` replacement.
- **Co-Stored Visual Keyframes:** `MAINodes_H3SceneBankStore` stores each named location's `KVDECK_TEXT_BRICK` **alongside** its `lat_post` keyframe `LATENT` and `retconshear_receipt`, so returning to `"room_a"` hands both the clean text brick and the post-pickup exit frame straight into `H3ClownKeyframe` (`Geiru Keystone`).

---

## 5. Dynamic Subject Room Brick (v3 — Zero-Mask Step-0 Auto-Shear)

When returning to a locked room (`Room A -> Room B -> Room A`), plain always-on `KA(20)` locks the static architecture (`SSIM = 0.892`) **but also freezes characters in their old Clip-1 poses** (`0.489×` dynamic freedom) and a back capstone slot yanks characters back toward the exit frame (`0.0861` end-of-clip doorway yank). Conversely, simply delaying the anchor until `25%` lets subjects move freely, but lets the camera zoom in and drift the room geometry (`SSIM = 0.28`).

**`MAINodes_H3XAttnSalienceTap`** + **`MAINodes_H3DynamicRoomBrick`** solve this with **zero SAM, zero DINO, and zero manual masks**:

1. **Source Clip 1 — Read-Only Salience Capture (`MAINodes_H3XAttnSalienceTap`):**
   - Attaches a bit-exact, read-only `Q_video × K_text` cross-attention tap on MiniMax-H3 Top-8 blocks (`16,20,24,28,32,36,40,44`) over comma-separated dynamic entity keywords (default `"<Subject 1>, <Subject 2>, penguin, clown, flask, bottle, potion, apple"`).
   - Normalizes real MiniMax-H3 `timestep = sigma * 1000` (`_resolve_sigma_from_timestep`), aligns automatically with Ref2VA's prepended `<Picture>/<Audio>` prefix tokens, and uses chunked reduction (`query_chunk_size=1024, head_chunk_size=4`, **`< 150 MB`** transient VRAM, **`~75 KB`** CPU `H3_SALIENCE_HANDLE`).
2. **Return Shot (Clip 3+) — Step-0 Static Room Lock + All-Block `log(w_eff)` Auto-Shear (`MAINodes_H3DynamicRoomBrick`):**
   - Wire directly after `H3ClownKeyframe` (recommended **`placement="capstone front"`** — front anchor only, eliminating end-of-clip back-capstone doorway yank).
   - Converts captured salience into smooth patch weights $w_{\text{patch}} = 1 - \alpha \cdot \operatorname{norm\_sigmoid}((s - \tau)/T)$: static room walls/archway/furniture stay locked at **$w = 1.00$ (`bias = 0.0`)** while dynamic subject silhouettes drop to **$w_{\min} = 0.01$** -> exact additive softmax logit bias **$\log(0.01) = -4.6052$** (`exp(s + log(w)) = w * exp(s)` with zero sign-flip even when $q \cdot k < 0$).
   - Applies `KA(20)` + `log(w_eff)` on Top-8 blocks and fast single-SDPA `log(w_eff)` bias on all remaining 42 DiT blocks (`shear_all_blocks=True`), with a live `salience_preview` `IMAGE` output for `PreviewImage`.
   - **Consumer `16–32 GB` `--lowvram` / Block-Streaming Safe:** Handles Kijai `list`-wrapped hidden states via `x.pop()`, stores zero persistent per-block GPU weight caches, clears per-step index caches in `try/finally`, uses head-chunked SDPA, and executes bit-exact passthrough whenever `cur_gate == 0.0`.

### Measured Presets (`MAINodes_H3DynamicRoomBrick`)

| `preset` | Gate Window (`start..end`, `taper`) | Auto-Shear (`alpha`, `tau`, `temp`, `all_blocks`) | Measured Behavior / Recommended Use |
|---|---|---|---|
| **`wide_lock_free_subject`** *(default, `arm3`)* | `0.00..0.85` (`taper=0.05`, Step-0 lock) | `0.99` (`log(0.01)=-4.605`), `0.42`, `0.05`, `True` | **Wide room lock (`SSIM = 0.594`) + `2.321×` subject freedom (`4.75×` vs `arm0`) + `8×↓` doorway yank (`0.0108` vs `0.0861`)** with `placement="capstone front"` |
| **`cinematic_reframe`** *(`arm5`)* | `0.10..0.85` (`taper=0.05`, 2-step breath) | `0.99`, `0.42`, `0.05`, `True` | Intentional cinematic push-in / closer re-blocking (`SSIM = 0.263`, `1.068×` freedom) |
| **`loose_story_beat`** *(`arm2`)* | `0.25..0.85` (`ramp=0.05`, `taper=0.05`) | `0.85`, `0.50`, `0.06`, `True` | Maximum creative framing freedom (`1.282×` freedom) while carrying room lighting & palette |
| **`static_tripod_lock`** *(`arm0`)* | `0.00..1.00` (`taper=0.00`, always-on) | `0.00` (off), `shear_all_blocks=False` | Strict locked tripod shot (`SSIM = 0.892`, `0.489×` freedom) |
| **`custom`** | Reads raw dials directly | Reads raw dials directly | Full manual control over `balance`, gate window, `alpha/tau/temp`, and `shear_all_blocks` |

---

## 6. Part 2 — Local Prompt-Writer Incremental Card Patching

**`MAINodes_H3PromptCardPatcher`** bridges multi-shot prompt cards (`World`, `Cast`, `Wardrobe`, `Shot 1..N`) to any local OpenAI-compatible or `kvdeckd` prompt-writer server (`http://127.0.0.1:18740/v1/chat/completions`):

1. **Canonical Hash Gate:** Normalizes cosmetic whitespace/newlines before hashing, so formatting tweaks trigger **0** tombstones and **0** LLM calls.
2. **`.kvcore/` `B10` Dependency Tombstones:** Given a list of cards with `depends_on` edges (e.g. `shot_3` depends on `["cast", "wardrobe", "room_a"]`, while `shot_2` depends on `["cast", "hallway_b"]`), editing `wardrobe` tombstones **only** `wardrobe` and its transitive dependents (`shot_3`) — rewriting only dependent cards while leaving `shot_2` byte-for-byte untouched (`0%` stale bleed).
3. **Dry-Run Preview:** Keep `dry_run=True` to inspect exact tombstones and topological rewrite order before dispatching a single HTTP call, then flip `dry_run=False` to patch dependent cards in place and feed the updated card strings straight into `MAINodes_H3TextBrickCompile`.

---

## 7. Node Reference

| Node ID | Display Name | Purpose |
|---|---|---|
| `MAINodes_H3TextBrickCompile` | `H3 Text Brick Compile (KVDeck)` | Compile reusable text/ref blocks into cached `KVDECK_TEXT_BRICK` (FP8/BF16, `T0` primer stripping, pre-RoPE `k_raw`) |
| `MAINodes_H3SceneBankStore` | `H3 Scene Bank Store (T0/T1 Bus)` | Pin `T0` Cast/World bricks and store/select/yoink `T1` named Location bricks + keyframe `LATENT` + `retconshear_receipt` |
| `MAINodes_H3TextBrickAssemble` | `H3 Text Brick Assemble (KVDeck)` | Stitch `T0` + `T1` + optional bricks + live `T2` `[Shot Action]` into MiniMax-H3 `CONDITIONING` |
| `MAINodes_H3TextBrickSaveLoad` | `H3 Text Brick Save/Load (.kvb)` | Zero-pickle `.kvb.safetensors` + `.kvb.json` persistence |
| `MAINodes_H3DiTBrickKeystone` | `H3 DiT Brick Keystone (Dual-Keystone)` | Default `top8_strided` (`16,20,24,28,32,36,40,44`) chain-safe additive DiT `"text"`-segment weight patcher |
| `MAINodes_H3PromptCardPatcher` | `H3 Prompt Card Patcher (Incremental)` | Local OpenAI-compatible / `kvdeckd` single-card incremental prompt-writer patcher |
| `MAINodes_H3RetconShear` | `H3 RetconShear (B10 World-State Excision)` | True entity omission (anti-pink-elephant), `ADD -> DELETE` lifecycle, `lat_post` exit anchor, zero-residual gate, SHA-256 receipt, and `ContextNoise × KA` safety warning |
| `MAINodes_H3XAttnSalienceTap` | `H3 XAttn Subject Salience Tap (Zero-Mask)` | Read-only, bit-exact internal `Q_video × K_text` subject salience tap on Top-8 blocks during Clip 1 (`< 150 MB` transient VRAM, `~75 KB` CPU `H3_SALIENCE_HANDLE`) |
| `MAINodes_H3DynamicRoomBrick` | `H3 Dynamic Subject Room Brick (Step-0 Auto-Shear)` | Step-0 static room lock + all-block `log(w_eff)` auto-shear (`wide_lock_free_subject`, `cinematic_reframe`, `loose_story_beat`, `static_tripod_lock`, `custom`), `salience_preview` `IMAGE`, 100% `--lowvram` / Kijai `list`-handoff safe |
| `MAINodes_H3SurgicalRetake` | `H3 Surgical Re-Take (Zero-SAM Variable-Stiffness)` | Zero-SAM intra-clip surgical re-take with 2D connected-component satellite pruner (`min_component_ratio=0.10`), exact causal-VAE boundary lock, 3 stiffness presets (`micro_tweak`, `surgical_retake`, `bold_reperformance`), and 1-pass self-pinned clean-clip Room KV (`H3_ROOM_KV_BANK`, `+0` extra sequence tokens) |

---

## 8. Experimental Additions (`feat/h3-e8-e2m1-loader`): `PRO-KV E8P` Room-Brick Codec, Arc 3 World-Memory Bridge & `geiru_context_suite >= 1.1.49`

### `H3ProKvE8pBrickCodec` (`brick_compression="prokv_e8p"`)
- **Module:** [`h3_prokv_e8p_brick.py`](../h3_prokv_e8p_brick.py) · **Dial:** `brick_compression` (`"bf16"` default | `"prokv_e8p"`) on `MAINodes_H3DynamicRoomBrick`.
- **How it works:** Compresses persistent saved room `(K, V)` caches (`D=128`, 3D-RoPE `(t, h, w)` axes `(32, 48, 48)`) via pre-RoPE per-channel mean removal (`mu_k`), orthogonal `Keyed-2R` Walsh-Hadamard transform (`U_K`), E8P-18b bounded spherical-shell lattice packing (`9 B / 4 codes` + FP16 scale = **`38 B/row`** at `D=128`), and `A3_folded` query-side scoring (`<U_K q, r_tilde> + <R_3D(-pos) q, mu_k>`) using 48-bit pure-FP32 Dekker phase reduction (zero FP64 ops).
- **Non-SM120 / CPU Fallback:** Runs cleanly in pure PyTorch on CPU and non-SM120 GPUs (cached per-device lookup tables, chunked `ENCODE_MISS_CHUNK_SIZE=8192`), with an optional lazy Triton SM120 hook.

### Arc 3 Prior-Scene World-Memory Bridge (`MAINodes/WorldMemory`)
- **Module:** [`nodes_h3_world_memory_bridge.py`](../nodes_h3_world_memory_bridge.py) · **4 Nodes:**
  - `MAINodes_PlatoReadR512Projector`: Loads `platoread_stage1b_b30_svd_v1` (`43.16 MB`) and projects MiniMax-H3 Block-30 DiT features `[T, 5376]` into 4-head `[T, 5120]` world-memory embeddings (`vit_emb`, `vit_ds0`, `vit_ds1`, `vit_ds2`, `concat_4head`).
  - `MAINodes_PlatoKeyVLV4Bridge`: Loads `platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1` (`88.70 MB`) with modes `polish_5120`, `vision_12816_plus_polish`, `text_12288`, and `mm_suffix_12288`.
  - `MAINodes_Step4HolonomyGate`: Computes exact cosine and L2 distance between prior-scene reference `z_ref` and Step-4 readout `z_step4` (zero-label OOD continuity guard; Table 219aa AUROC = `0.9987`).
  - `MAINodes_SnapWorldMemoryRecord`: Atomic, versioned `snap_world`-compatible JSON persistence (`save` / `load` / `verify`) with fail-closed SHA-256 verification and optional `snap_faces` / `snap_voice` / `snap_iris` hash tracking.
- **Mandatory `BF16` Safety Rule:** Native `BF16` is strictly enforced (`FP16` is rejected fail-closed because real MiniMax-H3 Block-30 activations reach `max|x| > 65,504` and overflow `FP16`). `keep_loaded=False` defaults to immediate post-call weight eviction.

### `geiru_context_suite >= 1.1.49` (`H3ClownKeyframe`) Note
- When pairing `MAINodes_H3DynamicRoomBrick` with `H3ClownKeyframe`, use **`geiru_context_suite >= 1.1.49`** and wire **`H3ClownKeyframe` (`placement="keystone front"`)** directly *before* `MAINodes_H3DynamicRoomBrick` so `clown_keyframe_slots` is populated on the model patcher (without `H3ClownKeyframe` upstream, `MAINodes_H3DynamicRoomBrick` falls back safely to passthrough).

---

## 9. Ready-to-Import Example Workflows

- **Experimental World-Memory + `PRO-KV E8P` + Surgical Re-Take (Web UI + API):** [`examples/experimental/h3_world_memory_prokv_retake.json`](../examples/experimental/h3_world_memory_prokv_retake.json) · [`examples/experimental/h3_world_memory_prokv_retake_api.json`](../examples/experimental/h3_world_memory_prokv_retake_api.json)
- **Full 3-Shot Multi-Shot World-Memory Loop (Web UI):** [`examples/kvdeck_multishot_prior_scene_memory.json`](../examples/kvdeck_multishot_prior_scene_memory.json) (guide: [`examples/README_MULTISHOT_WORLD_MEMORY.md`](../examples/README_MULTISHOT_WORLD_MEMORY.md))
- **Drag-and-Drop ComfyUI UI Workflow (Full v2 Multi-Room Stack):** [examples/kvdeck_retconshear_world_workflow.json](../examples/kvdeck_retconshear_world_workflow.json) — complete **Geiru Context Suite + KVDeck SceneBank + `RetconShear` *(B10)* + Chain-Safe `Top-8` DiT Dual-Keystone** workflow.
- **ComfyUI API Workflow:** [examples/h3_kvdeck_text_bricks_storyboard_api.json](../examples/h3_kvdeck_text_bricks_storyboard_api.json) — compact `Compile -> SaveLoad -> SceneBank (Room A -> Hallway B -> Room A) -> Assemble -> Top-8 DiTBrickKeystone` API graph.
