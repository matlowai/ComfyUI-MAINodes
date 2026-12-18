# KVDeck Text Bricks for MiniMax-H3 (`Qwen3-VL-32B`)

Modular, cached KV-brick conditioning for MiniMax-H3 in **ComfyUI-MAINodes** — zero edits to ComfyUI core, zero model retraining, and zero pickle on disk.

Instead of re-encoding your entire `[World] + [Cast] + [Location] + [Camera] + [Shot Action]` prompt (and reference blocks) from scratch every time you iterate on a shot or walk a character between sets, **KVDeck Text Bricks** compiles reusable prompt blocks into cached `KVDECK_TEXT_BRICK` objects (`.kvb.safetensors`), manages them on a **3-Lane Storyboard Memory Bus (`T0 / T1 / T2`)**, and stitches them cleanly with exact interleaved MRoPE key-rotation and rectangular causal masking.

---

## 1. The 3-Lane Storyboard Memory Bus (`T0 / T1 / T2`)

### Walkthrough: *"Room A -> Hallway B -> Back to Room A"* Without Background Drift

```text
  Lane T0 (Pinned across all shots)
    ├── [World Bible .kvb]   (rainy Kyoto night, warm tungsten lanterns, 35mm anamorphic)
    └── [Cast Sheet .kvb]    (woman in burgundy coat, leather satchel, clear umbrella)

  Lane T1 (Named Location Bank — inactive sets yoinked cleanly to CPU RAM)
    ├── "room_a"    -> [Room A Text Brick .kvb]    + optional Room A keyframe LATENT
    └── "hallway_b" -> [Hallway B Text Brick .kvb] + optional Hallway B keyframe LATENT

  Lane T2 (Live per-shot suffix — encoded fresh every take)
    └── [Shot Action] ("She pauses at the doorway, folds her umbrella, and turns toward the desk.")
```

1. **Compile once (`MAINodes_H3TextBrickCompile`):** Compile `[World]`, `[Cast]`, `[Room A]`, and `[Hallway B]` into `KVDECK_TEXT_BRICK` objects.
   - Standalone middle bricks (`[Room A]`, `[Hallway B]`) automatically compile with a short **`T0` sink primer** that is stripped cleanly on save — preventing secondary position-0 attention-sink explosion when mounted after `[World] + [Cast]`.
   - Store in **FP8 (`fp8_e4m3fn`)** (`27.5 MiB` per 256 tokens: `25.0 MiB` FP8 KV + `2.5 MiB` BF16 `H_50`) or **BF16** (`52.5 MiB` per 256 tokens), with pre-RoPE `k_raw` caching and an automatic RAM LRU cache.
2. **Store & swap sets (`MAINodes_H3SceneBankStore`):**
   - `action="pin_t0"` pins `[World]` and `[Cast]` into Lane `T0`.
   - `action="store_location_t1"` stores `"room_a"` (plus an optional `location_latent` keyframe) in Lane `T1`.
   - When the character walks into `"hallway_b"`, `store_location_t1` automatically **yoinks `"room_a"` to CPU RAM** (`0` VRAM held by inactive sets).
   - When the character walks **back into `"room_a"`**, `action="select_location"` (`slot_name="room_a"`) reloads the exact original `"room_a"` KV brick (and its saved `LATENT`) straight from RAM — **zero re-encode, zero background drift**.
3. **Assemble conditioning (`MAINodes_H3TextBrickAssemble`):**
   - Mounts `T0` + selected `T1` + optional `brick_1..4`, applies exact uniform-`Δ` interleaved MRoPE K-shift, runs only the live `T2` `[Shot Action]` suffix (plus optional `10%` CacheBlend boundary refresh in `mode2b_cacheblend_10pct`), and emits a standard ComfyUI `CONDITIONING` with exact concatenated `minimax_token_tags`, merged `minimax_refs`, and `kvdeck_brick_spans`.
4. **Persist across restarts (`MAINodes_H3TextBrickSaveLoad`):**
   - Saves any Character, World, or Location brick as safe **`.kvb.safetensors` + `.kvb.json`** (zero pickle!) under `output/kvdeck_bricks/` (or a custom `cache_dir`).

---

## 2. Live-Verified MiniMax-H3 `Qwen3-VL-32B` Benchmarks

All numbers below were measured live on real **MiniMax-H3 `Qwen3-VL-32B NVFP4 AWQ` (50 layers) + MiniMax-H3 DiT + Pika Turbo LoRA** against a full single-pass Oracle (`tok(S0)+tok(S1)+tok(S2)+tok(S3) == tok(full)`, stock ComfyUI parity `cos=1.0000000`, `rel_L2=2e-7`):

### Edit A — Trailing `S3` Shot-Action Iteration (`Mode 2A` Prefix Lock vs Full Oracle)

| Metric | All Sections (`ALL`) | Edited Suffix (`S3`) | Timing & Speedup |
|---|---:|---:|---|
| **`H_50` Cosine Sim (mean)** | **`1.0000000`** | **`1.0000000`** | Oracle: `514.54 ms` (`250` tok) |
| **`H_50` Rel L2 Error** | **`0.0000003`** | **`0.0000006`** | Mode 2A: `270.83 ms` (`49` tok) |
| **Post-`TokenRefiner` Cos** | **`0.9999889`** | — | **Speedup: `1.90×`** (`80.4%` tokens skipped) |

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
| **`mode2a_prefix_lock`** | Exact trailing shot-action iteration (`T2` changes) or sequential parent-brick chains | Bit-exact (`H_50 cos = 1.0000000`, `1.90×` faster) |
| **`mode2b_cacheblend_10pct`** | Mid-prompt swaps (`T1` location/wardrobe swaps with cross-references to `T0`) | `H_50 cos = 0.9936` (`-22.9%` rel-L2 vs 0%), `2.24×` faster |
| **`mode1b_mid_swap_0pct`** | Fast preview swaps of decoupled bricks (`Lighting`, `Camera`, standalone sets) | `H_50 cos = 0.9890`, `2.42×` faster |

---

## 3. Orthogonal `geiru_context_suite` Interoperability (`Dual-Keystone`)

MiniMax-H3 disables traditional `(word:1.4)` prompt weighting (`disable_weights=True`). **`MAINodes_H3DiTBrickKeystone`** gives you continuous per-brick semantic knobs (`weight` on each brick or `brick_weights_json={"cast": 1.6, "location": 0.7}`) without norm distortion:

- **Pie-Preserving Multi-Brick Math:** Inside MiniMax-H3's joint self-attention blocks, `MAINodes_H3DiTBrickKeystone` reads `transformer_options["minimax_h3_layout"]` and re-splits **only** the total `"text"` attention probability mass $S_{\text{text}} = \sum_m p_m$ across the brick spans `B_1..B_M`:
  $$p'_m = \frac{S_{\text{text}} \cdot w_m p_m}{\sum_k w_k p_k}, \qquad \text{out}' = \text{out} + \sum_{m=1}^{M} (p'_m - p_m)\, o_m$$
- **Zero Conflict with Geiru Keystone:** `geiru_context_suite`'s `GeiruKeystoneAttention` operates strictly on `kind == "video"` rows (`keystone` vs `carried`). `MAINodes_H3DiTBrickKeystone` operates strictly on `kind == "text"` rows, uses a disjoint wrapper key (`mainodes_kvdeck_dit_brick_keystone`), chains `m.object_patches` cleanly, and leaves `video`, `audio`, and `ref_img` (`1 - S_text`) **bit-for-bit untouched**. Both nodes stack in either order!
- **Co-Stored Visual Keyframes:** `MAINodes_H3SceneBankStore` stores each named location's `KVDECK_TEXT_BRICK` **alongside** its optional `location_latent` (`LATENT`) and `ref_metadata_json`, so returning to `"room_a"` hands both the text brick and the room's keyframe latent straight into your Geiru rolling-window chain.

---

## 4. Part 2 — Local Prompt-Writer Incremental Card Patching

**`MAINodes_H3PromptCardPatcher`** bridges multi-shot prompt cards (`World`, `Cast`, `Wardrobe`, `Shot 1..N`) to any local OpenAI-compatible or `kvdeckd` prompt-writer server (`http://127.0.0.1:18740/v1/chat/completions`):

1. **Canonical Hash Gate:** Normalizes cosmetic whitespace/newlines before hashing, so formatting tweaks trigger **0** tombstones and **0** LLM calls.
2. **`.kvcore/` `B10` Dependency Tombstones:** Given a list of cards with `depends_on` edges (e.g. `shot_3` depends on `["cast", "wardrobe", "room_a"]`, while `shot_2` depends on `["cast", "hallway_b"]`), editing `wardrobe` tombstones **only** `wardrobe` and its transitive dependents (`shot_3`) — rewriting only dependent cards while leaving `shot_2` byte-for-byte untouched (`0%` stale bleed).
3. **Dry-Run Preview:** Keep `dry_run=True` to inspect exact tombstones and topological rewrite order before dispatching a single HTTP call, then flip `dry_run=False` to patch dependent cards in place and feed the updated card strings straight into `MAINodes_H3TextBrickCompile`.

---

## 5. Node Reference

| Node ID | Display Name | Purpose |
|---|---|---|
| `MAINodes_H3TextBrickCompile` | `H3 Text Brick Compile (KVDeck)` | Compile reusable text/ref blocks into cached `KVDECK_TEXT_BRICK` (FP8/BF16, `T0` primer stripping, pre-RoPE `k_raw`) |
| `MAINodes_H3SceneBankStore` | `H3 Scene Bank Store (T0/T1 Bus)` | Pin `T0` Cast/World bricks and store/select/yoink `T1` named Location bricks + keyframe `LATENT` |
| `MAINodes_H3TextBrickAssemble` | `H3 Text Brick Assemble (KVDeck)` | Stitch `T0` + `T1` + optional bricks + live `T2` `[Shot Action]` into MiniMax-H3 `CONDITIONING` |
| `MAINodes_H3TextBrickSaveLoad` | `H3 Text Brick Save/Load (.kvb)` | Zero-pickle `.kvb.safetensors` + `.kvb.json` persistence |
| `MAINodes_H3DiTBrickKeystone` | `H3 DiT Brick Keystone (Dual-Keystone)` | Pie-preserving DiT `"text"`-segment weight patcher (composable with `geiru_context_suite`) |
| `MAINodes_H3PromptCardPatcher` | `H3 Prompt Card Patcher (Incremental)` | Local OpenAI-compatible / `kvdeckd` single-card incremental prompt-writer patcher |

See [examples/h3_kvdeck_text_bricks_storyboard_api.json](../examples/h3_kvdeck_text_bricks_storyboard_api.json) for a ready-to-import ComfyUI API workflow demonstrating `Compile -> SaveLoad -> SceneBank (Room A -> Hallway B -> Room A) -> Assemble -> DiTBrickKeystone`.
