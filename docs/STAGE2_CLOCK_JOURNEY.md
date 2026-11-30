# The Stage-2 DeRoPE Clock Journey — Dead Ends, Mistakes & How We Found the Fixes

This is the honest engineering trail behind `H3Stage2Clock` and [`docs/STAGE2_CLOCK_GUIDE.md`](STAGE2_CLOCK_GUIDE.md). Rather than only presenting the final recipe, this log records **what went wrong, which promising ideas failed under controlled tests, and the exact measurements that pointed to the real fixes** — so anyone working on H3 or similar video DiTs can skip the traps we fell into.

---

## 1. The Starting Trap: Two Opposing Failures at High Denoise (`σ = 0.973`)

In Stage-2 DeRoPE (`H3TimeSmear` → partial denoise → `H3ExactRecover`), held spans duplicate frames (e.g. `hold = 4`) so high-jerk action gets 4× more latent tokens. At light denoise (`σ ≤ 0.80`), the latent mostly follows the source clip. Push denoise up to **`σ = 0.973`** (5 of 6 Pika steps — where Stage-2 can actually redraw broken motion), and two opposite walls appear:

1. **Clock OFF (`no_clock`):** The model treats 4× dilated frames as normal 24 fps time and generates normal-speed motion inside the slow-mo span. After `H3ExactRecover` keeps 1 frame per hold, the clip plays back at **2×–4× comic speed** or hallucinates compressed action:
   - Live-action pier walk (`hold = 4` on `f132–150`): **`2.36×`** flow in the held span vs `0.60×` outside (**3.9× relative speed-up**).
   - Rooftop vault anime (`panrun`): crammed an unprompted **360° mid-air backwards spin** into 12 world frames (`f46 → f58`).
   - Sword clash (`rooftop`): rushed the sword clash 8 frames early (`f42` vs `f50`, `pops 4.32%`).
   - Fire transformation (`flames`): snapped hair/dress change 12 frames early (`f42 → f46`, `flash 3.92×`).
   - Bamboo katana swing (`σ = 0.80`): smeared the horizontal blade on `f41` into a white looped blob.

2. **Published True Clock ON (`keep_fine_bands = 2` + `run f` LoRA, all steps):** Fixed timing (`1.09×` on pier, solid blade on bamboo), **but introduced severe visual defects**:
   - **Chunk-start exposure flashes:** on `pier`, `11.93%` still-area pops, max pop `38.7` luma (`f147`), and **`28.7–29.0` luma brightness jumps** on 17-frame chunk-start frames (`g=170, g=204` washed out white).
   - **Multi-exposure ghosting:** translucent ghost bamboo stalks (`f36, f40`) and double-exposed phantom boots (`pier f144`).
   - **Every-other-frame vertical buzz:** horizon oscillating up and down (`dy_hf = 0.67–1.46 px` vs source `0.17 px`).

---

## 2. Wrong Turns & Falsified Hypotheses (What We Tried That Failed — and Why)

### Dead End 1 — Attention-Measure Compensation (`+α · log(span_phys / span_comp)`)
- **The theory:** Compressing RoPE coordinates packs 4× more keys into the same temporal radius, distorting softmax attention mass; adding a log-density bias to attention logits should cancel the ghosting and washout.
- **What actually happened:** Completely falsified. `K=0 + α=1.0` (no LoRA) still produced heavy double-exposure ghosting (`punching f36/38`), white washout (`f40`), `35.61%` pops, and `10.5–33.4` chunk jumps on `pier`. Adding it to `K=2 + run f` made both `pier` (`14.23%` pops, `12.37×` jitter) and `punching` (`3.66%` pops) *worse*.
- **Lesson:** Ghosting and exposure washout are caused by **RoPE phase collisions inside the 17-frame chunk**, not softmax normalization mass.

### Dead End 2 — Stage-1 Pixel-Diff Motion Mask (`dual_motionmask`)
- **The theory:** Blend `pred_clock` onto moving pixels and `pred_stock` onto still background pixels so static backgrounds can never pop.
- **What actually happened:** Dropped pops to `0.00%` — **and broke panning shots immediately.** On `pier`, low-contrast concrete planks on the outer walkway got low pixel-diff mask weight, leaking `pred_stock` (`2.36×` speed) onto the foreground ground (`outer_walkway_x_flow = 15.3` vs `10.1` source → treadmill effect where the ground raced under her feet).
- **Lesson:** Any pixel-contrast motion mask fails when camera pan moves low-texture surfaces at the same physical velocity as high-contrast subjects.

### Dead End 3 — Dual-Clock DC-Stripping on `K=2` (`dual_stripdc`, 2× NFEs)
- **The theory:** The white flash lives specifically on `t % 5 == 0` chunk-start singletons; stripping *only* the spatial mean (DC) of `pred_clock - pred_stock` on `t % 5 == 0` latents should cure the flash while keeping `K=2`'s tracking.
- **What actually happened:** **Proved the flash mechanism** (chunk brightness jump collapsed from **`28.7 → 0.4`** and still-area pops fell `11.93% → 0.03%`), **but failed as a usable recipe.** It left behind an ugly **`1.46 px` vertical buzz** on `pier`, smeared `panrun f42` (`7.47` chunk jump), popped `flames` (`2.83%`), produced the softest detail, and doubled NFE cost.
- **The hidden discovery inside the failure:** Measuring per-frame horizon `dy` on `dual_stripdc` exposed *why* it vibrated: warping **Band 2** (`inv_freq[2]`, **11.9-frame period = 1.43 turns per 17-frame chunk**) excited an **8-frame vertical camera bob** in dilated time (`4 frames up, 4 frames down`). When `H3ExactRecover` sampled every 4th frame (`hold = 4`), an 8-frame wave aliased directly into a **Nyquist sawtooth (`-1.12, +1.26, -1.12, +1.20 px`)**!
- **Even partial Band 2 failed:** Fractional Band-2 weights (`b2 = 0.35 / 0.50 / 0.75`, even paired with RYS + Euler) jumped `pier` vertical buzz 3.6× (`0.103 → 0.375 px`) and ghosted `panrun f54/58`.
- **Lesson:** **Band 2 must stay strictly at 0% (`K=3`).** `K=2` was derived from the 4-frame token Nyquist limit alone and overlooked H3's 17-frame `(1, 4, 4, 4, 4)` chunk structure.

### Dead End 4 — Smooth Optical-Flow Time-Smear & Standalone `euler` ODE
- **The theory:** Maybe the `2.36×` comic speed-up happens because `[A, A, A, A, B, B, B, B]` frozen repeats confuse the VAE, or because stochastic `lcm` re-noising breaks slow-motion velocity.
- **What actually happened:** Replacing frame repeats with smooth bidirectional DIS-optical-flow 4× slow-mo before `VAEEncode` **still triggered `2.23×` (`lcm`) and `2.34×` (`euler`) speed-up** without True Clock, and softened detail (`bamboo sharp 0.823`, `panrun 1.545`). Deterministic `euler` alone without True Clock still hit **`2.42×`**.
- **Lesson:** The 2×–4× speed-up comes strictly from H3's 24 fps temporal prior whenever `σ > 0.92` runs without True Clock — *not* from staircase VAE inputs or LCM noise. (However, once paired *with* `K=3` two-pass, `euler` consistently beat `lcm` on every stability and PSNR metric!)

### Dead End 5 — Single-Pass `K=3` & 1-Step Pass-1 Handoff
- **Single-pass `K=3` (all 5 steps):** Eliminated flashes and vertical buzz, **but even without any LoRA (`K3_nolora_all5`) left a blurry phantom boot on `pier f144–146`.** Leaving compressed RoPE active during low-sigma detail steps (`σ ≤ 0.571`) blends edges across held tokens.
- **1-step Pass 1 (`σ = 0.973 → 0.923`, 4 stock steps):** Failed (`2.54–2.77×` speed-up) because at `σ = 0.923`, Pass 2 still sees 92.3% noise and regenerates native-speed motion from scratch.
- **Lesson:** Two-pass handoff must occur **below `σ = 0.80`** (`handoff_sigma = 0.65` → Pass 2 runs pure native stock at `σ = 0.571, 0.333, 0.0` with `DisableNoise`). That immediately erased the phantom boot on `pier` and the ghost bamboo stalks on `bamboo f36/40`.

### Dead End 6 — 2nd-Order `res_multistep` ODE & Looping Both Passes
- **`res_multistep` on 3-step Pass 1:** Over-sharpened and haloed `pier` (`sharp 2.71`, `dy_hf 0.267`) and `panrun` (`sharp 2.98`, blurred chimney `f42`). Plain 1st-order `euler` stayed cleaner.
- **RYS loop on both Pass 1 and Pass 2:** No gain over Pass-1-only (`pier dy_max 0.48 px` vs `0.19–0.28 px`). Keep Pass 2 completely pure stock.

### Dead End 7 — `SelfRefiningSamplerPlus` With `perturb_strength_scale > 1.0` & Un-Gated Step 0 (`σ = 0.973`)
- **`perturb_strength_scale = 1.15–1.18`:** Boosted `σ_eff = min(1.0, σ * scale)`. On a dilated `pier` clip without clock, `0.80 * 1.18 = 0.944` crossed the `σ > 0.92` cliff and triggered `2.19×` speed-up; on anime (`bamboo`), it shifted palette/saturation (`PSNR` dropped to `14.6 dB`). **Fix:** setting **`perturb_strength_scale = 1.0`** restored `bamboo` PSNR to `20.14 dB` and drew a razor-sharp solid red katana blade!
- **Running `SRP` substeps on Step 0 (`σ = 0.973`):** At 97.3% noise, iterative Predict-and-Perturb re-rolled identity and framing — turning a walking woman on `pier` (`W7-4`) into a man and flipping a side-profile rooftop vault (`panrun`) into a front-facing boy with an umbrella hat!
- **Fix (Wave 8):** Gating `SRP` OFF Step 0 (`substeps_curve = [[0.0, 0.0], [0.5, 1.0], [1.0, 0.5]]` → `[0, 2, 1]` substeps) completely cured the `panrun` camera flip (`sharp 2.664`, `max_stutter 3.79`) and preserved exact identity on `pier`.

### Dead End 8 — Token-Aligned `(1, 4, 4, 4, 4)` Hold Maps (`h = 1` on `S(1)`) Under `K=3`
- **The theory:** When we noticed slight microstutters on `pier` (`f153–157` exit ramp + `f147` chunk-start spike), we hypothesized that putting `h = 1` on every `17k` singleton `S(1)` and `h = 4` on every `G4` token would align every world frame 1-to-1 with a single pure VAE token and eliminate straddling.
- **What actually happened:** **Backfired badly (`midSt` doubled from `1.59 → 2.63–3.47`).** Every single `17k` singleton frame froze to `0.25–0.49×` flow, followed by a `1.7–2.1×` jump on the next `G4` frame — a harsh 5-frame periodic stutter!
- **Why:** Under `K=3`, Bands 0–2 still live on the stock `(1, 4, 4, 4, 4)` rhythm where `S(1)` has span `1` and `G4` has span `4`. Assigning `h = 1` to `S(1)` vs `h = 4` to `G4` broke the uniform `world_step / stock_step` ratio (`1.0 / 1` vs `1.0 / 4`), so the model treated `S(1)` as 1/4 of a step.
- **The real culprit found in raw `all_frames`:** Auditing the raw 328-frame dilated output (`all_frames`) frame-by-frame revealed two completely different mechanisms:
  1. **4-Frame Causal VAE Decoder Nyquist Ripple:** Inside every 4-frame `G4` token, the decoded velocity is non-uniform (`G4[0]→1 ~0.50 px`, **`G4[1]→2 ~1.62 px` (~3× faster)**, `G4[2]→3 ~0.95 px`, `G4[3]→0 ~0.45 px`). Under `hold = 4`, all four phases sum and cancel (`midSt = 1.59` ≈ source `1.51`). Under **`hold = 2`** (exact half-period), `H3ExactRecover` aliases right at Nyquist (`2.55 px` fast step vs `0.94 px` slow step). Confirming this in Wave 8 with uniform `hold = 4` (`ramp = False`, zero `h = 2` anywhere) **cut exit microstutter in half (`exSt 1.92 → 0.88`)**, at the cost of a sharper single seam step at `1 → 4`.
  2. **Entry Inertia (`f124–126`):** `K=3`'s stock Bands 0–2 carry `~1×` velocity momentum ~6 generated frames across `h = 1 → h = 2` before Band 3 (`period ≥ 21.2f`) brakes it.
- **Also falsified:** Pairing `RYS 20–36` *inside* `SRP 1.0` regressed vs `RYS 16–32 + SRP 1.0` (dropped the red katana on `bamboo`, `PSNR 20.14 → 19.76 dB`). Use `16–32` with `SRP 1.0`, and `20–36` without `SRP`.

---

## 3. How Everything Came Together (Waves 5b → 8)

Once the dead ends were stripped away, four clean mechanisms reinforced each other:
1. **`K=3` fine-band splice** killed Band-2 exposure flashes and 8-frame vertical camera buzz.
2. **Two-pass `σ ≥ 0.80` → pure stock `σ ≤ 0.571`** killed low-sigma ghost boots and ghost bamboo stalks.
3. **Deterministic `euler` + damped RYS middle-block loop (`α = 0.20`)** dropped horizon jitter 3–4× below the source clip (`dy_hf 0.103–0.113 px` vs `0.171 px` source) and raised `bamboo` PSNR by `+0.7 dB` (`21.48 dB`) with zero training.
4. **Fixed-`σ` (`scale = 1.0`) + Identity-Locked (`[0, 2, 1]`) `SelfRefiningSamplerPlus`** added crisp anime linework, solid katana blades, and clean sparks without color drift or `σ = 0.973` camera flips — and worked **better with NO LoRA** than with the legacy `K=2` `run f` LoRA!

### Waves 8b–10: Purpose-Built `K=3` Training Showdown (`run_g` vs `run_h` vs `run_i` + `lateattn` Trims)
Auditing legacy `run f` explained why `NO LoRA` had beaten it inside `K=3 + SRP 1.0 + RYS 16-32`: `run f` was trained at `K=2`, hardcoded `hold = 1` on every chunk start, and saw only 720p live-action footage. We trained three dedicated 1,000-step `K=3` LoRAs (`864×480 × 124f`, 108 clips from 27 live-action + anime sources, sustained `hold = 4` plateaus averaging `5.46` chunk starts inside holds, `anchor_weight = 30`, `r = 16`) and benchmarked them head-to-head across `pier`, `bamboo`, `panrun`, and `rooftop`:

1. **`run_g` (`repeat` smears, full sigma):** Reached the tightest horizon lock of the entire project at step 1,000 (`pier dy_hf = 0.111 px / dy_mx = 0.23 px`, 3.3× calmer than source `0.75 px`), and cut `bamboo` background jitter 2–3× vs `run f` (`0.324–0.426` vs `0.955`), though by step 1,000 late-block weights made mid-clip stride slightly stiffer (`midSt 2.43`).
2. **`run_h` (bidirectional DIS optical-flow smooth slow-mo targets, full sigma):** Training on smooth slow-mo targets instead of repeated `[A,A,A,A]` staircases immediately produced the **smoothest checkpoint across all 4 scenes at step 400** (`pier midSt 1.48` — smoother than source `1.51`, lowest `f147pk 2.15×`, clean RYS `dy_hf 0.110 px`; `bamboo 1.004×` sharp & `held_dy_hf 0.348`; `panrun` lowest `σ=0.973` stutter `3.30`; `rooftop` lowest chunk jump `0.41`).
3. **`run_i` (DIS smooth-flow targets, HIGH-SIGMA ONLY `--min_timestep 550 --max_timestep 1000`, `σ ∈ [0.55, 1.00]`):** Since Pass 2 disables the LoRA below `σ = 0.571`, restricting 100% of training updates to `σ ∈ [0.55, 1.00]` concentrated the entire LoRA capacity into Pass 1:
   - Untrimmed `run_i` step 1,000 hit the sharpest `pier` (`2.323`), lowest `pier` chunk jump (`0.41`), and lowest `panrun` chunk jump (`1.12`).
   - **Auto-trimming late FFN (`blocks 35–49` MLP removed → `lateattn`, 170/200 modules) gave the best all-around LoRA (`run_i_lateattn`):** kept high-sigma `K=3` control while removing step-1,000 stiffness (`pier dy_hf 0.169 → 0.113 px`, `exSt 1.91 → 1.63`, `bamboo held_dy_hf 0.354`, `panrun stutter 6.11 → 4.38`, `rooftop` blazing sparks & `stutter 2.92`).

### Bonus Prototype Lesson (Wave 8b): Clean Boundary Anchors & Progressive Windows
Inspired by autoregressive rolling-window workflows (`denoise_mask = 0` on clean left/right anchors), we also probed locking untouched quiet frames outside the dilated burst to `denoise_mask = 0.0` at `σ = 0.973`. Visually it preserved **100% original golden-hour warmth, subject identity, and `1.08×` stride phase** even at `σ = 0.973` — proving clean anchors completely cure high-noise color/identity drift. Two implementation traps surfaced immediately for anyone building two-pass masked/rolling windows on H3:
1. Ending Pass 1 at `σ = 0.571` with `KSamplerX0Inpaint` pinning un-scaled clean anchors while running Pass 2 with `denoise_mask = None` + `DisableNoise` creates a `CONST.inverse_noise_scaling` jump right at the mask seam (`chunk = 33.46`). Both passes must share consistent mask scaling.
2. Wiring a full-clip `latent` into `SamplerSelfRefinePlus` caches the full-clip token count and throws a shape error on shorter rolling chunks — omit `latent` so `SamplerSelfRefinePlus` reads each chunk's `NestedTensor` shape dynamically.

All four winning `K=3` LoRAs, workflows, and comparison videos are published at [`MATLOWAI/MiniMax-H3-Variable-Clock`](https://huggingface.co/MATLOWAI/MiniMax-H3-Variable-Clock).
