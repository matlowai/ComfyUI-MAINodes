# Stage-2 DeRoPE Clock Guide — What Works Well & How to Use It

This guide covers the **experimental Stage-2 DeRoPE stack** shipped on this branch (`H3Stage2Clock` + ready-to-drop workflows in `examples/experimental/`). Every default here comes from 80+ controlled ablations across 6 test clips (live-action panning shots and fast anime sword/vault action).

If you want the full story of what broke, which hypotheses failed, and how we found these fixes, read [`docs/STAGE2_CLOCK_JOURNEY.md`](STAGE2_CLOCK_JOURNEY.md).

---

## 1. The Four Levers That Actually Work

### Lever 1 — Pop-Free `K=3` Fine-Band Splice (`keep_fine_bands = 3`)
MiniMax-H3's temporal RoPE spectrum has periods:
- Band 0: **3.8 frames**
- Band 1: **6.7 frames**
- Band 2: **11.9 frames** (1.43 turns inside one 17-frame VAE chunk)
- Band 3: **21.2 frames** (first band slower than a 17-frame chunk)

Keeping **3 fine bands** (`keep_fine_bands = 3`) leaves Bands 0–2 on the native stock grid while putting Band 3+ on the True Clock. That single change eliminates:
- Chunk-start white exposure flashes (`t % 5 == 0` singletons jumping 25–30 luma levels under `K=2`),
- Translucent multi-exposure ghosting on static backgrounds, and
- The 8-frame vertical camera bob that `K=2` excites and `hold = 4` aliases into an every-other-frame buzz.

### Lever 2 — Two-Pass Split (`σ ≥ 0.80` Clock → `σ ≤ 0.571` Pure Native Stock)
Leaving *any* compressed temporal RoPE active during the final low-sigma detail steps (`σ = 0.571, 0.333`) causes adjacent held frames to blend edges across time (blurry ghost boots, soft limbs).

Splitting the denoise cleanly at `handoff_sigma = 0.65` solves it with **zero extra steps**:
- **Pass 1 (`σ ≥ 0.80`):** `H3Stage2Clock` (`K=3` + optional RYS loop, with **no LoRA** or a `K=3` clock LoRA).
- **Pass 2 (`σ ≤ 0.571`, final 2 steps):** Pure native stock model + `euler` + `DisableNoise` — **no True Clock, no clock LoRA, no RYS loop**.

On Pika's 6-step schedule (`[1.0, 0.973, 0.923, 0.80, 0.571, 0.333, 0.0]`), `handoff_sigma = 0.65` automatically splits every common entry point:
- Enter at **`σ = 0.973`**: 3 Pass-1 steps (`0.973 → 0.923 → 0.80 → 0.571`) + 2 Pass-2 stock steps (`0.571 → 0.333 → 0.0`).
- Enter at **`σ = 0.923`**: 2 Pass-1 steps (`0.923 → 0.80 → 0.571`) + 2 Pass-2 stock steps.
- Enter at **`σ = 0.800`**: 1 Pass-1 step (`0.80 → 0.571`) + 2 Pass-2 stock steps.

### Lever 3 — Deterministic `euler` + Zero-Training Damped RYS Middle-Block Loop
Switching from stochastic `lcm` to deterministic **`euler`** removes re-noising jitter during the short Pass-1 window. Adding a zero-training **RYS ("Repeat Your Self") middle-block loop** during Pass 1 only — running a middle window of DiT blocks once more and blending with a damped residual `h = h_save + 0.20 * (h_loop - h_save)` — dramatically improves spatial/temporal lock without retraining:
- **`16-32` (`α = 0.20`):** Best general balance and **best when paired with `SelfRefiningSamplerPlus`** (tight velocity control, razor-sharp anime swords, 3–4× calmer horizons).
- **`20-36` (`α = 0.20`):** Best **without** `SelfRefiningSamplerPlus` on live-action walking/panning shots (preserves original warm palette and unlocks freer natural stride fluidity while keeping 3× calmer vertical stability than source).
- **Keep Pass 2 loop OFF:** Looping both passes showed no benefit over Pass-1-only.

### Lever 4 — Optional `ComfyUI-SelfRefiningSamplerPlus` at Fixed `σ` (`perturb_strength_scale = 1.0`)
If you install [`ComfyUI-SelfRefiningSamplerPlus`](https://github.com/Alex240z/ComfyUI-SelfRefiningSamplerPlus) (implements arXiv:2601.18577 Predict-and-Perturb self-refinement and natively supports H3's `NestedTensor` audio-video latents), wiring `SamplerSelfRefinePlus` into `H3Stage2Clock`'s `sampler` input gives a major jump in edge crispness and fast-action coherence (e.g. solid katana blades instead of smears, clean sparks, sharp tiles).

Two rules are critical when using `SelfRefiningSamplerPlus` on H3:
1. **Always set `perturb_strength_scale = 1.0`** (fixed-`σ` P&P, `uncertainty_metric = "l1_mean"`, `uncertainty_threshold = 0.20`, `max_substeps = 2`). Values `> 1.0` shift anime colors and can push dilated clips across the `σ > 0.92` speed-up cliff.
2. **Use the Identity-Locked curve when entering at `σ = 0.973` on character/anime shots:**
   - Standard curve (best on `σ = 0.973` live-action silhouettes or `σ = 0.80`):
     `[[0.0, 1.0], [0.5, 0.5], [1.0, 0.5]]` (`[2, 1, 1]` substeps on 3 Pass-1 steps)
   - **Identity-Locked curve** (skips P&P on `σ = 0.973` so 97.3% noise cannot re-roll face/gender/camera angle, then refines on `σ = 0.923 & 0.800`):
     `[[0.0, 0.0], [0.5, 1.0], [1.0, 0.5]]` (`[0, 2, 1]` substeps on 3 Pass-1 steps)

---

## 2. Quick-Reference Recipe Matrix

| Scenario | Entry `σ` | Clock & Loop (`H3Stage2Clock`) | Sampler | LoRA (Pass 1) | Why This Works |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Live-action high-denoise (max smoothness + sharpness)** | `0.973` | `K=3`, RYS `16-32`, `α=0.20`, `handoff=0.65` | `SelfRefine+` (`scale=1.0`, standard curve) + `euler` | **None** *(or `K=3` LoRA)* | Best overall temporal smoothness, calm horizon, zero ghost boots, no `K=2` LoRA drag. |
| **Live-action high-denoise (zero extra node packs / freer stride)** | `0.973` | `K=3`, RYS `20-36`, `α=0.20`, `handoff=0.65` | Plain `euler` | **None** *(or `K=3` LoRA)* | Exact original warm lighting, fluid walking stride, 3× calmer horizon than source, core nodes only. |
| **Anime / complex framing at high denoise (`σ = 0.973`)** | `0.973` | `K=3`, RYS `16-32`, `α=0.20`, `handoff=0.65` | `SelfRefine+` (`scale=1.0`, **Identity-Locked** `[0,2,1]` curve) + `euler` | **None** *(or `K=3` LoRA)* | Prevents `σ=0.973` camera/identity flips while sharpening swords, sparks, and flying debris and halving stutter. |
| **Fast-action anime at medium denoise (`σ = 0.80`)** | `0.800` | `K=3`, RYS `16-32`, `α=0.20`, `handoff=0.65` | `SelfRefine+` (`scale=1.0`, `1` Pass-1 step) + `euler` *(or plain `euler`)* | **None** *(or `K=3` LoRA)* | Solid sharp blades, zero background ghosting, exact source pose & palette. |
| **Maximum source identity & color lock** | `0.923` | `K=3`, RYS `16-32`, `α=0.20`, `handoff=0.65` | `SelfRefine+` (`scale=1.0`, 2 Pass-1 steps) + `euler` | **None** | Locks original face, silhouette, golden-hour warmth, and ~1.0× natural speed without touching `σ=0.973`. |

> **Note on LoRAs:** Everything in the table works **with no clock LoRA at all**. Legacy `run f` was trained at `K=2`, so inside `K=3 + SelfRefine+ + RYS 16-32`, dropping `run f` actually improved smoothness and background stability. Dedicated `K=3` sustained-hold LoRAs trained across live-action and anime clips can be dropped straight into Pass 1's optional LoRA slot (always keep Pass 2 LoRA-free).

---

## 3. Included Experimental Workflows

Both workflows live in `examples/experimental/` (each with a ComfyUI UI `.json` and headless `_api.json`):

1. **`examples/experimental/stage2_derope_k3_rys_twopass.json`**
   - **Dependencies:** Core ComfyUI + `ComfyUI-MAINodes` only (no third-party sampler required).
   - **Default setup:** `H3Stage2Clock` (`K=3`, RYS `20-36`, `α=0.20`, `handoff_sigma=0.65`) → `SamplerCustomAdvanced` Pass 1 → `SamplerCustomAdvanced` Pass 2 (pure stock `euler` + `DisableNoise`).
   - Change the `SplitSigmas` entry step to switch between `σ = 0.973` (`step = 1`), `σ = 0.923` (`step = 2`), and `σ = 0.800` (`step = 3`) — `H3Stage2Clock` splits Pass 1 and Pass 2 automatically.

2. **`examples/experimental/stage2_derope_k3_rys_selfrefine.json`**
   - **Dependencies:** Core ComfyUI + `ComfyUI-MAINodes` + [`ComfyUI-SelfRefiningSamplerPlus`](https://github.com/Alex240z/ComfyUI-SelfRefiningSamplerPlus).
   - **Default setup:** `SamplerSelfRefinePlus` (`perturb_strength_scale=1.0`, `l1_mean`, Identity-Locked curve `[[0.0, 0.0], [0.5, 1.0], [1.0, 0.5]]`) → `H3Stage2Clock` (`K=3`, RYS `16-32`, `α=0.20`, `handoff_sigma=0.65`) → two-pass `euler` finishing.

---

## 4. Hold-Map Tips for `K=3`

- **Keep `hold` uniform across `17k` chunk-start singletons (`S(1)`) and 4-frame tokens (`G4`):** Use standard `H3ManualHoldMap` / `H3JerkOracle` ramps (`1 → 2 → 3 → 4 → 3 → 2 → 1`). Do **not** force `hold = 1` on every `17k` singleton under `K=3` — that breaks the uniform `world_step / stock_step` ratio against `K=3`'s stock Bands 0–2 and creates a 5-frame periodic stutter.
- **If you notice faint microstutters specifically on `hold = 2` exit ramps:** H3's 4-frame causal VAE decoder has a periodic 4-frame velocity wave that aliases at Nyquist under `hold = 2` and cancels cleanly under `hold = 4`. Testing `ramp = False` (`hold = 4` uniform across the held span) halves exit microstutter, at the trade-off of a sharper single step at the `1 → 4` entry/exit seam.

---

## 5. Additional Fixes Included on This Branch

While building and testing `H3Stage2Clock`, three source-level bugs in `motion.py` were confirmed and fixed with unit tests:
1. **Same-length reference-video collision:** `_install_true_clock_patch` previously matched solely on token count (`len(spans) == n`), allowing a reference video with the same latent length as the target to inherit the target's clock. Reference blocks now stay strictly on the stock grid.
2. **Stale `_GUIDE_LAYOUTS` cache:** `_install_guide_layout_patch` now clears `_GUIDE_LAYOUTS[seq_len]` when a later layout of the same sequence length carries no guide condition rows.
3. **True Clock + DyRoPE patch-stacking crash:** Patch guards now walk the `_h3_prev` wrapper chain so running `H3TrueClock`, then `H3DyRoPE`, then `H3TrueClock` again in one ComfyUI session never double-wraps `rope_freqs`.
