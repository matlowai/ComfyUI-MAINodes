# MiniMax-H3 Acceleration, Feature Caching & Test-Time Compute — Lessons Learned

**Date:** 2026-12-15  
**Scope:** `ComfyUI-MAINodes` (`h3_accel.py`, `h3_fast_antispaghetti.py`, `examples/motion_pipeline_optimized_accel_api.json`, `examples/h3_accel_presets_playground*.json`)  
**Evidence Base:** 37 paired native `1280×704` (`124f` / `107f` / `73f`) runs executed 100% through real ComfyUI (`POST /prompt`) on RTX PRO 6000 Blackwell, scoring both Video (`PSNR`, Laplacian sharpness `Lap`) and Stereo Audio (`SI-SNR`, Pearson `r`) + visual contact-strip inspection.

---

## Part 1 — Mechanistic Lessons Learned (Why They Happened & When to Check Them Next)

### 1. Per-Row INT8 Activation Caching Crushes H3 Audio (`-15.67 dB`) → Use Group-64 INT8 + BF16 Scales (`+15.48 dB` Recovery)
- **Measured (Swordswoman `1280×704 × 124f`, `25st res_multistep`, identical `11/25` anchors):**
  - BF16 GPU cache: `PSNR 21.25 dB` | `Aud SI-SNR +0.10 dB` (`r = 0.711`)
  - Per-row INT8 (`1` scale across all `3072` channels): `PSNR 17.47 dB` (`-3.78 dB`) | `Aud SI-SNR -15.57 dB` (`-15.67 dB`, `r = 0.164`) + visible stone-floor grain & beam halos
  - **Group-64 INT8 + BF16 scales (`48` groups × `64` ch, `1.94×` smaller):** **`PSNR 21.28 dB` (`+3.81 dB`)** | **`Aud SI-SNR -0.09 dB` (`+15.48 dB`, `r = 0.703`)** — visually & audibly indistinguishable from BF16
  - Also confirmed on Ref2VA Train (`107f`): per-row INT8 dropped audio `-18.62 dB` (`+11.26 dB, r=0.965` in BF16 → `-7.36 dB, r=0.394` in per-row INT8).
- **Why:** MiniMax-H3 DiT hidden states contain heavy-tailed outlier channels (the exact same activation physics that requires ConvRot/SmoothQuant for weight/activation quantization). A single `amax / 127` scale across `3072` channels lets one outlier channel push normal channels — especially lower-amplitude audio token features — down to `0`. Using `bfloat16` group scales (`group_size=64`) preserves FP32 exponent range (zero FP16 subnormal underflow) while retaining `1.94×` memory compression.
- **When to check next time:** **Any time** you quantize or compress intermediate transformer activations, feature caches, KV caches, or residual histories on H3 or any modern DiT — never use a single per-row scale across `hidden_size` without checking channel outlier kurtosis and audio SI-SNR first.

### 2. Multi-Shift Audio/Video Streams (`shift=12` vs `shift=3`) Must Fit Independent TTC Weights
- **Measured (Swordswoman `1280×704 × 124f`, identical `11/25` anchors, 0 extra VRAM):**
  - Global TTC (`video + audio` pooled): `PSNR 21.45 dB` | `Lap 4.90` | `Aud SI-SNR -3.58 dB` (`r = 0.552`)
  - **Per-Stream Video/Audio TTC:** `PSNR 21.64 dB` (`+0.19 dB`) | `Lap 4.92` | **`Aud SI-SNR -2.15 dB` (`+1.43 dB`, `r = 0.615`)**
- **Why:** H3 denoises video on `shift=12` (most energy early/mid) and audio on `shift=3` (most fine energy late/tail), AND video tokens outnumber audio tokens ~`15:1`. A single global TTC ridge system fits video at the expense of audio.
- **When to check next time:** **Any joint Audio-Video or multi-shift model** (MiniMax-H3, LTX-2.5 AV, etc.) whenever fitting calibration weights, CFG schedules, step allocations, or loss probes — always decouple video and audio parameters and metrics.

### 3. Hermite (`O=2, scale=0.5`) Outperforms Taylor (`O=1`) at Identical Compute
- **Measured (Swordswoman `1280×704 × 124f`, identical `11/25` anchors):**
  - Taylor `O=1`: `21.45 dB` | `Aud -3.58 dB`
  - **Hermite `O=2` (`scale=0.5`):** **`22.12 dB` (`+0.67 dB`)** — visibly cleaner mid-cartwheel silhouette and less floor speckle
  - **Hermite `O=2` + Per-Stream TTC combined:** **`22.10 dB` (`+0.65 dB`)**, `Lap 4.86` (matches dense `4.85`), **`Aud -2.45 dB` (`+1.13 dB`, `r = 0.602`)**
  - On Storm Lighthouse (`20st`): **`29.19 dB`**, `Lap 4.21` (sharper than dense `3.82`), `Aud +3.39 dB` (`r = 0.828`).
- **Why:** Damped Hermite polynomials track curved DiT residual trajectories with less overshoot than linear Taylor extrapolation.
- **When to check next time:** Any feature forecaster, velocity extrapolator, or multi-step predictor-corrector cache.

### 4. Tighter Anchor Gaps (`N=3`) + Forced Final Step Crush Audio Drift at Zero Extra Anchors
- **Measured (Swordswoman `25st`, exact same `11/25` anchor budget):**
  - `FE=8, N=5` (`[0..7, 12, 17, 22]`, unanchored steps 23–24): `151.7s` | `PSNR 21.45 dB` | `Aud -3.58 dB` (`r = 0.552`)
  - **`auto_balanced_v2` (`FE=4, N=3` + step 24: `[0..3, 6, 9, 12, 15, 18, 21, 24]`):** **`145.7s` (`2.23×`)** | `PSNR 21.25 dB` | **`Aud +0.10 dB` (`+3.68 dB`, `r = 0.711`)**
  - On Storm Lighthouse (`20st`, `9/20` anchors + Safe Spark): **`97.7s` (`2.51×`)** | **`Aud +8.20 dB` (`r = 0.932`)**!
- **Why:** Spending 8 of 11 anchors on warmup leaves giant 4-step skip gaps and leaves the final `shift=3` audio denoising steps unanchored. Capping skip runs to ≤2 steps and anchoring the final step keeps audio locked onto the dense trajectory for free.
- **Important Caveat Caught in the Mecha 2-Stage `res_multistep` Bakeoff (`2026-12-15`):** On `25`-step `res_multistep` anime (`Mecha vs Thunder-Kaiju`, `73f`), `WARMUP_SHARE = 0.15` (`FE=4`) preserved stellar Stage-1 audio (`+6.71` to `+7.35 dB`, `r = 0.908–0.919`), **but caching as early as step 4 softened crisp anime lineart** (`Lap 4.72 → 3.51–3.78`, `BurstLap 4.28 → 3.10–3.45`), whereas `FE=8` (`paper_hermite_v2`) held full lineart sharpness (`Lap 4.86` vs dense `4.85` on Swordswoman). **Rule of thumb:** keep `FE=2` strictly for `< 16`-step Turbos, and use **`FE=6–8` (`~25–30%` warmup) + tight `N=3` + anchored final step** on `20–25`-step base/DeRoPE anime runs!
- **When to check next time:** Whenever budgeting compute across steps — verify *both* early lineart formation (`FE=6–8` on base `res_multistep`) *and* the late `shift=3` audio tail (`N=3` + final step anchored).

### 5. Short-Run Turbo Guard (`< 20` Steps: Max 1 Cached Step in a Row + Forced Final Anchor)
- **Measured (8-Step LightX2V Turbo Swordswoman `1280×704 × 124f`):**
  - Turbo 8-step Dense: `117.2s` | `Lap 5.32`
  - **Turbo 8-step + Short-Run LiteCa (`FF.F.F.F`, `5/8` full):** `84.1s` (`3.86×` vs 25st dense) | `Lap 5.56` | `Aud -0.34 dB` (`r = 0.693`), zero ghosting
  - **Turbo 8-step + Safe Spark (`39-42, 49` dense) + `FF.F.F.F` LiteCa:** **`67.6s` (`4.80×` vs 25st dense!)** | **`Lap 5.61`** | **`Aud +0.19 dB` (`r = 0.715`)**
- **Why:** Each step of a 6–12 step distilled Turbo spans a massive sigma jump; skipping 2+ consecutive steps or skipping the last step produces residual noise and double-edge ghosting. Clamping `max_order <= 1` under 16 steps keeps warmup at `2` steps (`FF.F.F.F`).
- **When to check next time:** Caching, skipping, or perturbing *any* few-step distilled/Turbo LoRA or checkpoint.

### 6. Protect Sensitive Boundary Blocks (`39–42, 49` Dense; `0–1, 37–43, 49` Careful) + Pin All Conditioning Queries in Spark-Attn
- **Measured:**
  - Swordswoman `25st` Spark + LiteCa: all-50-sparse v1 (`112.7s`, `17.84 dB`) → **`39–42, 49` dense + `20%` warmup + all-cond pin v2 (`111.4s`, `2.91×`, `19.62 dB` [`+1.78 dB`], `Aud -1.51 dB`, `r = 0.644`)**
  - Storm Lighthouse `20st`: `balanced` (`39–42, 49` dense: `97.7s`, `23.84 dB`, `Aud r=0.932`) vs **`careful` (`0–1, 37–43, 49` dense: `111.2s`, `25.36 dB` [`+1.52 dB`], `Lap 4.08`)**.
- **Why:** Block `49` feeds `FinalLayer` directly — where LiteCa fits its TTC JVP. Sparsifying Block `49` in INT8 bakes sparse/quantization error into LiteCa's anchor calibration and extrapolates that error across cached steps. Pinning *all* conditioning rows (`text + cond + ref_img + audio`) as both exact keys and dense queries prevents prompt/reference drift.
- **When to check next time:** Stacking *any* sparse/quantized attention with caching, LoRAs, or guidance hooks — always protect boundary blocks (`0–1`, `39–42`, `49`) first.

### 7. What Didn't Work on H3 (Avoid Re-Testing Without New Theory)
- **`FP32` feature cache banks:** `-0.03 dB`, `+16.5s`, `2×` VRAM — zero win on BF16 H3.
- **`AutoMonoRank` (monotone nested prefix rank reduction):** Collapsed rank `3 → 1 → 0` by step 22, hurting both video (`-0.09 dB`) and audio (`-0.12 dB`).
- **`DiCache` (`delta_minus` block-0 probe):** Skipped an 8-step gap `12 → 20` on `shift=12` and degraded audio (`-3.80 dB`). *(By contrast, `CGTaylor` block-0 Taylor error auto-picked a dense-tail schedule hitting `22.83 dB` Vid / `+4.89 dB` Aud `r = 0.869` at `15/25` anchors.)*

### 8. ComfyUI Production Engineering Traps (Always Audit!)
1. **Never trust standalone Python inference for MiniMax-H3:** Real ComfyUI runs `comfy_aimdo` (`malloc_graph`) and `DynamicVRAM` block prefetching. Always wrap conditional/persistent allocations inside block patches with `comfy.model_prefetch.pause_malloc_graph()` (caught & fixed a real crash in `H3MiniJerkGuide`), and prefetch `blocks[0]` via `make_prefetch_queue` in dynamic probes.
2. **Hook `blk.attn.out_proj`, not `blk.attn`:** External `args["attention"]` block patches (e.g. `sol_attn_chunked` / WAS `H3 Sparse Attention`) bypass `blk.attn.forward()` completely and invoke `attn.out_proj(out)` directly.
3. **Snap FP32 `shift=12` sigma knots:** `timestep / 1000.0` float32 drift can push integer step `12.0 → 11.9999 → floor=11`, silently skipping an anchor step. Snap within `1e-4` of grid knots.
4. **Verify exact prompt/seed/workflow parity before interpreting PSNR:** Always archive exact `workflows_submitted/*.json` alongside rendered MP4s and confirm prompt equality when reusing cached dense baselines.

---

## Part 2 — Inverting These Discoveries: Throwing *More* Compute at Model Quality

Every mechanism above was built to *skip* compute — but each one reveals a **high-leverage lever to spend `+15%` to `+100%` MORE test-time compute** to push MiniMax-H3 quality **beyond stock 25–50 step dense sampling**, completely training-free inside ComfyUI:

| # | Idea ("More Compute → Higher Quality") | Mechanism & Why It Should Beat Stock Dense | Rough Compute Cost |
|---|---|---|---|
| **1** | **Sensitive-Block (`39–49`) Refinement Loop** | We proved Blocks `39–42, 49` control fine spatial anatomy & `FinalLayer` sharpness. Looping ONLY Blocks `39–49` (`11/50` blocks = `22%` of a forward) 1–2 damped times during mid-to-late detail steps (`sigma 0.65 → 0.15`) gives effective `61–72`-block depth specifically for faces, hands, and moving limbs without warping global layout. | `+15–30%` wall time |
| **2** | **CGTaylor Curvature-Triggered Sub-Stepping / Heun Corrector** | Invert `CGTaylor`: instead of skipping when Block-0 Taylor error is low, **trigger 2nd-order Heun / micro-substeps / mild EDM churn** ONLY on the 4–6 high-curvature bifurcation steps where Block-0 drift spikes (where 180° flips & spaghetti limbs form!). | `+25–50%` wall time |
| **3** | **Decoupled Audio-Tail Polishing (`shift=3` Sub-Stepping)** | Video (`shift=12`) converges early while audio (`shift=3`) finishes in the last 15–20% of steps. Freeze/cache video residuals via LiteCa on the final steps while giving audio `6–10` extra fine denoising steps (or dense audio-tail sigma knots) for studio-clean transients. | `+15–30%` wall time |
| **4** | **Step-5 Early-Bifurcation Best-of-N Scout (Zero-Human Selection)** | Global motion coherence & 180° cartwheel flips lock in by Steps `4–6`. Run `N = 4` candidate seeds/perturbations ONLY through Step 5 (cheap scout via Safe Spark / Turbo), decode quick `x0` previews, auto-rank by optical-flow smoothness & jerk energy, and finish **only the cleanest winner** at full BF16 dense quality. | `+60–80%` wall time (`4×` effective hit-rate!) |
| **5** | **Motion-Gated High-Jerk Foreground Guidance (Inverted Spark)** | Combine `H3AutoBurstInpaintMask`'s per-token motion/jerk mask with localized CFG/PAG sharpening: spend an extra guidance pass on mid-steps (`6..18`) applied **strictly to the top-20% moving foreground tokens** (limbs, weapons, faces) while leaving static backgrounds untouched so skies/textures never fry or over-saturate. | `+30–60%` wall time |
| **6** | **Dense + Hermite/TTC Trajectory Velocity Stabilization** | Even at **100% full dense steps**, maintain the LiteCa `Hermite O=2 + Per-Stream TTC` history and blend `α = 0.05–0.15` of the AdaLN-gate-extrapolated velocity (or use it as a 2nd-order Adams-Bashforth predictor-corrector) to damp single-step solver micro-jitter and flicker. | `+5–10%` wall time (nearly free!) |
