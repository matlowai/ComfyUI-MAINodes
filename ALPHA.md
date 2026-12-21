# What is alpha here, and how alpha is it

This pack ships finished work and unfinished work in the same install. The
finished work is the Motion Lab de-rope pipeline and the contact sheet; it
has been measured, it has example graphs, and its dials have numbers behind
them in TUNING.md. Everything on this page is the other kind.

Alpha here means one or more of: it has run on one machine and no others,
the interesting half of it is not built, its interface will change, or it
is a real capability that simply has not been tested on enough material to
know where it stops working. Each entry below says which.

Nothing on this page changes existing behaviour or defaults. Alpha nodes
carry `(alpha)` in the name you see in the ComfyUI menu, and the subsystems
load behind a guarded loader, so a broken alpha module cannot take the rest
of the pack down with it.

If you find something wrong, an issue with the symptom and the graph is
worth more than a fix. Symptom-and-dial pairs belong in TUNING.md.

---

## Concept Lab

`concept_lab/`, and the nodes `MAI Concept Capture Arm / Flush` and
`MAI Concept Inject Delta`.

A research subsystem on the bet that a reusable concept does not have to
live in trained weights and can instead live in a measured functional
delta: measure what a piece of conditioning actually does to the model,
factor that into reusable components, compile them back through the model's
own conditioning channels.

**State: the interesting half is not built.** What exists is the data
layer (contracts, workspace, verbs, three surfaces over them) and an H3
capture tap that rides along on a render. What does not exist is anything
that turns a capture into a factor, or a factor into conditioning. Unbuilt
verbs raise and name the task that blocks them rather than returning an
empty result, because in a subsystem whose output is evidence a quiet
nothing is worse than a refusal.

Full status table, the layering rules, and a Contributing section naming
the four things most worth receiving: **`concept_lab/README.md`**. The
design decisions and their reasoning are in `concept_lab/DECISIONS.md`.

## Extension (long clips from short renders)

`h3_extend.py`: `H3 Extension Plan`, `H3 Tail Context`, `H3 Protect Prefix`,
`H3 Prefix Freeze Mask`, `H3 Trim`, `H3 Seam Normalize`; the shared types
in `capsule_types.py`; the graph `examples/motion_pipeline_extend_api.json`;
edge-protection dials on `H3 Jerk Oracle` (`protect_tail`) and
`H3 Window Plan` (`edge_protect`).

Short segments generated and de-roped one at a time, the last 39 frames
carried into the next segment, the overlap trimmed at assembly. Integer
time throughout: the 141/39 atom adds exactly 102 frames and 170 audio
ticks per segment. On a core with per-token masks (#15375) the handle is
WRITTEN INTO the next segment's own pass-1 latent under a time-varying
mask, with the audio handle on an audio-only `MiniMaxH3AddGuide`; on older
cores the whole handle rides the guide. The de-rope holds the prefix at 1
AND freezes it in pass 2; a non-final segment's last 17 frames are also
held at 1, because a gesture that runs into the cut has no "after" to slow
into and comes back fast otherwise. `H3 Seam Normalize` fits per-channel
linear-light gains on the hidden prefix (each VAE round trip darkens it
~2.4%) and applies them to the new material; its audio rms gain measured
NEGATIVE and defaults off.

**State: measured on two content sets, one machine, two segments.** The
masked path beats the image guide everywhere we measured: join jerk 0.86x
to 1.1x the clip's ordinary frame-to-frame motion vs 5x to 6.5x for the
guide, camera velocity continuous through the join instead of reversing,
handle within 2.2 to 3.3/255 of the carried tail, ~20% less wall (no
guide rows in every block). The closing-gesture fix measured 1.55x -> 1.06x.
Unmeasured: more than two segments (the drift curve), the 192/90 atom,
lower inject on continuation segments, dialogue across a join, and the
audio ambience bed, which still steps at the cut (a per-tick audio mask
is the planned fix). The API graph is the only form shipped so far.

## The timeline surface

Nodes: `H3 Drawn Plan`, `H3 Plan Settings`, `H3 Plan Estimate`,
`H3 Timeline Analyze`, `H3 Timeline Render`, `H3 Flight Recorder Start` and
`Stop`.

A plan document as the single source of truth: something proposes a plan,
a human edits it, a compiler turns it into a legal graph. The node surface
reaches parity with the compiler route, and the splice is proven on tensors.

**State: real but young.** The interface is expected to move, and the
editing experience around it is not built. If you are looking for the
production route, use the ordinary de-rope graphs.

## The audio init for dialogue

`H3 Audio Smear`, plus `audio_latent` / `audio_mode` on `H3 V2V Init` and
`audio_source` on `H3 Audio Recover`.

Fixes a real defect: a de-rope breaks speech, because the picture gets an
init and obeys it while the audio starts from zeros, so pass 2 writes a
fresh performance at natural rate and moves the mouth to that. Seeding the
audio rows with the baseline performance stretched onto the same dilated
clock makes pass 2 render a genuinely slowed take.
[Dialogue through a de-rope](docs/MOTION_LAB.md#dialogue-through-a-de-rope) has the adoption steps.

**State: it works, on material we have not varied enough.** The geometry
is solid: the smear/recover round trip is sample-exact in both directions
with envelope correlation 0.975, and the init costs nothing measurable in
picture quality. But it has been heard on a handful of clips, all
two-speaker sword-fight material at hold factors around 4 and dilations
between 2.4x and 2.7x. A single speaker, speech over music, non-anime
footage, and other hold factors are all unmeasured. If you try one of
those, that result is worth reporting whichever way it goes.

## The motion adapter (pilot)

A rank-16 LoRA trained on the de-rope task itself, applied to the de-rope
pass only. Documented with its measured settings and its known costs in
[The motion adapter (pilot)](docs/MOTION_LAB.md#the-motion-adapter-pilot), and released as an
intermediate option rather than a finished one. A more ambitious all-in-one
adapter is in progress and may not work.

## Manual mask paths

The `(alpha)`-tagged inputs on `H3 V2V Init` and `H3 Motion Composite`:
manual region masks, final-alpha masks, and the time-varying mask path.
These are exercised by the checklist in **`TESTING_ALPHA.md`**, which
covers the 2026-08-09 node batch and still wants human passes on the
interactive widget and the drag-in workflows.

---

## VRAM Lab

`H3 Streamed Blocks`, `H3 Memory Probe`, `H3 Free Cache`, `H3 Evict Text
Encoder` (`vram_lab.py`, 2026-08-18). Alpha because it has run on one
machine (RTX PRO 6000 Blackwell, 188 SMs) and its exactness is a kernel
property, not a code property: query chunking is bit-equal only while every
chunk keeps PyTorch's flash kernel off its split-KV path (measured boundary
`heads x ceil(L/64) >= 0.8 x 2 x SMs`; the node sizes chunks from the SM
count with a 2.6x margin and carries a `self_check` that compares stock and
streamed on the first block's real input). int8 and W4A8 checkpoints are
bit-equal by mechanism (row-wise activation scales, int32 accumulate);
NVFP4/FP8 would need one shared activation scale and are untested; bf16 is
numerically equivalent, not identical. `kv_block` is experimental and as
built does not lower memory (leave it at 0). The output head has an exact
mode (default) and a chunked-GEMM mode that changes the clip after 25 steps
by ~1e-6 per step of fp32 difference; that mode is labelled and off.

What was measured, one graph (294 f -> 702 f de-rope at 1376x768, ~217k
tokens): torch activations peak +11.9 GiB over the weight floor at any
card; a 16 GB card in a 32 GB machine renders it with ComfyUI's dynamic VRAM
and `--fast-disk` at 316 s/step; a 96 GB card resident is 311 s/step. RAM is
the small-machine ceiling in normal mode (CPU copies of the models without
`--fast-disk`, and CPU-side IMAGE intermediates); the text encoder costs
1 to 2.5 GiB of peak on a 16 GB card and about 3 s per new prompt, and
either eviction or the conditioning bank removes it. Untested: other GPUs,
Windows, ROCm, non-flash attention backends (cuDNN and mem-efficient are
chunk-invariant at every length here but 1.1 to 2x slower; no two backends
are bit-equal to each other).

The `kv_store` options (`kvi8r`, `kvi8s`) are the approximation tier of the
same node: half the K/V bytes (kvi8r measured +9.5 GiB forward peak against
the exact +11.9 at 217k tokens; kvi8s attends on int8/fp8 tensor cores
straight from the store, ~1.6x faster attention standalone), same-seed
renders are sibling takes, and only kvi8r's first cut has been in front of
eyes ("almost perfect" on the de-rope side by side, one clip, one viewer).
The node defaults to the exact store; the low-VRAM example graph turns kvi8r
on (operator's call for that graph); the table with the numbers and what is
still owed is in LOWVRAM.md. The int8_convrot video VAE now in the example graph is also an
approximation (60 dB PSNR against the fp16 decoder on the same latent).

**Current cores (issues #4 and #5, fixed 2026-11-06).** ComfyUI #15908 added
`sigma` / `sample_sigmas` / `shifts` to `FinalLayer.forward`, which broke every
Streamed Blocks render with `'Tensor' object has no attribute 'adaln_proj'` (#4);
ComfyUI #15375 made a modulation row a per-token tensor under any non-uniform
noise mask, which broke every masked render at step 0 (#5). Both are fixed:
the final-layer patch takes core's new arguments, and a PDD head bank
(more than one output head) falls back to core's own final layer. Rechecked
2026-11-06 on ComfyUI 0.43 (one machine, seeds fixed in the graphs): a Temporal
Insert render and an audio-ramp render through Streamed Blocks match stock
bit for bit, with `q_chunk` at or above the token count. The PDD fallback has
unit-level proof only (no core-form PDD checkpoint was available to render).

**Known issue ([#10](https://github.com/matlowai/ComfyUI-MAINodes/issues/10)):** on current cores `trim_forward` is skipped with a warning
(`installed _forward source hash ... != ...`): its copy of core's `_forward`
predates the core in use. The node falls back to core's `_forward`, so output
is unchanged; only that part of the VRAM saving is lost until the copy is
refreshed.


## Time burst (examples/experimental/time_burst_api.json)

Alpha because: one clip, one seed, one machine, and the effect is a defect
worn as a feature. The windowed insert with noise-born in-betweens and no
guide has no clock inside the window, so it rushes the span (about 2.7x the
source speed on the shipped clip) and invents flares. The graph is the exact
one that made `assets/time_burst_result.mp4` from `assets/time_burst_plate.mp4`,
so the first run is a reproduction, not an experiment. What is not built:
any control over how hard it rushes beyond the hold map and inject; a
second clip; a null pair. If you want the ordinary insert, start from the
motion pipeline graphs instead.

## Where to look next

| | |
|---|---|
| `concept_lab/README.md` | Concept Lab status, layering, contributing |
| `TESTING_ALPHA.md` | hands-on checklist for the manual mask and editor batch |
| `TUNING.md` | dials with measured numbers, for the finished pipeline |
| `ROADMAP.md` | where the unfinished parts are meant to go |

---

## Repair verb

`h3_repair.py`, nodes `H3 Repair Plan (alpha)` and `H3 Repair Splice (alpha)`.

Type a bad frame range; the plan snaps it outward to whole tokens, runs the
regeneration through the nearest shot cut, and the splice puts every
untouched pixel back bit-exact, printing its seam numbers. Validated on one
cell and one in-graph rerun (entry seam 0.26x the clip's median frame delta,
exit ON the source's own cut within 1.8%). Alpha because: one scene family
so far, and AUDIO IS STILL A WORK IN PROGRESS: the splice passes audio
through untouched, which is only right when the repair changed no performance.

## DyRoPE

`motion.py`, node `H3 DyRoPE (alpha)`.

An instrument that hands the de-rope's two clock geometries (true world time
vs the trained grid) to different transformer blocks or different denoise
steps. The dose map is measured and in TUNING.md: two settings keep the
world-time correction, everything below them loses it, everything above adds
shimmer. Alpha because: one scene measured deeply, everything else untested.

## Audio prefix freeze

`motion.py`, inputs `audio_prefix_ticks` and `audio_prefix_release_ticks` on
`H3 V2V Init`.

The audio twin of the video prefix freeze, with a half-cosine release.
Bench-tested on chained music (overlap correlation ~0.92 in the full
chain, 0.98 on the pass-1-only control; beat phase 0.0 ms). It carries local continuity (level, timbre, beat),
not a track's global phrase structure. Alpha because: the caveat list in
[Anchoring audio across a join](docs/MOTION_LAB.md#anchoring-audio-across-a-join-alpha) is load-bearing; read it before wiring.

## Drift Control

`h3_drift.py`, node `H3 Drift Control (alpha)`.

Schedule-matched noise on a carried video prefix so a chain's later joins
stop drifting. Second-join delta 0.680 to 0.860 with the first join
unchanged; replicated across two chains and new seeds; joins hold 0.85-0.89 through link 4 (the earlier chain sat in the 0.65 class at its second
join before the recipe; cross-chain comparison, not a paired arm). Refuses to stack with
any other dynamic denoise-mask patch; sigma-split samplers unsupported.

## Color Carry

`h3_color_carry.py`, nodes `H3 Delta Color Carry (alpha)` and
`H3 Scene Color Stats (alpha)`.

Cancels the VAE round-trip color bias on a carried prefix by adding only
E(corrected) minus E(original) to the latent, so the encode bias cancels and
the weak scene-one grade survives. Active path exercised on a real 4-link render 2026-08-24: it fires, corrects in the anchor direction, and stays sub-visible under its clamps on mildly-drifted content; on the deepest tested link it fires on both channels at or near its clamp. A strong-drift bench is still owed.

## Video Compare viewer (upgraded player)

`video_compare.py` + `web/video_compare.js`. The review player grew a
timeline, loop brackets, waveform, blips and a frame-exact export this
release. KNOWN ISSUES, alpha honesty: multi-video playback inside the
ComfyUI node surface does not hold sync reliably (browser video elements
each run their own clock; every correction strategy trades stutter for
offset), and the transport can wedge after scrubbing during playback -
re-queue or reload the page to recover. The standalone deck pages built
by `tools/compare_deck/` do not share these problems. Two more, both about
audio: in clock sync mode audio follows only the clock-owning side, so
locking audio to the other pane is silent until sync mode is flipped; and
the realtime export records audio from the locked side even when it is not
one of the two playing panes, so prefer the precise export. Planned fix,
next iteration: the node bakes each pair into ONE combined preview stream
and every view mode becomes a crop of it - one decoder, one clock, sync by
construction. Deferred with it: the player is duplicated (~330 lines)
between `web/video_compare.js` and the deck template, and a single-source
refactor is the next iteration's job (the deck's export bitrate selector
having been honored on only one of the two export paths was the first bite
of that divergence).

## Mid-denoise insert

`motion.py`, node `H3 MidInsert (alpha)`.

Inserts time-dilation tokens into a still-noisy latent at a handoff sigma
instead of between passes, with a measured variance top-up. Kept for
research honesty: at its one tested operating point (handoff sigma 0.53,
four dense steps) it breaks clip continuity in playback, and it is
documented as that negative rather than removed. Do not reach for it in
production; the two-pass insertion path is the shipped construction.

## VRAM lab instruments

`vram_lab.py`, node `H3 FakeQuant (alpha)`. `H3 Sol Attention` is in the
code but NOT registered this release.

Measurement instruments from the quantization review work: FakeQuant
fake-quantizes a chosen region of the model's activations so a precision
regime can be auditioned without real kernels; Sol Attention switches the
attention path for the same kind of audition. Instruments, not
accelerators: they exist to make honest comparison pages, and their
numbers only mean something next to a reference arm. FakeQuant ships;
Sol Attention stays unregistered until it gets the DyRoPE arm/disarm
pattern, because it rebinds attention process-globally with no restore
path.

## Dials

`dials/`, nodes `Dial Rack (alpha)`, `Make Dial (alpha)` and `Combine Dials (alpha)`; frontend `web/dial_rack.js`.

Prompt-pair steering ported from ComfyUI-Dials, plus a rack that stacks any number of dials with on/off, strength and
solo per row. The dial math is the released ComfyUI-Dials math (motion and villainy packs, measured there). New here:
the rack. CPU test `tests/test_dial_rack.py` proves rack = chain bit for bit and the off/zero/solo/all-off semantics on
ComfyUI's own ModelPatcher; the UI was driven headless (rows, solo, a wired Make Dial). Owed: a same-seed H3 render of
one rack vs the single-dial chain, and a human pass on the rack UI in both front ends. See `dials/README.md`.

## Attention measure (experimental)

`h3_measure.py`, node `H3 Attention Measure`. From the hold map a retime
used, it adds `strength * log(1 / duplication)` to the pre-softmax logit of
every target video key, so a temporal cell split into n near-identical
children stops collecting n times the softmax mass it represents.

Hypothesis under test, nothing measured yet: the uniform case is a no-op by
construction (`tests/test_attention_measure.py`), and whether the correction
changes a real render is exactly the open question.

## Core compatibility (H3 Core Compatibility, H3 Mask Conversion)

`h3_core_compat.py` and `h3_mask_conv.py`, nodes `H3 Core Compatibility
(alpha)` and `H3 Mask Conversion (alpha)`, both MODEL -> MODEL. Since ComfyUI
#15375 a masked H3 row is labelled at `m * sigma` inside the network, but the
velocity it returns is converted to x0 at the full sigma. Every fractional
mask value lands off target (endpoints 0 and 1 are unaffected). ComfyUI PR
#15988 fixes it in core (merged upstream 2026-09-09); on cores without it, these
nodes install the same correction as a keyed `DIFFUSION_MODEL` wrapper at the PR's
insertion point. On a current core `auto` reads `native` and installs nothing.

`H3 Core Compatibility` is the one to wire: `auto` installs the correction
only when `H3 Capability Probe` reads the running core as `compat_needed`, and
does nothing on a core that already carries #15988, on a core older than
#15375, or on any core whose `forward` cannot be attributed (a second scaling
would give mask^2 * v, worse than the bug). `H3 Streamed Blocks` calls the same
helper, so low-VRAM graphs need no rewiring, and applying both is safe.
`H3 Mask Conversion` is the instrument form: `off` / `on` / `scope`
(video, audio, both) for A/Bs on one warm process.

Measured 2026-09-04 on one machine: bit-exact against a core with #15988
applied, on tensors, on real weights, and on same-seed renders (identical
audio and video, with a mode-off control that differs in every frame).
Alpha because the capability probe reads core source, and a core that
rewrites `MiniMaxH3Model.forward` in a way the probe has not seen turns the
node off with a warning rather than guessing.

## Guide anchor (H3 Guide Anchor, pin / float)

`h3_guide_anchor.py`, node `H3 Guide Anchor (pin / float)`. Since ComfyUI
#15439 a guide's `frame_idx` is measured from the target's origin, so it names
the same frame whatever references are attached (`pin`). `float` restores the
older placement, where each reference slid every guide earlier by its own
span: still a useful look on a strong plate, and what a render from that era
must be reproduced against. No patch is installed; `float` shifts the index by
exactly the reference span. The node asks `H3 Capability Probe` which
placement the running core uses and refuses on a core it cannot classify,
because a wrong guess silently moves every guide the wrong way.

CPU tests only (`tests/test_h3_guide_anchor.py`); no render has used it yet.

## Per-kind conditioning strength (H3 Cond Strength)

`h3_cond_strength.py`, node `H3 Cond Strength (per kind)`. Core noises every
visual condition row with one strength and every audio row with another, so
"hold the opening frame exactly, treat the plate loosely" was not expressible.
This node sets a strength per kind (guide video, guide audio, reference image,
reference video, reference audio) and per source. It calls core's own row
builder once per latent, so a uniform setting is bit-identical to stock
(`torch.equal` on both streams at 1.0 / 0.999 / 0.8 / 0.25 / 0.0). A row
count that does not add up is refused rather than given the wrong strength.

Limit: core labels a stream's guide and reference rows with one timestep, so
when kinds get different strengths the label matches only one of them
(`label_follows` says which). The mismatch is bounded by the gap between the
strengths and shrinks late in sampling. `tools/label_ab/` is the experiment
meant to decide whether it matters; it has not been run.

CPU tests only (`tests/test_h3_cond_strength.py`); no render has used it yet.

---

## Experimental `feat/h3-e8-e2m1-loader` Suites (Experimental / Not Fully Tested)

> ⚠️ **EXPERIMENTAL / NOT FULLY TESTED.** The six suites below live on the experimental `feat/h3-e8-e2m1-loader` branch. Each ships with zero-GPU real-contract CPU tests and Web UI + API workflows, but broad multi-GPU, Windows, ROCm, and diverse production render coverage has **not** been completed.

### 1. `E8 ∩ E2M1` & `Alpha v0.3 / v0.4-Surgical` Crystal Loaders + Multi-LoRA Pack (experimental / not fully tested)

`nodes_e8_e2m1_loader.py`, `nodes_h3_crystal_lora.py`: `MAINodes_H3E8E2M1Loader` (`6.25 GB` `E8 ∩ E2M1 18b`), `MAINodes_H3AlphaV03Loader` (`8.25 GB` `Alpha v0.3` / `9.14 GB` `Alpha v0.4-Surgical` with zero-copy `blocks.0` INT8 detection alias + automatic dynamic `Aud=W4A8` slice hook), `MAINodes_H3CrystalLoRAStack`, `MAINodes_H3ApplyLoRAStack`, `MAINodes_H3BakeLoRAPack`, and `MAINodes_H3LoadLoRAPack`.

- **Tested:** Pure-CPU unit & contract tests (`tests/test_e8_e2m1_comfy_node.py`, `tests/test_h3_alpha_v03_lora_pack.py`), `E2M1` bit-exact parity audit, `blocks.0` INT8 alias detection, and single-machine Blackwell (`SM120`) Linux trials.
- **Untested:** Multi-GPU, Windows, ROCm, non-Blackwell GPU speed sweeps, and long-clip `--lowvram` chains. On `48–96 GB` cards, Stock-Core `INT8 ConvRot` (`20.97 GB`) + `comfy_kitchen_int8` / `comfy_kitchen_spark` remains the reference baseline.
- **Guide & Workflows:** [`docs/H3_E8_E2M1_LOADER.md`](docs/H3_E8_E2M1_LOADER.md) · Web UI: [`examples/experimental/h3_e8_e2m1_alpha_loader.json`](examples/experimental/h3_e8_e2m1_alpha_loader.json) · API: [`examples/experimental/h3_e8_e2m1_alpha_loader_api.json`](examples/experimental/h3_e8_e2m1_alpha_loader_api.json).

### 2. H3 Brick Dials, Attention Couplers & Audio-Reactive 3D Masks (experimental / not fully tested)

`brick_dials_nodes.py`, `brick_dials_audio_reactive.py`: `MAINodes_H3BrickDial`, `MAINodes_H3AttentionCoupler`, and `MAINodes_H3AudioReactiveDialMask`. Single-owner pre-`out_proj` tiled online LSE (`Q=512 / K=1024`) text-brick steering with 2D/3D SAM2/SAM3 causal `(1,4,4,4,4)` `MASK` auto-adaptation, pure NumPy/PyTorch FFT audio envelopes, and fail-closed `sol_attn` / `spark_attn` boundary guards.

- **Tested:** Zero-GPU real-contract CPU fixtures (`tests/test_h3_cpu_real_contract_pipeline.py`), tiled LSE equivalence, causal `(1,4,4,4,4)` mask adaptation, and fail-closed sparse-backend checks.
- **Untested:** Broad GPU visual/audio A/B benchmarks across diverse music tracks, live SAM2/SAM3 mask chains, and stacked `Beat` + `Pair` + `Viscosity` couplers.
- **Guide & Workflows:** [`docs/H3_BRICK_DIALS.md`](docs/H3_BRICK_DIALS.md) · Web UI: [`examples/experimental/h3_brick_dials_audio_reactive_mask.json`](examples/experimental/h3_brick_dials_audio_reactive_mask.json) · API: [`examples/experimental/h3_brick_dials_audio_reactive_mask_api.json`](examples/experimental/h3_brick_dials_audio_reactive_mask_api.json).

### 3. Same-Seed Diff-Branch Cache (`Diff-TeaCache` + Prefix-Fork + 3D Active-Mask Lock) (experimental / not fully tested)

`h3_diff_branch_alpha.py`: `MAINodes_H3DiffBranchCache` (`H3 Same-Seed Diff-Branch Cache (Alpha)`). Records `v_base[(branch, step)]` (`offload_to_cpu=True`) + optional `fork_step` prefix snapshot, and replays same-seed diff branches via strided `Diff-TeaCache` (`stride=2`, `warmup_steps=4`, `tail_steps=2`) with exact `0.0`-drift 3D `active_mask` outside-locking over native `NestedTensor` and packed-3D `latent_shapes` AV latents.

- **Tested:** Zero-GPU real-contract CPU suites (`tests/test_h3_diff_branch_alpha.py`, `tests/test_h3_cpu_real_contract_pipeline.py`) covering bypass identity, CFG `[1, 0]` striding, `NestedTensor`, packed-3D `latent_shapes`, and exact outside-mask lock.
- **Untested:** Multi-clip GPU quality sweeps across `stride=2..4`, `delta_ema < 1.0`, higher-order multi-call samplers, and long `192f+` `--lowvram` renders.
- **Guide & Workflows:** [`docs/H3_DIFF_BRANCH_CACHE.md`](docs/H3_DIFF_BRANCH_CACHE.md) · Web UI: [`examples/experimental/h3_diff_branch_same_seed_cache.json`](examples/experimental/h3_diff_branch_same_seed_cache.json) · API: [`examples/experimental/h3_diff_branch_same_seed_cache_api.json`](examples/experimental/h3_diff_branch_same_seed_cache_api.json).

### 4. True-24fps Speed Multiplier (`0.5x` Slow / `1.0x` Normal / `2.0x+` Fast) (experimental / not fully tested)

`h3_true_clock_speed.py`: `MAINodes_H3SpeedRetimePrewarp` and `MAINodes_H3SpeedDeRoPEPatch`. Single numeric `speed_multiplier` (`0.25–4.0`, step `0.5` or type any value), bidirectional occlusion-aware DIS pixel-flow pre-warp with PyTorch linear fallback, legal `17*k + 5` grid, `G2` / `G3` / `D2` auto-tuning, and exact `1.0x` identity bypass.

- **Tested:** Zero-GPU CPU contract tests (`tests/test_h3_speed_multiplier.py`) and single-machine Linux GPU trials (`0.5x G2` `73f -> 158f`, `1.0x`, `2.0x D2` `73f -> 39f`).
- **Untested:** Spoken dialogue lip-sync under `0.5x` / `2.0x`, extreme `0.25x` / `4.0x` ratios on long clips, anime/cel-shaded footage, Windows/ROCm, and non-Euler samplers.
- **Guide & Workflows:** [`docs/H3_SPEED_MULTIPLIER.md`](docs/H3_SPEED_MULTIPLIER.md) · Web UI: [`examples/experimental/h3_speed_multiplier_slow_normal_fast.json`](examples/experimental/h3_speed_multiplier_slow_normal_fast.json) · API: [`examples/experimental/h3_speed_multiplier_slow_normal_fast_api.json`](examples/experimental/h3_speed_multiplier_slow_normal_fast_api.json).

### 5. KVDeck `PRO-KV E8P` Room-Brick Codec & Arc 3 World-Memory Bridge (experimental / not fully tested)

`h3_prokv_e8p_brick.py`, `nodes_h3_world_memory_bridge.py`, `kvdeck_text_bricks.py`: `H3ProKvE8pBrickCodec` (`brick_compression="prokv_e8p"` on `MAINodes_H3DynamicRoomBrick`, `38 B/row` @ `D=128` + `A3_folded` scoring), `MAINodes_PlatoReadR512Projector`, `MAINodes_PlatoKeyVLV4Bridge`, `MAINodes_Step4HolonomyGate`, and `MAINodes_SnapWorldMemoryRecord` (native `BF16` only; requires `geiru_context_suite >= 1.1.49` for `H3ClownKeyframe` keystone pairing).

- **Tested:** Zero-GPU real-contract CPU suites (`tests/test_h3_prokv_e8p_brick.py`, `tests/test_h3_world_memory_bridge.py`, `tests/test_h3_cpu_real_contract_pipeline.py`) and targeted single-machine Blackwell (`SM120`) trials.
- **Untested:** Wide multi-shot production campaigns, non-Blackwell GPU latency sweeps, Windows/ROCm, and long-horizon `>3` room returns.
- **Guide & Workflows:** [`docs/KVDECK_TEXT_BRICKS.md`](docs/KVDECK_TEXT_BRICKS.md) · Web UI: [`examples/experimental/h3_world_memory_prokv_retake.json`](examples/experimental/h3_world_memory_prokv_retake.json) · API: [`examples/experimental/h3_world_memory_prokv_retake_api.json`](examples/experimental/h3_world_memory_prokv_retake_api.json).

### 6. Lockstep 1-Block Sparse-ROI Multi-Variation Batch (`1 Base + 1..4 Variations`) (experimental / live Blackwell verified)

`h3_lockstep_variation_batch.py`: `MAINodes_H3VariationPromptStack` (`H3 Variation Prompt Stack (1-4)`) and `MAINodes_H3LockstepVariationBatchSampler` (`H3 Lockstep Sparse-ROI Variation Batch Sampler`). Combines Phase-1 prefix-fork (`fork_step=6`), Phase-2 Active-Token FFN Packing (`T246`), Phase-3 1-block transient `(K_bg, V_bg)` Sparse-ROI Attention (`T322`/`T327`, `max_live_kv_blocks=1`, `0.0` cross-variation bleed), and Design B 1-block `Λ16` `w_i8` weight reuse (`T329`) with exact `0.0` outside-ROI background and `32 kHz` stereo audio lock.

- **Tested:** Zero-GPU real-contract CPU suite (`tests/test_h3_lockstep_variation_batch.py`) and live warm-vs-warm Blackwell (`SM120`) Linux `Batch-1` (`29.81 s / 9.94 GiB` after discarded `32.95 s` warmup), `Batch-2` (`37.59 s [1.59×] / 10.84 GiB`, `SSIM 0.9997`), and `Batch-4` (`54.14 s vs 119.22 s [2.20×] / 11.84 GiB`, `+8.27 s/var`, `R-BENCH-001 ratio 0.942 >= 0.70 PASS`, `outside_roi_ssim 0.9991–0.9993`, `selectivity 47.7–57.4×`, `outside_bg_max_abs_err=0.0`, `audio_max_abs_err=0.0`, `0` frozen frames, `0` audio clips) Penguin Story runs on `Alpha v0.5b` (`minimax_h3_alpha_v05b_clean_audio.safetensors`).
- **Untested:** Multi-GPU, Windows, ROCm, non-Blackwell GPU speed sweeps, `use_spark_kv_compress=True` visual quality sweeps, `step_stride >= 2` visual sweeps, and `cfg > 1.0` with negative conditioning on live GPU renders.
- **Guide & Workflows:** [`docs/H3_LOCKSTEP_VARIATION_BATCH.md`](docs/H3_LOCKSTEP_VARIATION_BATCH.md) · Web UI: [`examples/h3_penguin_story_fast_variations_batch.json`](examples/h3_penguin_story_fast_variations_batch.json) · API: [`examples/h3_penguin_story_fast_variations_batch_api.json`](examples/h3_penguin_story_fast_variations_batch_api.json).
