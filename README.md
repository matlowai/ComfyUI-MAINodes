# ComfyUI-MAINodes

Custom nodes for MiniMax H3 video. Three parts:

- **Motion Lab** fixes fast-motion smear (backflips, sword arcs, whip-fast
  turns) at inference time by re-rendering the clip as a slowed-down copy of
  itself and dropping the held frames afterward. No extra model, no training.
- **Dials** (alpha) are training-free steering sliders: make one from two
  prompts or two groups of pictures, stack them in a Dial Rack, and change
  them over the clip. Also runs on MOSS-Image, and with limits on Krea 2.
- **Contact-Sheet diffusion** makes five views of one subject from one
  reference image.

Around them: a video compare player, low-VRAM nodes for 16 to 24 GB cards,
and research nodes marked `(alpha)`.

> **In California, or sharing AI video there? Save with MAI Video Out / MAI Image Out.** California's AI Transparency Act wants AI-made media to
> carry a hidden label: who provides the system, which model, when, a unique ID, and that AI made or altered it. More of it starts on
> **January 1, 2027**, for sites that offer models and for large platforms. These two nodes write that label into your file and sign it (C2PA), on by default and on your own
> computer, and our example workflows use them. Use them in place of Save Video and Save Image, and MAI Audio Out in place of Save Audio. MAINodes is one part of the system, so it records the parts it can see (model files and
> where they were published); if you run it for other people, fill in `provider` yourself. The label does not make a service compliant on its own. **[Who it applies to, how to use it, and its limits](docs/CALIFORNIA_AI_DISCLOSURE.md)**

![baseline vs inject 0.70 vs inject 0.50](assets/kitsune_threeway.gif)

The baseline (left) smears the aerial spin; the two de-roped versions keep
it clean with the same choreography. Default settings, no per-clip tuning.
More demos: [Motion Lab page](https://matlowai.github.io/ComfyUI-MAINodes/),
[Dials page](https://matlowai.github.io/ComfyUI-Dials/).

Like it? A star helps. Want to feed the GPU? [Sponsor the experiments](#support-mainodes).

## Start here

| you want to | start from | read |
|---|---|---|
| **generate 4 pixel-locked variations in one pass (`11.84 GiB` VRAM)** | [`examples/h3_penguin_story_fast_variations_batch.json`](examples/h3_penguin_story_fast_variations_batch.json) ([API](examples/h3_penguin_story_fast_variations_batch_api.json)) | [`docs/H3_LOCKSTEP_VARIATION_BATCH.md`](docs/H3_LOCKSTEP_VARIATION_BATCH.md) · [2×2 Demo Page](https://matlowai.github.io/ComfyUI-MAINodes/lockstep-batch.html) |
| **make an H3 video (recommended start):** Pika H3 Flex + de-rope; steer look, mood or motion with Dials sliders | [`examples/dials/dials_simple_pika_derope.json`](examples/dials/dials_simple_pika_derope.json) | [`dials/README.md`](dials/README.md#simple-start) |
| fix smeared fast motion (Motion Lab graphs) | [`examples/motion_pipeline_ref2va_audioinit.json`](examples/motion_pipeline_ref2va_audioinit.json) | [Motion Lab](docs/MOTION_LAB.md), [`TUNING.md`](TUNING.md) |
| five views of one subject | [`examples/contact_sheet.json`](examples/contact_sheet.json) | [below](#contact-sheet-diffusion) |
| upscale a video 2x or 4x (RelayVSR) | [`examples/relayvsr/workflow_comfyui_native_video.json`](examples/relayvsr/workflow_comfyui_native_video.json) | [`relayvsr/README.md`](relayvsr/README.md) |
| run on a 16 to 24 GB card | [`examples/motion_pipeline_lowvram.json`](examples/motion_pipeline_lowvram.json) | [`LOWVRAM.md`](LOWVRAM.md), [`HARDWARE.md`](HARDWARE.md) |
| compare renders side by side | the **MAI Video Compare** node | [`VIDEO_TOOLS.md`](VIDEO_TOOLS.md) |
| pick among all the graphs | | [`examples/README.md`](examples/README.md) |

Every graph comes as `name.json` (drag onto the canvas) and usually
`name_api.json` (the same graph for scripts). Most Motion Lab graphs need
[ComfyUI-KJNodes](#install).

## Motion Lab (de-rope)

> **Newest: de-rope with a variable clock (H3 variable-clock LoRA).** A rank-16 LoRA trained so H3 reads a
> per-latent clock (normal / 2x / 4x real time per latent). Use it in the de-rope pass with **H3 True Clock**
> wired to the same hold map and `keep_fine_bands = 2`, so held stretches regenerate at their world speed
> instead of re-inventing fast detail at the normal per-frame rhythm. It also does stage-1 text-to-video
> straight onto a variable clock. LoRA, ready-to-run workflows (`stage2_derope_clock`, `stage1_t2v_clock`),
> example outputs, clock-map rules and an honest results write-up:
> [huggingface.co/MATLOWAI/MiniMax-H3-Variable-Clock](https://huggingface.co/MATLOWAI/MiniMax-H3-Variable-Clock).
> Experimental: trained on live action only, one-seed comparisons so far, no compute saving yet; keep the
> inject moderate (0.45 default, up to about 0.7) and judge timing of small detail on your own clips.

One latent token spans four video frames, and at high speed those four
frames need four poses one token cannot hold, so H3 smears. The pipeline
reads where motion runs too hot from the clip's own latent (the oracle),
holds those frames so the model has room, regenerates video-to-video from
that slowed init at partial denoise, and recovers the original frame rate
by exact frame selection.

```
(baseline video) -> VAEDecode frames        (baseline latent)
        |                                        |
        v                                        v
   H3TimeSmear  <-- hold_map ------------- H3JerkOracle
        |  (integer holds)                       |
        v                                        |
    VAEEncode -> H3V2VInit -> SamplerCustomAdvanced
                                  ^
              H3InjectSchedule ---/
                                  |
                              VAEDecode -> H3ExactRecover -> original fps
```

**Start from**
[`motion_pipeline_ref2va_audioinit.json`](examples/motion_pipeline_ref2va_audioinit.json):
pass 1 at 12 steps on the base model, the turbo LoRA at 6 steps for the
de-rope, dialogue kept intact by the audio init. 192 frames at 1 MP take
**about 12 minutes** end to end on an RTX PRO 6000 (36 for 25 steps both
passes without turbo). Reach for `inject` (0.45 is the safe default; 0.70 re-invents more)
before any other setting, and try a 2 to 3 second clip first.

The full guide, with every graph, node table, timing table and the alpha
features (repair, window mode, DyRoPE, chaining, the editor), is
[`docs/MOTION_LAB.md`](docs/MOTION_LAB.md).

## Fast HD De-Smear & Acceleration (experimental)

Two new MiniMax-H3 suites on the `experimental` branch:

- **Acceleration (`MAINodes/Accel`, [`h3_accel.py`](h3_accel.py)):**
  - **H3 LiteCa Feature Cache (`H3LiteCa`)**: pure-PyTorch `FE8/N5/O1` + rank-3 AdaLN SVD + TTC feature caching (`~1.9–2.3×` speedup on 20-step Base H3, zero extra weights, works on both pruned & unpruned FL2VA/Ref2VA + `int8_convrot`).
  - **H3 Spark / Sol / INT8 Attention (`H3SparkAttn`)**: sparse/quantized attention override fixing `spark_h3_kitchen.spark_attn`'s `video_start > 0` noise bug via `[video | prefix]` reorder + audio sink pinning + optional dense warmup steps (falls back cleanly to `comfy_kitchen` dense INT8 / Sol-Attn).
  - **H3 AnyFlow 2.0 (`H3AnyFlow2LoRA`, `H3AnyFlow2Sigmas`)**: loads safetensors 4-step AnyFlow 2.0 LoRAs ([`dc-ai/AnyFlow2-LoRA-Collections`](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections)) with `[value; gate] -> [gate; value]` swap and model-scoped horizon head (zero global class patches).
  - **H3 Acceleration Preset (`H3AccelPreset`)**: single dropdown switching 13 measured presets in [`examples/h3_accel_presets_playground.json`](examples/h3_accel_presets_playground.json) (benchmark clips: [`MATLOWAI/minimax-h3-accel-bench-20261214`](https://huggingface.co/datasets/MATLOWAI/minimax-h3-accel-bench-20261214)).
- **Fast HD Anti-Spaghetti & AntiBrick (`MAINodes/Motion`, [`h3_fast_antispaghetti.py`](h3_fast_antispaghetti.py)):**
  - **H3 Anti-Brick VAE Decode (`H3AntiBrickVAEDecode`)**: `~15ms` GPU Float32 seam-lift removing MiniMax-H3 ViT3DDecoder's `16×16` disjoint unpatchify grid before Stage-2 re-encode & export.
  - **Fast 55–73s Native HD De-Smear (`H3AnimeHoldExpand`, `H3AnimeHoldRecover`, `H3Anime48fpsK3Clock`, `H3MiniJerkGuide`, `H3AutoBurstInpaintMask`)**: uniform `hold=4` (`12fps` anime) or `hold=2` (`24fps` live-action) 2-step LCM `K=3` Stage 2 + untouched Step-1 audio, with optional `4.1 MB` `MiniJerkGuide v2` (`strength=0.85`). Ready-to-drop workflows: [`motion_pipeline_exp83_fast_lcm_antibrick.json`](examples/motion_pipeline_exp83_fast_lcm_antibrick.json), [`motion_pipeline_exp84_minijerk_lcm_58s.json`](examples/motion_pipeline_exp84_minijerk_lcm_58s.json), [`motion_pipeline_exp84_auto_burst_infill_90s.json`](examples/motion_pipeline_exp84_auto_burst_infill_90s.json). Weights & interactive comparisons: [`MATLOWAI/minimax-h3-turbo-shrink`](https://huggingface.co/MATLOWAI/minimax-h3-turbo-shrink) · [Turbo Shrink Space](https://huggingface.co/spaces/MATLOWAI/turbo-shrink).

## KVDeck Text Bricks, Dynamic Subject Room Brick & Surgical Re-Take (v4, alpha)

Multi-shot MiniMax-H3 continuity, intra-clip surgical editing & prompt-brick caching suite (10 nodes under `MAINodes/KVDeck Text Bricks`, [`kvdeck_text_bricks.py`](kvdeck_text_bricks.py), pure-math helpers in [`h3_surgical_retake_math.py`](h3_surgical_retake_math.py), full guide: [`docs/KVDECK_TEXT_BRICKS.md`](docs/KVDECK_TEXT_BRICKS.md)):

- **Zero-SAM Intra-Clip Surgical Re-Take (`MAINodes_H3SurgicalRetake`):** Post-generation surgical video re-takes on an already-generated MiniMax-H3 clip with **zero retraining** and **zero SAM/DINO/manual masks**:
  - Derives a 3D spatiotemporal mask `M_soft(t,h,w)` directly from `MAINodes_H3XAttnSalienceTap`, applies a **2D Connected-Component Satellite Pruner** (`min_component_ratio=0.10` default) before dilation & feathering to remove disconnected background/door speckles, snaps `edit_start_frame` onto the exact MiniMax-H3 **causal-VAE chunk boundary** (`SSIM_pre = 1.0000` opening lock), and quantizes to `<= 17` smooth AdaLN stiffness levels.
  - **3 Creator Stiffness Presets:** `micro_tweak` (`t_edit=0.45`, `9/20` steps, `~2.2×` faster), `surgical_retake` (`t_edit=0.65`, `13/20` steps, `~1.5×` faster — default prop swap & localized action), and `bold_reperformance` (`t_edit=0.78`, `16/20` steps, `~1.25×` faster — dramatic large-limb pose + lighting rewrite), plus `custom`.
  - **1-Pass Self-Pinned Clean-Clip Room KV (`H3_ROOM_KV_BANK`):** Captures `(K_clean, V_clean)` once at `σ=0.001` (`t=0.999`) across Top-8 keystone blocks (`+0` extra sequence tokens, reusable across takes in `< 0.02 s`, `--lowvram` CPU-offload & Kijai `list`-handoff safe), delivering **`SSIM_pre = 1.0000`**, **`Room_SSIM_out = 0.9998`**, **`-25.5%` to `-27.8%`** satellite mask pruning (`3.97×` lower background-door leakage), **`63×–82×`** surgical selectivity across multiple worlds, and **`13×`** smoother boundary seams than hard binary inpaint.
- **Zero-Mask Dynamic Subject Room Brick (`MAINodes_H3XAttnSalienceTap` + `MAINodes_H3DynamicRoomBrick`):** Locks static room architecture from **Step 0** while freeing dynamic subjects to walk, gesture, and re-block on return shots — with **zero SAM, zero DINO, and zero manual masks**:
  - `MAINodes_H3XAttnSalienceTap` runs read-only, bit-exact `Q_video × K_text` cross-attention collection on MiniMax-H3 Top-8 blocks (`16,20,24,28,32,36,40,44`) during Clip 1 (`< 150 MB` chunked transient VRAM, `~75 KB` CPU `H3_SALIENCE_HANDLE`).
  - `MAINodes_H3DynamicRoomBrick` (wired after `H3ClownKeyframe`, recommended `placement="capstone front"`) applies `KA(20)` on Top-8 + exact additive softmax logit bias `log(w_eff)` (`log(0.01) = -4.605` on dynamic subject patches, `0.0` on static room geometry) across all 50 DiT blocks, with 5 built-in presets (`wide_lock_free_subject` default, `cinematic_reframe`, `loose_story_beat`, `static_tripod_lock`, `custom`) and full dial overrides.
  - **Measured Clip-3 return results (`wide_lock_free_subject` / `arm3`, clean 20-step base):** **`SSIM = 0.594`** wide room lock, **`2.321×`** dynamic subject freedom (**`4.75×`** vs always-on `KA(20)` `arm0`), **`8×↓`** end-of-clip doorway yank (`0.0108` vs `0.0861`), and **100% `--lowvram` / consumer `16–32 GB` block-streaming / Kijai `list`-handoff compatible** (head-chunked SDPA, zero persistent per-block GPU weight caches, bit-exact passthrough when `gate == 0.0`).
- **3-Lane Storyboard Bus, `RetconShear` *(B10)* & Top-8 Dual-Keystone:** `MAINodes_H3TextBrickCompile`, `MAINodes_H3SceneBankStore`, `MAINodes_H3TextBrickAssemble`, `MAINodes_H3TextBrickSaveLoad`, `MAINodes_H3DiTBrickKeystone`, `MAINodes_H3PromptCardPatcher`, and `MAINodes_H3RetconShear` (`3.40×` long-context prefill speedup, `-99.1%` ghost-prop respawns).
- **Experimental (`feat/h3-e8-e2m1-loader`, not fully tested):** Additional alpha suites live under [`ALPHA.md`](ALPHA.md) and [`examples/experimental/`](examples/experimental/):
  - [`docs/H3_E8_E2M1_LOADER.md`](docs/H3_E8_E2M1_LOADER.md) — `E8 ∩ E2M1` (`6.25 GB`) & `Alpha v0.3 / v0.4-Surgical` (`8.25–9.14 GB`) Crystal loaders + multi-LoRA stack/bake/load (`nodes_e8_e2m1_loader.py`, `nodes_h3_crystal_lora.py`).
  - [`docs/H3_BRICK_DIALS.md`](docs/H3_BRICK_DIALS.md) — `H3 Brick Dials`, `H3 Attention Coupler`, and `H3 Audio-Reactive Dial & Mask` (`brick_dials_nodes.py`, `brick_dials_audio_reactive.py`).
  - [`docs/H3_DIFF_BRANCH_CACHE.md`](docs/H3_DIFF_BRANCH_CACHE.md) — `H3 Same-Seed Diff-Branch Cache (Alpha)` strided `Diff-TeaCache` + `fork_step` + 3D `active_mask` outside-lock (`h3_diff_branch_alpha.py`).
  - [`docs/H3_LOCKSTEP_VARIATION_BATCH.md`](docs/H3_LOCKSTEP_VARIATION_BATCH.md) — `H3 Lockstep Sparse-ROI Variation Batch Sampler` + `H3 Variation Prompt Stack (1-4)` (`h3_lockstep_variation_batch.py`): generate `1 Base + 3` pixel-locked `864×480 × 73f` AV variations in one pass (time depends on how much of the frame you edit and on `seam_mode`; measured times are in the guide; `11.84 GiB` peak VRAM, `0.0` outside-ROI & `32 kHz` audio drift).
  - [`docs/H3_SPEED_MULTIPLIER.md`](docs/H3_SPEED_MULTIPLIER.md) — True-24fps `0.5x / 1.0x / 2.0x+` Speed Multiplier pre-warp & block-stratified DeRoPE (`h3_true_clock_speed.py`).
  - [`docs/KVDECK_TEXT_BRICKS.md`](docs/KVDECK_TEXT_BRICKS.md) — `H3ProKvE8pBrickCodec` (`brick_compression="prokv_e8p"`) + Arc 3 World-Memory bridge (`MAINodes_PlatoReadR512Projector`, `MAINodes_PlatoKeyVLV4Bridge`, `MAINodes_Step4HolonomyGate`, `MAINodes_SnapWorldMemoryRecord`). When pairing `H3DynamicRoomBrick` or Snap multi-shot extensions with `H3ClownKeyframe`, use **`geiru_context_suite >= 1.1.49`**.

## Dials (alpha)

Training-free steering sliders for MiniMax H3 (also MOSS-Image, and Krea 2 with limits). A **dial** is a ~14 KB file
made from the difference between two prompts (or two groups of pictures); a negative strength pushes every generation
toward the first side, a positive one toward the second. No training, about a minute to make one. Stack them in a
**Dial Rack**, see how they interact, and vary them over the clip. Full guide: [`dials/README.md`](dials/README.md);
what we learned: [`dials/LESSONS.md`](dials/LESSONS.md); what's next: [`dials/ROADMAP.md`](dials/ROADMAP.md);
dial library on [Hugging Face](https://huggingface.co/MATLOWAI/H3-Dials). **See it in action:** the
[Dials project page and demo video](https://matlowai.github.io/ComfyUI-Dials/). The original stable release, with the
simple Load/Apply Dial nodes, is [ComfyUI-Dials](https://github.com/matlowai/ComfyUI-Dials); both packs share the same dial files.

**What you can do with them**

| capability | what it gives you |
|---|---|
| **Make a dial from prompts** | `A ||| B` pairs, prompt sets with weights, hold pairs (`!`) that keep a quality fixed |
| **Make a dial from pictures or clips** | two groups of pictures of any size (or matched video clips); pick how they are read: `content`, `look`, `bare`, `all averaged` or your own sentence |
| **Dial Rack** | any number of dials on one model: on/off, strength, solo, and **H** to hold a direction out of the mix. Row order should not change the result (one render did; under investigation) |
| **See what dials do** | a 2D map of two dials with their useful and overcooked ranges, an interaction matrix (who reinforces or cancels whom), a "who pushes" bar, and an influence wheel over 14 probe axes (motion, light, colour, mood, voice...) |
| **Edit a dial** | open a dial, see its probe profile, drag bars to add or remove a component (say, take the colour out of a dial), and export a new dial with its parentage recorded; Combine Dials mixes two dials into one file |
| **Control it over time** | draw a strength curve over the clip with the mouse (click to add a point, drag, double-click to delete, snap to seconds or beats) or drive it from audio; the dial switches inside one generation, not in a second pass |
| **Control it over depth** | a 50-cell strip sets how much of the dial each DiT block gets |
| **Keep audio clean** | an "audio: protect" option leaves the soundtrack undialled (measured: speech errors 0.29 to 0.00 in 3 of 4 cases) |
| **Works with de-rope** | a hold-map link keeps time curves in real clip time through a de-rope run |
| **Other models** | the same nodes detect MOSS-Image (works, about 2-4x H3's strengths) and Krea 2 (partial); dial files remember their model family |
| **Turbo Unclamp & Basin Rack** | `MAIDialTurboUnclamp` breaks few-step Turbo mode collapse on Step 1 via `mean_clamp` (`M`), on-the-fly rank pruning & Step-1 Quality Grafting; `MAIDialBasinRack` steers locked-seed 2D spatial/style basins across 8 DiT families (MOSS, MiniMax-H3/Image, Krea 2, Ideogram 4.6, Z-Image, Qwen-Image 2.1, LTX-2.5 AV, FLUX.2-Klein-9B). Weights & 10 workflows in [`examples/dials/`](examples/dials/) and the [Turbo Shrink HF Collection](https://huggingface.co/collections/MATLOWAI/turbo-shrink-sub-1mb-loras-basins-and-55s-hd-de-smear-6b207df9ac43f1c2ca2d461a) |
| **MAGI-2 (early alpha)** | dials, masks and time curves on the [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) pack, and a second prompt that follows a face and fires on the sound of a punch; [how to](dials/README.md#magi-2), [clips](https://matlowai.github.io/ComfyUI-Dials/magi2.html) |
| **Ideogram 4.6** | dials from your own pictures, and dials or second prompts in part of the picture ([how to](dials/README.md#self-attention-masks)) |
| **Examples and help** | a Simple front door (Render Preset, Dial Rack, one blueprint; core-only and KJNodes variants) and Pika H3 Flex + de-rope workflows for the rack, picture dials (folders, two pictures, groups) and prompt sets in [`examples/dials/`](examples/dials/); Node Info guides on the Dial Rack, Make Dial from Pictures, Render Preset and H3 De-rope Sigmas |

**Honest limits.** Dials are alpha. Strengths are starting points measured on Pika H3 Flex's 6-step schedule, mostly
one seed. Time curves switch smoothly (a lighting dial ramps over about 1.5 s; colour and style dials switch much
faster) and cannot follow individual drum hits. Picture dials come out weaker than text dials. Krea 2 steers on one
side only. A dial can leak into other qualities (a "psychedelic" dial also brings rave outfits); the lessons file lists
the known ones.

**Quick start.** Load [`examples/dials/dials_simple_pika_derope.json`](examples/dials/dials_simple_pika_derope.json)
(core ComfyUI only; [`_kj`](examples/dials/dials_simple_pika_derope_kj.json) adds KJNodes' VRAM savers and folder loader):
pick a Render Preset (Pika, Pika + reference pictures, DMAD, or your own), write a prompt, drag a slider on the Dial
Rack, and queue; de-rope is one choice on the same node (off, oracle or flat; 79 s off at 1280x704). [`dials_rack_pika_derope.json`](examples/dials/dials_rack_pika_derope.json)
is the same render with every node in view. To make your own, add **Make Dial**, write two prompts that differ in one
quality, and wire its output into a rack row.

## Contact-Sheet diffusion

Five standalone image latents packed on the model's time axis, jointly
denoised, decoded independently. Use with a Turnaround LoRA from
[matlod/minimax-h3-turnaround](https://huggingface.co/matlod/minimax-h3-turnaround).
Nodes: **H3 Contact Sheet**, **H3 Contact Sheet Decode**.
Drag-in workflow: [`examples/contact_sheet.json`](examples/contact_sheet.json)
(API twin alongside) — point the LoadImage at your reference image, pick
your downloaded LoRA file, queue. `ref_image` is optional: leave it
unconnected for a text-only sheet (drop the `<Picture 1>` tag from the
prompt); [`examples/contact_sheet_t2i.json`](examples/contact_sheet_t2i.json)
is that graph. Stock loaders and sampler throughout;
28 steps of res_multistep at denoise 1.0, LoRA strength 0.75. A scripted
example is in [`example_api_workflow.py`](example_api_workflow.py).
Previously published as ComfyUI-H3-ContactSheet; that repo remains up for
existing installs.

## More

- **Video tools:** MAI Video Out (file plus hold-map and metadata
  sidecars), MAI Video Compare (2 to 6 renders, synchronized, with
  frame-exact export), MAI Seed Hunter, and a standalone compare deck.
  [`VIDEO_TOOLS.md`](VIDEO_TOOLS.md).
- **Small cards:** `H3 Streamed Blocks`, `H3 Memory Probe`, `H3 Free Cache`
  and friends render a long de-rope that OOMed a 96 GB card on a 16 GB card
  in a 32 GB machine. [`LOWVRAM.md`](LOWVRAM.md), speed dials in
  [`FASTER.md`](FASTER.md).
- **De-rope for any model** (alpha): `H3 Clock Remap` retimes one hold map
  onto another model's clock from a preset (`minimax-h3`, `ltx-2.5`, Wan
  2.2). The LTX-2.5 de-rope deck behind
  <https://matlowai.github.io/flipbook/derope.html> was built with it.
  [`DEROPE_ANY_MODEL.md`](DEROPE_ANY_MODEL.md).
- **What is stable:** the Motion Lab pipeline and the contact sheet. Concept
  Lab, the timeline surface, the motion adapter, manual masks, the audio
  init and Dials are alpha: [`ALPHA.md`](ALPHA.md) says what each can do and
  where it was tested. Alpha nodes carry `(alpha)` in the menu and load
  behind a guarded loader, so a broken one cannot take the pack down.
- **Snap** (pre-alpha): a snap-together view over the ComfyUI graph, with agent tools. It works but is not polished
  yet. How to try it, known issues and the third-party model licenses: [`docs/snap/README.md`](docs/snap/README.md). It is off until you turn it on (Extensions menu: "Snap (pre-alpha): turn on"), and off it adds nothing to ComfyUI but that one entry.
- **Node Shelf:** hide node packs, or single nodes, you don't use. Open it from ComfyUI's command palette ("Node Shelf"), the Extensions menu, or Snap's top bar. Hidden nodes leave node search, the node library, the right-click Add Node menu and Snap's Add brick; they stay installed, so workflows that use them still load and run. Needs a ComfyUI interface from about August 2025 or later; on an older one the dialog says so and hides nothing. Also available by itself: [comfyui-node-shelf](https://github.com/matlowai/comfyui-node-shelf) (installing both is fine: one copy runs).
- **What's new:** RelayVSR upscaling with quality presets and 16 / 24 GB tiers ([`relayvsr/README.md`](relayvsr/README.md), 2026-11-03). Older notes in
  [`docs/NEWS.md`](docs/NEWS.md); open questions in [`ROADMAP.md`](ROADMAP.md).

## Signed saves

Why this exists, in plain words: [California's AI labelling law and the signed save nodes](docs/CALIFORNIA_AI_DISCLOSURE.md).

**Sharing an export without its ComfyUI workflow?** Turn off `embed_workflow` on MAI Video Out, MAI Video Out (VIDEO) or MAI Image Out. It defaults to on for existing workflows. ComfyUI’s `--disable-metadata` and Snap’s metadata-off mode still take precedence.

This controls the embedded prompt, workflow and extra tags from this save. Off also suppresses source container tags in ComfyUI’s standard video copy path. C2PA signing stays independent and can still include public provider, system and model labels. It does not clear job history or sanitize arbitrary metadata already present in imported media. Check the file before sharing. On the frame-based MAI Video Out, turn off `write_meta` separately if you also want to skip the `.meta.json` sidecar. A connected hold map and a signing failure can still produce their own files.

[Check a saved file in MATLOWAI Verify](https://huggingface.co/spaces/MATLOWAI/verify) or use the local CLI below. Local file checks in the browser accept media up to 128 MiB. A public URL check contacts the source website. Verification can check the signed file and show reported labels. It cannot determine which model actually ran.

MAI Video Out signs the final MP4 after encoding and audio muxing. Its VIDEO-input variant preserves ComfyUI Save Video settings. MAI Image Out signs PNG and WebP. MAI Audio Out signs FLAC, MP3 and WAV. Draft MP4s, Compare and Seed Hunter previews, RelayVSR exports and the built-in Snap private and vault saves use the same signer. Vault media is signed in memory before encryption. Separate Snap installations and unrelated save nodes are outside this pack.

Signing is built into MAINodes. No separate node pack, verifier, catalog, account or API key is required. For a manual upgrade, run `python -m pip install -r requirements.txt` from this pack’s folder using ComfyUI’s Python environment, then restart ComfyUI. The new Python dependency is `c2pa-python`. Without it, the save nodes retain renders and report that they are unsigned. Signing needs Python 3.10 or newer and a supported c2pa-python wheel. The tested library version provides Windows x64 and ARM64, macOS Intel and Apple Silicon, and Linux glibc 2.28+ x64 and ARM64 wheels. Only Linux x64 was tested here. Signing runs offline. No account, upload or timestamp server is used.

The **signing** switch on each save node is on by default. Off saves the file unsigned and unlabelled in any format; the first time, a notice asks you to accept that it is your responsibility to determine whether you need the label.

No first-run form or account is required. Signing runs locally. Older global provider preferences are ignored. Check any explicit provider saved in a workflow before sharing or switching systems.

- **Provider** is an optional public declaration for this save. Leave it blank for `unknown`. The certificate identifies a signing key. A local certificate by itself does not identify a person or organization. Neither the signer nor an adapter publisher automatically identifies the provider of the whole system.
- **Parts** lists the model files the graph names, and the repository each was published in when the bundled copy of the [public registry](https://huggingface.co/datasets/MATLOWAI/model-provenance) knows the file name. Matched by name, offline, and not proof of what ran. With your own `system_version`, names outside the registry are written as `withheld`.
- **Model credentials** are optional. A cooperating integration can pass reviewed, validated C2PA records for a base and adapters. They appear as reported inputs. This does not prove execution. Ordinary loaders do not automatically supply them. [Integration and trust model](docs/MODEL_CREDENTIALS.md).
- Enter the public **system_version** including base model, version and adapters when the graph cannot identify them. Otherwise the signer looks for one upstream base loader and recognized LoRA filenames. When passes use different LoRAs it lists them all. These are unverified workflow labels. A single label may be unavailable for conditional or multi-pass configurations. Disabled LoRAs are omitted where their controls can be resolved. It warns and uses `unknown` if it cannot resolve the system. Review filenames before sharing.
- Use **generated** for fully synthesized output and **altered** for AI edits to existing footage. **Auto** assumes generation unless it recognizes a RelayVSR export. It does not analyze the content. Select **altered** for other generative edits. Use these signing modes only for generated media or generative edits. The record describes the export and does not preserve a source file’s edit history. The signed record includes that choice, the IPTC source type, UTC save time, a fresh UUID, provider and system label. Save time is the local system clock. Prompts, folder paths and workflow JSON are excluded from the new assertion. Normal ComfyUI file metadata and local sidecars are separate. Check those for sensitive content before sharing.

- For pass-through, ordinary transcoding or non-generative edits such as cropping, explicitly select `non_generative (no new signature or AI disclosure)` in **ai_action**. This skips signing and does not attest to the source or its history. It adds no AI disclosure or model claims. The signing step leaves the encoded bytes untouched. A byte-for-byte copy retains existing credentials, but the encoder may already have removed them. Keep the original if its credentials matter. The job history and best-effort provenance sidecar distinguish this choice (`skipped: true`, `signed: false`) from an error. Here `signed` describes what MAINodes added on this save.

A local key and certificate are generated on first signed save under `~/.config/mai-signing/<installation-id>/`. The ID derives from the installation path. Moving the installation selects a new identity. Keep this directory private and back it up securely. An incomplete pair triggers a warning. It is never silently replaced. Advanced users can set both `MAI_C2PA_CERT` (PEM certificate chain, leaf first) and `MAI_C2PA_KEY` (matching unencrypted P-256 PEM key) in the ComfyUI process environment. Never put keys in a workflow or share them. A process with access to a key can sign with it.

A valid signature with an **untrusted** certificate is expected for local keys. The file can be checked for changes while the signer’s identity remains unconfirmed. Sharing a public certificate fingerprint is optional. There is no trusted timestamp by default. Validation can fail after the signing certificate expires. An expired certificate needs replacement.

Signed saves are checked before publication. Allow space for one extra output-sized file while signing. WebM, MKV and Opus cannot be signed yet: [the Content Credentials library](https://github.com/contentauth/c2pa-rs) does not support them. With signing on, MAI Video Out (VIDEO) and MAI Audio Out stop before rendering if you pick one. Auto saves AV1 as MP4. If signing fails, the render is retained and a single dismissible warning summarizes problems across jobs. Successful saves and intentional skips do not open a panel. The console and a best-effort sidecar also report the failure. The ComfyUI history output includes `mai_provenance`, a list of per-file results with one-based indices and a `signed` flag. The original return sockets and Compare manifest are unchanged. A missing sidecar is reported separately. MAI Video Out also records status in its optional metadata file.

For incomplete or mismatched credentials, restore a valid matching pair from backup or configure a fresh pair through the environment variables above. Never overwrite an existing private key. Verify any replacement fingerprint independently. If publication fails because the filesystem will not accept a new file, check the console for a retained staging file before retrying.

## Durability and known limitations

Supported MAINodes saves can embed signed C2PA Content Credentials. Re-encoding, remuxing or re-saving can remove them even when the picture and sound stay the same. A missing credential leaves the origin unknown. These exports do not embed an invisible watermark. In limited tests, we heard noise on quiet audio, lost audio synchronization after trimming and saw incomplete video message recovery. One still-image test survived JPEG compression, but visual quality across other images remains untested.

## Verify files signed by MATLOWAI

This fingerprint applies only to files signed with the MATLOWAI owner key. Other MAINodes installations use their own keys. A provider label alone does not establish who signed a file.

Use [c2patool](https://opensource.contentauthenticity.org/docs/c2patool/) and OpenSSL locally. Replace `video.mp4` with your file.

```sh
c2patool video.mp4
c2patool video.mp4 --certs | openssl x509 -noout -fingerprint -sha256
```

Check that the active signature and file hash validate. Then compare the entire first certificate fingerprint with the value below. A local certificate may be reported as untrusted. A mismatch or an invalid signature does not verify this file as ours.

`06:BB:B2:40:EE:7B:75:8C:87:22:80:C0:6A:A2:27:37:1D:92:08:F2:96:B0:FA:CC:85:E5:F0:55:4E:84:68:8D`

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/matlowai/ComfyUI-MAINodes
python -m pip install -r ComfyUI-MAINodes/requirements.txt
```

**Most Motion Lab example graphs also need [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)**
(the Dials picture-folder example uses its `LoadImagesFromFolderKJ` too).
They use `PathchSageAttentionKJ`,
`MiniMaxH3MemoryEfficientSageAttentionPatch` and `MiniMaxChunkFeedForward`
from it. Without KJNodes a graph loads with those three missing and will
not run. The nodes in this pack themselves have no such dependency.

Cloned before 2026-08-19 and `git pull` errors? Run
`git fetch origin && git reset --hard origin/main`, or re-clone.

Restart ComfyUI. Nodes appear under `latent/minimax/motion`,
`image/minimax/motion`, `sampling/custom_sampling/schedulers`, `MAINodes/Dials`, `MAINodes/Motion`, `MAINodes/MiniMax-H3 Motion`, `MAINodes/Accel`, `MAINodes/Quantization`, `MAINodes/WorldMemory`, and `MAINodes/KVDeck Text Bricks`.

## Support MAINodes

MAINodes is free and open source. If it saved you time, fixed a workflow
or made something cool possible, you can help fund the next round of GPU
time, benchmarking and increasingly questionable experiments:

- [Support MAINodes on Ko-fi](https://ko-fi.com/matlowai)
- Or just star the repo; that helps too.

## License

GPL-3.0-or-later. Copyright (C) 2026 MATLOWAI. See LICENSE.
