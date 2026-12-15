# H3 LiteCa Feature Cache

Pure-PyTorch LiteCa-TS feature caching (`FE8/N5/O1` + rank-3 AdaLN SVD + FinalLayer JVP TTC) for **MiniMax-H3** — accelerates 20-step Base H3 `~1.94×` and 30-step Base H3 `~2.30×` with zero extra weights. Supports pruned and unpruned **T2VA, FL2VA, Ref2VA, masked V2V, and H3-Image** checkpoints (`int8_convrot`, `bf16`, dynamic LoRAs, PDD, CFG=1 and CFG>1).

## When to use
- Pair with **20–30 step Base H3** (`Base 20-step + LiteCa Balanced` or `Fast` in `H3AccelPreset`) for high-fidelity speedups without LoRA style shift.
- Stacks cleanly with `H3SparkAttn` (`~2.7×` combined).
- Not for 4–6 step turbo schedules (too few steps to amortize cache reuse).

## Controls
- **preset**: Verified LiteCa schedule (`paper_balanced (FE8/N5/O1 + TTC, ~1.9-2.3x)`, `fast (FE6/N4/O1 + TTC, ~2.15x)`, `quality (FE10/N4/O1 + TTC, ~1.7x)`) or `custom` to use the manual dials below.
- **warmup_steps**: Initial full-compute warmup steps (`FE`, default `8`). Dead warmup steps that don't feed any forecast or TTC fit automatically skip capture overhead.
- **refresh_interval**: Full-compute anchor interval (`N`, default `5`) after warmup.
- **max_order**: Taylor extrapolation order (`0` = reuse, `1` = linear, default `1`). Supports continuous sub-step samplers (Heun/midpoint/SDE).
- **gate_rank**: Low-rank AdaLN gate basis rank (`K`, default `3`) with separate conditioning timelines for `video_cond`, `audio_cond`, and per-row `denoise_mask` levels.
- **use_ttc**: Enables Test-Time Calibration via exact PDD- and LoRA-safe `FinalLayer` JVP (solved jointly across CFG branches).
- **offload_history**: Stores anchor history in CPU RAM instead of VRAM (also auto-spills to CPU RAM on CUDA OOM).
