# H3 LiteCa Feature Cache

Pure-PyTorch LiteCa feature caching (`FE8/N5/O1` + rank-3 AdaLN SVD + TTC) for **MiniMax-H3** — accelerates 20-step Base H3 ~1.9–2.3× with zero extra weights, supporting both pruned and unpruned FL2VA/Ref2VA checkpoints and `int8_convrot`.

## When to use
- Pair with **20-step Base H3** (`Base 20-step + LiteCa Balanced` or `Fast` in `H3AccelPreset`) for high-fidelity speedups without LoRA style shift.
- Stacks cleanly with `H3SparkAttn` (`~2.7×` combined).
- Not for 4–6 step turbo schedules (too few steps to amortize cache reuse).

## Controls
- **mode**: `balanced` (`~1.94×`, `26.8–27.1 dB`, `0.85–0.87 SSIM`), `fast` (`~2.30×`), `quality` (conservative reuse), or `off`.
- **num_steps**: Must match your sampler step count (e.g. `20`) so the `FE/N/O` schedule aligns with denoising steps.
- **ttc**: Enables trajectory-trend correction for sharper cached steps.
