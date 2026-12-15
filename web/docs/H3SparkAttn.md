# H3 Spark / Sol / INT8 Attention

Reversible sparse and quantized attention override for **MiniMax-H3** supporting `spark_h3_kitchen.spark_attn`, `sol_attn`, and ComfyUI's built-in `comfy_kitchen` dense INT8 attention.

## Why this node exists
MiniMax-H3 uses a `[text | audio | video]` token layout (`video_start > 0`). Calling `spark_h3_kitchen.spark_attn` directly with `video_start > 0` triggers a CUDA static-noise bug. This node reorders tokens to `[video | prefix]` (`video_start = 0`), pins text/audio sink tokens so dialogue and music stay clean, preserves query-tail anchor reweighting, and optionally keeps early steps dense (`dense_warmup_frac`).

## Controls
- **preset / kind**:
  - `spark_k20_rew`: Spark-Attn (`k=0.20`, query-tail reweight ON, audio pinning) — `~1.44×` speedup; stacks with `H3LiteCa` or `AnyFlow 2.0`.
  - `int8_dense`: Lossless Comfy-Kitchen INT8 attention (`~1.25×`, works without `spark_h3_kitchen`).
  - `sol_tau10`: Sol-Attn (`tau=1.0`).
  - `off`: No-op bypass.
- **dense_warmup_frac**: Keep the first fraction of denoising steps (e.g. `0.20`) on dense attention to lock global choreography before switching to sparse attention.
