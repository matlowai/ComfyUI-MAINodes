# H3 Spark / Sol / INT8 Attention

Reversible sparse and quantized attention override for **MiniMax-H3** supporting `spark_h3_kitchen.spark_attn`, `sol_attn`, and ComfyUI's built-in `comfy_kitchen` dense INT8 attention.

## Why this node exists
MiniMax-H3 uses a `[text | audio | video]` token layout (`video_start > 0`). Calling `spark_h3_kitchen.spark_attn` directly with `video_start > 0` triggers a CUDA static-noise bug. This node reorders tokens to `[video | prefix]` (`video_start = 0`), pins text/cond/ref/audio sink tokens so dialogue and music stay clean, preserves query-tail anchor reweighting, and optionally keeps early steps dense (`dense_warmup_steps`).

## Controls
- **mode**:
  - `spark_fidelity (k=0.20, reweight)`: Spark-Attn (`k=0.20`, query-tail reweight ON, audio pinning) — `~1.44×` speedup; stacks with `H3LiteCa` or `AnyFlow 2.0`.
  - `comfy_kitchen_int8 (dense)`: Lossless Comfy-Kitchen INT8 attention (`~1.25×`, works without `spark_h3_kitchen`).
  - `sol_balanced (tau=1.0)` / `sol_fast`: Sol-Attn adaptive threshold.
  - `custom_spark`: Uses `topk_ratio`, `reweight`, and `tail_granularity` below.
- **protect_audio**: Pins `[text | cond | ref | audio]` keys and target audio queries as dense sinks.
- **dense_warmup_steps**: Keeps the first `N` denoising steps dense (e.g. `4` on 20-step runs) before switching to sparse attention.
- **min_tokens**: Sequences shorter than this (including `TokenRefiner`) always run dense.
