# H3 Mini Neural Jerk-Guide (1-Pass)

Applies a `~4.1 MiB` DeRoPE-distilled 3D convolutional residual guide at mid-late MiniMax-H3 blocks (`B30/B38/B44`) during Stage 1 (`+0.1s` to `+1.0s` overhead) to sharpen high-velocity action bursts before Stage-2 LCM polish (`+18%..+47%` HD burst sharpness across both Anime and Live-Action Fantasy).

## Weights & settings
- Download [`h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors`](https://huggingface.co/MATLOWAI/minimax-h3-turbo-shrink/tree/main/jerk_guides) into `ComfyUI/models/loras/dials/jerk_guides/`.
- **strength**: **`0.85`** (Exp 88 verified multi-domain sweet spot; `0.65` gentler, avoid `> 1.0`).
- **bell_anneal**: `False` (default, keeps guide active across `p = 0.12..0.92`).
