# H3 Stage 2 Clock

This experimental sampler is opt-in. Start with [the two-pass canvas](../examples/experimental/stage2_derope_k3_rys_twopass.json) or its [API graph](../examples/experimental/stage2_derope_k3_rys_twopass_api.json). Both use MAI Video Out (VIDEO) and need no additional custom node pack. All six examples expect a source video (replace `source_clip.mp4`) and the Pika H3 Flex LoRA (`pika_h3_flex_fl2va_v1_bf16.safetensors`).

Connect the base sampler, the hold map from time smear and the descending sigma schedule to H3 Stage-2 Clock. Use its first sampler and first sigma output in the initial sampling pass. Feed that latent into the next pass with DisableNoise, the ordinary sampler and the remaining sigmas. The two schedules share the handoff knot. A missing schedule produces empty sigma outputs.

The first pass keeps the requested number of fine temporal bands on the original grid. The selected middle block window is repeated once, with its residual scaled by the RYS alpha setting. Choose off to skip the block repeat. The second pass runs without the Stage 2 repeat. Preserve the original frame rate through the final save.

The [SelfRefine+ variant](../examples/experimental/stage2_derope_k3_rys_selfrefine.json) and [LoRA variant](../examples/experimental/stage2_derope_k3_rys_selfrefine_lora.json) each have an adjacent API graph and require [ComfyUI-SelfRefiningSamplerPlus](https://github.com/Alex240z/ComfyUI-SelfRefiningSamplerPlus). Only these SelfRefine+ examples need Alex240z’s external sampler. The additional Variable Clock LoRA is optional. See the [Variable Clock card](https://huggingface.co/MATLOWAI/MiniMax-H3-Variable-Clock) for updated comparisons.

CPU tests cover the split, repeat arithmetic, state cleanup, and reference timing. Run `python tests/test_stage2_clock.py` in the ComfyUI environment. The integration has not been benchmarked on a GPU.
