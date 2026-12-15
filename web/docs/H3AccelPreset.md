# H3 Acceleration Preset

One-dropdown preset switcher for **MiniMax-H3** combining Base 20-step Dense, **LiteCa** (`~1.9–2.3×`), **Comfy-Kitchen INT8** (`~1.25×`), fixed **Spark-Attn** (`~1.44×` / `~2.7×` with LiteCa), **Sol-Attn**, **Pika H3 Flex 6-step**, and **AnyFlow 2.0 4-step** (`~4.9×` / `~6.7×` with Spark).

## Quick start
Load [`examples/h3_accel_presets_playground.json`](https://github.com/matlowai/ComfyUI-MAINodes/blob/experimental/examples/h3_accel_presets_playground.json), pick a preset from the dropdown, and queue. Outputs patched `model`, matched `sigmas`, `cfg`, and a human-readable `preset_info` summary.

Benchmark clips & metrics: [`MATLOWAI/minimax-h3-accel-bench-20261214`](https://huggingface.co/datasets/MATLOWAI/minimax-h3-accel-bench-20261214).
