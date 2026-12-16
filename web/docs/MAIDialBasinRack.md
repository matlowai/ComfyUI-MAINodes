# Basin Dial Rack

Steers Step-1 residual-stream **basins** (orthogonal composition, framing, and lighting local minima) across 8 DiT families — **MOSS-Image**, **MiniMax H3 / H3-Image / HyperFlow**, **Krea 2**, **Ideogram 4.6**, **Z-Image**, **Qwen-Image 2.1**, **LTX-2.5 AV**, and **FLUX.2-Klein-9B** — using a compact `.basin.safetensors` file, with zero teacher runs at inference.

## Basin files
Place compiled `.basin.safetensors` files in `models/loras/dials/basins/` (or anywhere in `models/loras/dials/` ending in `.basin.safetensors`). Basin files can be compiled either from counterfactual Base-vs-Turbo rollouts or from zero-base-rollout Cross-Turbo PCA across community Turbo LoRAs.

Spatial bases are stored on a coarse `4x4` grid and bilinearly interpolated to the live latent resolution at runtime, so one file transfers across aspect ratios (`1024x1024`, `832x1216`, etc.) without recalibration.

## Three ways to steer
1. **Manual sliders (`dial_1` .. `dial_6`)**: Push a fixed seed cleanly across distinct sharp local minima.
2. **Permute corner (`permute_corner = 0..7`)**: Deterministically visits all `2^3 = 8` sign corners (`±permute_scale` across axes 1–3) on a locked seed—ideal for quick batch contact-sheet exploration. Set `-1` to disable.
3. **Auto-Spread (`auto_spread_radius > 0`)**: Draws a deterministic vector keyed by `auto_spread_seed` (wire your sampler seed) for automatic per-seed variety with zero extra NFEs.

## Combining with Turbo Unclamp
Chain **Turbo Unclamp (`mean_clamp = 0.25`)** → **Basin Dial Rack (`strength = 2.0–2.5`)** → **KSampler** (and optionally **Dial Rack** for prompt-space dials). Leaving `mean_clamp = 1.0` keeps the Turbo Step-1 attractor clamped and resists basin steering; unclamping `M` to `0.25` lets `strength = 2.0–2.5` hop cleanly between distinct sharp local minima. Multi-block basin files are automatically normalized by `1 / sqrt(num_blocks)` so one strength scale works consistently across single-block and multi-block files.
