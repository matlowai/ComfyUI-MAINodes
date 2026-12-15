# H3 Uniform-Hold K=3 Fine-Band Clock

Attaches MiniMax-H3's `K=3` fine-band temporal RoPE splice (`t_scale = 0.50`, `keep_fine_bands = 3`) with automatic `handoff_sigma` switching to native stock RoPE on late detail steps.

## Fast 2-Step LCM Stage 2 (Exp 83/84/88)
- Pair with `H3AnimeHoldExpand` (`hold_factor=4, step_stride=2` for 12fps Anime; `hold_factor=2, step_stride=1` for 24fps Live-Action) and `SamplerCustomAdvanced` (`lcm` sampler).
- **Fast tier (`~55–58s` total HD):** `ManualSigmas = "0.571429, 0.333333, 0.0"` with `handoff_sigma = 0.40`, `rys_alpha = 0.0` (step 1 runs under K=3, step 2 hands off cleanly to stock RoPE in a single sampler node).
- **Ultra-Crisp tier (`~70s` total HD):** `ManualSigmas = "0.65, 0.571429, 0.333333, 0.0"`.
