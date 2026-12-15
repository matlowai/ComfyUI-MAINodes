# H3 Auto-Burst Binary Inpaint Mask

Programmatically detects the highest-jerk 4-frame compressed burst tokens in a Stage-1 MiniMax-H3 clip and emits a strictly binary `0/1` latent `noise_mask` (zero human masking) so Stage 2 can re-roll smeared/floating-limb burst tokens (`σ = 0.923 -> 0.571`) while pinning clean 1-frame anchors.

## Wiring (Exp 84 Grand Stack, ~86–91s HD)
1. Wire Stage-1 frames into `H3AutoBurstInpaintMask` → attach mask to `H3V2VInit` latent → run high-sigma infill (`0.923 -> 0.571`).
2. Pass through **`H3StripNoiseMask`** to remove the mask cleanly.
3. Run full-frame 2-step LCM polish (`0.571429 -> 0.333333 -> 0.0`) + **`H3AntiBrickVAEDecode`**.
