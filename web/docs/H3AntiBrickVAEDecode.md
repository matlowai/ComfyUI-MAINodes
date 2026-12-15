# H3 Anti-Brick VAE Decode

Decodes MiniMax-H3 video latents and runs a `~15ms` GPU Float32 seam-lift (`vit16_seam_lift_torch`) that removes the `16×16` disjoint patch grid produced by MiniMax-H3's `ViT3DDecoder` unpatchify layer while preserving sharp ink lines and fine detail.

## Recommended placement
- **After Stage 1** (before Stage-2 `VAEEncode`): prevents Stage 2 from re-baking Stage-1 brick seams.
- **After Stage 2** (before `MAIVideoOut` at `crf=12`): delivers clean flat skies and gradients.

## Defaults (Exp 82/83/87/88 verified)
`patch=16`, `radius=6`, `tau=0.055`, `passes=2`, `seam_smooth=0.25`.
