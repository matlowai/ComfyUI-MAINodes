# H3 AnyFlow 2.0 Sigmas

Generates the exact 4-step flow-matching sigma schedule paired with **`H3AnyFlow2LoRA`** for MiniMax-H3 (`T2VA`, `FL2VA`, `Ref2VA`).

Wire directly into `SamplerCustomAdvanced` (`sigmas`) alongside `BasicGuider` (`CFG = 1.0`, `euler` sampler).
