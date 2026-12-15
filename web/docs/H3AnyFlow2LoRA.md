# H3 AnyFlow 2.0 LoRA (Safetensors)

Loads a `.safetensors` **AnyFlow 2.0** 4-step MiniMax-H3 LoRA (`T2VA` or `Ref2VA`) cleanly inside ComfyUI without permanent global class monkey-patches.

## What it handles automatically
- Converts diffusers `[value; gate]` AdaLN ordering to ComfyUI's `[gate; value]` layout.
- Scopes the 128-basis horizon final-layer head strictly to the cloned model (`model.clone()`), so unrelated models in the same ComfyUI session stay untouched.

## Weights & pairing
- Download safetensors AnyFlow 2.0 LoRAs from [`dc-ai/AnyFlow2-LoRA-Collections`](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) into `models/loras/`.
- Pair with **`H3AnyFlow2Sigmas`** (4 steps, CFG `1.0`) or select an AnyFlow 2.0 preset directly in **`H3AccelPreset`**.
