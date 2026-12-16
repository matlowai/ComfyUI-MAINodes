# Turbo Unclamp

Loads a **MOSS-Image**, **MiniMax H3**, **Krea 2**, or **Ideogram 4.6** Turbo LoRA dynamically in FP32 and breaks few-step Turbo mode collapse at **0 extra denoising steps** with a single Step-1 scalar (`mean_clamp`), on-the-fly QR-SVD pruning, or Step-1 quality grafting (`graft_lora_name`, including `(native_base)`).

## Why it works
In few-step distilled DiTs, late-block LoRA layers collapse to effective rank ~1 and use their right singular vector `v1` as a Step-1 AdaLN detector. On Step 1, the activation entering AdaLN-modulated layers splits into three parts:

- **S** (`shift(sigma)`): the pure timestep carrier that drives fast 4-step sharpening.
- **M** (`mean(h - shift)`): the spatially pooled visual token mean — **the sole driver of seed clone collapse**.
- **D** (`dev(h - shift)`): per-token spatial structure and fine detail.

Scaling only **M** down on Step 1 via `mean_clamp` restores wide cross-seed compositional, lighting, and pose diversity while keeping full 4-step sharpness and typography intact.

## Controls
- **lora_name**: Any standard `.safetensors` MOSS-Image, MiniMax H3, Krea 2, or Ideogram 4.6 Turbo LoRA (including low-rank SVD diffs extracted from full-weight Krea 2 Turbo). Applied dynamically via FP32 hooks so `int8_convrot` base weights never suffer orthogonal re-quantization noise.
- **mean_clamp**: Step-1 `M` scale (`1.0` = exact bit-for-bit unmodified Turbo; **`0.25`** = recommended balance of variety and crispness on shift-AdaLN DiTs; `0.0` = maximum variety at 4 steps). On zero-shift Ideogram 4.6, leave at `1.0` and use `graft_lora_name = "(native_base)"` on Steps 2–5 instead.
- **max_rank**: On-the-fly exact QR-SVD rank truncation (`0` = keep original rank; `1` = Rank-1 fast path; `4` = Rank-4).
- **min_block**: Skip early blocks (`0` = all blocks; `21` or `25` on MOSS-Image gives a ~1.5x speedup and matches the 1.8–2.2 MB minimal circuit; `28` on MiniMax H3; `14` on Krea 2 for late-block unclamp).
- **proj_mode** *(advanced)*: `all`, `ffn_only` (late-block FFN denoising core only), or `attn_only`.
- **clamp_mode** *(advanced)*: `adaln_projs` (default, cleanest) clamps `q/k/v/qkv` + `ffn_up_gate`/`fc1`; `all_projs` also clamps output projections for maximum spread.
- **graft_lora_name / graft_start_step** *(advanced)*: Hot-swaps to a second refinement LoRA on later steps (e.g., unclamped 4-step Rank-1 on Steps 1–2 grafted into 8-step Rank-4 on Steps 3–5), or set to **`(native_base)`** to drop Turbo cleanly from `graft_start_step` onward (Ideogram 4.6 5-step Native Graft).
