"""Experimental Stage-2 DeRoPE Clock node: K=3 True Clock + Damped RYS Loop + Two-Pass Sigma Split.

Packages the measured Stage-2 DeRoPE winners into one clean, merge-ready node
without altering existing H3TrueClock graphs or widget order:

  1. Pop-free K=3 fine-band splice (default keep_fine_bands=3): keeps temporal
     RoPE Bands 0-2 (periods 3.8f, 6.7f, 11.9f — all sub-chunk under H3's
     17-frame VAE chunk) on the native stock grid, eliminating both chunk-start
     exposure flashes and 8-frame vertical camera oscillation.
  2. Zero-training damped RYS ("Repeat Your Self") middle-block loop: re-runs a
     middle block window once with a damped residual
     `h = h_save + alpha * (h_loop - h_save)` during Pass 1 only.
  3. Safe two-pass sigma splitter: splits an incoming SIGMAS schedule around
     `handoff_sigma` (default 0.65 -> splits Pika's 6-step schedule cleanly
     between 0.80 and 0.571 regardless of whether Pass 1 enters at 0.973,
     0.923, or 0.80) so Pass 2 runs pure native stock finishing with
     DisableNoise and zero compressed-RoPE ghosting.

See docs/STAGE2_CLOCK_GUIDE.md for recipes and docs/STAGE2_CLOCK_JOURNEY.md
for the ablation trail behind every default here.
"""
from __future__ import annotations

import json
import torch

RYS_PRESETS = [
    "16-32 (balanced, best w/ SelfRefine+)",
    "20-36 (fluid stride, best w/o SelfRefine+)",
    "off",
    "custom",
]

_RYS_LOOP = {
    "active": False,
    "start": 0,
    "end": 0,
    "alpha": 0.0,
}


def resolve_rys_window(preset: str, custom_start: int = 16, custom_end: int = 32, alpha: float = 0.20) -> tuple[int, int, float]:
    """Return `(start, end, alpha)` for the requested RYS loop preset."""
    a = max(0.0, min(0.5, float(alpha)))
    if preset == "off" or a <= 0.0:
        return (0, 0, 0.0)
    if preset.startswith("16-32"):
        return (16, 32, a)
    if preset.startswith("20-36"):
        return (20, 36, a)
    s = max(0, int(custom_start))
    e = max(s, int(custom_end))
    if e <= s:
        return (0, 0, 0.0)
    return (s, e, a)


def split_two_pass_sigmas(sigmas: torch.Tensor | None, handoff_sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a descending 1D sigma schedule into `(pass1_sigmas, pass2_sigmas)`.

    Pass 1 runs every step starting at `sigma >= handoff_sigma` (ending at the
    first knot strictly below `handoff_sigma`). Pass 2 begins at that exact
    handoff knot with DisableNoise and finishes down to 0.

    On Pika's 6-step grid `[1.0, 0.973, 0.923, 0.80, 0.571, 0.333, 0.0]` with
    `handoff_sigma = 0.65`:
      - Enter at 0.973 -> Pass 1 `[0.973, 0.923, 0.80, 0.571]` (3 steps), Pass 2 `[0.571, 0.333, 0.0]` (2 steps)
      - Enter at 0.923 -> Pass 1 `[0.923, 0.80, 0.571]` (2 steps), Pass 2 `[0.571, 0.333, 0.0]` (2 steps)
      - Enter at 0.800 -> Pass 1 `[0.80, 0.571]` (1 step), Pass 2 `[0.571, 0.333, 0.0]` (2 steps)
    """
    if sigmas is None or sigmas.numel() == 0:
        empty = torch.zeros(0, dtype=torch.float32)
        return empty, empty
    s = sigmas.reshape(-1)
    n = int(s.numel())
    if n <= 1 or handoff_sigma <= 0.0:
        return s.clone(), s[-1:].clone()
    cut = None
    for i in range(n):
        if float(s[i]) < float(handoff_sigma):
            cut = i
            break
    if cut is None:
        return s.clone(), s[-1:].clone()
    if cut == 0:
        # Entire schedule is already below handoff -> Pass 1 is a 0-step no-op, Pass 2 runs all steps
        return s[:1].clone(), s.clone()
    return s[:cut + 1].clone(), s[cut:].clone()


def _install_rys_loop_patch():
    """Chain a gated middle-block RYS loop onto MiniMaxH3Model._run_blocks, once.

    No-op unless `_RYS_LOOP["active"]` is armed by `_Stage2ClockSampler.sample()`
    and always disarmed in a `finally:` block."""
    import comfy.ldm.minimax.model as _mm
    from .motion import _has_patch

    if _has_patch(_mm.MiniMaxH3Model._run_blocks, "_h3_stage2_rys"):
        return
    prev_run = _mm.MiniMaxH3Model._run_blocks

    def patched_run(self, h, t_emb, mod_segments, layout, transformer_options):
        st = _RYS_LOOP
        ls, le, la = int(st["start"]), int(st["end"]), float(st["alpha"])
        if not st["active"] or le <= ls or la <= 0.0:
            return prev_run(self, h, t_emb, mod_segments, layout, transformer_options)

        device = h.device
        rope_freqs = _mm.rope_rotation_table(self.rope_freqs(layout.position_ids, device), h.dtype)
        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        n_blocks = len(self.blocks)
        ls = max(0, min(ls, n_blocks))
        le = max(ls, min(le, n_blocks))
        if le <= ls:
            return prev_run(self, h, t_emb, mod_segments, layout, transformer_options)

        def run_one(idx, blk, cur_h):
            transformer_options["block_index"] = idx
            if ("double_block", idx) in blocks_replace:
                def block_wrap(args):
                    return {
                        "img": blk(
                            args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                            transformer_options=args["transformer_options"], attention=args.get("attention"),
                        )
                    }
                return blocks_replace[("double_block", idx)](
                    {
                        "img": cur_h, "t_emb": t_emb, "mod_segments": mod_segments, "rope_freqs": rope_freqs,
                        "layout": layout, "transformer_options": transformer_options,
                    },
                    {"original_block": block_wrap},
                )["img"]
            return blk(cur_h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)

        # Prelude + first pass through middle window [0 .. le-1]
        for i in range(le):
            h = run_one(i, self.blocks[i], h)

        # Damped RYS repeat of middle window [ls .. le-1]
        h_save = h
        for i in range(ls, le):
            h = run_one(i, self.blocks[i], h)
        h = h_save + la * (h - h_save)

        # Coda [le .. n_blocks-1]
        for i in range(le, n_blocks):
            h = run_one(i, self.blocks[i], h)
        return h

    patched_run._h3_stage2_rys = True
    patched_run._h3_prev = prev_run
    _mm.MiniMaxH3Model._run_blocks = patched_run


class _Stage2ClockSampler:
    """Sampler wrapper that arms K-band True Clock + optional RYS loop for Pass 1 only."""

    def __init__(self, inner, spans, fine_bands: int, loop_start: int, loop_end: int, loop_alpha: float):
        self.inner = inner
        self.spans = spans
        self.fine_bands = int(fine_bands)
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.loop_alpha = float(loop_alpha)

    def max_denoise(self, model_wrap, sigmas):
        return self.inner.max_denoise(model_wrap, sigmas)

    def sample(self, *args, **kwargs):
        from .motion import _TRUE_CLOCK
        _TRUE_CLOCK["spans"] = self.spans
        _TRUE_CLOCK["fine_bands"] = self.fine_bands
        _TRUE_CLOCK["suppress"] = False
        _RYS_LOOP["active"] = self.loop_end > self.loop_start and self.loop_alpha > 0.0
        _RYS_LOOP["start"] = self.loop_start
        _RYS_LOOP["end"] = self.loop_end
        _RYS_LOOP["alpha"] = self.loop_alpha
        try:
            return self.inner.sample(*args, **kwargs)
        finally:
            _TRUE_CLOCK["spans"] = None
            _TRUE_CLOCK["fine_bands"] = 0
            _TRUE_CLOCK["suppress"] = False
            _RYS_LOOP["active"] = False
            _RYS_LOOP["start"] = 0
            _RYS_LOOP["end"] = 0
            _RYS_LOOP["alpha"] = 0.0


class H3Stage2Clock:
    """Experimental Stage-2 DeRoPE clock node: K=3 True Clock + damped RYS loop + two-pass sigma split."""

    DESCRIPTION = (
        "EXPERIMENTAL Stage-2 DeRoPE clock: pairs pop-free K=3 True Clock "
        "(keeps intra-chunk RoPE Bands 0-2 on the stock grid), an optional "
        "zero-training damped RYS middle-block loop, and an automatic two-pass "
        "sigma split (Pass 1 high-sigma structure with clock+RYS -> Pass 2 pure "
        "native stock finishing below handoff_sigma with DisableNoise).\n\n"
        "Wire pass1_sampler + pass1_sigmas into SamplerCustomAdvanced #1. "
        "Wire your stock model + base sampler (euler) + DisableNoise + "
        "pass2_sigmas into SamplerCustomAdvanced #2. Works with NO LoRA out of "
        "the box, with K=3 clock LoRAs, and with SelfRefiningSamplerPlus "
        "(perturb_strength_scale=1.0). See docs/STAGE2_CLOCK_GUIDE.md."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": ("SAMPLER",),
                "hold_map": ("STRING", {"default": "", "forceInput": True}),
                "keep_fine_bands": ("INT", {
                    "default": 3, "min": 0, "max": 4,
                    "tooltip": "Leading high-frequency temporal RoPE bands kept on the stock grid. 3 = pop-free & zero vertical buzz (recommended); 2 = legacy run_f default.",
                }),
                "rys_window": (RYS_PRESETS, {
                    "default": RYS_PRESETS[0],
                    "tooltip": "Zero-training damped middle-block loop window during Pass 1. Use 16-32 with SelfRefine+ (default) or 20-36 without SelfRefine+ for freer stride.",
                }),
                "rys_alpha": ("FLOAT", {
                    "default": 0.20, "min": 0.0, "max": 0.50, "step": 0.05,
                    "tooltip": "Residual blend weight for the RYS middle-block repeat (0.20 recommended; 0.0 disables loop).",
                }),
            },
            "optional": {
                "sigmas": ("SIGMAS",),
                "handoff_sigma": ("FLOAT", {
                    "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Split threshold between Pass 1 (clock+RYS, sigma >= handoff) and Pass 2 (pure stock finishing, sigma < handoff). Default 0.65 cleanly hands off at 0.571 on Pika 6-step.",
                }),
                "custom_loop_start": ("INT", {"default": 16, "min": 0, "max": 50}),
                "custom_loop_end": ("INT", {"default": 32, "min": 0, "max": 50}),
            },
        }

    RETURN_TYPES = ("SAMPLER", "SIGMAS", "SIGMAS", "STRING")
    RETURN_NAMES = ("pass1_sampler", "pass1_sigmas", "pass2_sigmas", "report")
    FUNCTION = "wrap"
    CATEGORY = "sampling/custom_sampling/samplers"

    @classmethod
    def IS_CHANGED(cls, *a, **k):
        return float("nan")

    def wrap(
        self,
        sampler,
        hold_map,
        keep_fine_bands=3,
        rys_window=RYS_PRESETS[0],
        rys_alpha=0.20,
        sigmas=None,
        handoff_sigma=0.65,
        custom_loop_start=16,
        custom_loop_end=32,
    ):
        from .motion import (
            _TRUE_CLOCK,
            _install_fine_band_patch,
            _install_guide_layout_patch,
            _install_true_clock_patch,
            true_clock_spans,
        )

        holds = json.loads(hold_map)["holds"]
        spans = true_clock_spans(holds)
        k = int(keep_fine_bands)
        ls, le, la = resolve_rys_window(rys_window, custom_loop_start, custom_loop_end, rys_alpha)

        _install_true_clock_patch()
        _install_guide_layout_patch()
        if k > 0:
            _install_fine_band_patch()
        if le > ls and la > 0.0:
            _install_rys_loop_patch()

        # Arm immediately because ComfyUI builds PackedLayout in extra_conds BEFORE sampler.sample runs.
        _TRUE_CLOCK["spans"] = spans
        _TRUE_CLOCK["fine_bands"] = k
        _TRUE_CLOCK["suppress"] = False

        p1_sigmas, p2_sigmas = split_two_pass_sigmas(sigmas, handoff_sigma)
        n_p1 = max(0, int(p1_sigmas.numel()) - 1)
        n_p2 = max(0, int(p2_sigmas.numel()) - 1)
        rys_str = f"blocks {ls}..{le} (alpha={la:.2f})" if (le > ls and la > 0.0) else "off"
        report = (
            f"H3Stage2Clock: K={k}, RYS={rys_str}, tokens={len(spans)}, "
            f"world={len(holds)}f, pass1={n_p1}st, pass2={n_p2}st (handoff<{handoff_sigma:.2f})"
        )
        wrapped = _Stage2ClockSampler(sampler, spans, k, ls, le, la)
        return (wrapped, p1_sigmas, p2_sigmas, report)


NODE_CLASS_MAPPINGS = {
    "H3Stage2Clock": H3Stage2Clock,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3Stage2Clock": "H3 Stage-2 Clock (K=3 + RYS Two-Pass)",
}
