"""Self-attention masks for dials: a dial, or a second prompt, that only part of the picture reads.

The prompt goes into the model twice: once as written, once with the dial added (or as another prompt altogether). Both
copies sit at the same text positions and never see each other. Every picture token then reads a mix of the two, set by
the mask: with gate g it reads the second copy with weight g and the first with 1 - g. The mix happens inside the softmax,
as log(g) and log(1 - g) added to the attention scores, so each token's attention still sums to 1:

    gate 1 everywhere   the plain dial, on every token
    gate 0 everywhere   no dial

The bias depends only on (token, which copy), so it is written as a few extra channels on the queries and keys and any exact
attention kernel applies it. `attention_bias`, `mask_tokens` and `Region` are shared by every family; the class below
runs them on Ideogram 4.6, magi2.py on MAGI-2.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn.functional as F

from comfy.patcher_extension import WrappersMP

from . import blocks, core, families, words

KEY = "mai_dial_regions"  # transformer_options: the model's regions; also the wrapper's key
OFF = -60.0               # exp(-60): a copy this far down gets no attention
MAX_REGIONS = 7           # 8 extra channels: the prompt itself and 7 more


@dataclass
class Region:
    label: str
    terms: list = field(default_factory=list)  # [(vec, strength, envelope curve or None)]: the dial shift of the copy
    prompt: Any = None                         # another prompt's features; None: a copy of the prompt being rendered
    mask: Optional[torch.Tensor] = None        # [H, W] or [frames, H, W], 0..1; None: everywhere
    amount: float = 1.0
    first: int = 0                             # model blocks that read the copy
    last: int = 10 ** 6
    options: dict = field(default_factory=dict)  # what only one family reads (clip time, audio)
    words: dict = field(default_factory=dict)  # {word: words.word_prompt()}: the mask comes from the model's attention to these

    def shift(self, progress):
        """The copy's dial shift at this point of the sampling (0..1), or None."""
        parts = [vec.double() * (s * (1.0 if curve is None else float(curve(progress)))) for vec, s, curve in self.terms]
        return sum(parts).float() if parts else None


def frame_spans(count, frames):
    """Which pictures of a mask clip each latent frame covers: the first latent frame is the first picture, the others
    share the rest equally (Wan-style VAEs)."""
    if frames == 1:
        return [(0, count)]
    step = (count - 1) / (frames - 1)
    return [(0, 1)] + [(1 + step * i, 1 + step * (i + 1)) for i in range(frames - 1)]


def mask_tokens(mask, frames, height, width):
    """A mask at any size -> [frames * height * width] gates: area average over each token; a clip mask also over time."""
    m = mask.detach().float().cpu()
    m = m[:, 0] if m.ndim == 4 and m.shape[1] == 1 else m
    m = m[None] if m.ndim == 2 else m
    if m.ndim != 3 or not m.numel():
        raise ValueError(f"the mask must be [height, width] or [frames, height, width], got {tuple(mask.shape)}")
    if not torch.isfinite(m).all():
        raise ValueError("the mask has values that are not numbers")
    m = F.interpolate(m.clamp(0, 1)[:, None], size=(height, width), mode="area")[:, 0]
    if len(m) == 1:
        m = m.expand(frames, -1, -1)
    elif len(m) != frames:
        def average(a, b):
            lo = min(int(a), len(m) - 1)
            return m[lo:max(lo + 1, min(len(m), math.ceil(b - 1e-6)))].mean(0)
        m = torch.stack([average(a, b) for a, b in frame_spans(len(m), frames)])
    return m.reshape(-1).clamp(0, 1)


def share(gates):
    """[regions, tokens] gates -> [regions + 1, tokens] shares, the prompt itself first. Where regions overlap by more than
    1 in all, they split the token between them."""
    total = gates.sum(0)
    gates = gates / total.clamp_min(1.0)
    return torch.cat(((1 - gates.sum(0, keepdim=True)).clamp(0, 1), gates))


def log_share(shares):
    return torch.where(shares > 1e-6, shares.clamp_min(1e-6).log(), OFF)


def channels(groups):
    return 8 * math.ceil(groups / 8)


def attention_bias(length, copies, readers, device=None):
    """-> (query channels, key channels), each [length, 8]: their product is the bias to add to the attention scores.

    copies: [(first, last)] rows of each prompt copy, the prompt itself first. readers: [(first, last, shares)] with
    shares [copies, rows]. Rows named in neither (references) read the prompt itself."""
    n = len(copies)
    q = torch.zeros(length, channels(n), device=device)
    k = torch.zeros_like(q)
    q[:, 1:n] = OFF
    for i, (a, b) in enumerate(copies):
        k[a:b, i] = 1
        q[a:b, :n] = OFF
        q[a:b, i] = 0
    for a, b, shares in readers:
        q[a:b, :n] = log_share(shares.to(q)).T
    return q, k


def progress(options):
    """How far the sampling is, 0 at the first step and 1 at the last (as step envelopes count it)."""
    sigmas = options.get("sample_sigmas")
    if sigmas is None or len(sigmas) < 3:
        return 0.0
    now, steps = float(options["sigmas"].flatten()[0]), len(sigmas) - 1
    return int((sigmas[:-1].float().cpu() - now).abs().argmin()) / (steps - 1)


class Ideogram4Regions:
    """Diffusion-model wrapper: packs the prompt copies next to the prompt and biases the attention of the call."""

    def __call__(self, executor, *args, **kwargs):
        args = list(args)
        options = blocks.call_options(args, kwargs)
        regions = options.get(KEY)
        context = args[2] if len(args) > 2 else kwargs.get("context")
        if not regions or context is None:
            return executor(*args, **kwargs)
        if options.get("seamless_tiling"):
            raise ValueError("a self-attention mask cannot be combined with seamless tiling")
        if "optimized_attention_override" in options:
            raise ValueError("a self-attention mask needs the model's own attention; remove the attention patch before it")
        dm, point, call = executor.class_obj, progress(options), {}
        shifts = [r.shift(point) for r in regions]
        original = type(dm)._backbone

        def backbone(features, refs, image, t, positions, text_mask, grid, transformer_options={}):
            batch, n = features.shape[:2]
            copies, rows, at, masks = [features], [(0, n)], [positions[:n]], [text_mask]
            for region in regions:
                f = features
                if region.prompt is not None:
                    f = region.prompt.to(features)
                    f = f[:, :f.shape[1] - dropped_tokens(refs)]
                    f = f.expand(batch, -1, -1)
                rows.append((rows[-1][1], rows[-1][1] + f.shape[1]))
                copies.append(f)
                at.append(torch.arange(f.shape[1], device=positions.device).view(-1, 1).expand(-1, 3).to(positions))
                if text_mask is not None:
                    masks.append(text_mask if region.prompt is None else text_mask.new_ones(batch, f.shape[1]))
            length = rows[-1][1] + (refs.shape[1] if refs is not None else 0) + image.shape[1]
            gates = torch.stack([gate(r, *grid, i, options, batch) for i, r in enumerate(regions)])  # [regions, batch, tokens]
            if words.TAP in options:
                options[words.TAP]["grid"] = grid
            call.update(rows=rows, length=length, tokens=image.shape[1], gates=gates, bias={})
            return original(dm, torch.cat(copies, 1), refs, image, t, torch.cat([*at, positions[n:]]),
                            None if text_mask is None else torch.cat(masks, 1), grid, transformer_options=transformer_options)

        def gate(region, height, width, i, options, batch):
            g = torch.ones(height * width) if region.mask is None else mask_tokens(region.mask, 1, height, width)
            g = (g * region.amount).expand(batch, -1).clone()
            if region.prompt is not None:  # another prompt replaces the positive prompt only
                kinds = options.get("cond_or_uncond") or [0]
                g.view(len(kinds), -1, g.shape[1])[[k != 0 for k in kinds]] = 0
            return g

        def add_shifts(module, inputs, out):
            for (a, b), shift in zip(call["rows"][1:], shifts):
                if shift is not None:
                    out[:, a:b] += shift.to(out)
            return out

        def bias(block, device, dtype):
            live = tuple(r.first <= block <= r.last for r in regions)
            if live not in call["bias"]:
                keep = torch.tensor(live, dtype=torch.float32)[:, None]
                end = call["length"]
                made = [attention_bias(end, call["rows"], [(end - call["tokens"], end, share(call["gates"][:, b] * keep))], device)
                        for b in range(call["gates"].shape[1])]
                call["bias"][live] = [torch.stack(side)[:, None].to(dtype) for side in zip(*made)]
            return call["bias"][live]

        def attend(func, q, k, v, heads, mask=None, **kw):
            b, _, length, dim = q.shape
            scale = dim ** -0.5
            tap = options.get(words.TAP)
            if tap is not None:
                step = min(range(len(tap["sigmas"])), key=lambda i: abs(tap["sigmas"][i] - float(options["sigmas"].flatten()[0])))
                kinds = options.get("cond_or_uncond") or [0]
                keep = [i for i in range(b) if kinds[i * len(kinds) // b] == 0]
                for (word, (first, last)), (start, _) in zip(tap["words"], call["rows"][1:]):
                    if keep:
                        tap["maps"][(word, step, kw["transformer_options"]["block_index"])] = words.share_of_word(
                            q[keep], k[keep], call["rows"][0], (start + first, start + last), (length - call["tokens"], length), scale).mean(0).cpu()
            extra_q, extra_k = bias(kw["transformer_options"]["block_index"], q.device, torch.float32)
            extra = extra_q.shape[-1]
            q = torch.cat((q, (extra_q / scale).to(q.dtype).expand(b, heads, -1, -1)), -1)
            k = torch.cat((k, extra_k.to(k.dtype).expand(b, heads, -1, -1)), -1)
            out = F.scaled_dot_product_attention(q, k, F.pad(v, (0, extra)), attn_mask=mask, scale=scale)[..., :dim]
            return out.transpose(1, 2).reshape(b, length, heads * dim)

        options = {**options, "optimized_attention_override": attend}
        if "transformer_options" in kwargs:
            kwargs["transformer_options"] = options
        else:
            args[next(i for i in reversed(range(len(args))) if isinstance(args[i], dict))] = options
        handle = dm.llm_cond_proj.register_forward_hook(add_shifts)
        dm.__dict__["_backbone"] = backbone
        try:
            return executor(*args, **kwargs)
        finally:
            del dm.__dict__["_backbone"]
            handle.remove()


def dropped_tokens(refs):
    """How many trailing prompt tokens Ideogram 4.6 drops when it reads references."""
    if refs is None:
        return 0
    from comfy.ldm.ideogram4.model import ASSISTANT_PROMPT_TOKENS
    return ASSISTANT_PROMPT_TOKENS


def add_regions(model, regions):
    """A clone of a ComfyUI MODEL with these regions on top of the ones it has."""
    family = families.of_model(model)
    families.require(family, "mask")
    m = model.clone()
    options = m.model_options["transformer_options"] = dict(m.model_options.get("transformer_options", {}))
    options[KEY] = [*options.get(KEY, []), *regions]
    if len(options[KEY]) > MAX_REGIONS:
        raise ValueError(f"at most {MAX_REGIONS} masked dials or prompts on one model, got {len(options[KEY])}")
    m.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, KEY)
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, Ideogram4Regions())
    m.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, KEY)
    if any(r.words for r in options[KEY]):
        m.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, KEY, words.Scout(KEY))
    return m


def rack_region(applied, holds, specs, mask, amount=1.0, found=None):
    """The rack's post rows as one region: holds and envelopes work as in a rack without a mask."""
    from . import envelopes
    if any(d["mode"] != "post" for _, d, _ in applied):
        raise ValueError("a masked rack takes post-refiner dials only: a pre-refiner (LoRA file) dial changes the weights every token reads")
    if holds:
        combined, _ = core.rack_hold_shift(applied, holds)
        terms = [(combined["vec"], 1.0, None)]
    else:
        terms = [(d["vec"], s, None if spec is None else envelopes.envelope_curve(spec)) for (_, d, s), spec in zip(applied, specs)]
    return Region(" + ".join(label for label, _, _ in applied), terms, mask=mask, amount=amount, words=found or {})
