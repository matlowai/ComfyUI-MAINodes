"""One entry per model family: everything the dials need to know about a model, in one place.

To add a model: write its Family entry here, then run `python tests/test_dial_families.py`. The test lists every feature
the new family neither supports nor explains, and docs come from `support_table()`.

A family without a ComfyUI MODEL (MAGI-2 runs in its own sampler pack) has no `classes`; its nodes are in magi2_nodes.py.
"""
import collections
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

# One model family's prompt path. pre: Linear whose bias a pre dial shifts (None: post dials only). post: module whose
# output a post dial shifts. refine(dm, tokens): [n, dim] from the pre seam's output (the encoder output when there is no
# pre seam) to the post seam's output. cached: extra_conds refines the prompt once, so the DiT's context is the post seam.
# clip_type: the CLIPLoader type that loads this family's text encoder (how a UI reads the family off a graph).
TextPath = collections.namedtuple("TextPath", "family pre post refine cached clip_type")


def _moss_refine(dm, x):  # TextEmbedder.forward after its proj; text rope positions 0..n-1, as without references
    pe = dm.rope(0, 0, x.shape[0], x.device)
    x = x[None]
    for block in dm.text_embedder.blocks:
        x = block(x, pe)
    return x[0]


def _ig46_refine(dm, x):  # Ideogram 4 / 4.6: RMSNorm + linear projection directly into the DiT stream (no refiner blocks)
    return dm.llm_cond_proj(dm.llm_cond_norm(x))


@dataclass(frozen=True)
class Reader:
    """How a family's text encoder reads a picture or a clip. encode(clip, text, item) -> (context [n, dim], bool mask of
    the text rows that have seen the item); item None is a plain text."""
    encode: Callable
    framings: dict
    kinds: tuple = ("pictures",)


def _h3_read(clip, text, item=None):
    kwargs = {} if item is None else {"minimax_ref_items": [item]}
    ctx, extra = clip.encode_from_tokens_scheduled(clip.tokenize(text, **kwargs))[0]
    ctx = ctx[0]
    if item is None:
        return ctx, torch.ones(ctx.shape[0], dtype=torch.bool)
    tags = extra.get("minimax_token_tags")
    if tags is None:
        raise ValueError("reference dial requires minimax_token_tags from the H3 text encoder")
    mask = torch.as_tensor(tags).reshape(-1).cpu() == 1
    if not mask.any():
        raise ValueError("reference dial needs at least one text token (minimax_token_tags == 1)")
    return ctx, mask


def _ig46_read(clip, text, item=None):
    """Qwen3-VL puts the picture before the text of the user turn and reads left to right, so the rows after the picture are
    the ones that have seen it. One <|image_pad|> token becomes as many rows as the picture has patches."""
    if item is None:
        ctx = clip.encode_from_tokens_scheduled(clip.tokenize(text))[0][0][0]
        return ctx, torch.ones(ctx.shape[0], dtype=torch.bool)
    tokens = clip.tokenize(text, images=[item["data"]])
    row = next(iter(tokens.values()))[0]
    at = [i for i, t in enumerate(row) if isinstance(t[0], dict)]
    if len(at) != 1:
        raise ValueError("this text encoder did not read the picture: load Qwen3-VL-8B with its vision weights as type ideogram4")
    ctx = clip.encode_from_tokens_scheduled(tokens)[0][0][0]
    after = len(row) - at[0] - 1
    if ctx.shape[0] <= len(row) or after < 1:
        raise ValueError(f"the picture took no rows in the prompt ({ctx.shape[0]} rows from {len(row)} tokens)")
    mask = torch.zeros(ctx.shape[0], dtype=torch.bool)
    mask[-after:] = True
    return ctx, mask


def _ig46_text_rows(dm, context, kwargs):
    """The text rows of the packed [text, references, image] sequence; with references the model drops the trailing
    assistant tokens of the prompt."""
    n = context.shape[1]
    if kwargs.get("ref_latents") and dm.ref_latent_proj is not None:
        from comfy.ldm.ideogram4.model import ASSISTANT_PROMPT_TOKENS
        n -= ASSISTANT_PROMPT_TOKENS
    return 0, n


FEATURES = {
    "pairs": "Make Dial from prompt pairs",
    "pictures": "Make Dial from pictures",
    "videos": "Make Dial from videos",
    "envelopes": "strength over the sampling steps",
    "blocks": "strength per model block",
    "time": "strength over clip time",
    "mask": "self-attention mask (a dial or a second prompt in part of the picture)",
    "probes": "probe bank (dial editor and influence wheel)",
    "turbo": "Turbo Unclamp",
    "basins": "Basin Dial Rack",
}
YES = True
STILL = "makes one still picture, so there is no clip time"


@dataclass(frozen=True)
class Family:
    name: str
    text: TextPath
    support: dict                                   # feature -> True, or the reason it is missing
    classes: tuple = ()                             # ComfyUI diffusion model classes
    blocks: Optional[str] = None                    # the module list of the model's blocks
    n_blocks: Optional[int] = None                  # for the rack UI before the first run
    text_rows: Optional[Callable[[Any, Any, dict], tuple]] = None  # (dm, context, kwargs) -> (first, last) text row
    reader: Optional[Reader] = None
    notes: str = field(default="", compare=False)


H3_PATH = TextPath("MiniMax H3", "condition_proj", "token_refiner", lambda dm, x: dm.token_refiner(x), True, "minimax")

FAMILIES = {f.name: f for f in (
    Family(
        "MiniMax H3", H3_PATH,
        # MiniMaxH3ImageModel: MiniMax's image fine-tune of the same stack without the audio stream. H3 dials load on it (2026-11-12;
        # the day-night dial steered it at about 3x the video strength). HyperFlowModel: HyperFlow H3 Flash
        # (VideoRebirthAI/hyperflow-h3-flash, loaded by ComfyUI-HyperFlow-Flash): the H3 stack with a two-time (t, r) time
        # embedder and the same prompt path. H3 dials steered it on 2026-11-17 (one seed each: ink wash 2, day/night +1.5 and
        # -1.5, an impact frame pulse at 4.5; motion +1.5 replaced the scene). Safetensors loader only tested.
        classes=("MiniMaxH3Model", "MiniMaxH3ImageModel", "HyperFlowModel"),
        blocks="blocks", n_blocks=50,
        reader=Reader(_h3_read, {
            "content": "A video of the subject in <Picture 1>.",
            "look": "A video with the colours, light and look of <Picture 1>.",
            "bare": "A video of <Picture 1>.",
        }, ("pictures", "videos")),
        support={"pairs": YES, "pictures": YES, "videos": YES, "envelopes": YES, "blocks": YES, "time": YES,
                 "mask": "use H3 Brick Dials (MAINodes/KVDeck Text Bricks), which mixes masked prompts into H3's self-attention",
                 "probes": YES, "turbo": YES, "basins": YES}),
    Family(
        "MOSS-Image", TextPath("MOSS-Image", "text_embedder.proj", "text_embedder", _moss_refine, False, "moss_image"),
        classes=("MOSSImage",),
        support={"pairs": YES, "pictures": "its text encoder's picture input is not wired up yet", "videos": STILL, "envelopes": YES,
                 "blocks": "not wired up yet", "time": STILL, "mask": "not wired up yet", "probes": "no probe bank made yet",
                 "turbo": YES, "basins": YES}),
    Family(
        # txtfusion has no biased projection up front; txtmlp ends in a Linear, so a post dial equals a txtmlp.3 bias diff
        "Krea 2", TextPath("Krea 2", None, "txtmlp", lambda dm, x: dm.txtmlp(dm.txtfusion(dm._unpack_context(x[None])))[0], False, "krea2"),
        classes=("SingleStreamDiT",),
        support={"pairs": YES, "pictures": "its text encoder's picture input is not wired up yet", "videos": STILL, "envelopes": YES,
                 "blocks": "not wired up yet", "time": STILL, "mask": "not wired up yet", "probes": "no probe bank made yet",
                 "turbo": YES, "basins": YES}),
    Family(
        # llm_cond_norm has no bias and llm_cond_proj is the final biased Linear before text_mask, so a post dial equals a llm_cond_proj.bias diff
        "Ideogram 4.6", TextPath("Ideogram 4.6", None, "llm_cond_proj", _ig46_refine, False, "ideogram4"),
        classes=("Ideogram4Transformer2DModel",),
        blocks="layers", n_blocks=34, text_rows=_ig46_text_rows,
        reader=Reader(_ig46_read, {
            "content": "A picture of the subject in the image above.",
            "look": "A picture with the colours, light and look of the image above.",
            "bare": "The image above.",
        }),
        support={"pairs": YES, "pictures": YES, "videos": STILL, "envelopes": YES, "blocks": YES, "time": STILL, "mask": YES,
                 "probes": "no probe bank made yet", "turbo": YES, "basins": YES}),
    Family(
        # The dial is added to the Qwen3.5-27B features that MAGI-2's text_embedder (one Linear) reads. That equals a shift
        # after the Linear, and keeps the file at 5120 numbers where the four residual streams would take 24576.
        "MAGI-2", TextPath("MAGI-2", None, "text_features", None, False, None),
        blocks="block.layers", n_blocks=40,
        reader=Reader(None, {
            "content": "A video of the subject in figure_1.",
            "look": "A video with the colours, light and look of figure_1.",
            "bare": "A video of figure_1.",
        }, ("pictures", "videos")),
        support={"pairs": YES, "pictures": YES, "videos": YES, "envelopes": YES, "blocks": YES, "time": YES, "mask": YES,
                 "probes": "no probe bank made yet", "turbo": "needs a MAGI-2 turbo LoRA to split",
                 "basins": "needs a basin file made from MAGI-2 turbo LoRAs"}),
)}
BY_CLASS = {c: f for f in FAMILIES.values() for c in f.classes}


def supporting(feature):
    return [f.name for f in FAMILIES.values() if f.support[feature] is True]


def of_model(model):
    """The Family of a ComfyUI MODEL."""
    name = type(model.model.diffusion_model).__name__
    if name not in BY_CLASS:
        raise ValueError(f"Dials support {', '.join(f.name for f in FAMILIES.values() if f.classes)} so far, got {name}")
    return BY_CLASS[name]


def require(family, feature, fix=""):
    """Raise a clear error unless the family supports the feature."""
    why = family.support[feature]
    if why is not True:
        raise ValueError(f"{FEATURES[feature]}: works on {', '.join(supporting(feature))}; this model is {family.name} ({why})" + (f"; {fix}" if fix else ""))


def support_table():
    """The support matrix as Markdown (dials/README.md holds a copy; tests/test_dial_families.py compares them)."""
    names = list(FAMILIES)
    lines = ["| feature | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label in FEATURES.items():
        lines.append(f"| {label} | " + " | ".join("yes" if FAMILIES[n].support[key] is True else "no: " + FAMILIES[n].support[key] for n in names) + " |")
    return "\n".join(lines)
