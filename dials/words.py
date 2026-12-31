"""Word masks: "face" becomes a self-attention mask, read from the model's own attention. No SAM and no second workflow.

The method is H3 Self-Guided Guider's (h3_self_guided_audio_face_guider.py): the word competes with the prompt for every picture
token's attention, and its share is the map. Two things differ here. The word rides along as an extra prompt copy that no
picture token reads (regions.py), so its keys are the model's own at every block. And because a dial does nearly all its work
in the first steps, before the map exists, the sampler scouts: it runs the first few steps without the masked dials, reads the
map, then starts again from the same noise with the mask in place. Same noise, same prompt: the picture settles in the same place.
"""
import dataclasses

import torch
import torch.nn.functional as F

SCOUT_STEPS = 4
# The blocks whose attention is averaged; most of the others look away from the word. Chosen on one portrait and seed for "face" and "coat"
# against SAM 3's masks (2026-12-31), then checked on a second seed: face .95, coat .77 (area under the curve; .5 is chance, all blocks give .5 to .6).
BLOCKS = (2, 9, 10, 11, 14, 26, 29, 30)
LOW, HIGH = .3, .6    # where the soft edge starts and ends, between the picture's median and the word's peak
TAP = "mai_dial_tap"  # transformer_options: where a scouting run leaves its maps
LAST = {}             # the last scouting run's maps, for inspection: {"grid", "maps": {(word, step, block): [tokens]}}


class Tap:
    """What a scouting run collects. An object, not a dict: ComfyUI copies the dicts in transformer_options for every call."""

    def __init__(self, found, sigmas):
        self.words, self.sigmas, self.maps, self.grid = found, sigmas, {}, None


def word_prompt(clip, word):
    """-> (features [1, rows, dim], (first, last) rows of the word itself), read inside a short carrier sentence."""
    carrier = "A picture of the"
    ids = lambda text: [t[0] for t in next(iter(clip.tokenize(text).values()))[0]]
    full, bare = ids(f"{carrier} {word}"), ids(carrier)
    same = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    first, tail = same(full, bare), same(full[::-1], bare[::-1])
    features = clip.encode_from_tokens_scheduled(clip.tokenize(f"{carrier} {word}"))[0][0][:1].detach().cpu()
    if first >= len(full) - tail or features.shape[1] != len(full):
        raise ValueError(f"cannot find the word {word!r} in the text encoder's tokens")
    return features, (first, len(full) - tail)


def parse(text):
    """'face, hands' -> ['face', 'hands']; their masks are joined."""
    return list(dict.fromkeys(w.strip() for w in text.split(",") if w.strip()))


def share_of_word(q, k, prompt, word, picture, scale):
    """How much of each picture token's attention to text goes to the word when it competes with the prompt: [batch, tokens],
    the mean over heads. q, k [batch, heads, rows, dim]; prompt, word, picture are (first, last) rows."""
    keys = torch.cat((k[:, :, prompt[0]:prompt[1]], k[:, :, word[0]:word[1]]), 2).float()
    out = 0
    for h in range(q.shape[1]):  # a head at a time: a 4 MP picture has 16k tokens
        scores = q[:, h, picture[0]:picture[1]].float() @ keys[:, h].transpose(-1, -2) * scale
        out = out + scores.softmax(-1)[..., prompt[1] - prompt[0]:].sum(-1)
    return out / q.shape[1]


def blur(m):
    kernel = torch.tensor([1., 4., 6., 4., 1.]) / 16
    m = F.pad(m[None, None], (2, 2, 2, 2), mode="replicate")
    return F.conv2d(F.conv2d(m, kernel.view(1, 1, 1, 5)), kernel.view(1, 1, 5, 1))[0, 0]


def to_mask(share):
    """A share map [height, width] -> a soft mask: between the picture's background level and the word's peak."""
    m = blur(share.float().cpu())
    floor, peak = torch.quantile(m.flatten(), torch.tensor([.5, .99])).tolist()
    m = ((m - floor) / max(peak - floor, 1e-9)).clamp(0, 1)
    return ((m - LOW) / (HIGH - LOW)).clamp(0, 1)


class Scout:
    """Sampler wrapper: the scouting run, then the real one with each word region's mask filled in."""

    def __init__(self, key):
        self.key = key

    def __call__(self, executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs):
        options = extra_args["model_options"]["transformer_options"]
        regions = options.get(self.key, [])
        found = {w: p for r in regions for w, p in r.words.items()}
        if not found:
            return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)
        n = max(1, min(SCOUT_STEPS, len(sigmas) - 2))
        plain = dataclasses.replace(regions[0], terms=[], mask=None, amount=0.0, words={}, first=0, last=10 ** 6)
        tap = Tap([(w, rows) for w, (_, rows) in found.items()], sigmas[:-1].tolist())

        def call(changes):
            return {**extra_args, "model_options": {**extra_args["model_options"], "transformer_options": {**options, **changes}}}
        scouts = [dataclasses.replace(plain, label=w, prompt=features) for w, (features, _) in found.items()]
        executor(guider, sigmas[:n + 1], call({self.key: scouts, TAP: tap}), None, noise.clone(), *args, **kwargs)
        LAST.clear()
        if not tap.maps:
            raise RuntimeError("the scouting run read no attention: something replaced the model's own attention, or the prompt is empty")
        LAST.update(grid=tap.grid, maps=tap.maps)
        masks = {}
        for w in found:
            maps = [m for (word, _, block), m in tap.maps.items() if word == w and block in BLOCKS]
            # evened out first, so that no block counts for more because its shares are larger
            masks[w] = to_mask(torch.stack([(m - m.mean()) / m.std().clamp_min(1e-9) for m in maps]).mean(0).reshape(tap.grid))
        filled = []
        for r in regions:
            if r.words:
                m = torch.stack([masks[w] for w in r.words]).amax(0)[None]
                m = m if r.mask is None else m * F.interpolate(r.mask.float().cpu().reshape(-1, 1, *r.mask.shape[-2:])[:1], size=m.shape[-2:], mode="area")[0]
                r = dataclasses.replace(r, mask=m, words={})
            filled.append(r)
        return executor(guider, sigmas, call({self.key: filled}), callback, noise, *args, **kwargs)
