"""Where and when, from the model itself (MAGI-2): a mask that follows words of the prompt and opens when the sound hits.

The first SCOUT_STEPS sampling steps already fix the action. They run once without the region, and two things are read:
  where: each picture token's attention to the prompt goes partly to the followed words ("face"); that share, evened out per block and
         averaged, is a map that moves with the subject;
  when:  the clean sound guessed at that step jumps at a hit.
Then sampling starts again from the same noise with the mask in place. Cost: SCOUT_STEPS extra model calls.
"""
import re

import numpy as np
import torch

SCOUT_STEPS = 3
JUMP, QUIET = .6, .3       # a hit is a sound jump over JUMP of the clip's largest; the first QUIET seconds are the clip's own onset
EDGE, OPEN = .52, 1.5      # the subject: tokens over EDGE of the map's peak; OPEN > 1 holds the full strength a little after a hit


class Scouted(Exception):
    """Ends the scouting run; not an error."""


def word_rows(offsets, prompt, words):
    """Token rows of every whole-word mention of each word. offsets: (first, last) character of each prompt token."""
    rows = {}
    for word in words:
        spans = [m.span() for m in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", prompt, re.IGNORECASE)]
        if not spans:
            raise ValueError(f"follow_words: {word!r} is not in the main prompt; follow a word the prompt uses for it")
        rows[word] = [i for i, (a, b) in enumerate(offsets) if b > a and any(a < y and b > x for x, y in spans)]
    return rows


class Tap:
    """What the scouting run collects."""

    def __init__(self, rows, steps=SCOUT_STEPS):
        self.rows, self.steps = rows, steps
        self.maps, self.blocks, self.sound = {}, 0, None

    def read(self, q, k, picture, text):
        """One block of the last scouting step. q [S, H, D], k [S, G, D]; picture and text are (first, last) rows."""
        heads, groups, dim = q.shape[1], k.shape[1], q.shape[2]
        repeat, share = heads // groups, 0
        for g in range(groups):
            scores = q[picture[0]:picture[1], g * repeat:(g + 1) * repeat].float().transpose(0, 1) @ k[text[0]:text[1], g].float().T * dim ** -.5
            share = share + scores.softmax(-1).sum(0)
        for word, rows in self.rows.items():
            m = share[:, rows].sum(-1)
            self.maps[word] = self.maps.get(word, 0) + ((m - m.mean()) / m.std().clamp_min(1e-9)).cpu()
        self.blocks += 1


def subject(tap, grid):
    """[frames, height, width] soft mask of the followed words: per moment, the patch around the strongest attention."""
    from scipy import ndimage
    m = ndimage.gaussian_filter((sum(tap.maps.values()) / tap.blocks).reshape(grid).numpy(), (.4, 1.2, 1.2))
    out = []
    for frame in m:
        rel = (frame - np.median(frame)) / max(frame.max() - np.median(frame), 1e-9)
        patches, _ = ndimage.label(rel > EDGE)
        core = np.unravel_index(ndimage.gaussian_filter(frame, 2.2).argmax(), frame.shape)
        patch = patches[core] or patches[np.unravel_index(frame.argmax(), frame.shape)]
        out.append(ndimage.gaussian_filter(ndimage.binary_dilation(patches == patch, iterations=2).astype(np.float32), .8))
    return torch.from_numpy(np.stack(out)).clamp(0, 1)


def hits(sound, frames, fps, audio_fps, fade):
    """-> ([frames] strengths, seconds of the hits): 1 when the guessed sound [rows, channels] jumps, then fading over `fade` seconds."""
    jump = (sound[1:] - sound[:-1]).float().square().mean(1).sqrt().numpy()
    seconds = (np.arange(len(jump)) + 1) / audio_fps
    rest = float(np.median(jump))
    jump = np.where(seconds < QUIET, rest, jump)
    level = np.clip((jump - rest) / max(jump.max() - rest, 1e-9), 0, 1)
    level = np.where(level >= JUMP, level, 0)
    held, follow = 0., np.empty_like(level)
    for i, x in enumerate(level):
        held = max(x, held * np.exp(-1 / audio_fps / fade))
        follow[i] = held
    at = np.clip((seconds * fps + 3) // 4, 0, frames - 1).astype(int)  # latent frame 0 is one picture, the others four
    out = np.clip(np.array([follow[at == t].max() if (at == t).any() else 0 for t in range(frames)]) * OPEN, 0, 1)
    out[out < .1] = 0
    starts = seconds[(level > 0) & (np.concatenate(([0], level[:-1])) == 0)]
    return torch.from_numpy(out).float(), [round(float(s), 2) for i, s in enumerate(starts) if i == 0 or s - starts[i - 1] > .25]


def mask(tap, options, grid, fps, audio_fps, given=None):
    """-> ([frames, height, width] mask, a line for the console). given: the user's own mask as [frames * height * width] gates."""
    m, notes = torch.ones(grid), []
    if options["words"]:
        m = m * subject(tap, grid)
        notes.append(f"follows {', '.join(options['words'])}")
    if options["sound"]:
        if tap.sound is None or len(tap.sound) < 2:
            raise ValueError("on_sound needs a clip with sound")
        level, starts = hits(tap.sound, grid[0], fps, audio_fps, options["fade"])
        m = m * level[:, None, None]
        notes.append("sound hits at " + ", ".join(f"{s:.2f} s" for s in starts) if starts else "NO HIT found in the sound, so this stays off; "
                     "ask for one clear sound in the prompt, or use a mask")
    return m if given is None else m * given.reshape(grid), "; ".join(notes)
