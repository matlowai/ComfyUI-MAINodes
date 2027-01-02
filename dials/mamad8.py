"""The MAGI-2 dials on a second pack: ComfyUI-MAGI2-Mamad ("MAGI-2 Home") by mamad8. The racks and region prompts of magi2_nodes.py write the
same plain data; here it reaches that pack's engine, which computes MAGI-2 with its own INT8 kernels.

Both packs feed the transformer the same Qwen3.5-27B features (5120 numbers per token), so a dial file works on both.

How it attaches: the data travels in the model's own options dict. `install` wraps methods of the engine in memory (no file is touched):
  Session.run     takes the dials out of the options (the pack compares and saves those), runs the scouting for follow_words / on_sound,
                  and says so if no step had them;
  Session.prepare plans and loads without them;
  give_back._others  the pack keeps its model on the card between runs only if the workflow has no nodes of other packs; the MAGI-2 dial
                  nodes take nothing of the card, so they do not count;
  Seat.run        'Run Together' takes another way through the engine: refused, or the dials would silently do nothing;
  Session._all    hands the dials to the engine's Model;
  Model.project   also projects the dial vectors, while the text matrix is on the card;
  Model.step      the one pass every sampler of the pack goes through: per-step text, block strengths, blended curves.
Masks, region prompts and "fast" time curves use the slot the pack has for another attention (clip.sparse): extra copies of the prompt
behind the text, and a bias on the attention scores. A model without dials runs the pack's own code.
"""
import copy
import dataclasses
import importlib
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import follow, magi2, regions

LOADER, OPTION, AUDIO_FPS = "MAGI2HomeLoadModel", "mai_dials", 44100 / 1024


def package():
    import nodes
    node = nodes.NODE_CLASS_MAPPINGS.get(LOADER)
    if node is None:
        raise ValueError("this model comes from the MAGI-2 Home nodes, which are not loaded (github.com/mamad8c/ComfyUI-MAGI2-Mamad)")
    return node.__module__.rsplit(".", 1)[0]


def engine(name):
    return importlib.import_module(f"{package()}.engine.{name}")


def is_home(bundle):
    """Whether a model bundle is mamad8's: it names the expert file, where MAGI-2-ComfyUI names a model path."""
    return isinstance(bundle, dict) and "experts" in bundle and "model_path" not in bundle


class Spec:
    """The dials of one model."""

    def __init__(self, rows=(), regions=(), blends=()):
        self.rows, self.regions, self.blends = list(rows), list(regions), list(blends)
        self.tap, self.steps_seen, self.images, self.prompts = None, 0, {}, {}

    def __bool__(self):
        return bool(self.rows or self.regions or self.blends or self.tap)  # a scouting run may have nothing but its tap

    def vectors(self):
        out = [r["vec"] for r in self.rows] + [b["shift"] for b in self.blends] + [vec for r in self.regions for vec, _, _ in r.terms]
        return {id(v): v for v in out}


def attach(bundle, rows=(), added=(), blends=()):
    install()
    old = (bundle.get("options") or {}).get(OPTION) or Spec()
    spec = Spec([*old.rows, *rows], [*old.regions, *added], [*old.blends, *blends])
    if len(spec.regions) > regions.MAX_REGIONS:
        raise ValueError(f"at most {regions.MAX_REGIONS} masked dials, region prompts and time-curve rows on one model, got {len(spec.regions)}")
    return {**bundle, "options": {**(bundle.get("options") or {}), OPTION: spec}}


class Run(magi2.Run):
    """One clip's dials. The bookkeeping (step strengths, gates, curves) is magi2.Run's; the text is kept in the transformer's width."""

    def __init__(self, spec, clip, device):
        super().__init__(vars(spec), clip.words, len(clip.levels) - 1, clip.about[3], AUDIO_FPS)
        self.spec, self.device, self.base, self.tap = spec, device, clip.text, spec.tap
        self.levels = [float(v) for v in clip.levels[:-1]]
        self.shape = SimpleNamespace(grid=tuple(clip.grid), V=clip.V, A=clip.A)
        self.sound = clip.S
        n, self.start = len(clip.text), clip.T - len(clip.text)
        if self.regions:  # the copies stand behind the prompt, at the prompt's own positions
            layout, more, turns = engine("layout"), [], []
            for r, (a, b) in zip(self.regions, self.copies[1:]):
                more.append(clip.text if r.prompt is None else spec.prompts[id(r.prompt)])
                turns.append(clip.rope[-n:] if b - a == n else layout.rope(clip.grid, clip.A, b - a, clip.rope.device, clip.about[3])[-(b - a):])
            self.base = torch.cat([clip.text, *more])
            clip.rope = torch.cat([clip.rope, *turns]).contiguous()
            clip.sizes = [*clip.sizes[:2], len(self.base)]
            clip.T = sum(clip.sizes)
        self.total = clip.T
        reads = self.regions or (self.tap is not None and self.tap.rows)
        if clip.sparse and (reads or self.blends):  # a blend's two predictions would also share what sparse attention keeps from step to step
            raise ValueError("MAGI-2 dials with a mask, region prompt, follow_words or a time curve need full attention: set 'MAGI-2 Home Attention' "
                             "to full, or remove it")
        if reads:
            clip.sparse = Attention(self)

    def at_level(self, level):
        level = float(level.max() if torch.is_tensor(level) else level)
        self.now = max(1, sum(v >= level - 2e-6 for v in self.levels)) - 1
        self.current = {}

    def projected(self, extra=None):
        out, image = self.base.float().clone(), self.spec.images
        end = self.copies[-1][1]
        if extra is not None:
            out[:end] += image[id(extra)]
        for row in self.rows:
            first = 1.0 if row.get("blocks") is None else row["blocks"][0]
            out[:end] += self.strength(row, self.now) * first * image[id(row["vec"])]
        for (a, b), region in zip(self.copies[1:], self.regions):
            for vec, s, curve in region.terms:
                out[a:b] += s * (1.0 if curve is None else float(curve(self.at(self.now)))) * image[id(vec)]
        return out.bfloat16()

    def deltas_now(self):
        """{layer: what the prompt's rows get on top before it}, for rows with block strengths."""
        out = {}
        for r in self.rows:
            for i in range(1, len(r.get("blocks") or ())):
                gain = (r["blocks"][i] - r["blocks"][i - 1]) * self.strength(r, self.now)
                if gain:
                    out[i] = out.get(i, 0) + gain * self.spec.images[id(r["vec"])]
        return out

    def bias(self):
        live = tuple(r.first <= self.layer <= r.last and self.now < r.options.get("time", {}).get("steps", 10 ** 6) for r in self.regions)
        if not self.regions:
            return None
        if live not in self.current:
            shares = regions.share(self.region_gates(self.shape) * torch.tensor(live, dtype=torch.float32)[:, None])
            V, A = self.shape.V, self.shape.A
            self.current[live] = regions.attention_bias(self.total, [(self.start + a, self.start + b) for a, b in self.copies],
                                                        [(0, V, shares[:, :V]), (self.sound, self.sound + A, shares[:, V:V + A])], self.device)
        return self.current[live]


class Attention:
    """Takes the place of the pack's sparse attention in a clip: exact attention in bf16, with the dials' bias."""
    choice, note, kept, broken, error = None, None, {}, False, None

    def __init__(self, run):
        self.run, self.notes = run, []

    def begin(self, level, near=False):
        if near:
            raise ValueError("MAGI-2 dials with a mask or a region prompt need nearby_seconds 0 in 'MAGI-2 Home Attention'")

    def __call__(self, layer, x, clip, full):
        run = self.run
        run.layer = layer.i
        bias = run.bias()
        reading = run.tap is not None and run.tap.rows and run.now + 1 >= run.tap.steps
        if bias is None and not reading:
            return full(layer, x, clip)
        return attention(layer, x, clip, bias, run if reading else None)


def attention(layer, x, clip, bias, reader=None):
    """Layer attention of the pack (gates, INT8 matrices, LoRAs, sinks) around magi2.biased_attention. x [T, 6144], changed in place."""
    k, T, sizes = engine("kernels"), len(x), clip.sizes
    kinds, first = [], 0
    for kind, n in enumerate(sizes):
        if n:
            kinds.append((kind, slice(first, first + n)))
        first += n
    pick = lambda w, kind: w[kind if len(w) > 1 else 0].contiguous()
    alone = lambda rows, kind: [rows if j == kind else 0 for j in range(3)]
    gate = torch.empty((T, 64), device=x.device)
    for kind, rows in kinds:
        k.gates(x[rows], pick(layer.gate, kind), gate[rows])
    into, out_of = layer.lora.get("attention.linear_qkv"), layer.lora.get("attention.linear_proj")
    low = into.down(x, sizes, layer.norm) if into else None
    xq, scale = k.quant_in(x, layer.norm, sizes)
    q, key, value = x.new_empty((64, T, 128)), x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    for kind, rows in kinds:
        raw = k.mm8(xq[rows], scale[rows], *layer.qkv(kind))
        if into:
            into.up(low[rows], raw, alone(len(raw), kind))
        k.norm_rope(raw, 0, 64, pick(layer.q_norm, kind), clip.rope, q, rows.start)
        k.norm_rope(raw, 8192, 8, pick(layer.k_norm, kind), clip.rope, key, rows.start)
        value[:, rows] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
        del raw
    del xq, scale, low
    q, key, value = (t.transpose(0, 1).contiguous() for t in (q, key, value))
    if reader is not None:
        start = reader.start
        reader.tap.read(q, key, (0, reader.shape.V), (start, start + reader.copies[0][1]))
    extra = bias if bias is not None else (x.new_zeros((T, 8)).float(),) * 2
    out = magi2.biased_attention(q, key, value, layer.sinks, T, *extra)
    del q, key, value
    for part, g in zip(out.split(4096), gate.split(4096)):  # piece by piece: in 32 bits the whole would take gigabytes on a large clip
        part.copy_(part.float() * torch.sigmoid(g.float())[..., None])
    out = out.flatten(1).contiguous()
    more = out_of.down(out, sizes) if out_of else None
    oq, scale = k.quant_blocks(out)
    del out
    for kind, rows in kinds:
        k.mm8(oq[rows], scale[rows], *layer.proj(kind), dst=x[rows], bm=256)
    return out_of.up(more, x, sizes) if out_of else x


def scouted():
    """What ends a scouting run. To the pack it is a Stop, after which it keeps the model on the card for the run that follows."""
    from comfy.model_management import InterruptProcessingException
    return type("ScoutedHome", (follow.Scouted, InterruptProcessingException), {})()


def keep_model():
    give_back = engine("give_back")
    others = give_back._others
    give_back._others = lambda graph: others({k: n for k, n in graph.items() if not str(n.get("class_type")).startswith("MAIDialMagi2")})
    from server import PromptServer  # the run that is going on was looked at before this
    queue = getattr(getattr(PromptServer, "instance", None), "prompt_queue", None)
    for item in list(getattr(queue, "currently_running", {}).values()):
        give_back.alone = any(n.get("class_type") == LOADER for n in item[2].values()) and not give_back._others(item[2])


def install():
    """Wrap the engine's methods once per process."""
    Model, Session, Seat = engine("model").Model, engine("session").Session, engine("together").Seat
    if getattr(Model, OPTION, False) is not False:
        return
    setattr(Model, OPTION, None)
    keep_model()
    step, project, run_, all_, prepare, seat = Model.step, Model.project, Session.run, Session._all, Session.prepare, Seat.run
    setattr(Session, OPTION, None)
    without = lambda options: {k: v for k, v in options.items() if k != OPTION} if options else options

    def project_(self, *texts):
        spec = getattr(self, OPTION)
        if spec and "text" in self.embed:
            matrix, offset = self.embed["text"]
            spec.images = {i: F.linear(v.to(matrix.device).float(), matrix.float()) for i, v in spec.vectors().items()}
            spec.prompts = {id(r.prompt): F.linear(r.prompt.to(matrix.device).float(), matrix.float(), offset.float()).bfloat16() for r in spec.regions if r.prompt is not None}
        return project(self, *texts)

    def all_clips(self, c, model_, *args, **kwargs):
        setattr(model_, OPTION, getattr(self, OPTION))
        try:
            return all_(self, c, model_, *args, **kwargs)
        finally:
            setattr(model_, OPTION, None)

    def step_(self, clips, states, tv, ta, plan, loader, tick, schedule_level=None):
        spec = getattr(self, OPTION)
        if not spec:
            return step(self, clips, states, tv, ta, plan, loader, tick, schedule_level)
        if self.parts:
            raise ValueError("MAGI-2 dials do not work yet on a clip that is computed in pieces: make it shorter or smaller, or free memory on the card")
        if self.short:
            raise ValueError("MAGI-2 dials need every step computed: switch 'MAGI-2 Home Shortcuts' off")
        each = lambda t, n=len(clips): list(t) if isinstance(t, list) else [t] * n
        tv, ta, levels = each(tv), each(ta), each(schedule_level)
        for c, t, level in zip(clips, tv, levels):
            if getattr(c, OPTION, None) is None:
                setattr(c, OPTION, Run(spec, c, self.device))
            getattr(c, OPTION).at_level(t if level is None else level)
        crew, given, mixes = [], [], []
        for j, c in enumerate(clips):
            run = getattr(c, OPTION)
            c.text = run.projected()
            crew.append(c)
            given.append(j)
            live = [(b, *run.blend_weights(b, run.shape)) for b in run.blends if run.now < b["time"]["steps"]]
            for b, video, sound in live:
                if video.any() or sound.any():  # the clip once more in the same pass, with the dial on the whole prompt
                    twin = copy.copy(c)
                    twin.text, twin.against, twin.look = run.projected(b["shift"]), None, None
                    mixes.append((j, len(crew), video, sound))
                    crew.append(twin)
                    given.append(j)
        if len(crew) > len(clips) and getattr(plan, "split", None):
            raise ValueError("a 'blend' time curve needs one clip at a time here")
        deltas, streams = [getattr(c, OPTION).deltas_now() for c in crew], []
        plain_state, plain_layer = self.embed_state, self.layer

        def embed_state(c, *args):
            streams.append(plain_state(c, *args))
            return streams[-1]

        def layer(i):
            for c, s, d in zip(crew, streams, deltas):
                if i in d:
                    start = getattr(c, OPTION).start
                    s[start:start + len(c.text)] += d[i].to(s)
            return plain_layer(i)
        if any(deltas):
            self.embed_state, self.layer = embed_state, layer
        try:
            take = lambda some: [some[j] for j in given]
            out = step(self, crew, take(states), take(tv), take(ta), plan, loader, tick, take(levels))
        finally:
            for name in ("embed_state", "layer"):
                self.__dict__.pop(name, None)
        spec.steps_seen += 1
        at = {id(c): i for i, c in enumerate(crew)}
        result = [list(out[at[id(c)]]) for c in clips]
        plain = [tuple(r) for r in result]
        for j, twin, video, sound in mixes:
            for i, m in enumerate((video[None, :, None, None], sound[:, None])):
                result[j][i] = result[j][i] + m.to(plain[j][i]) * (out[twin][i] - plain[j][i])
        run = getattr(clips[0], OPTION)
        if run.tap is not None and run.now + 1 >= run.tap.steps:
            run.tap.sound, run.tap.grid = (states[0][1] - result[0][1] * ta[0]).float().cpu(), run.shape.grid
            raise scouted()
        return [tuple(r) for r in result]

    def prepare_(self, *args, **kwargs):
        if "options" in kwargs:
            kwargs["options"] = without(kwargs["options"])
        return prepare(self, *args, **kwargs)

    def seat_run(self, *args, **kwargs):
        if (kwargs.get("options") or {}).get(OPTION):
            raise ValueError("MAGI-2 dials do not work with 'MAGI-2 Home Run Together' yet: render these clips one after the other")
        return seat(self, *args, **kwargs)

    def dialled(self, spec, *args, options, **kwargs):
        setattr(self, OPTION, spec)
        try:
            return run_(self, *args, options={**without(options), "resume": False}, **kwargs)  # a kept clip does not know which dials it had
        finally:
            setattr(self, OPTION, None)

    def session_run(self, text, *args, options=None, **kwargs):
        spec = (options or {}).get(OPTION)
        if not spec:
            return run_(self, text, *args, options=without(options), **kwargs)
        refuse = {
            "'MAGI-2 Home Shortcuts' off": options.get("shortcuts"),
            "sound_when of the LoRA on its first choice": options.get("sound_again"),
            "no negative prompt when a mask, region prompt or fast time curve is used": options.get("against") and spec.regions,
        }
        if any(refuse.values()):
            raise ValueError("MAGI-2 dials need " + "; ".join(k for k, bad in refuse.items() if bad))
        wants = [r.options.get("follow") for r in spec.regions]
        if any(wants):
            if kwargs.get("drive") is not None or kwargs.get("small") is not None or (isinstance(text, (list, tuple)) and len(text) > 1):
                raise ValueError("follow_words and on_sound need the pack's own sampler, one clip, and no small steps")
            levels = kwargs.get("levels")
            if levels is not None and len(levels[0]) - 1 <= follow.SCOUT_STEPS:
                raise ValueError(f"follow_words and on_sound need more than {follow.SCOUT_STEPS} sampling steps")
            words = list(dict.fromkeys(w for want in wants if want for w in want["words"]))
            prompt = next((want["prompt"] for want in wants if want and want.get("prompt")), None)
            if words and not prompt:
                raise ValueError("follow_words needs your main prompt's words here: connect the text encoder's output to main_text of the region node")
            scout = Spec(spec.rows, [r for r, want in zip(spec.regions, wants) if not want], spec.blends)
            scout.tap = follow.Tap(follow.word_rows(offsets(prompt, text), prompt, words) if words else {})
            try:
                dialled(self, scout, text, *args, options=options, **kwargs)
                raise RuntimeError("the scouting run for follow_words / on_sound ended without a result")
            except follow.Scouted:
                pass
            tap, made = scout.tap, []
            for r, want in zip(spec.regions, wants):
                if want:
                    part = follow.Tap({w: tap.rows[w] for w in want["words"]})
                    part.maps, part.blocks, part.sound = {w: tap.maps[w] for w in want["words"]}, tap.blocks, tap.sound
                    m, note = follow.mask(part, want, tap.grid, float(kwargs.get("fps", 12.5)), AUDIO_FPS, None if r.mask is None else regions.mask_tokens(r.mask, *tap.grid))
                    print(f"[MAGI-2 dials] {r.label}: {note}; reads {float(m.mean()):.1%} of the video", flush=True)
                    r = dataclasses.replace(r, mask=m, options={k: v for k, v in r.options.items() if k != "follow"})
                made.append(r)
            spec = Spec(spec.rows, made, spec.blends)
        before = spec.steps_seen
        out = dialled(self, spec, text, *args, options=options, **kwargs)
        if spec.steps_seen == before:
            raise RuntimeError("this sampler used a path the MAGI-2 dials are not on; use 'MAGI-2 Home Sampler'")
        return out
    Model.step, Model.project, Session.run, Session._all, Session.prepare, Seat.run = step_, project_, session_run, all_clips, prepare_, seat_run


def offsets(prompt, text):
    """(first, last) character of each token of the main prompt, by the tokenizer the pack uses."""
    found = engine("text").words().tokenizer.encode(prompt, add_special_tokens=False).offsets
    rows = len(text[0] if isinstance(text, (list, tuple)) else text)
    if not 0 <= rows - len(found) <= 8:
        raise ValueError(f"follow_words could not line the prompt up with its features ({len(found)} tokens, {rows} rows); write the prompt as plain text")
    return found


# ---------------------------------------------------------------------------
# Making dials
# ---------------------------------------------------------------------------


class Encoder:
    """The pack's text encoder. It streams its file once per call, so `together` takes many prompts at a time."""

    def __init__(self, text_encoder="auto", clip=None):
        self.pack, self.clip = importlib.import_module(f"{package()}.nodes"), clip
        self.name = self.pack._texts()[0] if text_encoder in ("", "auto", None) else text_encoder

    def together(self, prompts, groups=()):
        return self.pack.encode_prompts(self.name, list(prompts), None, {"groups": list(groups)} if groups else None, False, "off", self.clip)

    def __call__(self, prompt, groups=()):
        return self.together([prompt], groups)[0]


def text_weight(bundle):
    key = "pre_adapter.text_embedder.weight"
    from comfy import model_management
    file = engine("settings").check_trunk(bundle["trunk"])
    return file.load(model_management.get_torch_device(), lambda: None, keys=[key]).tensor(key).float().cpu()


def _temp(end):
    import os
    import uuid
    import folder_paths
    os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
    return os.path.join(folder_paths.get_temp_directory(), f"mai_dial_{uuid.uuid4().hex[:16]}{end}")


def save_image(image):
    from PIL import Image
    path = _temp(".png")
    Image.fromarray((image[0, ..., :3].detach().cpu().clamp(0, 1) * 255).round().byte().numpy()).save(path)
    return path


def save_video(video):
    path = _temp(".mp4")
    video.save_to(path)
    return path
