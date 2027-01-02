"""Dials on MAGI-2, which runs in its own pack (MAGI-2-ComfyUI by alisson-anjos) and not as a ComfyUI MODEL.

Where a dial goes in: MAGI-2 reads Qwen3.5-27B features through one Linear (pre_adapter.text_embedder), so adding s * v to
the features equals adding s * W v where the transformer reads the prompt. Dials are kept in feature space (5120 numbers).
Everything that measures a dial while it is made (the wording directions, pair agreement, holds) uses the transformer's
side of that Linear, W v: raw Qwen features have a few huge channels that would drown the rest.

How it attaches: the rack writes plain data into the MAGI2_MODEL bundle under "mai_dials", which the pack ignores. `install`
wraps three functions of the pack in memory (its files are not touched): sample_latents finds that data, Sequence.forward
swaps in the dialled text at each step, and attention_with_sinks adds the mask bias (regions.py). A bundle without dials
runs the pack's own code. If a sampler path does not go through these functions, the run stops with an error instead of
returning a video without the dials.
"""
import contextlib
import contextvars
import dataclasses
import importlib
import inspect

import numpy as np
import torch
import torch.nn.functional as F

from . import core, envelopes, families, follow, regions, timecurve

FAMILY = families.FAMILIES["MAGI-2"]
KEY = "mai_dials"
TARGET, DIM = FAMILY.text.post, 5120
RUN = contextvars.ContextVar("mai_dials_magi2", default=None)


def backend(name):
    """A module of the installed MAGI-2-ComfyUI pack, e.g. backend("pipeline")."""
    import nodes
    node = nodes.NODE_CLASS_MAPPINGS.get("MAGI2Sampler")
    if node is None:
        raise ValueError("MAGI-2 dials need the MAGI-2-ComfyUI node pack (github.com/alisson-anjos/MAGI-2-ComfyUI)")
    return importlib.import_module(f"{node.__module__.rsplit('.', 1)[0]}.backend.{name}")


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class Run:
    """One sampling run. rows: [{vec, strength, curve, blocks}] act on every prompt copy; regions: [regions.Region], whose
    options may hold time (a checked time-curve spec), features (its audio features) and audio (the audio tokens read the copy too)."""

    def __init__(self, spec, text, steps, fps, audio_fps):
        self.rows, self.regions, self.blends = spec.get("rows", []), spec.get("regions", []), spec.get("blends", [])
        self.steps, self.fps, self.audio_fps = steps, fps, audio_fps
        self.texts = [text] + [text if r.prompt is None else r.prompt for r in self.regions]
        ends = np.cumsum([0] + [len(t) for t in self.texts]).tolist()
        self.copies = list(zip(ends[:-1], ends[1:]))  # rows of each copy inside the text
        self.seen, self.calls, self.layer, self.current = [], 0, 0, None
        self.gates, self.handles, self.tap = {}, [], None

    def step(self, t):
        """The step this diffusion time belongs to; a step that is repeated (out of memory) keeps its number."""
        if not self.seen or t != self.seen[-1]:
            self.seen.append(t)
        return len(self.seen) - 1

    def at(self, step):
        return step / max(self.steps - 1, 1)

    def strength(self, row, step):
        return row["strength"] * (1.0 if row.get("curve") is None else float(row["curve"](self.at(step))))

    def text(self, seq, step, extra=None):
        out = seq.text.float().clone()
        end = self.copies[-1][1]
        if extra is not None:
            out[:end] += extra.to(out)
        for row in self.rows:
            first = 1.0 if row.get("blocks") is None else row["blocks"][0]
            out[:end] += (self.strength(row, step) * first * row["vec"]).to(out)
        for (a, b), region in zip(self.copies[1:], self.regions):
            shift = region.shift(self.at(step))
            if shift is not None:
                out[a:b] += shift.to(out)
        return out

    def coords(self, seq):
        """Every copy at the prompt's own text positions; references where they are without the copies."""
        out, start = seq.coords.clone(), seq.V + seq.A
        n, total = self.copies[0][1], self.copies[-1][1]
        first = out[start, 0].clone()
        for a, b in self.copies:
            out[start + a:start + b, 0] = first + torch.arange(b - a, device=out.device)
            out[start + a:start + b, 4] = b - a
        out[start + total:seq.valid, 0] -= total - n
        return out

    def region_gates(self, seq):
        """[regions, video + audio rows] gates on this latent grid, before the step and block limits."""
        if seq.grid not in self.gates:
            frames, height, width = seq.grid
            seconds = (1 + (frames - 1) * 4) / self.fps
            made = []
            for r in self.regions:
                video = torch.ones(seq.V) if r.mask is None else regions.mask_tokens(r.mask, frames, height, width)
                audio = torch.full((seq.A,), float(r.options.get("audio", False)))
                if r.options.get("time") is not None:
                    per_frame, per_audio = self.clip_curve(r, frames, seq.A, seconds)
                    video = video * per_frame.repeat_interleave(height * width)
                    audio = audio * per_audio
                made.append(torch.cat((video, audio)) * r.amount)
            self.gates[seq.grid] = torch.stack(made)
        return self.gates[seq.grid]

    def clip_curve(self, region, frames, audio, seconds):
        """The region's clip-time curve as gates: the mean over each latent frame's pictures, and the value at each audio row."""
        f = timecurve.curve_fn(region.options["time"], seconds, region.options.get("features"))
        side, top = region.options.get("side", 1), region.options.get("top", 1.0)
        return self.on_grid(lambda t: np.clip(side * np.asarray(f(np.asarray(t, dtype=np.float64))) / top, 0, 1), frames, audio)

    def on_grid(self, f, frames, audio):
        pictures = [range(1)] + [range(1 + 4 * i, 5 + 4 * i) for i in range(frames - 1)]
        video = [float(np.mean(f([p / self.fps for p in r]))) for r in pictures]
        return torch.tensor(video, dtype=torch.float32), torch.as_tensor(f((np.arange(audio) + .5) / self.audio_fps), dtype=torch.float32)

    def blend_weights(self, blend, seq):
        """M of a two-branch row on this latent grid: (per latent frame, per audio row), not limited to 0..1."""
        key = (id(blend), seq.grid, seq.A)
        if key not in self.gates:
            spec, frames = blend["time"], seq.grid[0]
            f = timecurve.curve_fn(spec, (1 + (frames - 1) * 4) / self.fps, blend.get("features"))
            video, audio = self.on_grid(lambda t: np.asarray(f(np.asarray(t, dtype=np.float64)), dtype=np.float64), frames, seq.A)
            self.gates[key] = video, torch.zeros_like(audio) if spec["audio"] == "protect" else audio
        return self.gates[key]

    def bias(self):
        """(query channels, key channels) for the running layer, or None when nothing is masked here."""
        live = tuple(r.first <= self.layer <= r.last and self.now < r.options.get("time", {}).get("steps", 10 ** 6) for r in self.regions)
        if not self.regions:
            return None
        if live not in self.current:
            gates = self.region_gates(self.seq) * torch.tensor(live, dtype=torch.float32)[:, None]
            start = self.seq.V + self.seq.A
            self.current[live] = regions.attention_bias(self.seq.total, [(start + a, start + b) for a, b in self.copies],
                                                        [(0, start, regions.share(gates))], self.seq.device)
        return self.current[live]

    def begin(self, model, seq, step):
        self.seq, self.now, self.current = seq, step, {}
        self.calls += 1
        self.deltas = {}
        rows = [r for r in self.rows if r.get("blocks") is not None]
        weight = model.pre_adapter.text_embedder.weight
        for i in range(1, len(model.block.layers)):
            gains = [(r["blocks"][i] - r["blocks"][i - 1]) * self.strength(r, step) for r in rows]
            if any(gains):
                vec = sum(g * r["vec"].double() for g, r in zip(gains, rows) if g).float()
                self.deltas[i] = F.linear(vec.to(weight.device), weight.float())
        if not self.handles:
            for i, layer in enumerate(model.block.layers):
                self.handles.append(layer.register_forward_pre_hook(lambda module, args, i=i: self.enter(i, *args)))

    def enter(self, i, x, rope, ctx):
        self.layer = i
        if i in self.deltas:  # rows are sorted by modality here: video, audio, then the text in its own order
            start = sum(ctx.sizes[:2])
            x[start:start + self.copies[-1][1]] += self.deltas[i].to(x)

    def close(self):
        for h in self.handles:
            h.remove()


def biased_attention(q, k, v, sinks, valid, extra_q, extra_k):
    """MAGI-2's exact grouped-query attention with sinks, with the mask bias in extra channels. q [S, H, D], k / v [S, G, D]."""
    S, H, D = q.shape
    groups, repeat, scale, E = k.shape[1], H // k.shape[1], D ** -0.5, extra_q.shape[1]
    out = torch.zeros_like(q)
    for g in range(groups):
        heads = slice(g * repeat, (g + 1) * repeat)
        x = torch.cat((q[:valid, heads], (extra_q[:valid, None] / scale).to(q).expand(-1, repeat, -1)), -1).transpose(0, 1)[None].contiguous()
        keys = torch.cat((k[:valid, g], extra_k[:valid].to(k)), -1).expand(repeat, -1, -1)[None].contiguous()
        values = F.pad(v[:valid, g], (0, E)).expand(repeat, -1, -1)[None].contiguous()
        if q.is_cuda:
            y, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(x, keys, values, 0.0, False, False, scale=scale)
        else:
            scores = x.float() @ keys.float().transpose(-1, -2) * scale
            y, lse = scores.softmax(-1) @ values.float(), scores.logsumexp(-1)
        weight = torch.sigmoid(lse[0].float() - sinks[heads].float()[:, None])
        out[:valid, heads] = (y[0, ..., :D].float() * weight[..., None]).transpose(0, 1).to(q.dtype)
    return out


def install():
    """Wrap the pack's functions once per process."""
    pipeline = backend("pipeline")
    if getattr(pipeline.sample_latents, KEY, False):
        return
    pipeline.ensure_magi2_imports()
    sequence, transformer = backend("native.sequence"), backend("native.transformer")
    sample, forward, attention = pipeline.sample_latents, sequence.Sequence.forward, transformer.attention_with_sinks

    def sample_latents(model_bundle, cond, *args, **kwargs):
        spec = model_bundle.get(KEY)
        if not spec or not (spec.get("rows") or spec.get("regions") or spec.get("blends")):
            return sample(model_bundle, cond, *args, **kwargs)
        call = inspect.signature(sample).bind(model_bundle, cond, *args, **kwargs)
        call.apply_defaults()
        a = call.arguments
        masked = bool(spec.get("regions"))
        timed = masked or bool(spec.get("blends"))
        refuse = {
            "one prompt and batch_size 1": len(cond.get("texts") or [0]) > 1 or int(a["batch_size"]) > 1,
            "speed_mode Exact": a["cache_mode"] != "Off (Exact)",
            "save_resume_checkpoint off": bool(a["save_resume_checkpoint"]),
            "no Long Video node when a mask, region prompt or time curve is used": timed and bool(a["local_seconds"]),
            "attention_backend Default or Flash H8 when a mask, region prompt or time curve is used": masked and a["attention_backend"] not in ("Default", "Flash H8"),
        }
        if any(refuse.values()):
            raise ValueError("MAGI-2 dials need " + "; ".join(k for k, bad in refuse.items() if bad))
        fps, audio_fps = float(a["fps"]), 44100 / 1024
        if any(r.options.get("follow") for r in spec.get("regions", [])):
            if (int(a["steps"]) if a["sigmas"] is None else len(a["sigmas"]) - 1) <= follow.SCOUT_STEPS:
                raise ValueError(f"follow_words and on_sound need more than {follow.SCOUT_STEPS} sampling steps")
            spec = scouted(spec, cond, lambda s, tap: sample_with(s, call, tap), fps, audio_fps)
        return sample_with(spec, call)

    def sample_with(spec, call, tap=None):
        a, cond = call.arguments, call.arguments["cond"]
        text = cond["text"]
        if text.shape[-1] != DIM:
            raise ValueError(f"MAGI-2 dials expect Qwen3.5-27B features of width {DIM}, got {tuple(text.shape)}")
        steps = int(a["steps"]) if a["sigmas"] is None else len(a["sigmas"]) - 1
        audio_fps = 44100 / 1024
        run = Run(spec, text, steps, float(a["fps"]), audio_fps)
        joined = torch.cat([t.to(text) for t in run.texts])
        run.tap = tap
        a["cond"] = {**cond, "text": joined, "texts": [joined]}
        token = RUN.set(run)
        try:
            out = sample(*call.args, **call.kwargs)
        except follow.Scouted:
            return run.seq.grid
        finally:
            a["cond"] = cond
            RUN.reset(token)
            run.close()
        if run.calls < steps:
            raise RuntimeError(f"the MAGI-2 sampler used a path the dials are not on ({run.calls} of {steps} steps had them); choose sampler_name "
                               "unipc2_bh2_shifted or euler with scheduler magi2_shifted")
        return out

    def sequence_forward(self, model, video, video_t, audio, audio_t):
        run = RUN.get()
        if run is None:
            return forward(self, model, video, video_t, audio, audio_t)
        step = run.step(float(video_t.max()))
        run.begin(model, self, step)
        kept = self.text, self.coords
        self.coords = run.coords(self)

        def predict(extra=None):
            self.text = kept[0]
            self.text = run.text(self, step, extra)
            out = forward(self, model, video, video_t, audio, audio_t)
            if run.tap is not None and step + 1 >= run.tap.steps:
                run.tap.sound = (audio - out[1] * audio_t).float().cpu()  # the clean sound guessed at this step
                raise follow.Scouted
            return out
        try:
            live = [(b, *run.blend_weights(b, self)) for b in run.blends if step < b["time"]["steps"]]
            live = [(b, v, a) for b, v, a in live if v.any() or a.any()]
            if len(live) == 1 and bool((live[0][1] == 1).all()) and bool((live[0][2] == 1).all()):
                return predict(live[0][0]["shift"])
            base = predict()
            out = list(base)
            for b, v, a in live:
                dialled = predict(b["shift"])
                for i, m in enumerate((v[None, :, None, None], a[:, None])):
                    out[i] = out[i] + m.to(base[i]) * (dialled[i] - base[i])
            return tuple(out)
        finally:
            self.text, self.coords = kept

    def attention_with_sinks(q, k, v, sinks, valid, *args, **kwargs):
        run = RUN.get()
        if run is not None and run.tap is not None and run.tap.rows and run.now + 1 >= run.tap.steps:
            start = run.seq.V + run.seq.A
            run.tap.read(q, k, (0, run.seq.V), (start, start + run.copies[0][1]))
        bias = run.bias() if run is not None else None
        if bias is None:
            return attention(q, k, v, sinks, valid, *args, **kwargs)
        if len(q) != run.seq.total:
            raise RuntimeError(f"MAGI-2 attention over {len(q)} rows does not match the dialled sequence of {run.seq.total}")
        return biased_attention(q, k, v, sinks, valid, *bias)

    setattr(sample_latents, KEY, True)
    pipeline.sample_latents = sample_latents
    sequence.Sequence.forward = sequence_forward
    transformer.attention_with_sinks = attention_with_sinks


def prompt_offsets(cond):
    """(first, last) character of each token of the main prompt, by the pack's own tokenizer."""
    from tokenizers import Tokenizer
    pipeline, paths = backend("pipeline"), backend("paths")
    folder = pipeline.find_tokenizer_dir(paths.resolve_asset("text_encoder", "auto"), paths.find_magi2_code_dir(), "")
    offsets = Tokenizer.from_file(str(folder / "tokenizer.json")).encode(cond["prompt"], add_special_tokens=False).offsets
    if not 0 <= len(cond["text"]) - len(offsets) <= 8:  # the encoder keeps a few closing tokens after the prompt
        raise ValueError(f"follow_words could not line the prompt up with its features ({len(offsets)} tokens, {len(cond['text'])} rows); "
                         "write the prompt as plain text")
    return offsets


def scouted(spec, cond, run, fps, audio_fps):
    """The spec with every following region's mask filled in. run(spec, tap) samples until the tap has what it needs -> latent grid."""
    regions_, wants = spec["regions"], [r.options.get("follow") for r in spec["regions"]]
    words = list(dict.fromkeys(w for want in wants if want for w in want["words"]))
    rows = follow.word_rows(prompt_offsets(cond), cond["prompt"], words) if words else {}
    tap = follow.Tap(rows)
    grid = run({**spec, "regions": [r for r, want in zip(regions_, wants) if not want]}, tap)
    out = []
    for r, want in zip(regions_, wants):
        if want:
            part = follow.Tap({w: rows[w] for w in want["words"]})
            part.maps, part.blocks, part.sound = {w: tap.maps[w] for w in want["words"]}, tap.blocks, tap.sound
            given = None if r.mask is None else regions.mask_tokens(r.mask, *grid)
            m, note = follow.mask(part, want, grid, fps, audio_fps, given)
            print(f"[MAGI-2 dials] {r.label}: {note}; reads {float(m.mean()):.1%} of the video", flush=True)
            r = dataclasses.replace(r, mask=m, options={k: v for k, v in r.options.items() if k != "follow"})
        out.append(r)
    return {**spec, "regions": out}


def attach(bundle, rows=(), added=(), blends=()):
    """A copy of a model bundle with these rows and regions on top of the ones it has. Both packs' bundles are plain dicts."""
    if mamad8.is_home(bundle):
        return mamad8.attach(bundle, rows, added, blends)
    install()
    old = bundle.get(KEY) or {}
    spec = {"rows": [*old.get("rows", []), *rows], "regions": [*old.get("regions", []), *added],
            "blends": [*old.get("blends", []), *blends]}
    if len(spec["regions"]) > regions.MAX_REGIONS:
        raise ValueError(f"at most {regions.MAX_REGIONS} masked dials, region prompts and time-curve rows on one model, got {len(spec['regions'])}")
    return {**bundle, KEY: spec}


def time_blends(rows, features=None):
    """Clip-time rows (vec, strength, spec) as H3 runs them (timecurve.py): at each step the model also predicts with the dial on
    the whole prompt, and v = v0 + M(t) * (v_dial - v0) per latent frame. One more model call per step for each distinct curve."""
    groups = {}
    for vec, strength, spec in rows:
        groups.setdefault(repr(spec), (spec, []))[1].append(vec.double() * strength)
    return [{"shift": sum(shifts).float(), "time": spec, "features": features} for spec, shifts in groups.values()]


def time_regions(label, vec, strength, spec, features=None, mask=None):
    """A clip-time row as regions: a dialled copy of the prompt that each moment of the clip reads as much as the curve says.
    A gate is 0..1, so the copy carries the curve's highest value; a curve that also goes negative gets a second copy."""
    if spec["type"] == "keys":
        values = [m for _, m in spec["points"]]
    else:
        values = [float(v) for v in timecurve.shape(features[spec["feature"]], spec)]
    out = []
    for side, top in ((1, max(values)), (-1, -min(values))):
        if top > 0:
            out.append(regions.Region(label, [(vec, side * top * strength, None)], mask=mask,
                                      options={"time": spec, "features": features, "side": side, "top": top, "audio": spec["audio"] == "follow"}))
    return out


# ---------------------------------------------------------------------------
# Making dials
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def encoder(text_encoder="auto", clip=None, model=None):
    """-> encode(prompt, reference groups) giving [tokens, 5120] features, with the encoder loaded once for all prompts.
    model: the bundle the dial is made for; its own pack reads the prompts."""
    if mamad8.is_home(model):
        yield mamad8.Encoder(text_encoder, clip)
        return
    pipeline = backend("pipeline")
    if clip is not None:
        def encode(prompt, groups=()):
            if groups:
                raise ValueError("pictures and videos need the MAGI-2 pack's own text encoder: disconnect clip")
            return pipeline.encode_text_native_clip(clip, prompt, unload_after=False)["text"]
        yield encode
        return
    paths = backend("paths")
    path = paths.resolve_asset("text_encoder", text_encoder or "auto")
    code = paths.find_magi2_code_dir()
    pipeline.ensure_magi2_imports(code)
    device = pipeline.get_device()
    pipeline.free_memory(device, unload_models=True)
    if not (path.is_file() and path.suffix == ".safetensors"):
        made = backend("native.text_encoder").JointTextEncoder(str(path), device=device, offload=True)
        yield lambda prompt, groups=(): made.encode(prompt, list(groups)).float().cpu()
        return
    free = torch.cuda.mem_get_info(device)[0] / 2 ** 30 if device.type == "cuda" else 0
    made = backend("qwen_w4a8").W4A8JointTextEncoder(qwen_w4a8_path=path, tokenizer_dir=pipeline.find_tokenizer_dir(path, code, ""), device=device,
                                                     stream_layers=free < 26)  # 18 GB of weights: kept on the card when they fit
    # The pack unloads the vision tower after every picture and clears its computed buffers (rotary positions) with it, which
    # no file holds: put them back, or the second picture fails.
    kept = [(module, name, value) for module in made.model.visual.modules() for name, value in module._buffers.items()
            if value is not None and value.device.type != "meta"]

    def encode(prompt, groups=()):
        for module, name, value in kept:
            module._buffers[name] = value
        return made.encode(prompt, list(groups)).float().cpu()
    try:
        yield encode
    finally:
        made.close()


def saver(kind, model):
    """A function that puts a picture tensor or a VIDEO into a file the model's own pack can read as a reference -> its path."""
    if mamad8.is_home(model):
        return {"image": mamad8.save_image, "video": mamad8.save_video}[kind]
    pipeline = backend("pipeline")
    return {"image": pipeline._save_ref_image_tensor, "video": pipeline._save_ref_video_input}[kind]


def text_weight(bundle):
    """W of the checkpoint's text_embedder, [24576, 5120]: the only transformer weights a dial needs."""
    if mamad8.is_home(bundle):
        return mamad8.text_weight(bundle)
    import json
    from pathlib import Path
    from safetensors import safe_open
    path, key = Path(bundle["model_path"]), "pre_adapter.text_embedder.weight"
    if path.is_dir():
        path = path / json.loads((path / "model.safetensors.index.json").read_text())["weight_map"][key]
    with safe_open(str(path), "pt") as f:
        return f.get_tensor(key).float()


class Space:
    """Directions kept in feature space and measured where the transformer reads them: every vector v has its image W v, and
    dot products are taken between images."""

    def __init__(self, weight):
        self.weight = weight

    def image(self, v):
        return F.linear(v.float(), self.weight).double()

    def cos(self, a, b):
        return float(F.cosine_similarity(self.image(a), self.image(b), dim=0))

    def basis(self, vectors, dims=None, above=()):
        """Orthonormal directions spanning the vectors (their `dims` strongest), each a (vector, image) pair, off `above`."""
        vectors = torch.stack([self.remove(v, above) for v in vectors])
        u, s, _ = torch.linalg.svd(self.image(vectors), full_matrices=False)
        keep = min(dims or len(s), int((s > 1e-6 * s[0].clamp_min(1e-12)).sum()))
        made = (u[:, :keep].T.double() @ vectors.double()) / s[:keep, None]
        return [(v.float(), self.image(v)) for v in made]

    def remove(self, v, basis):
        for direction, image in basis:
            v = v - float(self.image(v) @ image) * direction
        return v


def direction(space, diffs, weights, name, meta, nuisance=(), holds=None, nuisance_dims=3):
    """Pair differences in feature space -> (dial, report): core.make_dial's arithmetic, measured on the transformer's side."""
    w = torch.tensor(weights)
    raw = (w[:, None] * diffs).sum(0) / w.abs().sum()
    basis = space.basis(nuisance, nuisance_dims) if len(nuisance) else []
    clean = space.remove(raw, basis)
    held = []
    for group in (holds or {}).values():
        held += space.basis([torch.stack(group).mean(0)], 1, [*basis, *held])
    vec = space.remove(clean, held)
    size = lambda v: float(space.image(v).square().sum())
    removed, hold_removed = 1 - size(clean) / max(size(raw), 1e-12), 1 - size(vec) / max(size(clean), 1e-12)
    agree = sum(space.cos(space.remove(space.remove(d, basis), held), vec) for d in diffs) / len(diffs) if size(vec) > 0 else 0.0
    dial = {"vec": vec, "target": TARGET, "mode": "post",
            "meta": {"name": name, "model_family": FAMILY.name, "n_pairs": str(len(diffs)), "pair_agreement_cos": f"{agree:.3f}", "inject": "post_refiner",
                     "debias_removed": f"{removed:.3f}" if len(nuisance) else "off", "calibrated": "False", "format": "ComfyUI-Dials v1",
                     **({"hold_removed": f"{hold_removed:.3f}"} if held else {}), **meta}}
    report = core.dial_label(dial) + (f"; debias removed {removed:.0%} of the raw dial (generic wording shift)" if len(nuisance) else "")
    if held:
        report += f"; hold pairs removed {hold_removed:.0%} of the dial"
    if agree < 0.4:
        report += "\nlow pair agreement: the pairs differ in more than one way; tighten the wording or match the pictures"
    return dial, report


def make_dial(encode, space, pairs, subjects, name, debias=True, nuisance_dims=3):
    prompts, weights, holds = core.parse_pairs(pairs, subjects)
    nuisance = core.nuisance_pairs(subjects) if debias else []
    cache = {}
    if hasattr(encode, "together"):  # an encoder that reads its file once per call: all prompts in one
        sides = [s for pp in (prompts, nuisance, *holds.values()) for pair in pp for s in pair]
        texts = list(dict.fromkeys(t for s in sides for t, _ in core.side_terms(s)))
        cache = {t: x.float().mean(0) for t, x in zip(texts, encode.together(texts))}

    def mean(text):
        if text not in cache:
            cache[text] = encode(text).float().mean(0)
        return cache[text]

    def diffs(pp):
        side = lambda s: sum(c * mean(t) for t, c in core.side_terms(s))
        return [side(b) - side(a) for a, b in pp]
    meta = {"pairs": prompts, **({"pair_weights": weights} if any(w != 1 for w in weights) else {}), **({"hold_groups": holds} if holds else {})}
    return direction(space, torch.stack(diffs(prompts)), weights, name, meta, diffs(nuisance), {g: diffs(pp) for g, pp in holds.items()}, nuisance_dims)


def make_reference_dial(encode, space, items_a, items_b, prompts, name, source, debias=True, nuisance_dims=3):
    """items: reference groups ({"image_path": ...} or {"video_path": ...}); every kept row comes after the picture, so all have read it."""
    together = getattr(encode, "together", lambda texts, groups=(): [encode(t, groups) for t in texts])
    side = lambda items: torch.stack([torch.stack([x.float().mean(0) for x in together(prompts, [item])]).mean(0) for item in items])
    a, b = side(items_a), side(items_b)
    paired = len(a) == len(b)
    diffs = b - a if paired else (b.mean(0) - a.mean(0))[None]
    generic = core.nuisance_pairs("") if debias else []
    read = together([t for pair in generic for t in pair]) if generic else []
    nuisance = [y.float().mean(0) - x.float().mean(0) for x, y in zip(read[::2], read[1::2])]
    meta = {"pairs": [[i, i] for i in range(len(a))] if paired else [], "source": source, "prompt": "\n".join(prompts),
            f"n_{source}_a": len(a), f"n_{source}_b": len(b), "paired_by_index": paired, "token_pooling": "prompt rows after the reference"}
    dial, report = direction(space, diffs, [1.0] * len(diffs), name, meta, nuisance, None, nuisance_dims)
    if not paired:
        dial["meta"].update({"n_pairs": "0", "pair_agreement_cos": "n/a"})
    return dial, report + f"; {source} A={len(a)}, B={len(b)}" + ("; paired by index" if paired else "; side means only, pair agreement n/a (unequal counts)")


def row_specs(applied, specs, profiles):
    """Rack rows -> the sampler's rows."""
    n = FAMILY.n_blocks
    out = []
    for (label, dial, strength), spec, blocks in zip(applied, specs, profiles):
        if blocks is not None and len(blocks) != n:
            raise ValueError(f"{label}: block strengths cover {len(blocks)} blocks; MAGI-2 has {n}")
        out.append({"vec": dial["vec"], "strength": strength, "curve": None if spec is None else envelopes.envelope_curve(spec),
                    "blocks": None if blocks is None else [float(w) for w in blocks]})
    return out


from . import mamad8  # noqa: E402  at the end: it builds on Run and biased_attention above
