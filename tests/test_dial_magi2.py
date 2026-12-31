#!/usr/bin/env python3
"""Dials on MAGI-2, against the installed MAGI-2-ComfyUI pack's own transformer and sequence code.

  MAGI2_PACK=<folder of MAGI-2-ComfyUI> python tests/test_dial_magi2.py      (skips when the pack is not found)

CPU only, no model files: a tiny MAGI-2 (3 layers, one of them mixture-of-experts) with random weights, driven through
Sequence.forward as the sampler does.
  1. a row's dial equals writing strength * vec into the prompt features; envelopes follow the step; a repeated step keeps its number;
  2. a white mask with sound equals the plain dial, a black mask equals no dial; a half mask leaves the other half alone in layer 0;
  3. a region prompt on a white mask equals rendering that prompt; references keep their place;
  4. block strengths: all ones equals the plain dial; a late start differs;
  5. clip-time curves: a curve of 1 equals the dial, 0 equals none, 2 equals twice the strength, -1 the opposite; frames split;
     with method "blend" (H3's two predictions) exactly: frames and sound before the switch equal no dial, after it the dial;
  6. the sampler wrapper: a bundle without dials runs the pack's code, wrong settings and bypassed steps stop the run;
  Runs on one thread: more threads round the masked attention differently (0.1 % in layer 0, bf16's own precision), and this tiny random
  model turns that into another choice of expert and a 4 % different output.
  7. follow_words and on_sound: three scouting steps without the region, then the run equals one given the found mask;
  8. Make Dial: the feature-space arithmetic equals core's on the transformer's side; the rack node builds what the sampler reads.
Exit code 0 = pass.
"""
import importlib
import importlib.util
import json
import os
import sys
import types

from test_dial_rack import COMFY, core, torch

magi2 = importlib.import_module("mai_dials.magi2")
magi2_nodes = importlib.import_module("mai_dials.magi2_nodes")
regions = importlib.import_module("mai_dials.regions")
follow = importlib.import_module("mai_dials.follow")
timecurve = importlib.import_module("mai_dials.timecurve")
PACK = os.environ.get("MAGI2_PACK") or os.path.join(COMFY, "custom_nodes", "MAGI-2-ComfyUI")
D = 5120


def load_pack():
    spec = importlib.util.spec_from_file_location("magi2_pack", os.path.join(PACK, "__init__.py"), submodule_search_locations=[PACK])
    pack = importlib.util.module_from_spec(spec)
    sys.modules["magi2_pack"] = pack  # its __init__ registers routes and nodes, which the test does not need
    comfy_nodes = types.ModuleType("nodes")
    comfy_nodes.NODE_CLASS_MAPPINGS = {"MAGI2Sampler": type("MAGI2Sampler", (), {"__module__": "magi2_pack.nodes"})}
    sys.modules["nodes"] = comfy_nodes


def tiny():
    transformer, config = magi2.backend("native.transformer"), magi2.backend("native.config")
    torch.manual_seed(0)
    moe = config.MoEConfig(num_experts=4, top_k=2, num_heads=2, moe_layers=[1], expert_intermediate_size=16,
                           shared_expert_intermediate_size=16, modality_specific_expert_intermediate_size=16)
    model = transformer.Magi2Transformer(config.ModelConfig(num_layers=3, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=2, intermediate_size=32,
                                                            mm_layers=[0, 2], moe_config=moe, mhc_config=config.MHCConfig(num_stream=2)))
    for p in model.parameters():
        p.data = torch.randn_like(p.float()).to(p.dtype) * (.02 if D in p.shape else .3)
    model.reset_buffers()
    return model


GRID = (3, 4, 6)


def sequence(text, refs=False, audio=8):
    module, config = magi2.backend("native.sequence"), magi2.backend("native.config")
    r = module.References(images=[torch.randn(48, 1, 2, 2, generator=torch.Generator().manual_seed(8))] if refs else [])
    return module.Sequence(config.DataProxyConfig(time_channel_dim=8), grid=GRID, fps=12.5, stride=4, audio_len=audio, text=text, refs=r, device=torch.device("cpu"))


def forward(model, text, spec=None, step=0, steps=4, refs=False, capture=None):
    """The velocities of one step, as sample_latents computes them."""
    run = magi2.Run(spec, text, steps, 12.5, 44100 / 1024) if spec else None
    seq = sequence(torch.cat(run.texts) if run else text, refs)
    noise = torch.Generator().manual_seed(1)
    video, audio = torch.randn(48, *GRID, generator=noise), torch.randn(8, 64, generator=noise)
    token = magi2.RUN.set(run)
    hook = model.block.layers[0].register_forward_hook(lambda m, a, out: capture.append(out.clone())) if capture is not None else None
    try:
        for i in range(step + 1):
            t = 1 - i / steps
            for _ in range(2 if i == 1 else 1):  # step 1 runs twice, as after an out-of-memory rescue
                out = seq.forward(model, video, torch.full((3,), t), audio, t)
        assert run is None or run.step(t) == step, "a repeated step changed the count"
        return torch.cat([o.flatten() for o in out])
    finally:
        magi2.RUN.reset(token)
        if run:
            run.close()
        if hook:
            hook.remove()


def close(a, b, what, tol=.02):
    size = float((a - b).norm() / b.norm())
    assert size < tol, f"{what}: relative difference {size:.4f}"


def differ(a, b, what, by=.05):
    size = float((a - b).norm() / b.norm())
    assert size > by, f"{what}: relative difference only {size:.4f}"


def fails(fn, text):
    try:
        fn()
    except (ValueError, RuntimeError) as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError(f"expected error: {text}")


def rack(rows, dials, **kw):
    return magi2_nodes.Magi2DialRack.execute(model={"model_path": "x"}, rack=json.dumps(rows), dials=dials, **kw).result[0].get(magi2.KEY)


def main():
    if not os.path.isdir(PACK):
        print(f"test_dial_magi2: SKIPPED, no MAGI-2-ComfyUI at {PACK} (set MAGI2_PACK)")
        return
    load_pack()
    magi2.install()
    pipeline = magi2.backend("pipeline")
    wrapped = pipeline.sample_latents
    magi2.install()
    assert pipeline.sample_latents is wrapped, "installed twice"
    model, noise = tiny(), torch.Generator().manual_seed(5)
    text = torch.randn(7, D, generator=noise)
    vec = torch.randn(D, generator=noise) * .6
    dial = {"vec": vec, "target": "text_features", "mode": "post", "meta": {"name": "d", "model_family": "MAGI-2"}}
    ins = {"dial_0": dial}
    row = lambda s, **kw: [{"input": "dial_0", "strength": s, **kw}]
    white, black, left = torch.ones(1, 32, 48), torch.zeros(1, 32, 48), torch.zeros(1, 32, 48)
    left[..., :24] = 1
    base, dialled = forward(model, text), forward(model, text + 2 * vec)
    differ(base, dialled, "the dial")

    close(forward(model, text, rack(row(2), ins)), dialled, "a row", 1e-6)
    early = rack(row(2, envelope="early"), ins)
    close(forward(model, text, early), dialled, "early envelope, first step", 1e-6)
    close(forward(model, text, early, step=3), forward(model, text, step=3), "early envelope, last step", 1e-6)

    close(forward(model, text, rack(row(2), ins, mask=white, mask_audio="follow")), dialled, "white mask")
    close(forward(model, text, rack(row(2), ins, mask=black)), base, "black mask")
    close(forward(model, text, rack(row(2), ins, mask=black), refs=True), forward(model, text, refs=True), "black mask with a reference")
    a, b = [], []
    forward(model, text, capture=a)
    forward(model, text, rack(row(2), ins, mask=left), capture=b)
    a, b = (x[0][:72].reshape(3, 4, 6, -1) for x in (a, b))
    close(b[:, :, 3:], a[:, :, 3:], "tokens outside the mask in layer 0")
    differ(b[:, :, :3], a[:, :, :3], "tokens inside the mask", .01)
    masked_clip = torch.zeros(9, 32, 48)
    masked_clip[5:] = 1  # the last of three latent frames
    b = []
    forward(model, text, rack(row(2), ins, mask=masked_clip), capture=b)
    b = b[0][:72].reshape(3, 4, 6, -1)
    close(b[:2], a[:2], "frames outside a clip mask")
    differ(b[2], a[2], "frames inside a clip mask", .01)

    other = torch.randn(4, D, generator=noise)
    region = lambda mask, **kw: magi2_nodes.Magi2DialRegion.execute(model={}, cond={"text": other}, mask=mask, **{"audio": "follow", **kw}).result[0][magi2.KEY]
    close(forward(model, text, region(white)), forward(model, other), "white region prompt")
    close(forward(model, text, region(black, audio="keep")), base, "black region prompt")
    close(forward(model, text, region(white, first_block=39)), base, "a region past the last layer")

    spec = rack(row(2, blocks=[1] * 40), ins)
    close(forward(model, text, spec), dialled, "all blocks")
    late = forward(model, text, rack(row(2, blocks=[0, 0] + [1] * 38), ins))
    differ(late, base, "a late block", .01)
    differ(late, dialled, "a late block against the whole dial", .01)
    fails(lambda: rack(row(1, blocks=[1] * 3), ins), "MAGI-2 has 40")

    keys = lambda points, **kw: {"type": "keys", "points": points, "steps": 2, **kw}
    close(forward(model, text, rack(row(2, time=keys([[0, 1]])), ins)), dialled, "a curve of 1")
    close(forward(model, text, rack(row(1, time=keys([[0, 2]])), ins)), dialled, "a curve of 2")
    close(forward(model, text, rack(row(-2, time=keys([[0, -1]])), ins)), dialled, "a curve of -1")
    close(forward(model, text, rack(row(2, time=keys([[0, 1]])), ins), step=2), forward(model, text, step=2), "a curve after its last step")
    b = []
    forward(model, text, rack(row(2, time=keys([[0, 0], [.5, 1]], interp="step")), ins), capture=b)
    b = b[0][:72].reshape(3, 4, 6, -1)
    close(b[:1], a[:1], "a curve that starts later, first frame")
    differ(b[2], a[2], "a curve that starts later, last frame", .01)
    assert len(rack(row(1, time=keys([[0, -1], [1, 1]])), ins)["regions"]) == 2
    free = rack(row(2, time={"type": "keys", "points": [[0, 1]]}), ins)
    close(forward(model, text, free, step=3), forward(model, text + 2 * vec, step=3), "a curve without steps is on to the last one")
    fails(lambda: rack(row(1, time={"type": "audio"}), ins), "needs the music")

    # method "blend": v0 + M (v_dial - v0) on whole predictions
    blend = lambda s, points, **kw: rack(row(s, time=keys(points, method="blend", **kw)), ins)
    split = lambda out: (out[:48 * 72].reshape(48, 3, 4, 6), out[48 * 72:])
    close(forward(model, text, blend(2, [[0, 1]])), dialled, "a blended curve of 1", 1e-6)
    close(forward(model, text, blend(2, [[0, 0]])), base, "a blended curve of 0", 1e-6)
    close(forward(model, text, blend(2, [[0, .25]])), base + .25 * (dialled - base), "a blended curve of 0.25", 1e-5)
    close(forward(model, text, blend(2, [[0, 1]]), step=2), forward(model, text, step=2), "a blended curve after its last step", 1e-6)
    late = [[0, 0], [.5, 1]]  # 9 pictures: latent frame 0 = picture 0, 1 = pictures 1-4 (0.08-0.32 s), 2 = 5-8; the switch is at 0.36 s
    v, a_ = split(forward(model, text, blend(2, late, interp="step")))
    (v0, a0), (v1, a1) = split(base), split(dialled)
    close(v[:, :2], v0[:, :2], "blended frames before the switch", 1e-6)
    close(v[:, 2], v1[:, 2], "blended frames after the switch", 1e-5)
    late_audio = (torch.arange(8) + .5) / (44100 / 1024) >= .36
    close(a_.reshape(8, 64), torch.where(late_audio[:, None], a1.reshape(8, 64), a0.reshape(8, 64)), "blended sound follows", 1e-5)
    close(split(forward(model, text, blend(2, late, interp="step", audio="protect")))[1], a0, "protected sound", 1e-6)
    two = rack(row(1, time=keys(late, method="blend")) + row(1, time=keys(late, method="blend")), ins)
    assert len(two["blends"]) == 1 and not two["regions"], "rows with the same curve share one branch"
    close(forward(model, text, two), forward(model, text, blend(2, late)), "two rows of 1 against one of 2", 1e-5)
    fails(lambda: rack(row(1, time=keys(late, method="blend")), ins, mask=left), "takes no mask")
    fails(lambda: rack(row(1, time=keys(late, method="x")), ins), "must be 'attention'")

    calls = []
    fake = lambda model_bundle, cond, steps=4, fps=12.5, batch_size=1, cache_mode="Off (Exact)", save_resume_checkpoint=False, local_seconds=None, \
        attention_backend="Default", sigmas=None: calls.append(cond["text"].shape) or "video"
    pipeline.sample_latents = fake
    magi2.install()
    sample = pipeline.sample_latents
    assert sample({"model_path": "x"}, {"text": text}) == "video" and calls == [text.shape]
    masked = {magi2.KEY: rack(row(2), ins, mask=left)}
    fails(lambda: sample(masked, {"text": text}), "0 of 4 steps had them")
    assert calls[-1] == (14, D) and magi2.RUN.get() is None
    fails(lambda: sample(masked, {"text": text}, batch_size=2), "one prompt and batch_size 1")
    fails(lambda: sample(masked, {"text": text}, attention_backend="Spark"), "Default or Flash H8")
    fails(lambda: rack(row(1), {"dial_0": {**dial, "meta": {"name": "h3"}}}), "was made for MiniMax H3; this model is MAGI-2")

    # follow_words and on_sound: a scouting run, then the same clip again with the mask it found
    log = []

    def stepping(model_bundle, cond, steps=6, fps=12.5, batch_size=1, cache_mode="Off (Exact)", save_resume_checkpoint=False, local_seconds=None,
                 attention_backend="Default", sigmas=None):
        seq, g = sequence(cond["text"], audio=8), torch.Generator().manual_seed(1)
        video, audio = torch.randn(48, *GRID, generator=g), torch.randn(8, 64, generator=g)
        for i in range(steps):
            t = 1 - i / steps
            log.append((i, len(cond["text"])))
            out = seq.forward(model, video, torch.full((3,), t), audio, t)
        return torch.cat([o.flatten() for o in out])
    pipeline.sample_latents = stepping
    magi2.install()
    sample = pipeline.sample_latents
    cond, second = {"text": text, "prompt": "a face, his Face; surface"}, {"text": other}
    offsets, magi2.prompt_offsets = magi2.prompt_offsets, lambda c: [(0, 1), (1, 6), (6, 7), (7, 11), (11, 16), (16, 17), (17, 25)]
    node = lambda **kw: magi2_nodes.Magi2DialRegion.execute(model={"model_path": "x"}, cond=second, **kw).result[0]
    try:
        assert follow.word_rows(magi2.prompt_offsets(cond), cond["prompt"], ["face"]) == {"face": [1, 4]}, "whole words, any case"
        seen, real = [], follow.mask
        follow.mask = lambda *a: seen.append(real(*a)) or seen[-1]
        out = sample(node(follow_words="face"), cond)
        assert log == [(i, 7) for i in range(3)] + [(i, 11) for i in range(6)], f"three scouting steps on the plain prompt, then the whole run: {log}"
        found = seen[0][0]
        assert found.shape == GRID and 0 <= float(found.min()) and float(found.max()) <= 1 and magi2.RUN.get() is None
        assert torch.equal(out, sample(node(mask=found), cond)), "the found mask is not what the second run used"
        differ(out, sample({"model_path": "x"}, cond), "the second prompt through the found mask", 1e-4)
        both = sample(node(follow_words="face", mask=black), cond)
        assert float(seen[-1][0].max()) == 0 and torch.equal(both, sample(node(mask=black), cond)), "a given mask limits the found one"
        assert "NO HIT" in (sample(node(on_sound=True), cond), seen[-1][1])[1], "a clip without a hit must say so"
        fails(lambda: sample(node(follow_words="hand"), cond), "'hand' is not in the main prompt")
        fails(lambda: sample(node(on_sound=True), cond, steps=3), "more than 3 sampling steps")
        fails(node, "connect a mask, type follow_words")
    finally:
        magi2.prompt_offsets, follow.mask = offsets, real
    quiet = torch.zeros(132, 64)
    quiet[59:] = 1  # one jump, at row 59 of a 3.08 s clip
    level, starts = follow.hits(quiet, 20, 25.0, 44100 / 1024, .55)
    assert starts == [1.37] and level[:9].max() == 0 and level[9] == 1 and (level[10:].diff() <= 0).all() and level[-1] < .3, (starts, level)

    # Make Dial, on a projection small enough to check by hand
    weight = torch.randn(40, D, generator=noise)
    vocab = {}
    encode = lambda t, groups=(): torch.stack([vocab.setdefault(w, torch.randn(D, generator=noise)) for w in (t + " ".join(str(g) for g in groups)).split()])
    space, pairs, subjects = magi2.Space(weight), "{subject} by day ||| {subject} at night\n! {subject} soft ||| {subject} loud", "A man\nA dog"
    made, report = magi2.make_dial(encode, space, pairs, subjects, "night")
    image = lambda t: torch.nn.functional.linear(encode(t).mean(0), weight).double()
    prompts, weights, holds = core.parse_pairs(pairs, subjects)
    basis = core.nuisance_basis(core.nuisance_pairs(subjects), image, 3)
    want = torch.stack([image(b) - image(a) for a, b in prompts]).mean(0)
    hold = core.hold_basis([torch.stack([image(b) - image(a) for a, b in holds[""]]).mean(0)], basis)
    want = want - basis @ (basis.T @ want)
    want = want - hold @ (hold.T @ want)
    close(space.image(made["vec"]), want, "Make Dial against core's arithmetic", 1e-3)
    assert made["vec"].shape == (D,) and "hold pairs removed" in report and core.dial_family(made) == "MAGI-2"
    pics, report = magi2.make_reference_dial(encode, space, [{"image_path": "a"}], [{"image_path": "b"}, {"image_path": "c"}], ["figure_1"], "p", "pictures")
    assert "pair agreement n/a" in report and pics["meta"]["n_pictures_b"] == 2
    print("test_dial_magi2: PASS")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        main()
