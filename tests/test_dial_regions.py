#!/usr/bin/env python3
"""Self-attention masks and block strengths on Ideogram 4.6, and the shared mask math.

  python tests/test_dial_regions.py      (uses the ComfyUI checkout two levels up, or $COMFYUI_ROOT)

CPU only, no model files: a tiny instance of the real Ideogram4Transformer2DModel.
  1. a white mask equals the plain dial and a black mask equals no dial, also with padded text and with references;
  2. a half mask changes the masked tokens' attention only: after one block the other half is unchanged;
  3. a region prompt at amount 1 on a white mask equals rendering that prompt, and leaves an unconditional pass alone;
  4. several racks add regions, holds and envelopes work inside a mask, and the original model is untouched;
  5. block strengths: all ones equals the plain dial, a late start changes the result, envelopes scale it;
  6. a word mask: found by a short scouting run, and equal to the same mask given by hand;
  7. mask_tokens: area averaging and the first-frame-alone clip mapping; attention_bias keeps copies apart.
Exit code 0 = pass.
"""
import importlib
import json

import test_dial_models as models
from test_dial_models import comfy, core, fails, nodes, torch
from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel
from comfy.patcher_extension import copy_nested_dicts

regions = importlib.import_module("mai_dials.regions")
SIGMAS = torch.tensor([1., .8, .5, .2, 0.])


def patcher(layers=3):
    models.FAMILIES["Ideogram 4.6"] = (lambda: models.tiny(
        Ideogram4Transformer2DModel, in_channels=4, num_layers=layers, num_attention_heads=2, attention_head_dim=16,
        intermediate_size=64, adaln_dim=16, llm_features_dim=24, mrope_section=(4, 2, 2), ref_in_channels=16), 24)
    return models.patcher("Ideogram 4.6")


def call(m, clip, step=1, text="a dog at night", pad=False, refs=False, cond=(0,), capture=None):
    """One diffusion-model call with the patcher's options, as ComfyUI makes it."""
    dm = m.model.diffusion_model
    ctx = clip.encode_from_tokens_scheduled(text)[0][0]
    ctx = ctx.expand(len(cond), -1, -1)
    mask = None
    if pad:
        ctx = torch.cat((ctx, torch.zeros_like(ctx[:, :1])), 1)
        mask = torch.ones(ctx.shape[:2], dtype=torch.long)
        mask[:, -1] = 0
    options = {**copy_nested_dicts(m.model_options["transformer_options"]), "wrappers": m.wrappers, "sample_sigmas": SIGMAS,
               "sigmas": SIGMAS[step:step + 1], "cond_or_uncond": list(cond)}
    kw = {"ref_latents": [torch.randn(1, 4, 4, 4, generator=torch.Generator().manual_seed(4))]} if refs else {}
    x = torch.randn(1, 4, 4, 6, generator=torch.Generator().manual_seed(9)).expand(len(cond), -1, -1, -1)
    hook = dm.layers[0].register_forward_hook(lambda mod, a, out: capture.append(out.detach().clone())) if capture is not None else None
    try:
        with torch.no_grad():
            return dm(x, torch.full((len(cond),), .5), ctx, mask, options, **kw)
    finally:
        assert "_backbone" not in dm.__dict__, "the model was left patched"
        if hook:
            hook.remove()


def rack(m, rows, dials, mask=None):
    return nodes.DialRack.execute(model=m, rack=json.dumps(rows), dials=dials, mask=mask).result[0]


def close(a, b, what, atol=2e-5):
    assert torch.allclose(a, b, atol=atol), f"{what}: max difference {float((a - b).abs().max()):.2e}"


def differ(a, b, what, by=1e-3):
    assert float((a - b).abs().max()) > by, f"{what}: no difference"


WHITE, BLACK = torch.ones(1, 64, 96), torch.zeros(1, 64, 96)
LEFT = torch.zeros(1, 64, 96)
LEFT[..., :48] = 1


def check_mask(m, clip, dial, other):
    ins = {"dial_0": dial, "dial_1": other}
    row = lambda i, s, **kw: {"input": f"dial_{i}", "strength": s, **kw}
    for kw in ({}, {"pad": True}):
        plain, dialled = call(m, clip, **kw), call(rack(m, [row(0, 1.5)], ins), clip, **kw)
        differ(plain, dialled, "the dial")
        close(call(rack(m, [row(0, 1.5)], ins, WHITE), clip, **kw), dialled, f"white mask is not the plain dial {kw}")
        close(call(rack(m, [row(0, 1.5)], ins, BLACK), clip, **kw), plain, f"black mask is not the plain prompt {kw}")
    close(call(rack(m, [row(0, 1.5)], ins, BLACK), clip, refs=True), call(m, clip, refs=True), "black mask with references")
    differ(call(rack(m, [row(0, 1.5)], ins, WHITE), clip, refs=True), call(m, clip, refs=True), "white mask with references")

    a, b = [], []
    call(m, clip, capture=a)
    call(rack(m, [row(0, 1.5)], ins, LEFT), clip, capture=b)
    before, after = (h[0][:, -24:].reshape(4, 6, -1) for h in (a, b))
    close(before[:, 3:], after[:, 3:], "tokens outside the mask changed in block 0")
    differ(before[:, :3], after[:, :3], "tokens inside the mask")

    # two racks: the second keeps the first's region, and a half + half of one dial is the whole dial
    both = rack(rack(m, [row(0, 1.5)], ins, LEFT), [row(0, 1.5)], ins, 1 - LEFT)
    assert len(both.model_options["transformer_options"][regions.KEY]) == 2 and regions.KEY not in m.model_options["transformer_options"]
    close(call(both, clip), call(rack(m, [row(0, 1.5)], ins), clip), "two halves of one dial")
    # a plain rack before a masked one acts everywhere
    chained = rack(rack(m, [row(1, 1.)], ins), [row(0, 1.5)], ins, WHITE)
    close(call(chained, clip), call(rack(m, [row(0, 1.5), row(1, 1.)], ins), clip), "plain rack + masked rack")

    held = [row(0, 1.5), {**row(1, 0), "hold": True}]
    close(call(rack(m, held, ins, WHITE), clip), call(rack(m, held, ins), clip), "hold inside a mask")
    early = rack(m, [row(0, 1.5, envelope="early")], ins, WHITE)
    close(call(early, clip, step=0), call(rack(m, [row(0, 1.5)], ins), clip, step=0), "early envelope, first step")
    close(call(early, clip, step=3), call(m, clip, step=3), "early envelope, last step")
    fails(lambda: rack(m, [row(0, 1., blocks=[1, 1, 0])], ins, WHITE), "a masked rack takes strengths")
    fails(lambda: call(rack(rack(m, [row(0, 1., blocks=[1, 1, 0])], ins), [row(0, 1.)], ins, WHITE), clip), "cannot share a model")
    assert rack(m, [row(0, 0)], ins, WHITE) is m


def check_prompt(m, clip):
    cond = clip.encode_from_tokens_scheduled("two red foxes in deep snow")
    region = lambda mask, amount=1.: nodes.DialRegion.execute(model=m, conditioning=cond, mask=mask, amount=amount).result[0]
    fox = call(m, clip, text="two red foxes in deep snow")
    differ(fox, call(m, clip), "the prompts")
    close(call(region(WHITE), clip), fox, "a white region prompt is not that prompt")
    close(call(region(BLACK), clip), call(m, clip), "a black region prompt")
    close(call(region(WHITE), clip, cond=(1,)), call(m, clip, cond=(1,)), "the unconditional pass changed")
    out = call(region(WHITE), clip, cond=(1, 0))
    close(out[:1], call(m, clip), "unconditional half of a joint batch")
    close(out[1:], fox, "conditional half of a joint batch")
    assert region(WHITE, 0.) is m
    far = nodes.DialRegion.execute(model=m, conditioning=cond, mask=WHITE, amount=1., first_block=50, last_block=99).result[0]
    close(call(far, clip), call(m, clip), "a region past the last block")


def check_blocks(m, clip, dial):
    ins = {"dial_0": dial}
    row = lambda s, **kw: [{"input": "dial_0", "strength": s, **kw}]
    plain, dialled = call(m, clip), call(rack(m, row(1.5), ins), clip)
    close(call(rack(m, row(1.5, blocks=[1, 1, 1]), ins), clip), dialled, "all blocks is not the plain dial")
    late = call(rack(m, row(1.5, blocks=[0, 0, 1]), ins), clip)
    differ(late, plain, "a late block")
    differ(late, dialled, "a late block against the whole dial")
    fails(lambda: rack(m, row(1., blocks=[1, 1]), ins), "cover 2 blocks; this model has 3")
    # with an envelope: the sampler wrapper compiles the per-step strengths
    e = rack(m, row(1.5, blocks=[1, 1, 1], envelope="early"), ins)
    sampler, = [w for w in e.get_wrappers("sampler_sample", regions.blocks.envelopes.WRAPPER_KEY)]
    compiled = sampler.compile(SIGMAS, e)
    stepped = e.clone()
    stepped.add_wrapper_with_key("diffusion_model", "test", compiled)
    close(call(stepped, clip, step=0), call(rack(m, row(1.5), ins), clip, step=0), "block envelope, first step")
    close(call(stepped, clip, step=3), call(m, clip, step=3), "block envelope, last step")


def check_words(m, clip, dial):
    """The word mask: the scouting run reads each block's attention, and the real run equals the same mask given by hand."""
    words = importlib.import_module("mai_dials.words")

    class Clip:  # a tokenizer with ComfyUI's shape: {name: [[(id, weight), ...]]}
        def tokenize(self, text):
            return {"t": [[(t, 1.) for t in ["<user>", *text.split(), "<end>"]]]}

        def encode_from_tokens_scheduled(self, tokens):
            return clip.encode_from_tokens_scheduled(" ".join(t for t, _ in tokens["t"][0]))
    assert words.word_prompt(Clip(), "green coat")[1] == (5, 7) and words.parse(" face, hands,face,") == ["face", "hands"]
    q, k = torch.zeros(1, 1, 6, 4), torch.zeros(1, 1, 6, 4)
    q[0, 0, 4, 0], k[0, 0, 3, 0] = 10., 10.  # picture token 4 looks at the word in row 3
    share = words.share_of_word(q, k, (0, 3), (3, 4), (4, 6), .5)[0]
    assert share[0] > .99 and abs(float(share[1]) - .25) < 1e-6, share

    ins = {"dial_0": dial}
    rows = json.dumps([{"input": "dial_0", "strength": 1.5}])
    racked = nodes.DialRack.execute(model=m, rack=rows, dials=ins, mask_words="fox", clip=Clip()).result[0]
    wrapper, = racked.get_wrappers("sampler_sample", regions.KEY)
    seen = []

    def sampler(guider, sigmas, extra_args, callback, noise):
        fake = racked.clone()
        fake.model_options = extra_args["model_options"]
        seen.append((len(sigmas) - 1, extra_args["model_options"]["transformer_options"][regions.KEY], callback))
        return call(fake, clip, step=0)
    out = wrapper(sampler, None, SIGMAS, {"model_options": racked.model_options}, "callback", torch.zeros(1, 4, 4, 6))
    assert [(n, c) for n, _, c in seen] == [(3, None), (4, "callback")], "the scouting run is not a short, silent run before the real one"
    maps = words.LAST["maps"]
    assert {(w, b) for w, _, b in maps} == {("fox", 0), ("fox", 1), ("fox", 2)} and words.LAST["grid"] == (4, 6)
    mask = seen[1][1][0].mask
    assert mask.shape == (1, 4, 6) and not seen[1][1][0].words and 0 < float(mask.mean()) < 1
    close(out, call(rack(m, json.loads(rows), ins, mask), clip, step=0), "a word mask against the same mask by hand")
    assert racked.model_options["transformer_options"][regions.KEY][0].words, "the model's own region was changed"
    half = nodes.DialRack.execute(model=m, rack=rows, dials=ins, mask=LEFT, mask_words="fox", clip=Clip()).result[0]
    seen.clear()
    wrapper(sampler, None, SIGMAS, {"model_options": half.model_options}, None, torch.zeros(1, 4, 4, 6))
    assert torch.allclose(seen[1][1][0].mask[..., :3], mask[..., :3]) and float(seen[1][1][0].mask[..., 3:].max()) == 0, "mask and word do not both count"
    fails(lambda: nodes.DialRack.execute(model=m, rack=rows, dials=ins, mask_words="fox"), "connect clip")


def check_math():
    g = regions.mask_tokens(LEFT, 1, 4, 6).reshape(4, 6)
    assert torch.equal(g[:, :3], torch.ones(4, 3)) and torch.equal(g[:, 3:], torch.zeros(4, 3))
    clip = torch.arange(9.).reshape(9, 1, 1).expand(9, 4, 4) / 8  # 9 pictures -> 3 latent frames: 0 | 1-4 | 5-8
    assert torch.allclose(regions.mask_tokens(clip, 3, 1, 1), torch.tensor([0., 2.5, 6.5]) / 8)
    assert torch.allclose(regions.mask_tokens(clip[:3], 5, 2, 2).reshape(5, 4)[0], torch.zeros(4))
    for shape in ((4,), (1, 2, 3, 4, 5)):
        fails(lambda: regions.mask_tokens(torch.ones(shape), 1, 2, 2), "the mask must be")
    shares = regions.share(torch.tensor([[.25, 1., 0.], [.25, 1., 0.]]))
    assert torch.allclose(shares, torch.tensor([[.5, 0., 1.], [.25, .5, 0.], [.25, .5, 0.]]))
    q, k = regions.attention_bias(9, [(0, 2), (2, 5)], [(5, 8, torch.tensor([[1., 0., .5], [0., 1., .5]]))])
    bias = q @ k.T
    assert torch.equal(bias[0], torch.tensor([0., 0, -60, -60, -60, 0, 0, 0, 0])) and torch.equal(bias[3, :2], torch.tensor([-60., -60]))
    assert torch.allclose(bias[7], torch.tensor([.5] * 5 + [1.] * 4).log()) and torch.equal(bias[8], bias[0])


def main():
    check_math()
    m, clip = patcher()
    dial, _ = core.make_dial(clip, m, models.PAIRS, models.SUBJECTS, "night", "post", debias=False)
    other, _ = core.make_dial(clip, m, "{subject} in calm weather ||| {subject} in a storm", models.SUBJECTS, "storm", "post", debias=False)
    comfy.model_management.unload_all_models()
    check_mask(m, clip, dial, other)
    check_prompt(m, clip)
    check_blocks(m, clip, dial)
    check_words(m, clip, dial)
    print("test_dial_regions: PASS")


if __name__ == "__main__":
    main()
