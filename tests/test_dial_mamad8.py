#!/usr/bin/env python3
"""Dials on ComfyUI-MAGI2-Mamad ("MAGI-2 Home"), against that pack's own engine and kernels.

  MAMAD_PACK=<folder of the pack> COMFYUI_ROOT=<ComfyUI> python tests/test_dial_mamad8.py [cuda:N]      (needs an NVIDIA card with 8 GB free)

No model files: MAGI-2 at full width with random weights, as the pack's own probe builds it, driven through Model.step. Only DEPTH layers run: over
all 40, random weights turn INT8 rounding into a difference as large as a dial's. Two results count as equal when they differ by less than half of
what the dial changes, and the test first makes sure that rounding stays well under that and that 'no dial' would fail it.
Exit code 0 = pass.
"""
import importlib
import importlib.util
import os
import sys
import types
from types import SimpleNamespace

from test_dial_rack import torch  # puts ComfyUI on the path and loads the dials as mai_dials

PACK = os.environ["MAMAD_PACK"]
DEVICE = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
spec_ = importlib.util.spec_from_file_location("mamad_pack", os.path.join(PACK, "__init__.py"), submodule_search_locations=[PACK])
sys.modules["mamad_pack"] = importlib.util.module_from_spec(spec_)
comfy_nodes = types.ModuleType("nodes")
comfy_nodes.NODE_CLASS_MAPPINGS = {"MAGI2HomeLoadModel": type("MAGI2HomeLoadModel", (), {"__module__": "mamad_pack.nodes"})}
sys.modules["nodes"] = comfy_nodes
magi2 = importlib.import_module("mai_dials.magi2")
mamad8, regions, follow, timecurve = magi2.mamad8, *(importlib.import_module(f"mai_dials.{n}") for n in ("regions", "follow", "timecurve"))
mamad8.install()
model, selftest, layout = mamad8.engine("model"), mamad8.engine("selftest"), mamad8.engine("layout")
W = layout.STREAMS * layout.WIDTH
LEVELS, DEPTH = [1., .9, .7, .4, 0.], 2
model.LAYERS = DEPTH
gen = torch.Generator(DEVICE).manual_seed(1)
normal = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE)


def build():
    net = object.__new__(model.Model)
    net.device, net.shuttle, net.energy, net.layers, net.text, net.loras = DEVICE, None, {}, {}, {}, {}
    net.embed = {n: (normal(W, d) / d ** .5, normal(W) / 10) for n, d in (("video", 48), ("audio", 64), ("text", 5120))}
    net.final = [normal(n, W) / W ** .5 for n in (48, 64)]
    for moe, mods in ((False, 3), (True, 1)):
        layer = selftest._layer(gen, moe, mods)
        layer.mixers = [(normal(mods, 24, W) / W ** .5, normal(24)) for _ in range(2)]
        if moe:
            layer.router, layer.bias = (normal(layout.HEADS * 256, 512) / 16).bfloat16(), normal(layout.HEADS * 256) / 10
        for i in range(layout.LAYERS):
            if (i in layout.EXPERT_LAYERS) == moe:
                net.layers[i] = SimpleNamespace(i=i, **vars(layer))
    return net


with torch.inference_mode():
    NET, BANK = build(), selftest._bank(gen)[0]
    MATRIX = NET.embed["text"]
    TEXT, OTHER, VEC = normal(40, 5120).cpu(), normal(40, 5120).cpu(), (normal(5120) * 30).cpu()
LOADER, PLAN = SimpleNamespace(get=lambda key: BANK, release=lambda: None), SimpleNamespace(saw=lambda layer, energy: None)


@torch.inference_mode()
def render(text, spec=None, step=0, clips=1):
    NET.embed["text"], NET.text, NET.energy = MATRIX, {}, {}
    setattr(NET, mamad8.OPTION, spec)
    try:
        some = [model.Clip(NET, text, 256, 256, 2.0, 7, 12.5) for _ in range(1)]
        for c in some:
            c.levels = LEVELS
        out, = NET.step(some, [(c.video, c.audio) for c in some], LEVELS[step], LEVELS[step], PLAN, LOADER, lambda: None)
        return torch.cat([x.float().flatten().cpu() for x in out]), some[0]
    finally:
        setattr(NET, mamad8.OPTION, None)


def off(a, b):
    return float((a - b).norm() / b.norm())


row = lambda s, **more: {"vec": VEC, "strength": s, "curve": None, "blocks": None, **more}
region = lambda mask=None, **more: regions.Region("r", [(VEC, 1., None)], mask=mask, options={"audio": True}, **more)
S = mamad8.Spec
plain, clip = render(TEXT)
dial, _ = render(TEXT + VEC)
V = clip.V * 48
effect, failed = off(dial, plain), []


def check(name, a, b, most):
    d = off(a, b)
    print(f"{'ok  ' if d <= most else 'FAIL'} {name}: {d:.4f} (at most {most:.4f})")
    if d > most:
        failed.append(name)


print(f"a dial of strength 1 moves the result by {effect:.3f}; tokens {clip.T}, video {clip.V}")
check("same run twice", render(TEXT)[0], plain, 0)
noise = off(render(TEXT + 1e-4 * torch.randn_like(TEXT))[0], plain)
print(f"a change of 0.0001 in the prompt moves it by {noise:.3f}")
near = .5 * effect
assert 1.5 * noise < near and off(plain, dial) > near, 'this test cannot tell a dial from rounding'
check("row = dial written into the prompt", render(TEXT, S([row(1.)]))[0], dial, near)
check("row of strength 0 = no dial", render(TEXT, S([row(0.)]))[0], plain, 1e-6)
env = [row(1., curve=lambda p: 1. if p > .5 else 0.)]
check("step envelope, off at step 1", render(TEXT, S(env))[0], render(TEXT)[0], 1e-6)
check("step envelope, on at step 4", render(TEXT, S(env), 3)[0], render(TEXT + VEC, None, 3)[0], near)
check("block strengths all 1 = dial", render(TEXT, S([row(1., blocks=[1.] * 40)]))[0], render(TEXT, S([row(1.)]))[0], 1e-6)
late = render(TEXT, S([row(1., blocks=[0.] + [1.] * 39)]))[0]
print(f"{'ok  ' if off(late, plain) > 1e-3 and off(late, dial) > 1e-3 else 'FAIL'} block strengths from block 1: {off(late, plain):.3f} from plain, {off(late, dial):.3f} from the dial")

# the attention itself, one layer at a time
with torch.inference_mode():
    for i in (0, 20):
        layer, x = NET.layers[i], normal(clip.T, layout.WIDTH).bfloat16()
        base, own = model.attention(layer, x.clone(), clip), mamad8.attention(layer, x.clone(), clip, None, None)
        check(f"layer {i}: our attention = the pack's", own, base, .05)
        for name, gate, want in (("white mask reads only the copy", 1., True), ("black mask reads only the prompt", 0., False)):
            n = clip.sizes[2]
            longer = SimpleNamespace(sizes=[*clip.sizes[:2], 2 * n], T=clip.T + n, rope=torch.cat([clip.rope, clip.rope[-n:]]), sparse=None)
            x2 = torch.cat([x, normal(n, layout.WIDTH).bfloat16()])
            start = clip.T - n
            bias = regions.attention_bias(clip.T + n, [(start, clip.T), (clip.T, clip.T + n)], [(0, start, regions.share(torch.full((1, start), gate)))], DEVICE)
            got = mamad8.attention(layer, x2.clone(), longer, bias)[:start]
            alone = torch.cat([x[:start], x2[clip.T:] if want else x[start:]])
            check(f"layer {i}: {name}", got, model.attention(layer, alone, clip)[:start], .05)

white, black = torch.ones(8, 8), torch.zeros(8, 8)
silent = regions.Region("r", [(VEC, 1., None)], mask=black, options={"audio": False})
a, c = render(TEXT, S([], [silent]))
check("black mask = no dial", a, plain, near)
check("white mask with sound = dial", render(TEXT, S([], [region(white)]))[0], dial, near)
check("region prompt everywhere = that prompt", render(TEXT, S([], [regions.Region("r", [], prompt=OTHER, options={"audio": True})]))[0], render(OTHER)[0], near)
longer = torch.cat([OTHER, TEXT[:13]])
got, c = render(TEXT, S([], [regions.Region("r", [], prompt=longer, options={"audio": True})]))
check("a longer region prompt", got, render(longer)[0], near)
assert c.sizes[2] == 40 + 53 and len(c.rope) == c.T == sum(c.sizes)

# a fast time curve: rows before the switch read the prompt alone, rows after it the dialled copy alone
with torch.inference_mode():
    clock = timecurve.check_spec({"type": "keys", "unit": "seconds", "interp": "step", "smooth": 0, "steps": 99, "audio": "protect", "points": [[0, 0], [1., 1]]})
    NET.embed["text"], NET.text = MATRIX, {}
    late_ = S([], magi2.time_regions("t", VEC, 1., clock))
    setattr(NET, mamad8.OPTION, late_)
    timed = model.Clip(NET, TEXT, 256, 256, 2.0, 7, 12.5)
    setattr(NET, mamad8.OPTION, None)
    timed.levels = LEVELS
    short_ = model.Clip.__new__(model.Clip)
    short_.__dict__.update(sizes=list(timed.sizes), T=timed.T, rope=timed.rope)
    run = mamad8.Run(late_, timed, DEVICE)
    run.at_level(1.)
    layer, n, start = NET.layers[20], len(TEXT), clip.V + clip.A
    x = normal(timed.T, layout.WIDTH).bfloat16()
    run.layer = 20
    got = mamad8.attention(layer, x.clone(), timed, run.bias())
    first, second = (model.attention(layer, torch.cat([x[:start], x[start + i * n:start + (i + 1) * n]]), short_) for i in (0, 1))
    per = clip.grid[1] * clip.grid[2]
    gate_ = run.region_gates(run.shape)[0, :clip.V].view(clip.grid[0], -1).mean(1).tolist()
    edge = gate_.index(1.)
    assert gate_ == [0.] * edge + [1.] * (clip.grid[0] - edge) and 0 < edge < clip.grid[0], gate_
    check("fast curve: frames before the switch read the prompt", got[:edge * per], first[:edge * per], .05)
    check("fast curve: frames after it read the copy", got[edge * per:clip.V], second[edge * per:clip.V], .05)
    print(f"     reading the other copy instead would differ by {off(first[:clip.V], second[:clip.V]):.3f}")
    assert off(first[:clip.V], second[:clip.V]) > .05

# words of a prompt, by the pack's tokenizer
prompt = "A red boat rocks. The boat waits."
spans = mamad8.offsets(prompt, torch.zeros(len(mamad8.engine("text").words()(prompt, add_special_tokens=False)["input_ids"]) + 2, 5120))
rows = follow.word_rows(spans, prompt, ["boat"])["boat"]
assert [prompt[slice(*spans[i])].strip() for i in rows] == ["boat", "boat"], rows
print("ok   follow_words finds its words in the prompt")

# LoRAs on the attention matrices, in our masked attention
with torch.inference_mode():
    for i in (0, 20):
        layer, x = NET.layers[i], normal(clip.T, layout.WIDTH).bfloat16()
        bare = model.attention(layer, x.clone(), clip)
        kept, lora = layer.lora, mamad8.engine("lora").Lora
        made = lambda rows, columns, mods: lora([(normal(8, columns).bfloat16() / columns ** .5, normal(rows, 8).bfloat16() / 2) for _ in range(mods)])
        mods = 3 if i == 0 else 1
        layer.lora = {"attention.linear_qkv": made(10240, layout.WIDTH, mods), "attention.linear_proj": made(layout.WIDTH, 8192, mods)}
        base, own = model.attention(layer, x.clone(), clip), mamad8.attention(layer, x.clone(), clip, None, None)
        print(f"     the LoRA changes layer {i} by {off(base, bare):.3f}")
        assert off(base, bare) > .2
        check(f"layer {i} with a LoRA: our attention = the pack's", own, base, .05)
        layer.lora = kept

# the blended curve: two predictions, mixed per latent frame, in one pass
ones = [{"shift": VEC, "time": {"type": "keys", "points": [[0, 1]], "interp": "hold", "steps": 99, "audio": "follow"}, "features": None}]
real, mamad8.Run.blend_weights = mamad8.Run.blend_weights, lambda self, b, seq: (torch.tensor([0.] * (seq.grid[0] // 2) + [1.] * (seq.grid[0] - seq.grid[0] // 2)), torch.zeros(seq.A))
half = render(TEXT, S([], [], ones))[0]
mamad8.Run.blend_weights = real
t, h, w = clip.grid
view = lambda x: x[:V].view(48, t, h, w)
check("blend: frames before the switch = no dial", view(half)[:, :t // 2].flatten(), view(plain)[:, :t // 2].flatten(), 1e-5)
check("blend: frames after it = the dial", view(half)[:, t // 2:].flatten(), view(dial)[:, t // 2:].flatten(), near)
check("blend: protected sound = no dial", half[V:], plain[V:], 1e-5)

held = model.Clip.sparse
model.Clip.sparse = types.SimpleNamespace(begin=lambda *a: None)
try:
    render(TEXT, S([], [], ones))
    failed.append("a blend with sparse attention was not refused")
except ValueError:
    print("ok   a blend with sparse attention is refused")
model.Clip.sparse = held

# scouting: the map of a followed word, and the guessed sound
scout = S([], [], [])
scout.tap = follow.Tap({"word": [3, 4]})
assert scout, 'a scouting run with no other dial must still count as one'
render(TEXT, scout, 0)
try:
    render(TEXT, scout, follow.SCOUT_STEPS - 1)
    failed.append("scouting did not stop")
except follow.Scouted:
    tap = scout.tap
    good = tap.blocks == DEPTH and tap.maps["word"].shape == (clip.V,) and tap.sound.shape == (clip.A, 64) and tap.grid == tuple(clip.grid)
    print(f"{'ok  ' if good else 'FAIL'} scouting read {tap.blocks} blocks, map {tuple(tap.maps['word'].shape)}, sound {tuple(tap.sound.shape)}")
    failed += [] if good else ["scouting"]
check("afterwards a run without dials is the pack's own", render(TEXT)[0], plain, 0)
print("test_dial_mamad8:", "FAIL " + ", ".join(failed) if failed else "PASS")
sys.exit(bool(failed))
