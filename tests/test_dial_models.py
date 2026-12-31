#!/usr/bin/env python3
"""Dials on MOSS-Image, Krea 2 and Ideogram 4.6: the TEXT_PATHS adapters, family checks and envelopes.

  python tests/test_dial_models.py      (uses the ComfyUI checkout two levels up, or $COMFYUI_ROOT)

CPU only, no model files: tiny instances of the real MOSSImage, SingleStreamDiT and Ideogram4Transformer2DModel classes in a ModelPatcher.
  1. each adapter's refine runs the model's own text path (MOSS: TextEmbedder after proj; Krea: txtfusion + txtmlp; Ideogram 4.6: llm_cond_norm + llm_cond_proj), and
     Make Dial's post dial is the pair mean of post-seam token means;
  2. a post dial shifts the post module's output by strength * vec and reaches the DiT; on Krea it equals a txtmlp.3 bias
     diff and on Ideogram 4.6 it equals a llm_cond_proj.bias diff (and keeps text_mask padding zeroed), the reason neither has a separate pre seam (Make Dial refuses pre there); a MOSS pre dial biases text_embedder.proj;
     a clone on another copy of the weights (multi-GPU deepclone, non-dynamic delegate) shifts its own post module;
  3. dial files record their family; the rack and Combine Dials refuse another family's dial, and old files count as H3;
     picture and video dials and the probe bank say clearly which families they work on;
  4. step envelopes: constant equals the plain rack bit for bit, each step of an early envelope equals the rack at that
     step's strength, nested envelope racks add up, and nothing is shifted outside sampling.
Exit code 0 = pass.
"""
import importlib
import json
import tempfile
import zlib

from test_dial_rack import comfy, core, folder_paths, nodes, torch
import comfy.model_management
import comfy.ops
from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel
from comfy.ldm.krea2.model import SingleStreamDiT
from comfy.ldm.moss_image.model import MOSSImage
from comfy.patcher_extension import WrapperExecutor, WrappersMP, copy_nested_dicts, get_all_wrappers

envelopes = importlib.import_module("mai_dials.envelopes")
analysis = importlib.import_module("mai_dials.analysis")
presets = importlib.import_module("mai_dials.presets")
OPS = comfy.ops.disable_weight_init
SIGMAS = torch.tensor([1., .8, .5, .2, 0.])
PAIRS = "{subject} by day ||| {subject} at night\n{subject} under warm light ||| {subject} under cold light"
SUBJECTS = "A man\nA dog"


def tiny(cls, **kw):
    torch.manual_seed(3)
    dm = cls(operations=OPS, **kw)
    for p in dm.parameters():
        p.data = torch.randn_like(p) * 0.2
    return dm


FAMILIES = {
    "MOSS-Image": (lambda: tiny(MOSSImage, dim=32, ffn_dim=64, num_heads=2, num_layers=1, text_dim=24, latent_channels=4), 24),
    "Krea 2": (lambda: tiny(SingleStreamDiT, features=32, tdim=16, txtdim=16, heads=2, kvheads=2, multiplier=2, layers=1,
                            channels=4, txtlayers=3, txtheads=2, txtkvheads=2), 48),
    "Ideogram 4.6": (lambda: tiny(Ideogram4Transformer2DModel, in_channels=4, num_layers=1, num_attention_heads=2,
                                  attention_head_dim=16, intermediate_size=64, adaln_dim=16, llm_features_dim=24,
                                  mrope_section=(4, 2, 2)), 24),
}


class Fake(torch.nn.Module):
    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm

    def get_dtype_inference(self):
        return torch.float32


class FakeClip:
    def __init__(self, dim):
        self.dim = dim

    def tokenize(self, text):
        return text

    def encode_from_tokens_scheduled(self, text):
        vecs = [torch.randn(self.dim, generator=torch.Generator().manual_seed(zlib.crc32(w.encode()))) for w in text.split()]
        return [[torch.stack(vecs).unsqueeze(0), {}]]


def patcher(family):
    make, dim = FAMILIES[family]
    return comfy.model_patcher.ModelPatcher(Fake(make()), load_device=torch.device("cpu"), offload_device=torch.device("cpu")), FakeClip(dim)


def post_tokens(dm, ctx):
    """The post seam as the model computes it in its own forward."""
    if isinstance(dm, MOSSImage):
        return dm.text_embedder(ctx[None], dm.rope(0, 0, ctx.shape[0], ctx.device))[0]
    if isinstance(dm, Ideogram4Transformer2DModel):
        return dm.llm_cond_proj(dm.llm_cond_norm(ctx[None]))[0]
    return dm.txtmlp(dm.txtfusion(dm._unpack_context(ctx[None])))[0]


def patched(m, fn):
    comfy.model_management.unload_all_models()  # Make Dial leaves the base loaded, which would skip the clone's weight patches
    m.patch_model()
    try:
        return fn(m.model.diffusion_model).detach().clone()
    finally:
        m.unpatch_model()


def forward(dm, transformer_options={}):
    x = torch.randn(1, 4, 4, 4, generator=torch.Generator().manual_seed(9))
    dim = 48 if isinstance(dm, SingleStreamDiT) else 24
    ctx = FakeClip(dim).encode_from_tokens_scheduled("a dog at night")[0][0]
    if isinstance(dm, Ideogram4Transformer2DModel):
        # Include a masked-out padding token to verify PostShift preserves text_mask zeroing
        pad = torch.zeros_like(ctx[:, :1])
        ctx = torch.cat((ctx, pad), dim=1)
        mask = torch.ones((1, ctx.shape[1]), dtype=torch.long)
        mask[:, -1] = 0
        return dm(x, torch.tensor([0.5]), ctx, attention_mask=mask, transformer_options=transformer_options)
    return dm(x, torch.tensor([0.5]), ctx, transformer_options=transformer_options)


def run(m):
    """One diffusion-model call with the patcher's wrappers, outside sampling."""
    return patched(m, lambda dm: forward(dm, {"wrappers": m.wrappers}))


def sample(m, sigmas=SIGMAS):
    """One apply-model call per step through the patcher's sampler wrappers, as ComfyUI's sampler makes them."""
    comfy.model_management.unload_all_models()
    m.patch_model()
    try:
        dm = m.model.diffusion_model

        def apply(x, t, c_concat, c_crossattn, control, transformer_options):
            return forward(dm, transformer_options).detach().clone()

        def run(model, schedule, extra_args):
            opts = extra_args["model_options"]["transformer_options"]
            out = []
            for s in schedule[:-1]:
                call = {**opts, "sigmas": torch.tensor([float(s)])}
                out.append(WrapperExecutor.new_executor(apply, get_all_wrappers(WrappersMP.APPLY_MODEL, call)).execute(None, s, None, None, None, call))
            return out

        extra_args = {"model_options": copy_nested_dicts({"transformer_options": {"wrappers": m.wrappers}})}
        return WrapperExecutor.new_executor(run, m.get_all_wrappers(WrappersMP.SAMPLER_SAMPLE)).execute(m, sigmas, extra_args)
    finally:
        m.unpatch_model()
        assert envelopes.SHIFT.get() is None, "envelope shift leaked out of the call"


def rack(m, rows, dials):
    return nodes.DialRack.execute(model=m, rack=json.dumps(rows), dials=dials).result[0]


def fails(fn, text):
    try:
        fn()
    except ValueError as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError(f"expected error: {text}")


def check_family(family):
    m, clip = patcher(family)
    dm = m.model.diffusion_model
    path = core.text_path(m)
    assert path.family == family
    ctx = clip.encode_from_tokens_scheduled("a dog at night")[0][0][0]
    pre = dm.get_submodule(path.pre)(ctx) if path.pre else ctx
    assert torch.equal(path.refine(dm, pre), post_tokens(dm, ctx)), "adapter refine differs from the model's text path"

    dial, report = core.make_dial(clip, m, PAIRS, SUBJECTS, "night", "post", debias=False)
    mean = lambda t: post_tokens(dm, clip.encode_from_tokens_scheduled(t)[0][0][0]).float().mean(0)
    expected = torch.stack([mean(b) - mean(a) for a, b in core.parse_pairs(PAIRS, SUBJECTS)[0]]).mean(0)
    assert torch.allclose(dial["vec"], expected, atol=1e-6), "post dial is not the pair mean at the post seam"
    assert (dial["target"], dial["mode"], dial["meta"]["model_family"]) == (path.post, "post", family)
    debiased, _ = core.make_dial(clip, m, PAIRS, SUBJECTS, "night", "post")
    assert debiased["vec"].norm() < dial["vec"].norm() and "debias removed" in _

    steered = m.clone()
    core.apply_dial(steered, dial, 1.5)
    handle = dm.get_submodule(path.post).register_forward_hook(lambda module, args, out: out + 1.5 * dial["vec"])
    try:
        expected = forward(dm).detach()
    finally:
        handle.remove()
    assert torch.equal(run(steered), expected), "post dial is not strength * vec on the post module's output"
    assert not torch.allclose(run(steered), forward(dm).detach()), "post dial did not reach the DiT"

    if path.pre is None:
        fails(lambda: core.make_dial(clip, m, PAIRS, SUBJECTS, "x", "pre"), f"{family} has no pre_refiner seam")
        bias_key = "diffusion_model.llm_cond_proj.bias" if family == "Ideogram 4.6" else "diffusion_model.txtmlp.3.bias"
        as_bias = m.clone()
        as_bias.add_patches({bias_key: ("diff", (dial["vec"],))}, 1.5)
        assert torch.allclose(patched(as_bias, forward), run(steered), atol=1e-5), f"post dial != {bias_key} diff"
    else:
        pre_dial, report = core.make_dial(clip, m, PAIRS, SUBJECTS, "x", "pre")
        assert pre_dial["target"] == path.pre and "calibrated" in report
        biased = m.clone()
        core.apply_dial(biased, pre_dial, 1.0)
        assert torch.allclose(patched(biased, lambda d: d.get_submodule(path.pre)(ctx)), pre + pre_dial["vec"], atol=1e-6)

    image = torch.rand(1, 8, 8, 3)
    if family == "Ideogram 4.6":
        fails(lambda: core.make_video_dial(clip, m, [(image, 24)], [(image, 24)], "x", "x"), "this model is Ideogram 4.6 (makes one still picture")
    else:
        fails(lambda: core.make_picture_dial(clip, m, [image], [image], ["<Picture 1>"], "x"), f"works on MiniMax H3, Ideogram 4.6, MAGI-2; this model is {family}")
    return m, clip, dial


def check_envelopes(m, clip, dial):
    other, _ = core.make_dial(clip, m, "{subject} in calm weather ||| {subject} in a storm", SUBJECTS, "storm", "post", debias=False)
    ins = {"dial_0": dial, "dial_1": other}
    row = lambda i, s, **kw: {"input": f"dial_{i}", "strength": s, **kw}
    plain = sample(m)
    constant = rack(m, [row(0, 1.3, envelope="constant")], ins)
    expected = sample(rack(m, [row(0, 1.3)], ins))
    assert all(torch.equal(a, b) for a, b in zip(sample(constant), expected)), "constant envelope != plain rack"
    assert torch.equal(run(constant), forward(m.model.diffusion_model).detach()), "shifted outside sampling"

    early = rack(m, [row(0, 1., envelope="early")], ins)
    values = envelopes.EnvelopeForward([("a", dial, 1., envelopes.envelope_curve("early"))], SIGMAS).rows[0][2]
    for i, (got, strength) in enumerate(zip(sample(early), values)):
        want = sample(rack(m, [row(0, strength)], ins))[i] if strength else plain[i]
        assert torch.equal(got, want), f"early envelope step {i} (strength {strength})"

    nested = rack(rack(m, [row(0, 1., envelope="constant")], ins), [row(1, -.5)], ins)
    both = sample(rack(m, [row(0, 1.), row(1, -.5)], ins))
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(sample(nested), both)), "nested envelope racks did not add"
    assert sum(isinstance(w, envelopes.ScheduledShift) for w in nested.get_wrappers(WrappersMP.DIFFUSION_MODEL, core.POST_KEY)) == 1


def check_clone(family, dial):
    """A clone on another copy of the weights, as deepclone_multigpu and the non-dynamic delegate make it, applies the
    rack's dials to its own post module: equal to the rack on that model, not to the original's output."""
    m, _ = patcher(family)
    other, _ = patcher(family)
    for p in other.model.parameters():
        p.data = p.data * 1.5
    ins = {"dial_0": dial}
    for rows in ([{"input": "dial_0", "strength": 1.}], [{"input": "dial_0", "strength": 1., "envelope": "early"}]):
        racked = rack(m, rows, ins)
        moved = racked.clone(model_override=(other.model, ({}, {}, {}, set())))
        got = sample(moved)
        assert all(torch.equal(a, b) for a, b in zip(got, sample(rack(other, rows, ins)))), f"{family} clone did not shift its own module"
        assert not torch.equal(got[0], sample(racked)[0])


def check_files(models):
    (moss, moss_dial), (krea, krea_dial), (ig46, ig46_dial) = models
    with tempfile.TemporaryDirectory(prefix="models_dials_") as tmp:
        folder_paths.add_model_folder_path("loras", tmp, is_default=True)
        core.save_dial(moss_dial, "moss_night")
        core.save_dial(krea_dial, "krea_night")
        core.save_dial(ig46_dial, "ig46_night")
        old = {"vec": torch.ones(32), "target": "token_refiner", "mode": "post", "meta": {"name": "old_h3"}}
        core.save_dial(old, "old_h3")
        loaded = core.load_dial("dials/moss_night.safetensors")
        loaded_ig = core.load_dial("dials/ig46_night.safetensors")
        assert core.dial_family(loaded) == "MOSS-Image" and core.dial_family(core.load_dial("dials/old_h3.safetensors")) == "MiniMax H3"
        assert core.dial_family(loaded_ig) == "Ideogram 4.6"
        steered = rack(moss, [{"dial": "dials/moss_night.safetensors", "strength": 1}], None)
        assert not steered.object_patches and not steered.patches
        assert [type(w) for w in steered.get_wrappers(WrappersMP.DIFFUSION_MODEL, core.POST_KEY)] == [core.PostShift]
        steered_ig = rack(ig46, [{"dial": "dials/ig46_night.safetensors", "strength": 1}], None)
        assert [type(w) for w in steered_ig.get_wrappers(WrappersMP.DIFFUSION_MODEL, core.POST_KEY)] == [core.PostShift]
        fails(lambda: rack(krea, [{"dial": "dials/moss_night.safetensors", "strength": 1}], None), "dial night was made for MOSS-Image; this model is Krea 2")
        fails(lambda: rack(ig46, [{"dial": "dials/moss_night.safetensors", "strength": 1}], None), "dial night was made for MOSS-Image; this model is Ideogram 4.6")
        fails(lambda: rack(moss, [{"dial": "dials/ig46_night.safetensors", "strength": 1}], None), "dial night was made for Ideogram 4.6; this model is MOSS-Image")
        fails(lambda: rack(moss, [{"dial": "dials/old_h3.safetensors", "strength": 1}], None), "was made for MiniMax H3; this model is MOSS-Image")
        fails(lambda: rack(moss, [{"dial": "dials/moss_night.safetensors", "strength": 1}, {"dial": "dials/old_h3.safetensors", "hold": True}], None),
              "was made for MiniMax H3")
        assert rack(krea, [{"dial": "dials/moss_night.safetensors", "strength": 0}], None) is krea, "an inactive row was checked"
        fails(lambda: analysis.dial_profile("dials/krea_night.safetensors"),
              "no probe bank for Krea 2 yet")
        fails(lambda: analysis.dial_profile("dials/ig46_night.safetensors"),
              "no probe bank for Ideogram 4.6 yet")
        combine = lambda a, b: nodes.CombineDials.execute(a=a, b=b, weight_a=1., weight_b=.5, orthogonalize=False, name="").result[0]
        fails(lambda: combine(loaded, core.load_dial("dials/old_h3.safetensors")), "dial a was made for MOSS-Image, dial b for MiniMax H3")
        fails(lambda: combine(loaded_ig, loaded), "dial a was made for Ideogram 4.6, dial b for MOSS-Image")
        assert core.dial_family(combine(loaded, moss_dial)) == "MOSS-Image"
        assert core.dial_family(combine(loaded_ig, ig46_dial)) == "Ideogram 4.6"


def main():
    models = []
    for family in FAMILIES:
        m, clip, dial = check_family(family)
        check_envelopes(m, clip, dial)
        check_clone(family, dial)
        models.append((m, dial))
    check_files(models)
    print("test_dial_models: PASS")


if __name__ == "__main__":
    main()
