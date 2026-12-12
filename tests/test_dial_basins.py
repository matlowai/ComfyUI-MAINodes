#!/usr/bin/env python3
"""Residual-stream Basin Dial Rack tests (MOSS-Image + MiniMax H3).

  python tests/test_dial_basins.py

CPU only, no real weights: verifies dials_basin_v1 + legacy Exp 2/5 loading, resolution-agnostic
bilinear 4x4 interpolation on square and non-square grids, dynamic Step-1 sigma gating (including
CFG double-call), 2^3 corner permutation symmetry, deterministic Auto-Spread, stacking/chaining
with TurboUnclamp, family checks, and V3 node registration.
Exit code 0 = pass.
"""
import importlib.util
import os
import sys
import tempfile
import types

import torch
import torch.nn.functional as F
from aiohttp import web
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
COMFY = os.environ.get("COMFYUI_ROOT") or os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, COMFY)

import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True
import comfy.model_patcher  # noqa: E402
from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers  # noqa: E402
import server  # noqa: E402
server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())


def load_dials():
    pkg_dir = os.path.join(HERE, "..", "dials")
    spec = importlib.util.spec_from_file_location("mai_dials", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mai_dials"] = pkg
    spec.loader.exec_module(pkg)
    return (
        importlib.import_module("mai_dials.basins"),
        importlib.import_module("mai_dials.turbo_unclamp"),
        importlib.import_module("mai_dials.nodes"),
    )


basins, tu, nodes = load_dials()
D = 16
N_BLKS = 4


class MOSSImage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N_BLKS)])

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        return WrapperExecutor.new_class_executor(
            self._forward, self, get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
        B, C, H, W = x.shape
        hw = H * W
        h = torch.cat((x.flatten(2).transpose(1, 2), context), dim=1)  # [B, hw + text, D]
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        for i, blk in enumerate(self.layers):
            if ("single_block", i) in blocks_replace:
                def block_wrap(args, _blk=blk):
                    return {"img": _blk(args["img"])}
                h = blocks_replace[("single_block", i)]({"img": h, "transformer_options": transformer_options}, {"original_block": block_wrap})["img"]
            else:
                h = blk(h)
        return h[:, :hw].transpose(1, 2).reshape(B, C, H, W), h[:, hw:].clone()


class MiniMaxH3Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N_BLKS)])

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        return WrapperExecutor.new_class_executor(
            self._forward, self, get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
        vid, aud = x
        # vid: [1, D, T, H_lat, W_lat] -> pretend 2x2 spatial patching to (T, H_lat//2, W_lat//2)
        t, hp, wp = vid.shape[2], vid.shape[3] // 2, vid.shape[4] // 2
        n_vid = t * hp * wp
        t_len = context.shape[1]
        layout = types.SimpleNamespace(segments=[(0, t_len, "text"), (t_len, t_len + n_vid, "video")])
        v_tok = vid[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(n_vid, D)
        h = torch.cat((context[0], v_tok), dim=0)
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        for i, blk in enumerate(self.blocks):
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _blk=blk):
                    return {"img": _blk(args["img"])}
                h = blocks_replace[("double_block", i)]({"img": h, "layout": layout, "transformer_options": transformer_options}, {"original_block": block_wrap})["img"]
            else:
                h = blk(h)
        return h[t_len:].reshape(t, hp, wp, D), h[:t_len].clone()


class _Wrap(torch.nn.Module):
    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm


def run_sampler(patcher, sigmas, call_fn):
    extra_args = {"model_options": {"transformer_options": {}, "wrappers": {k: dict(v) for k, v in patcher.wrappers.items()}}}

    def inner_sample(model, sigmas_t, ea, *args, **kwargs):
        outs = []
        base_t_opts = ea["model_options"]["transformer_options"]
        wrappers = ea["model_options"]["wrappers"]
        for s in sigmas_t[:-1]:
            step_outs = []
            for _cfg in range(2):
                t_opts = dict(base_t_opts, sigmas=torch.tensor([float(s)]), wrappers=wrappers)
                step_outs.append(call_fn(patcher.model.diffusion_model, float(s), t_opts))
            outs.append(step_outs)
        return outs

    sampler_wrappers = get_all_wrappers(WrappersMP.SAMPLER_SAMPLE, extra_args["model_options"])
    return WrapperExecutor.new_executor(inner_sample, sampler_wrappers).execute(patcher, sigmas, extra_args)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(3)
        # 1. Save & reload canonical dials_basin_v1 multi-block file
        per_block = {
            1: {"basis_sp": torch.randn(6, 16, D), "stds_sp": torch.linspace(2.0, 0.5, 6),
                "basis_ch": torch.randn(4, D), "stds_ch": torch.linspace(1.5, 0.5, 4)},
            3: {"basis_sp": torch.randn(6, 16, D), "stds_sp": torch.linspace(2.5, 0.7, 6)},
        }
        v1_path = os.path.join(tmp, "moss_multi.basin.safetensors")
        basins.save_basin_file(v1_path, per_block, model_family="MOSS-Image", method="counterfactual_rollout", collapsed_block=3)
        loaded = basins.load_basin_file(v1_path)
        assert loaded["blocks"] == [1, 3] and loaded["family"] == "MOSS-Image"
        assert torch.allclose(loaded["per_block"][1]["basis_sp"], per_block[1]["basis_sp"])

        # Legacy Exp 2/5 single-block compatibility
        leg_path = os.path.join(tmp, "legacy_exp5.basin.safetensors")
        save_file({"basis_sp4": per_block[3]["basis_sp"], "stds_sp4": per_block[3]["stds_sp"]}, leg_path,
                  metadata={"block": "3", "method": "cross_turbo_pca"})
        leg = basins.load_basin_file(leg_path)
        assert leg["blocks"] == [3] and torch.allclose(leg["per_block"][3]["basis_sp"], per_block[3]["basis_sp"])

        # 2. Resolution-agnostic MOSS steering on square (8x8) and portrait (6x10) grids + Step-1 gating
        dm = MOSSImage().eval()
        patcher = comfy.model_patcher.ModelPatcher(_Wrap(dm), torch.device("cpu"), torch.device("cpu"))
        sigmas = torch.tensor([1.0, 0.91, 0.717, 0.024, 0.0])
        ctx = torch.randn(1, 5, D)

        for (H, W) in [(8, 8), (6, 10)]:
            x = torch.randn(1, D, H, W)
            m, _ = basins.apply_basin_rack(patcher, v1_path, [1.0, -0.5, 0.0, 0.0, 0.0, 0.0], strength=0.5, space="spatial", blocks_csv="3")
            outs = run_sampler(m, sigmas, lambda d, s, opts: d(x, torch.tensor([s * 1000.0]), ctx, opts))
            # Expected bilinear delta at block 3
            raw = (1.0 * per_block[3]["stds_sp"][0] * per_block[3]["basis_sp"][0]
                   - 0.5 * per_block[3]["stds_sp"][1] * per_block[3]["basis_sp"][1]) * 0.5
            up = F.interpolate(raw.view(4, 4, D).permute(2, 0, 1).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)
            assert float((outs[0][0][0] - (x + up)).abs().max()) < 1e-5, f"spatial delta mismatch at {H}x{W}"
            assert torch.equal(outs[0][0][0], outs[0][1][0]), "CFG double-call must see same Step-1 basin shift"
            assert torch.equal(outs[0][0][1], ctx), "text tokens must remain untouched"
            for st in (1, 2, 3):
                assert torch.equal(outs[st][0][0], x), f"Step {st+1} must be untouched under gate_steps=1"

        # 3. 2^3 corner symmetry and Auto-Spread determinism
        x = torch.zeros(1, D, 8, 8)
        corners = []
        for c in range(8):
            mc, _ = basins.apply_basin_rack(patcher, v1_path, [0.0] * 6, strength=0.4, permute_corner=c, permute_scale=1.0)
            oc = run_sampler(mc, sigmas, lambda d, s, opts: d(x, torch.tensor([s * 1000.0]), ctx, opts))[0][0][0]
            corners.append(oc)
        # Opposite corners (0 = ---, 7 = +++) are exact negatives
        assert float((corners[0] + corners[7]).abs().max()) < 1e-5, "corner 0 and corner 7 must be exact opposites"
        for i in range(8):
            for j in range(i + 1, 8):
                assert float((corners[i] - corners[j]).abs().max()) > 1e-3, f"corners {i} and {j} collided"

        ma1, _ = basins.apply_basin_rack(patcher, v1_path, [0.0] * 6, strength=0.5, auto_spread_radius=0.8, auto_spread_seed=42)
        ma2, _ = basins.apply_basin_rack(patcher, v1_path, [0.0] * 6, strength=0.5, auto_spread_radius=0.8, auto_spread_seed=42)
        ma3, _ = basins.apply_basin_rack(patcher, v1_path, [0.0] * 6, strength=0.5, auto_spread_radius=0.8, auto_spread_seed=43)
        oa1 = run_sampler(ma1, sigmas, lambda d, s, opts: d(x, torch.tensor([s * 1000.0]), ctx, opts))[0][0][0]
        oa2 = run_sampler(ma2, sigmas, lambda d, s, opts: d(x, torch.tensor([s * 1000.0]), ctx, opts))[0][0][0]
        oa3 = run_sampler(ma3, sigmas, lambda d, s, opts: d(x, torch.tensor([s * 1000.0]), ctx, opts))[0][0][0]
        assert torch.equal(oa1, oa2), "Auto-Spread must be deterministic for same seed"
        assert float((oa1 - oa3).abs().max()) > 1e-3, "Auto-Spread must vary across seeds"

        # 4. Stacking TWO BasinDialRack nodes adds cleanly without overwriting
        m_a, _ = basins.apply_basin_rack(patcher, v1_path, [1.0, 0, 0, 0, 0, 0], strength=0.5, blocks_csv="3")
        m_ab, _ = basins.apply_basin_rack(m_a, v1_path, [0, 1.0, 0, 0, 0, 0], strength=0.5, blocks_csv="3")
        m_both, _ = basins.apply_basin_rack(patcher, v1_path, [1.0, 1.0, 0, 0, 0, 0], strength=0.5, blocks_csv="3")
        o_ab = run_sampler(m_ab, sigmas, lambda d, s, opts: d(x, torch.tensor([s * 1000.0]), ctx, opts))[0][0][0]
        o_both = run_sampler(m_both, sigmas, lambda d, s, opts: d(x, torch.tensor([s * 1000.0]), ctx, opts))[0][0][0]
        assert float((o_ab - o_both).abs().max()) < 1e-5, "stacked BasinDialRack nodes failed additive composability"

        # 5. MiniMax H3 video spatial steering + family guard
        h3_path = os.path.join(tmp, "h3.basin.safetensors")
        basins.save_basin_file(h3_path, {2: {"basis_sp": per_block[3]["basis_sp"], "stds_sp": per_block[3]["stds_sp"]}},
                               model_family="MiniMax H3", method="counterfactual_rollout", collapsed_block=2)
        dm_h3 = MiniMaxH3Model().eval()
        p_h3 = comfy.model_patcher.ModelPatcher(_Wrap(dm_h3), torch.device("cpu"), torch.device("cpu"))
        try:
            basins.apply_basin_rack(p_h3, v1_path, [1.0] + [0.0] * 5)
            raise AssertionError("expected family mismatch error")
        except ValueError:
            pass
        mh3, _ = basins.apply_basin_rack(p_h3, h3_path, [1.0, 0, 0, 0, 0, 0], strength=0.5)
        vid = torch.zeros(1, D, 2, 8, 12)  # T=2, hp=4, wp=6
        aud = torch.zeros(1, 4, 2, 3)
        o_h3 = run_sampler(mh3, sigmas, lambda d, s, opts: d([vid, aud], torch.tensor([s * 1000.0]), ctx, opts))
        assert float(o_h3[0][0][0].abs().max()) > 1e-3, "H3 Step-1 spatial steering did not apply"
        assert torch.equal(o_h3[0][0][0][0], o_h3[0][0][0][1]), "H3 spatial delta should broadcast cleanly across T frames"
        assert torch.equal(o_h3[0][0][1], ctx[0]), "H3 text segment must stay untouched"
        assert float(o_h3[1][0][0].abs().max()) == 0.0, "H3 Step 2 must be untouched"

        # 6. Chaining TurboUnclamp + BasinDialRack composes cleanly (both fire on Step 1, neither on Step 2+)
        class _MossBlockWithProj(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.ModuleDict({
                    "ffn_up_gate": torch.nn.Linear(D, D, bias=False),
                    "ffn_down": torch.nn.Linear(D, D, bias=False),
                })

            def forward(self, x):
                return x + self.proj["ffn_down"](self.proj["ffn_up_gate"](x)) * 0.1

        dm_c = MOSSImage().eval()
        dm_c.layers = torch.nn.ModuleList([_MossBlockWithProj() for _ in range(N_BLKS)])
        dm_c.shared_block_modulation = torch.nn.Linear(1, 6 * D, bias=True)
        p_c = comfy.model_patcher.ModelPatcher(_Wrap(dm_c), torch.device("cpu"), torch.device("cpu"))
        lora_p = os.path.join(tmp, "chain_lora.safetensors")
        g_l = torch.Generator().manual_seed(55)
        save_file({
            "diffusion_model.layers.3.proj.ffn_up_gate.lora_down.weight": torch.randn(2, D, generator=g_l) * 0.2,
            "diffusion_model.layers.3.proj.ffn_up_gate.lora_up.weight": torch.randn(D, 2, generator=g_l) * 0.2,
            "diffusion_model.layers.3.proj.ffn_up_gate.alpha": torch.tensor(2.0),
        }, lora_p)
        m_tu, _ = tu.apply_turbo_unclamp(p_c, lora_p, strength=1.0, mean_clamp=0.25)
        m_both_nodes, _ = basins.apply_basin_rack(m_tu, v1_path, [1.0, 0, 0, 0, 0, 0], strength=0.5, blocks_csv="3")
        x_c = torch.randn(1, D, 8, 8)
        o_tu_only = run_sampler(m_tu, sigmas, lambda d, s, opts: d(x_c, torch.tensor([s * 1000.0]), ctx, opts))
        o_chain = run_sampler(m_both_nodes, sigmas, lambda d, s, opts: d(x_c, torch.tensor([s * 1000.0]), ctx, opts))
        assert float((o_chain[0][0][0] - o_tu_only[0][0][0]).detach().abs().max()) > 1e-3, "BasinDialRack did not apply after TurboUnclamp"
        assert torch.equal(o_chain[1][0][0], o_tu_only[1][0][0]), "BasinDialRack leaked into Step 2 when chained with TurboUnclamp"

        # 6b. Krea 2 SingleStreamDiT 6-arg WrapperExecutor spatial + channel steering
        class SingleStreamDiT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = 2
                self.diffusion_graphs = True
                self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N_BLKS)])

            def forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
                return WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
                ).execute(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

            def _forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
                bs, c, h, w = x.shape
                hp, wp = h // self.patch, w // self.patch
                img = x[:, :, :hp, :wp].flatten(2).transpose(1, 2)  # [1, hp*wp, D]
                txtlen = context.shape[1]
                comb = torch.cat((context, img), dim=1)
                for blk in self.blocks:
                    comb = blk(comb)
                return comb[:, txtlen:].transpose(1, 2).reshape(bs, D, hp, wp), comb[:, :txtlen]

        k2_path = os.path.join(tmp, "k2.basin.safetensors")
        basins.save_basin_file(k2_path, {3: per_block[3]}, model_family="Krea 2", method="counterfactual_rollout", collapsed_block=3)
        dm_k2 = SingleStreamDiT().eval()
        p_k2 = comfy.model_patcher.ModelPatcher(_Wrap(dm_k2), torch.device("cpu"), torch.device("cpu"))
        mk2, _ = basins.apply_basin_rack(p_k2, k2_path, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="both")
        x_k2 = torch.zeros(1, D, 12, 16)  # hp=6, wp=8
        o_k2 = run_sampler(mk2, sigmas, lambda d, s, opts: d(x_k2, torch.tensor([s]), ctx, transformer_options=opts))
        assert float(o_k2[0][0][0].abs().max()) > 1e-3, "Krea 2 Step-1 basin steering did not apply"
        assert torch.equal(o_k2[0][0][1], ctx), "Krea 2 text tokens must stay untouched"
        assert float(o_k2[1][0][0].abs().max()) == 0.0, "Krea 2 Step 2 must stay untouched"
        assert dm_k2.diffusion_graphs is True, "Krea 2 diffusion_graphs flag was not restored"
        for blk in dm_k2.blocks:
            assert len(blk._forward_hooks) == 0, "Krea 2 basin hook leaked"

        # 6c. Ideogram 4.6 Ideogram4Transformer2DModel trailing-image-token steering
        class Ideogram4Transformer2DModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N_BLKS)])

            def forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
                return WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
                ).execute(x, timesteps, context, attention_mask, transformer_options, **kwargs)

            def _forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
                bs, c, h, w = x.shape
                img = x.flatten(2).transpose(1, 2)  # [1, h*w, D]
                hw = img.shape[1]
                comb = torch.cat((context, img), dim=1)
                for lyr in self.layers:
                    comb = lyr(comb)
                return comb[:, -hw:].transpose(1, 2).reshape(bs, D, h, w), comb[:, :-hw]

        ig_path = os.path.join(tmp, "ig46.basin.safetensors")
        basins.save_basin_file(ig_path, {3: per_block[3]}, model_family="Ideogram 4.6", method="counterfactual_rollout", collapsed_block=3)
        dm_ig = Ideogram4Transformer2DModel().eval()
        p_ig = comfy.model_patcher.ModelPatcher(_Wrap(dm_ig), torch.device("cpu"), torch.device("cpu"))
        mig, _ = basins.apply_basin_rack(p_ig, ig_path, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="both")
        x_ig = torch.zeros(1, D, 6, 8)  # non-square 6x8 grid
        o_ig = run_sampler(mig, sigmas, lambda d, s, opts: d(x_ig, torch.tensor([s]), ctx, None, opts))
        assert float(o_ig[0][0][0].abs().max()) > 1e-3, "IG 4.6 Step-1 basin steering did not apply"
        assert torch.equal(o_ig[0][0][1], ctx), "IG 4.6 text tokens must stay untouched"
        assert float(o_ig[1][0][0].abs().max()) == 0.0, "IG 4.6 Step 2 must stay untouched"
        for lyr in dm_ig.layers:
            assert len(lyr._forward_hooks) == 0, "IG 4.6 basin hook leaked"

        # 6d. Structurally pruned 47-block HyperFlowModel auto-remaps 50-block H3 basins (dropped [6,21,22])
        class HyperFlowModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(47)])
                self.hit_blocks: list[int] = []

            def forward(self, x, timestep, context, transformer_options={}, **kwargs):
                return WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
                ).execute(x, timestep, context, transformer_options, **kwargs)

            def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
                vid_x = x[0]
                t, hp, wp = vid_x.shape[2], vid_x.shape[3] // 2, vid_x.shape[4] // 2
                txt_len = context.shape[1]
                n_vid = t * hp * wp
                h = torch.cat([context[0], torch.zeros(n_vid, D, dtype=vid_x.dtype)], dim=0)
                layout = types.SimpleNamespace(segments=[(0, txt_len, "text"), (txt_len, txt_len + n_vid, "video")])
                dit = transformer_options.get("patches_replace", {}).get("dit", {})
                self.hit_blocks = []
                for bi in range(len(self.blocks)):
                    key = ("double_block", bi)
                    if key in dit:
                        self.hit_blocks.append(bi)
                        h = dit[key]({"img": h, "layout": layout}, {"original_block": lambda a: {"img": a["img"]}})["img"]
                return h[txt_len:].view(t, hp, wp, D), h[:txt_len]

        h3_50_path = os.path.join(tmp, "h3_50blk.basin.safetensors")
        basins.save_basin_file(
            h3_50_path,
            {
                b: {k: v.clone() for k, v in per_block[3].items()}
                for b in (36, 40, 44)
            },
            model_family="MiniMax H3",
            method="cross_turbo_pca",
            collapsed_block=44,
        )
        dm_hf = HyperFlowModel().eval()
        p_hf = comfy.model_patcher.ModelPatcher(_Wrap(dm_hf), torch.device("cpu"), torch.device("cpu"))
        m_hf, rep_hf = basins.apply_basin_rack(p_hf, h3_50_path, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="spatial")
        assert "[36, 40, 44] -> [33, 37, 41]" in rep_hf, f"expected HyperFlow auto-remap in report, got:\n{rep_hf}"
        o_hf = run_sampler(m_hf, sigmas, lambda d, s, opts: d([vid, aud], torch.tensor([s * 1000.0]), ctx, opts))
        assert dm_hf.hit_blocks == [], "Step 4 must not hit any block hooks"
        # Check Step 1 explicitly
        _ = run_sampler(m_hf, sigmas[:2], lambda d, s, opts: d([vid, aud], torch.tensor([s * 1000.0]), ctx, opts))
        assert dm_hf.hit_blocks == [33, 37, 41], f"expected remapped blocks [33, 37, 41], got {dm_hf.hit_blocks}"
        assert float(o_hf[0][0][0].abs().max()) > 1e-3, "HyperFlow remapped spatial steering did not apply"

        # Already-remapped file with dropped_blocks metadata must NOT double-remap!
        h3_pre_path = os.path.join(tmp, "h3_preremapped.basin.safetensors")
        save_file(
            {"basis_sp4_b33": per_block[3]["basis_sp"], "stds_sp4_b33": per_block[3]["stds_sp"]},
            h3_pre_path,
            metadata={"model_family": "MiniMax H3", "method": "cross_turbo_pca", "dropped_blocks": "[6, 21, 22]"},
        )
        m_pre, rep_pre = basins.apply_basin_rack(p_hf, h3_pre_path, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="spatial")
        assert "auto-remapped" not in rep_pre, f"must not double-remap pre-remapped file: {rep_pre}"
        _ = run_sampler(m_pre, sigmas[:2], lambda d, s, opts: d([vid, aud], torch.tensor([s * 1000.0]), ctx, opts))
        assert dm_hf.hit_blocks == [33], f"expected [33], got {dm_hf.hit_blocks}"

        # 6e. Z-Image (NextDiT) dotted schema + 16:9 bilinear spatial + Early/Late 2D stacking!
        class NextDiT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 2
                self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N_BLKS)])

            def forward(self, x, timesteps, context, num_tokens, attention_mask=None, **kwargs):
                return WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    get_all_wrappers(WrappersMP.DIFFUSION_MODEL, kwargs.get("transformer_options", {})),
                ).execute(x, timesteps, context, num_tokens, attention_mask, **kwargs)

            def _forward(self, x, timesteps, context, num_tokens, attention_mask=None, transformer_options={}, **kwargs):
                bs, _, h, w = x.shape
                hp, wp = h // self.patch_size, w // self.patch_size
                hw = hp * wp
                cap_len = context.shape[1]
                img_seq = torch.cat((context, torch.zeros(bs, hw, D, dtype=x.dtype)), dim=1)
                patches = transformer_options.get("patches", {})
                for i, lyr in enumerate(self.layers):
                    img_seq = lyr(img_seq)
                    for p in patches.get("double_block", []):
                        out = p({"img": img_seq[:, cap_len:], "x": x, "block_index": i, "transformer_options": transformer_options})
                        if "img" in out:
                            img_seq[:, cap_len:] = out["img"]
                return img_seq[:, cap_len:].transpose(1, 2).reshape(bs, D, hp, wp), img_seq[:, :cap_len]

        zi_early_p = os.path.join(tmp, "zimage_early.basin.safetensors")
        zi_late_p = os.path.join(tmp, "zimage_late.basin.safetensors")
        save_file(
            {"b1.basis_sp": per_block[1]["basis_sp"], "b1.std_sp": per_block[1]["stds_sp"],
             "b1.basis_ch": per_block[1]["basis_ch"], "b1.std_ch": per_block[1]["stds_ch"]},
            zi_early_p,
            metadata={"format": "dials_basin_v1", "model_family": "Z-Image", "blocks": "[1]"},
        )
        save_file(
            {"b3.basis_sp": per_block[3]["basis_sp"], "b3.std_sp": per_block[3]["stds_sp"]},
            zi_late_p,
            metadata={"format": "dials_basin_v1", "model_family": "Z-Image", "blocks": "[3]"},
        )
        dm_zi = NextDiT().eval()
        p_zi = comfy.model_patcher.ModelPatcher(_Wrap(dm_zi), torch.device("cpu"), torch.device("cpu"))
        m_zi_e, _ = basins.apply_basin_rack(p_zi, zi_early_p, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="spatial")
        m_zi_2d, _ = basins.apply_basin_rack(m_zi_e, zi_late_p, [0, 1.0, 0, 0, 0, 0], strength=0.5, space="spatial")
        x_zi = torch.zeros(1, D, 12, 20)  # non-square 16:9-like hp=6, wp=10
        o_zi_e = run_sampler(m_zi_e, sigmas, lambda d, s, opts: d(x_zi, torch.tensor([s]), ctx, 5, transformer_options=opts))
        o_zi_2d = run_sampler(m_zi_2d, sigmas, lambda d, s, opts: d(x_zi, torch.tensor([s]), ctx, 5, transformer_options=opts))
        assert float(o_zi_e[0][0][0].abs().max()) > 1e-3, "Z-Image Step-1 spatial steering did not apply"
        assert float((o_zi_2d[0][0][0] - o_zi_e[0][0][0]).abs().max()) > 1e-3, "Z-Image 2D Early+Late stacking failed"
        assert torch.equal(o_zi_2d[0][0][1], ctx), "Z-Image caption tokens must stay untouched"
        assert float(o_zi_2d[1][0][0].abs().max()) == 0.0, "Z-Image Step 2 must stay untouched"

        # 6f. Qwen-Image-2.1 trailing-image-token steering (both prefix uncached AND prefix-cached!)
        class QwenImage21Transformer2DModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N_BLKS)])

            def forward(self, x, timestep, context, ref_latents=None, image_slots=None, transformer_options={}, **kwargs):
                return WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
                ).execute(x, timestep, context, ref_latents, image_slots, transformer_options, **kwargs)

            def _forward(self, x, timesteps, context, ref_latents=None, image_slots=None, transformer_options={}, cached_prefix=False, **kwargs):
                bs, _, h, w = x.shape
                hw = h * w
                img_t = torch.zeros(bs, hw, D, dtype=x.dtype)
                hs = img_t if cached_prefix else torch.cat((context, img_t), dim=1)
                dit = transformer_options.get("patches_replace", {}).get("dit", {})
                for i, blk in enumerate(self.transformer_blocks):
                    if ("single_block", i) in dit:
                        hs = dit[("single_block", i)]({"img": hs, "transformer_options": transformer_options}, {"original_block": lambda a, _b=blk: {"img": _b(a["img"])}})["img"]
                    else:
                        hs = blk(hs)
                pre = None if cached_prefix else hs[:, :-hw]
                return hs[:, -hw:].transpose(1, 2).reshape(bs, D, h, w), pre

        q21_p = os.path.join(tmp, "qwen21.basin.safetensors")
        save_file(
            {"b1.basis_sp": per_block[1]["basis_sp"], "b1.std_sp": per_block[1]["stds_sp"],
             "b3.basis_sp": per_block[3]["basis_sp"], "b3.std_sp": per_block[3]["stds_sp"]},
            q21_p,
            metadata={"format": "dials_basin_v1", "model_family": "Qwen-Image-2.1", "blocks": "[1, 3]"},
        )
        dm_q21 = QwenImage21Transformer2DModel().eval()
        p_q21 = comfy.model_patcher.ModelPatcher(_Wrap(dm_q21), torch.device("cpu"), torch.device("cpu"))
        mq21, _ = basins.apply_basin_rack(p_q21, q21_p, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="spatial")
        x_q21 = torch.zeros(1, D, 6, 8)
        o_q21_full = run_sampler(mq21, sigmas, lambda d, s, opts: d(x_q21, torch.tensor([s]), ctx, None, None, opts, cached_prefix=False))
        o_q21_cached = run_sampler(mq21, sigmas, lambda d, s, opts: d(x_q21, torch.tensor([s]), ctx, None, None, opts, cached_prefix=True))
        assert float(o_q21_full[0][0][0].abs().max()) > 1e-3, "Qwen-Image 2.1 Step-1 steering did not apply"
        assert torch.allclose(o_q21_full[0][0][0], o_q21_cached[0][0][0], atol=1e-5), "Qwen-Image 2.1 tail slice must match under prefix caching"
        assert torch.equal(o_q21_full[0][0][1], ctx), "Qwen-Image 2.1 text tokens must stay untouched"
        assert float(o_q21_full[1][0][0].abs().max()) == 0.0, "Qwen-Image 2.1 Step 2 must stay untouched"

        # 6g. LTX-2.5 (LTXAVModel) Video + Audio Joint AV Basin Steering & Unimodal Isolation!
        D_A = 8
        class LTXAVModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N_BLKS)])

            def forward(self, x, timestep, context, attention_mask=None, frame_rate=25, transformer_options={}, keyframe_idxs=None, **kwargs):
                return WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
                ).execute(x, timestep, context, attention_mask, frame_rate, transformer_options, keyframe_idxs, **kwargs)

            def _forward(self, x, timestep, context, attention_mask, frame_rate=25, transformer_options={}, keyframe_idxs=None, **kwargs):
                vid_x, aud_x = x
                bs, _, t, h, w = vid_x.shape
                vx = torch.zeros(bs, t * h * w, D, dtype=vid_x.dtype)
                ax = torch.zeros(bs, aud_x.shape[2], D_A, dtype=aud_x.dtype)
                dit = transformer_options.get("patches_replace", {}).get("dit", {})
                for i in range(len(self.transformer_blocks)):
                    if ("double_block", i) in dit:
                        vx, ax = dit[("double_block", i)]({"img": (vx, ax), "transformer_options": transformer_options}, {"original_block": lambda a: {"img": a["img"]}})["img"]
                return vx.view(bs, t, h, w, D), ax

        ltx_vid_p = os.path.join(tmp, "ltx25_vid.basin.safetensors")
        ltx_aud_p = os.path.join(tmp, "ltx25_aud.basin.safetensors")
        save_file(
            {"b1.basis_sp": per_block[1]["basis_sp"], "b1.std_sp": per_block[1]["stds_sp"]},
            ltx_vid_p,
            metadata={"format": "dials_basin_v1", "model_family": "LTX-2.5", "blocks": "[1]"},
        )
        save_file(
            {"b3.basis_ch": torch.randn(4, D_A), "b3.std_ch": torch.linspace(1.5, 0.5, 4)},
            ltx_aud_p,
            metadata={"format": "dials_basin_v1", "model_family": "LTX-2.5-Audio", "blocks": "[3]"},
        )
        dm_ltx = LTXAVModel().eval()
        p_ltx = comfy.model_patcher.ModelPatcher(_Wrap(dm_ltx), torch.device("cpu"), torch.device("cpu"))
        vid_ltx = torch.zeros(1, D, 3, 4, 6)  # T=3, H=4, W=6
        aud_ltx = torch.zeros(1, D_A, 12)
        m_ltx_aud, rep_la = basins.apply_basin_rack(p_ltx, ltx_aud_p, [1.0, 0, 0, 0, 0, 0], strength=0.6, space="spatial")
        assert "[stream=audio]" in rep_la and "space=channel" in rep_la, f"Audio basin must auto-select channel stream: {rep_la}"
        o_la = run_sampler(m_ltx_aud, sigmas, lambda d, s, opts: d([vid_ltx, aud_ltx], torch.tensor([s]), ctx, None, 24, opts))
        assert float(o_la[0][0][0].abs().max()) == 0.0, "LTX-2.5 Audio-only basin must NOT perturb video stream"
        assert float(o_la[0][0][1].abs().max()) > 1e-3, "LTX-2.5 Audio-only basin did not steer audio stream"
        assert float(o_la[1][0][1].abs().max()) == 0.0, "LTX-2.5 Audio basin leaked into Step 2"

        # Joint AV stacking (Video + Audio on the same LTXAVModel!)
        m_ltx_joint, _ = basins.apply_basin_rack(m_ltx_aud, ltx_vid_p, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="spatial")
        o_lj = run_sampler(m_ltx_joint, sigmas, lambda d, s, opts: d([vid_ltx, aud_ltx], torch.tensor([s]), ctx, None, 24, opts))
        assert float(o_lj[0][0][0].abs().max()) > 1e-3, "LTX-2.5 Joint AV did not steer video stream"
        assert torch.equal(o_lj[0][0][0][0, 0], o_lj[0][0][0][0, 2]), "LTX-2.5 spatial delta should broadcast across T frames"
        assert torch.allclose(o_lj[0][0][1], o_la[0][0][1], atol=1e-5), "LTX-2.5 Joint AV must preserve audio steering cleanly"
        assert float(o_lj[1][0][0].abs().max()) == 0.0 and float(o_lj[1][0][1].abs().max()) == 0.0, "LTX-2.5 Joint AV leaked into Step 2"

        # 6h. 8th DiT Family: Flux / FLUX.2-Klein hybrid double_blocks + single_blocks!
        class Flux(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 1
                self.double_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(2)])
                self.single_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])

            def forward(self, x, timestep, context, y=None, guidance=None, ref_latents=None, control=None, transformer_options={}, **kwargs):
                return WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
                ).execute(x, timestep, context, y, guidance, ref_latents, control, transformer_options, **kwargs)

            def _forward(self, x, timestep, context, y=None, guidance=None, ref_latents=None, control=None, transformer_options={}, **kwargs):
                bs, _, h, w = x.shape
                hw = h * w
                img = torch.zeros(bs, hw, D, dtype=x.dtype)
                txt = context.clone()
                dit = transformer_options.get("patches_replace", {}).get("dit", {})
                for i in range(len(self.double_blocks)):
                    if ("double_block", i) in dit:
                        out = dit[("double_block", i)]({"img": img, "txt": txt, "transformer_options": transformer_options}, {"original_block": lambda a: {"img": a["img"], "txt": a["txt"]}})
                        img, txt = out["img"], out["txt"]
                comb = torch.cat((txt, img), dim=1)
                t_opts = dict(transformer_options, img_slice=[txt.shape[1], comb.shape[1]])
                for i in range(len(self.single_blocks)):
                    if ("single_block", i) in dit:
                        comb = dit[("single_block", i)]({"img": comb, "transformer_options": t_opts}, {"original_block": lambda a: {"img": a["img"]}})["img"]
                return comb[:, txt.shape[1]:].view(bs, h, w, D), comb[:, :txt.shape[1]]

        flx_dbl_p = os.path.join(tmp, "flux_double.basin.safetensors")
        flx_sgl_p = os.path.join(tmp, "flux_single.basin.safetensors")
        save_file({"b1.basis_sp": per_block[1]["basis_sp"], "b1.std_sp": per_block[1]["stds_sp"]}, flx_dbl_p, metadata={"format": "dials_basin_v1", "model_family": "Flux", "blocks": "[1]"})
        save_file({"b4.basis_sp": per_block[3]["basis_sp"], "b4.std_sp": per_block[3]["stds_sp"]}, flx_sgl_p, metadata={"format": "dials_basin_v1", "model_family": "Flux", "blocks": "[4]"})
        dm_flx = Flux().eval()
        p_flx = comfy.model_patcher.ModelPatcher(_Wrap(dm_flx), torch.device("cpu"), torch.device("cpu"))
        m_flx, _ = basins.apply_basin_rack(p_flx, flx_dbl_p, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="spatial")
        m_flx, _ = basins.apply_basin_rack(m_flx, flx_sgl_p, [1.0, 0, 0, 0, 0, 0], strength=0.5, space="spatial")
        x_flx = torch.zeros(1, D, 6, 8)
        o_flx = run_sampler(m_flx, sigmas, lambda d, s, opts: d(x_flx, torch.tensor([s]), ctx, None, None, None, None, opts))
        assert float(o_flx[0][0][0].abs().max()) > 1e-3, "Flux hybrid double+single Step-1 basin steering did not apply"
        assert torch.equal(o_flx[0][0][1], ctx), "Flux text tokens must stay untouched"
        assert float(o_flx[1][0][0].abs().max()) == 0.0, "Flux Step 2 must stay untouched"

        # 7. All-zero pass-through & V3 node registration
        m_zero, _ = basins.apply_basin_rack(patcher, v1_path, [0.0] * 6)
        assert m_zero is patcher
        assert "MAIDialBasinRack" in nodes.NODE_CLASS_MAPPINGS
        out_n = nodes.BasinDialRack.execute(model=patcher, basin_file="none").result[0]
        assert out_n is patcher
        out_live = nodes.BasinDialRack.execute(model=patcher, basin_file=v1_path, strength=0.5, dial_1=1.0).result[0]
        assert out_live is not patcher

    print("dial basins: schema v1/dotted/legacy, resolution-agnostic 4x4, Step-1 gating, 2^3 corners, Auto-Spread, stacking, MOSS, H3, HyperFlow, Krea2, IG4.6, Z-Image, Qwen2.1, LTX-2.5 AV, Flux/FLUX.2 and node passed")


if __name__ == "__main__":
    main()
