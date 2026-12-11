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

        # 7. All-zero pass-through & V3 node registration
        m_zero, _ = basins.apply_basin_rack(patcher, v1_path, [0.0] * 6)
        assert m_zero is patcher
        assert "MAIDialBasinRack" in nodes.NODE_CLASS_MAPPINGS
        out_n = nodes.BasinDialRack.execute(model=patcher, basin_file="none").result[0]
        assert out_n is patcher
        out_live = nodes.BasinDialRack.execute(model=patcher, basin_file=v1_path, strength=0.5, dial_1=1.0).result[0]
        assert out_live is not patcher

    print("dial basins: schema v1/legacy, resolution-agnostic 4x4, Step-1 gating, 2^3 corners, Auto-Spread, stacking, H3, HyperFlow auto-remap, Krea2, IG4.6 and node passed")


if __name__ == "__main__":
    main()
