"""Unit, GPU-kernel, and workflow-integrity tests for `h3_accel.py`.

Covers:
  - Pure-PyTorch LiteCa (basis SVD, Taylor extrapolation, box-ridge TTC, pruned & unpruned H3 models,
    chunked MLP parity, CFG dual-branch isolation, multi-run reset, CPU history offload, clone isolation).
  - Spark / Sol / Comfy-Kitchen INT8 attention override (reorder roundtrip, sparse-marker compatibility
    with H3AttentionMeasure, dense warmup & TokenRefiner gating, and live CUDA kernel accuracy test).
  - Safetensors-only AnyFlow 2.0 LoRA + scoped BasisHead (diffusers [value; gate] -> [gate; value] swap,
    .pt pickle rejection, exact horizon-basis partition of unity, zero permanent FinalLayer mutation).
  - H3AccelPreset end-to-end validation + Web UI & API workflow JSON structural integrity.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file

PACK_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = Path(os.environ.get("COMFYUI_DIR", str(PACK_ROOT.parent.parent)))
EXAMPLES_DIR = PACK_ROOT / "examples"

if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))


def _load_mainodes():
    mod_name = "mai_test_h3_accel_pkg"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(
        mod_name,
        str(PACK_ROOT / "__init__.py"),
        submodule_search_locations=[str(PACK_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _h3_accel():
    pkg = _load_mainodes()
    return sys.modules[f"{pkg.__name__}.h3_accel"]


def _make_tiny_h3_patcher(use_adaln_curves: bool = False):
    """Build a tiny synthetic ComfyUI MiniMaxH3Model wrapped in a real ModelPatcher (CPU, < 2 MB)."""
    import comfy.ldm.minimax.model as mm_mod
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling
    import comfy.ops
    import comfy.supported_models_base

    torch.manual_seed(1234)
    hidden = 64
    heads = 2
    head_dim = 32
    ffn = 96
    t_dim = 32 if use_adaln_curves else hidden
    num_blocks = 3

    dm = mm_mod.MiniMaxH3Model(
        hidden_size=hidden,
        num_layers=num_blocks,
        token_refiner_num_layers=1,
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        ffn_hidden_size=ffn,
        text_dim=hidden,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        timestep_input_dim=32,
        time_embed_hidden_size=hidden,
        time_embed_dim=t_dim,
        rope_inv_freq_len=4,
        adaln_curve_grid=33 if use_adaln_curves else None,
        dtype=torch.float32,
        device=torch.device("cpu"),
        operations=comfy.ops.manual_cast,
    )
    dm.eval().requires_grad_(False)
    # Give linear/norm layers small finite weights so outputs stay well-conditioned across 20 steps.
    with torch.no_grad():
        dm.rope.inv_freq.copy_(torch.tensor([1.0, 0.25, 0.0625, 0.015625], dtype=torch.float32))
        for name, p in dm.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
            elif p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)
            else:
                p.zero_()
        if use_adaln_curves:
            grid = torch.linspace(0.0, 1.0, dm.adaln_t_table.shape[0]).unsqueeze(1)
            freqs = torch.linspace(0.5, 4.0, dm.adaln_t_table.shape[1]).unsqueeze(0)
            dm.adaln_t_table.copy_(torch.sin(grid * freqs) * 0.5)

    class _Cfg(comfy.supported_models_base.BASE):
        unet_config = {}
        sampling_settings = {"shift": 12.0, "audio_shift": 3.0}

    cfg = _Cfg({})

    class _MS(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
        pass

    ms = _MS(cfg)
    ms.set_parameters(shift=12.0, audio_shift=3.0)

    class _DummyBaseModel(torch.nn.Module):
        def __init__(self, diffusion_model, model_sampling, model_config):
            super().__init__()
            self.diffusion_model = diffusion_model
            self.model_sampling = model_sampling
            self.model_config = model_config
            self.latent_format = None
            self.adm_channels = 0

        def memory_required(self, input_shape):
            return 0

    base = _DummyBaseModel(dm, ms, cfg)
    patcher = comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    return patcher


def _make_tiny_h3_inputs():
    video_x = torch.randn(1, 24, 2, 4, 4, dtype=torch.float32) * 0.1
    audio_x = torch.randn(1, 32, 2, 4, dtype=torch.float32) * 0.1
    context = torch.randn(1, 6, 64, dtype=torch.float32) * 0.1
    return [video_x, audio_x], context


# ==============================================================================
#  1. REGISTRATION & SCHEMA TESTS
# ==============================================================================

EXPECTED_NODES = (
    "H3LiteCa",
    "H3SparkAttn",
    "H3AnyFlow2LoRA",
    "H3AnyFlow2Sigmas",
    "H3AccelPreset",
)


def test_all_5_accel_nodes_registered():
    pkg = _load_mainodes()
    for nid in EXPECTED_NODES:
        assert nid in pkg.NODE_CLASS_MAPPINGS, f"Missing node: {nid}"
        assert nid in pkg.NODE_DISPLAY_NAME_MAPPINGS, f"Missing display name: {nid}"
        cls = pkg.NODE_CLASS_MAPPINGS[nid]
        schema = cls.GET_SCHEMA()
        assert schema.node_id == nid
        assert schema.category == "MAINodes/Accel"


# ==============================================================================
#  2. LITECA PURE-PYTORCH MATH & SYNTHETIC MINIMAX-H3 INTEGRATION
# ==============================================================================

def test_liteca_schedule_and_basis_math():
    ha = _h3_accel()
    anchors_20 = [s for s in range(20) if ha.liteca_is_anchor(s, 8, 5)]
    assert anchors_20 == [0, 1, 2, 3, 4, 5, 6, 7, 12, 17]
    anchors_30 = [s for s in range(30) if ha.liteca_is_anchor(s, 8, 5)]
    assert anchors_30 == [0, 1, 2, 3, 4, 5, 6, 7, 12, 17, 22, 27]

    # Exact rank-3 synthetic recovery via pooled_gate_basis
    torch.manual_seed(0)
    T, M, H = 20, 6, 16
    u = torch.randn(T, 3)
    groups = tuple(torch.einsum("tr,rmh->tmh", u, torch.randn(3, M, H)) + torch.randn(1, M, H) for _ in range(3))
    coords, weights = ha.pooled_gate_basis(groups, rank=3)
    assert coords.shape == (T, 3)
    for g, w in zip(groups, weights):
        assert w.shape == (3, M, H)
        centered = g - g.mean(dim=0, keepdim=True)
        recon = torch.einsum("tr,rmh->tmh", coords, w)
        assert float((centered - recon).abs().max()) < 1e-4

    # Box-ridge solver respects bounds & matches unconstrained solution inside box
    gram = torch.tensor([[4.0, 0.5, 0.0], [0.5, 3.0, 0.2], [0.0, 0.2, 2.0]], dtype=torch.float64)
    rhs = torch.tensor([100.0, -100.0, 1.0], dtype=torch.float64)
    sol = ha.solve_box_ridge(gram, rhs, bounds=(-5.0, 5.0), ridge=0.1)
    assert len(sol) == 3
    assert sol[0] == pytest.approx(5.0, abs=1e-6)
    assert sol[1] == pytest.approx(-5.0, abs=1e-6)
    assert -5.0 < sol[2] < 5.0


@pytest.mark.parametrize("use_adaln_curves", [False, True])
def test_liteca_synthetic_h3_20step_pruned_and_unpruned(use_adaln_curves):
    ha = _h3_accel()
    patcher = _make_tiny_h3_patcher(use_adaln_curves=use_adaln_curves)
    orig_dit = dict(patcher.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {}))

    patched = ha.apply_h3_liteca(
        patcher, warmup_steps=8, refresh_interval=5, max_order=1, gate_rank=3, use_ttc=True, offload_history=False,
    )
    # Clone isolation: original patcher must not be mutated
    assert dict(patcher.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})) == orig_dit

    sigmas = torch.linspace(1.0, 0.0, 21)
    x_in, context = _make_tiny_h3_inputs()
    dm = patched.get_model_object("diffusion_model")
    eng = patched.model_options["transformer_options"]["mainodes_liteca_engine"]

    # Run 2 consecutive 20-step trajectories to verify clean reset across runs
    for run_idx in range(2):
        eng.reset_run()
        eng.stats["anchor_steps"] = 0
        eng.stats["cached_steps"] = 0
        eng.stats["ttc_fits"] = 0
        eng.stats["skipped_warmup_captures"] = 0
        for step in range(20):
            s = sigmas[step]
            t_opts = {
                **patched.model_options["transformer_options"],
                "sample_sigmas": sigmas,
                "sigmas": s.reshape(1),
                "cond_or_uncond": [0],
                "wrappers": patched.wrappers,
            }
            # Attach wrappers through ComfyUI's standard transformer_options["wrappers"] path
            out = dm(x_in, torch.tensor([float(s) * 1000.0]), context, transformer_options=t_opts)
            assert len(out) == 2
            assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
        assert eng.stats["anchor_steps"] == 10, f"run {run_idx}: expected 10 anchors, got {eng.stats}"
        assert eng.stats["cached_steps"] == 10, f"run {run_idx}: expected 10 cached, got {eng.stats}"
        assert eng.stats["skipped_warmup_captures"] == 5, f"run {run_idx}: expected 5 dead warmup skips, got {eng.stats}"
        assert eng.stats["ttc_fits"] >= 3, f"run {run_idx}: expected >=3 TTC fits, got {eng.stats}"


def test_liteca_dead_warmup_skip_exact_parity():
    """Skipping dead warmup captures (plan()) must produce identical cached-step predictions."""
    ha = _h3_accel()
    patcher = _make_tiny_h3_patcher(use_adaln_curves=True)
    sigmas = torch.linspace(1.0, 0.0, 21)
    x_in, context = _make_tiny_h3_inputs()

    def _run(skip_dead: bool):
        p = ha.apply_h3_liteca(
            patcher, warmup_steps=8, refresh_interval=5, max_order=1, gate_rank=3,
            use_ttc=True, offload_history=False, skip_dead_warmup=skip_dead,
        )
        dm = p.get_model_object("diffusion_model")
        outs = []
        for step in range(20):
            s = sigmas[step]
            t_opts = {
                **p.model_options["transformer_options"],
                "sample_sigmas": sigmas,
                "sigmas": s.reshape(1),
                "cond_or_uncond": [0],
                "wrappers": p.wrappers,
            }
            outs.append(dm(x_in, torch.tensor([float(s) * 1000.0]), context, transformer_options=t_opts)[0])
        eng = p.model_options["transformer_options"]["mainodes_liteca_engine"]
        eng.flush_pending()
        return outs, eng

    outs_fast, eng_fast = _run(skip_dead=True)
    outs_full, eng_full = _run(skip_dead=False)
    assert eng_fast.stats["skipped_warmup_captures"] == 5
    assert eng_full.stats["skipped_warmup_captures"] == 0
    for step, (a, b) in enumerate(zip(outs_fast, outs_full)):
        assert float((a - b).abs().max()) < 1e-5, f"Step {step} diverged with skip_dead_warmup=True"


def test_liteca_ref2va_cond_mask_and_continuous_substeps():
    """Verify Ref2VA/FL2VA cond timelines, partial denoise_mask rows, continuous substeps, and joint CFG TTC."""
    ha = _h3_accel()
    patcher = _make_tiny_h3_patcher(use_adaln_curves=False)
    sigmas = torch.linspace(1.0, 0.0, 13)
    x_in, context = _make_tiny_h3_inputs()

    # Partial denoise_mask (frame 0 pinned = 0.0, frame 1 generated = 1.0) + Ref2VA image & audio refs!
    denoise_mask = torch.ones(1, 1, 2, 4, 4, dtype=torch.float32)
    denoise_mask[:, :, 0] = 0.0
    ref_img = torch.randn(1, 24, 1, 4, 4, dtype=torch.float32) * 0.1
    ref_aud = torch.randn(1, 32, 2, 2, dtype=torch.float32) * 0.1
    payload = {
        "refs": [
            {"kind": "image", "latent_h": 4, "latent_w": 4},
            {"kind": "audio", "ref_audio_t": 2},
        ],
        "cond_video_latents": [ref_img],
        "cond_audio_latents": [ref_aud],
        "visual_cond_noise_aug": 0.999,
        "audio_cond_noise_aug": 0.999,
    }

    p = ha.apply_h3_liteca(
        patcher, warmup_steps=4, refresh_interval=3, max_order=1, gate_rank=3,
        use_ttc=True, offload_history=False,
    )
    dm = p.get_model_object("diffusion_model")
    eng = p.model_options["transformer_options"]["mainodes_liteca_engine"]

    for step in range(12):
        s = sigmas[step]
        for branch in (0, 1):
            ctx = context if branch == 0 else context * -0.5
            t_opts = {
                **p.model_options["transformer_options"],
                "sample_sigmas": sigmas,
                "sigmas": s.reshape(1),
                "cond_or_uncond": [branch],
                "wrappers": p.wrappers,
            }
            out = dm(
                x_in, torch.tensor([float(s) * 1000.0]), ctx,
                transformer_options=t_opts, minimax_payload=payload, denoise_mask=denoise_mask,
            )
            assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
        eng.flush_pending()

    # Joint CFG TTC: both branches must share the exact same fitted coefficient vector!
    assert eng._branches[(0,)].coefficients == eng._branches[(1,)].coefficients
    # Basis key must contain separate video_cond, audio_cond & video_mask timelines (not just raw 3 tags)
    classes = eng._basis_cache_key[1]
    timelines = {tl for tl, _ in classes}
    assert "video_cond" in timelines, f"Missing video_cond timeline in {timelines}"
    assert "audio_cond" in timelines, f"Missing audio_cond timeline in {timelines}"
    assert any(isinstance(tl, tuple) and tl[0] == "video_mask" for tl in timelines), f"Missing video_mask in {timelines}"

    # Continuous position interpolation between knots (e.g. midpoint Heun/SDE step)
    mid_sigma = float(0.5 * (sigmas[5] + sigmas[6]))
    pos, fl_step, n_st = ha._resolve_continuous_position(sigmas, mid_sigma)
    assert n_st == 12 and fl_step == 5 and pos == pytest.approx(5.5, abs=1e-5)
    a_mid = eng.alpha_at(5.5)
    a_avg = 0.5 * (eng._coordinates[5] + eng._coordinates[6])
    assert float((a_mid - a_avg).abs().max()) < 1e-6

    # Regression: real MiniMax-H3 shift=12.0 sigmas rounded through fp32 timestep/1000.0 must snap exact knots!
    for steps in (20, 30):
        t_lin = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
        s_shift = (12.0 * t_lin) / (1.0 + 11.0 * t_lin)
        for k in range(steps):
            # Simulate ComfyUI's fp32 timestep = sigma * 1000.0 -> timestep.item() / 1000.0 (+ worst-case +/- 5e-7 jitter)
            for jitter in (0.0, 5e-7, -5e-7):
                sv = float((s_shift[k] * 1000.0).float().item()) / 1000.0 + jitter
                p_k, idx_k, n_k = ha._resolve_continuous_position(s_shift, sv)
                assert (p_k, idx_k, n_k) == (float(k), k, steps), f"steps={steps} k={k} jitter={jitter}: got {(p_k, idx_k, n_k)}"


def test_liteca_final_layer_jvp_matches_finite_diff_and_pdd():
    """_final_layer_jvp via final_layer.forward must match central finite difference on pdd=1 and pdd=4."""
    import comfy.ldm.minimax.model as mm_core
    import comfy.ops

    ha = _h3_accel()
    patcher = _make_tiny_h3_patcher(use_adaln_curves=False)
    dm = patcher.get_model_object("diffusion_model")

    for pdd_steps in (1, 4):
        torch.manual_seed(42 + pdd_steps)
        fl = mm_core.FinalLayer(
            hidden=64, t_dim=64, video_dim=96, audio_dim=32, eps=1e-6,
            pdd_steps=pdd_steps, dtype=torch.float32, device=torch.device("cpu"),
            operations=comfy.ops.manual_cast,
        )
        with torch.no_grad():
            for name, param in fl.named_parameters():
                if "norm" in name:
                    param.fill_(1.0)
                elif param.ndim >= 2:
                    torch.nn.init.normal_(param, std=0.1)
                else:
                    torch.nn.init.normal_(param, std=0.05)
        dm.final_layer = fl

        layout = SimpleNamespace(segments=[(0, 6, "text"), (6, 14, "audio"), (14, 30, "video")])
        mod_segments = [(0, 6, 1), (6, 14, 5), (14, 30, 0)]
        t_emb = torch.randn(2, 64, dtype=torch.float32)
        h = torch.randn(30, 64, dtype=torch.float32)
        v = torch.randn(30, 64, dtype=torch.float32) * 0.2
        sigmas = torch.linspace(1.0, 0.0, 9)
        sigma_v = float(sigmas[2])

        jvp = ha._final_layer_jvp(
            dm, t_emb, mod_segments, layout, h, v,
            sigma_v=sigma_v, sample_sigmas=sigmas, shift_v=12.0, shift_a=3.0,
        )
        assert jvp is not None and torch.isfinite(jvp).all()

        # Central finite difference reference
        eps_fd = 1e-3
        grids = (mm_core.pdd_grid(pdd_steps, 12.0), mm_core.pdd_grid(pdd_steps, 3.0))
        with torch.no_grad():
            out_p = fl(h + eps_fd * v, t_emb, (14, 30, 0), (6, 14, 1), sigma_v, sigmas, grids)
            out_m = fl(h - eps_fd * v, t_emb, (14, 30, 0), (6, 14, 1), sigma_v, sigmas, grids)
            fd = torch.cat([((p - m) / (2.0 * eps_fd)).flatten() for p, m in zip(out_p, out_m)])
        rel_err = float((jvp - fd).norm() / fd.norm().clamp_min(1e-8))
        assert rel_err < 1e-3, f"pdd_steps={pdd_steps}: JVP rel_err={rel_err}"


def test_liteca_oom_spill_and_integrity_check(caplog):
    """Verify auto-OOM CPU spill moves history cleanly and step-0 integrity check passes without false alarms."""
    import logging

    ha = _h3_accel()
    patcher = _make_tiny_h3_patcher(use_adaln_curves=True)
    sigmas = torch.linspace(1.0, 0.0, 13)
    x_in, context = _make_tiny_h3_inputs()

    p = ha.apply_h3_liteca(
        patcher, warmup_steps=4, refresh_interval=3, max_order=1, gate_rank=3,
        use_ttc=True, offload_history=False,
    )
    dm = p.get_model_object("diffusion_model")
    eng = p.model_options["transformer_options"]["mainodes_liteca_engine"]

    with caplog.at_level(logging.WARNING, logger="MAINodes.H3Accel"):
        for step in range(8):
            s = sigmas[step]
            t_opts = {
                **p.model_options["transformer_options"],
                "sample_sigmas": sigmas,
                "sigmas": s.reshape(1),
                "cond_or_uncond": [0],
                "wrappers": p.wrappers,
            }
            out = dm(x_in, torch.tensor([float(s) * 1000.0]), context, transformer_options=t_opts)
            assert torch.isfinite(out[0]).all()
            eng.flush_pending()

    assert eng._integrity_checked is True
    assert not any("residual mismatch" in rec.message for rec in caplog.records)
    assert eng.offload_history is False

    # Trigger auto-OOM spill path directly and ensure subsequent cached + anchor steps keep working
    eng._spill_history_to_cpu()
    assert eng.offload_history is True
    for br in eng._branches.values():
        for node in br.history:
            assert node.residual.device.type == "cpu"
    for step in range(8, 12):
        s = sigmas[step]
        t_opts = {
            **p.model_options["transformer_options"],
            "sample_sigmas": sigmas,
            "sigmas": s.reshape(1),
            "cond_or_uncond": [0],
            "wrappers": p.wrappers,
        }
        out = dm(x_in, torch.tensor([float(s) * 1000.0]), context, transformer_options=t_opts)
        assert torch.isfinite(out[0]).all()
        eng.flush_pending()


def test_liteca_chunked_mlp_parity_and_cfg_dual_branch_and_offload():
    import comfy.ldm.minimax.model as mm_mod

    ha = _h3_accel()
    patcher = _make_tiny_h3_patcher(use_adaln_curves=True)
    sigmas = torch.linspace(1.0, 0.0, 13)
    x_in, context = _make_tiny_h3_inputs()

    def _run_once(chunk_limit: int, offload: bool, dual_cfg: bool):
        orig_chunk = mm_mod.MLP_CHUNK_TOKENS
        mm_mod.MLP_CHUNK_TOKENS = chunk_limit
        try:
            p = ha.apply_h3_liteca(
                patcher, warmup_steps=4, refresh_interval=3, max_order=1, gate_rank=3,
                use_ttc=True, offload_history=offload,
            )
            dm = p.get_model_object("diffusion_model")
            outs = []
            for step in range(12):
                s = sigmas[step]
                for branch in ([0, 1] if dual_cfg else [0]):
                    ctx = context if branch == 0 else context * -0.5
                    t_opts = {
                        **p.model_options["transformer_options"],
                        "sample_sigmas": sigmas,
                        "sigmas": s.reshape(1),
                        "cond_or_uncond": [branch],
                        "wrappers": p.wrappers,
                    }
                    outs.append(dm(x_in, torch.tensor([float(s) * 1000.0]), ctx, transformer_options=t_opts)[0])
            eng = p.model_options["transformer_options"]["mainodes_liteca_engine"]
            return outs, eng
        finally:
            mm_mod.MLP_CHUNK_TOKENS = orig_chunk

    # Compare unchunked (limit=8192) vs chunked (limit=8, forcing 2-way MLP split on every block!)
    outs_full, eng_full = _run_once(8192, offload=False, dual_cfg=False)
    outs_chunk, eng_chunk = _run_once(8, offload=True, dual_cfg=False)
    assert eng_full.stats["anchor_steps"] == eng_chunk.stats["anchor_steps"]
    assert eng_full.stats["cached_steps"] == eng_chunk.stats["cached_steps"] > 0
    for a, b in zip(outs_full, outs_chunk):
        assert float((a - b).abs().max()) < 1e-5, "Chunked MLP bank accumulation must match unchunked exactly"
    # Verify offload stored tensors on CPU
    for node in eng_chunk._branches[(0,)].history:
        assert node.residual.device.type == "cpu"

    # Verify CFG dual-branch keeps independent cond/uncond histories
    outs_cfg, eng_cfg = _run_once(8192, offload=False, dual_cfg=True)
    assert set(eng_cfg._branches.keys()) == {(0,), (1,)}
    assert eng_cfg.stats["cached_steps"] == 2 * eng_full.stats["cached_steps"]
    assert all(torch.isfinite(o).all() for o in outs_cfg)


# ==============================================================================
#  3. SPARK / SOL / INT8 ATTENTION TESTS (CPU + LIVE CUDA KERNEL)
# ==============================================================================

def test_spark_reorder_and_measure_compatibility():
    pkg = _load_mainodes()
    ha = _h3_accel()
    h3m = sys.modules[f"{pkg.__name__}.h3_measure"]

    # Roundtrip video-first reorder across 3 layout shapes
    for s, va, vb in [(128, 0, 128), (128, 32, 128), (160, 32, 128)]:
        x = torch.randn(1, s, 4, 16)
        re = ha._reorder_video_first(x, va, vb)
        back = ha._unreorder_video_first(re, va, vb, s)
        assert torch.equal(x, back)

    # Sparse marker compatibility with H3AttentionMeasure
    patcher = _make_tiny_h3_patcher()
    m_spark = ha.apply_h3_spark_attn(patcher, kind="spark")
    m_sol = ha.apply_h3_spark_attn(patcher, kind="sol")
    m_int8 = ha.apply_h3_spark_attn(patcher, kind="int8")
    assert h3m.is_sparse_override(m_spark.model_options["transformer_options"]["optimized_attention_override"])
    assert h3m.is_sparse_override(m_sol.model_options["transformer_options"]["optimized_attention_override"])
    assert not h3m.is_sparse_override(m_int8.model_options["transformer_options"]["optimized_attention_override"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Spark/Sol/INT8 kernel check")
def test_spark_sol_int8_live_cuda_kernels():
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    ha = _h3_accel()
    device = torch.device("cuda")
    torch.manual_seed(7)

    # Packed H3 layout: [text=128 | audio=256 | video=1024], total S=1408 (multiples of 64)
    text_len, a_len, v_len = 128, 256, 1024
    s = text_len + a_len + v_len
    h, d = 4, 128
    layout = SimpleNamespace(
        seq_len=s,
        segments=[(0, text_len, "text"), (text_len, text_len + a_len, "audio"), (text_len + a_len, s, "video")],
    )
    q = torch.randn(1, h, s, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, h, s, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, h, s, d, device=device, dtype=torch.bfloat16)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, s, h * d)

    patcher = _make_tiny_h3_patcher()
    sigmas = torch.linspace(1.0, 0.0, 11)

    # 1. Spark k=1.0 with [video|prefix] reorder must closely match exact SDPA (catches video_start>0 bug!)
    m_sp1 = ha.apply_h3_spark_attn(
        patcher, kind="spark", topk_ratio=1.0, reweight=True, protect_audio=True, dense_warmup_steps=2, min_tokens=64,
    )
    to_sp1 = {
        **m_sp1.model_options["transformer_options"],
        "minimax_h3_layout": layout,
        "sample_sigmas": sigmas,
        "sigmas": sigmas[0:1],  # step 0 < warmup=2 -> must stay dense!
    }
    out_warm = optimized_attention(
        AttentionTensorContainer(q.clone()), AttentionTensorContainer(k.clone()), AttentionTensorContainer(v.clone()),
        h, skip_reshape=True, transformer_options=to_sp1,
    )
    assert to_sp1["mainodes_h3_attn_stats"]["dense_calls"] == 1
    assert to_sp1["mainodes_h3_attn_stats"]["accel_calls"] == 0
    assert torch.isfinite(out_warm).all()

    # Step 3 >= warmup=2 -> must dispatch Spark kernel!
    to_sp1["sigmas"] = sigmas[3:4]
    out_sp1 = optimized_attention(
        AttentionTensorContainer(q.clone()), AttentionTensorContainer(k.clone()), AttentionTensorContainer(v.clone()),
        h, skip_reshape=True, transformer_options=to_sp1,
    )
    assert to_sp1["mainodes_h3_attn_stats"]["accel_calls"] == 1
    rel_l2 = float((out_sp1.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6))
    assert rel_l2 < 0.12, f"Spark topk=1.0 rel_L2 too high ({rel_l2:.4f}); video_start reorder broken!"

    # 2. Spark k=0.20 with audio pinning -> audio segment error stays tiny!
    m_sp20 = ha.apply_h3_spark_attn(
        patcher, kind="spark", topk_ratio=0.20, reweight=True, protect_audio=True, min_tokens=64,
    )
    to_sp20 = {**m_sp20.model_options["transformer_options"], "minimax_h3_layout": layout}
    out_sp20 = optimized_attention(
        AttentionTensorContainer(q.clone()), AttentionTensorContainer(k.clone()), AttentionTensorContainer(v.clone()),
        h, skip_reshape=True, transformer_options=to_sp20,
    )
    assert to_sp20["mainodes_h3_attn_stats"]["accel_calls"] == 1
    aud_rel = float(
        (out_sp20[:, text_len : text_len + a_len].float() - ref[:, text_len : text_len + a_len].float()).norm()
        / ref[:, text_len : text_len + a_len].float().norm().clamp(min=1e-6)
    )
    assert aud_rel < 0.08, f"Pinned audio rel_L2 too high: {aud_rel:.4f}"

    # 3. Sol-Attn & Dense INT8 both run cleanly and return finite exact shapes
    for kind in ("sol", "int8"):
        mk = ha.apply_h3_spark_attn(patcher, kind=kind, min_tokens=64)
        tok = {**mk.model_options["transformer_options"], "minimax_h3_layout": layout}
        out_k = optimized_attention(
            AttentionTensorContainer(q.clone()), AttentionTensorContainer(k.clone()), AttentionTensorContainer(v.clone()),
            h, skip_reshape=True, transformer_options=tok,
        )
        assert out_k.shape == ref.shape
        assert torch.isfinite(out_k).all()
        assert tok["mainodes_h3_attn_stats"]["accel_calls"] == 1


# ==============================================================================
#  4. ANYFLOW 2.0 SAFETENSORS LORA, BASIS HEAD & SIGMAS
# ==============================================================================

def test_anyflow2_sigmas_and_basis_coefficients():
    ha = _h3_accel()
    s_t2va = ha.anyflow2_sigmas(4, 12.0, 0.5)
    s_ref = ha.anyflow2_sigmas(4, 12.0, 0.6)
    assert s_t2va.shape == (5,) and s_ref.shape == (5,)
    assert float(s_t2va[0]) == pytest.approx(1.0)
    assert float(s_t2va[-1]) == pytest.approx(0.0)
    assert torch.all(s_t2va[:-1] > s_t2va[1:])
    assert float(s_t2va[-2]) != pytest.approx(float(s_ref[-2]))

    # Triangular basis partition of unity over every step interval and point query
    for i in range(4):
        c = ha.anyflow2_basis_coefficients(s_t2va[i], s_t2va[i + 1], 12.0, count=128)
        assert c.shape == (128,)
        assert float(c.sum()) == pytest.approx(1.0, abs=1e-4)
        assert float(c.min()) >= -1e-6
    c_pt = ha.anyflow2_basis_coefficients(s_t2va[1], s_t2va[1], 12.0, count=128)
    assert float(c_pt.sum()) == pytest.approx(1.0, abs=1e-5)


def test_anyflow2_safetensors_lora_swap_and_scoped_final_layer(tmp_path: Path):
    ha = _h3_accel()
    patcher = _make_tiny_h3_patcher(use_adaln_curves=False)
    dm = patcher.get_model_object("diffusion_model")
    hidden = 64
    inner = 64
    ffn = 96
    rank = 4
    v_out = dm.final_layer.video_out.weight.shape[0]
    a_out = dm.final_layer.audio_out.weight.shape[0]

    # Reject .pt pickle files cleanly
    with pytest.raises(ValueError, match="safetensors"):
        ha.apply_h3_anyflow2_lora(patcher, str(tmp_path / "fake.pt"), strength=1.0)

    # Build a synthetic AnyFlow 2.0 .safetensors LoRA covering Q/K/V, out, fc1 [value; gate], fc2, and 128 basis heads
    torch.manual_seed(99)
    fc1_b = torch.randn(2 * ffn, rank)
    sd = {
        "base_model.model.transformer_blocks.0.attn.to_q.lora_A.real.weight": torch.randn(rank, hidden) * 0.05,
        "base_model.model.transformer_blocks.0.attn.to_q.lora_B.real.weight": torch.randn(inner, rank) * 0.05,
        "base_model.model.transformer_blocks.0.attn.to_k.lora_A.real.weight": torch.randn(rank, hidden) * 0.05,
        "base_model.model.transformer_blocks.0.attn.to_k.lora_B.real.weight": torch.randn(inner, rank) * 0.05,
        "base_model.model.transformer_blocks.0.attn.to_v.lora_A.real.weight": torch.randn(rank, hidden) * 0.05,
        "base_model.model.transformer_blocks.0.attn.to_v.lora_B.real.weight": torch.randn(inner, rank) * 0.05,
        "base_model.model.transformer_blocks.0.attn.to_out.0.lora_A.real.weight": torch.randn(rank, inner) * 0.05,
        "base_model.model.transformer_blocks.0.attn.to_out.0.lora_B.real.weight": torch.randn(hidden, rank) * 0.05,
        "base_model.model.transformer_blocks.0.ff.net.0.proj.lora_A.real.weight": torch.randn(rank, hidden) * 0.05,
        "base_model.model.transformer_blocks.0.ff.net.0.proj.lora_B.real.weight": fc1_b,
        "base_model.model.transformer_blocks.0.ff.net.2.lora_A.real.weight": torch.randn(rank, ffn) * 0.05,
        "base_model.model.transformer_blocks.0.ff.net.2.lora_B.real.weight": torch.randn(hidden, rank) * 0.05,
        "base_model.model.proj_out.basis_proj.lora_A.real.weight": torch.randn(rank, hidden) * 0.1,
        "base_model.model.proj_out.basis_proj.lora_B.real.weight": torch.randn(128 * v_out, rank) * 0.1,
        "base_model.model.audio_proj_out.basis_proj.lora_A.real.weight": torch.randn(rank, hidden) * 0.1,
        "base_model.model.audio_proj_out.basis_proj.lora_B.real.weight": torch.randn(128 * a_out, rank) * 0.1,
    }
    # Verify exact [value; gate] -> [gate; value] swap in mapper
    entries, key_map, heads = ha.map_anyflow2_lora_state_dict(sd, inner, ffn)
    assert key_map["transformer_blocks.0.ff.net.0.proj.gate"] == ("diffusion_model.blocks.0.mlp.fc1.weight", (0, 0, ffn))
    assert key_map["transformer_blocks.0.ff.net.0.proj.value"] == ("diffusion_model.blocks.0.mlp.fc1.weight", (0, ffn, ffn))
    assert torch.equal(entries["transformer_blocks.0.ff.net.0.proj.gate.lora_B.weight"], fc1_b[ffn:])
    assert torch.equal(entries["transformer_blocks.0.ff.net.0.proj.value.lora_B.weight"], fc1_b[:ffn])
    assert set(heads.keys()) == {"video", "audio"}

    lora_file = tmp_path / "anyflow2_test.safetensors"
    safetensors_save_file(sd, str(lora_file))

    orig_fl_forward = dm.final_layer.forward
    x_in, context = _make_tiny_h3_inputs()
    sigmas = ha.anyflow2_sigmas(4, 12.0, 0.5)

    out_base = dm(x_in, torch.tensor([float(sigmas[0]) * 1000.0]), context, transformer_options={"sample_sigmas": sigmas})
    patched = ha.apply_h3_anyflow2_lora(patcher, str(lora_file), strength=1.0)
    t_opts = {
        **patched.model_options["transformer_options"],
        "sample_sigmas": sigmas,
        "wrappers": patched.wrappers,
    }
    out_af2 = dm(x_in, torch.tensor([float(sigmas[0]) * 1000.0]), context, transformer_options=t_opts)

    assert torch.isfinite(out_af2[0]).all() and torch.isfinite(out_af2[1]).all()
    assert float((out_af2[0] - out_base[0]).abs().max()) > 1e-4, "BasisHead should modify output"
    assert float((out_af2[1] - out_base[1]).abs().max()) > 1e-4, "Audio BasisHead should modify output"
    # FinalLayer.forward must be cleanly restored after forward exits!
    assert dm.final_layer.forward == orig_fl_forward


# ==============================================================================
#  5. H3ACCELPRESET & WORKFLOW JSON INTEGRITY
# ==============================================================================

def test_accel_preset_all_recipes():
    pkg = _load_mainodes()
    ha = _h3_accel()
    cls = pkg.NODE_CLASS_MAPPINGS["H3AccelPreset"]
    patcher = _make_tiny_h3_patcher(use_adaln_curves=True)

    for name, spec in ha.ACCEL_PRESETS.items():
        if spec["lora_mode"] != "none":
            with pytest.raises(ValueError, match="requires"):
                cls.execute(
                    model=patcher, preset=name, pika_lora="none", anyflow2_lora="none",
                    lora_strength=1.0, steps_override=0, cfg_override=-1.0, shift_video=12.0, shift_audio=3.0,
                )
        else:
            m, sampler, sigmas, cfg, info = cls.execute(
                model=patcher, preset=name, pika_lora="none", anyflow2_lora="none",
                lora_strength=1.0, steps_override=0, cfg_override=-1.0, shift_video=12.0, shift_audio=3.0,
            ).result
            assert sigmas.shape == (spec["steps"] + 1,)
            assert torch.all(sigmas[:-1] > sigmas[1:])
            assert cfg == pytest.approx(spec["cfg"])
            assert name in info
            assert m is not patcher


def test_playground_workflows_structural_integrity():
    pkg = _load_mainodes()
    ui_path = EXAMPLES_DIR / "h3_accel_presets_playground.json"
    api_path = EXAMPLES_DIR / "h3_accel_presets_playground_api.json"
    assert ui_path.is_file() and api_path.is_file()

    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    api = json.loads(api_path.read_text(encoding="utf-8"))

    # Check UI graph integrity: unique node IDs, exact last_node_id / last_link_id, valid links
    node_by_id = {n["id"]: n for n in ui["nodes"]}
    assert len(node_by_id) == len(ui["nodes"])
    assert ui["last_node_id"] == max(node_by_id.keys())
    link_ids = [lk[0] for lk in ui["links"]]
    assert len(link_ids) == len(set(link_ids))
    assert ui["last_link_id"] == max(link_ids)

    for lid, src_id, src_slot, dst_id, dst_slot, ltype in ui["links"]:
        src_n = node_by_id[src_id]
        dst_n = node_by_id[dst_id]
        assert 0 <= src_slot < len(src_n["outputs"]), f"Link {lid} invalid src_slot"
        assert 0 <= dst_slot < len(dst_n["inputs"]), f"Link {lid} invalid dst_slot"
        assert src_n["outputs"][src_slot]["type"] == ltype
        assert dst_n["inputs"][dst_slot]["type"] == ltype
        assert dst_n["inputs"][dst_slot]["link"] == lid
        assert lid in src_n["outputs"][src_slot]["links"]

    # Check every MAINodes node referenced in UI and API actually exists in NODE_CLASS_MAPPINGS
    for n in ui["nodes"]:
        if n["type"].startswith(("H3", "MAI")):
            assert n["type"] in pkg.NODE_CLASS_MAPPINGS, f"Unregistered UI node: {n['type']}"
    for nid, spec in api.items():
        ct = spec["class_type"]
        if ct.startswith(("H3", "MAI")):
            assert ct in pkg.NODE_CLASS_MAPPINGS, f"Unregistered API node: {ct}"
        for val in spec["inputs"].values():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                assert val[0] in api, f"API node {nid} references missing node {val[0]}"

    # Ensure zero hardcoded machine paths or pickle calls leaked into h3_accel.py or workflows
    opt_api_path = EXAMPLES_DIR / "motion_pipeline_optimized_accel_api.json"
    assert opt_api_path.is_file()
    opt_api = json.loads(opt_api_path.read_text(encoding="utf-8"))
    for nid, spec in opt_api.items():
        ct = spec["class_type"]
        if ct.startswith(("H3", "MAI")):
            assert ct in pkg.NODE_CLASS_MAPPINGS, f"Unregistered API node in optimized wf: {ct}"
    src_text = (PACK_ROOT / "h3_accel.py").read_text(encoding="utf-8")
    assert "torch.load(" not in src_text
    for text in (
        src_text,
        ui_path.read_text(encoding="utf-8"),
        api_path.read_text(encoding="utf-8"),
        opt_api_path.read_text(encoding="utf-8"),
    ):
        assert "/mnt/" not in text
        assert "/home/" not in text


def test_v2_turbo_short_run_schedule_hermite_per_stream_int8_and_cgtaylor():
    ha = _h3_accel()

    # Short-run Turbo guard (<20st): max 1 cached step in a row + forced final anchor!
    anc8, wu8, ri8, ord8 = ha.liteca_planned_schedule(8, "balanced", 2)
    assert sorted(anc8) == [0, 1, 3, 5, 7], f"8st turbo must be FF.F.F.F, got {sorted(anc8)}"
    assert wu8 == 2 and ri8 == 2 and ord8 == 1

    anc12, wu12, ri12, ord12 = ha.liteca_planned_schedule(12, "fast", 2)
    assert sorted(anc12) == [0, 1, 3, 5, 7, 9, 11], f"12st turbo must be FF.F.F.F.F.F, got {sorted(anc12)}"

    anc25, wu25, ri25, ord25 = ha.liteca_planned_schedule(25, "balanced", 2)
    assert 24 in anc25 and len(anc25) == 11 and ord25 == 2

    # End-to-end synthetic H3 check: Hermite O=2 + Per-Stream Video/Audio TTC + INT8 packed cache + auto_balanced!
    patcher = _make_tiny_h3_patcher(use_adaln_curves=True)
    x_in, context = _make_tiny_h3_inputs()
    dm = patcher.get_model_object("diffusion_model")

    # 8-step Turbo short-run + INT8 packed cache + Per-Stream TTC
    patched_t8 = ha.apply_h3_liteca(
        patcher, speed_mode="balanced", max_order=2, gate_rank=3, use_ttc=True,
        forecaster="hermite", per_stream_ttc=True, anchor_last=True, cache_precision="int8", offload_history=True,
    )
    sig8 = torch.linspace(1.0, 0.0, 9)
    eng8 = patched_t8.model_options["transformer_options"]["mainodes_liteca_engine"]
    for step in range(8):
        s = sig8[step]
        t_opts = {
            **patched_t8.model_options["transformer_options"],
            "sample_sigmas": sig8, "sigmas": s.reshape(1), "cond_or_uncond": [0], "wrappers": patched_t8.wrappers,
        }
        out = dm(x_in, torch.tensor([float(s) * 1000.0]), context, transformer_options=t_opts)
        assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
    eng8.flush_pending()
    assert eng8.stats["anchor_steps"] == 5 and eng8.stats["cached_steps"] == 3
    br8 = eng8._branches[(0,)]
    assert br8.audio_coefficients is not None and len(br8.audio_coefficients) == 3
    assert isinstance(br8.history[-1].residual, ha._PackedCacheTensor)
    assert br8.history[-1].residual.device.type == "cpu"

    # CGTaylor dynamic block-0 probe on 16 steps
    patched_cg = ha.apply_h3_liteca(
        patcher, warmup_steps=4, max_order=1, gate_rank=3, use_ttc=True,
        forecaster="hermite", per_stream_ttc=True, anchor_last=True,
        schedule_mode="cgtaylor", dynamic_threshold=0.5,
    )
    sig16 = torch.linspace(1.0, 0.0, 17)
    eng_cg = patched_cg.model_options["transformer_options"]["mainodes_liteca_engine"]
    for step in range(16):
        s = sig16[step]
        t_opts = {
            **patched_cg.model_options["transformer_options"],
            "sample_sigmas": sig16, "sigmas": s.reshape(1), "cond_or_uncond": [0], "wrappers": patched_cg.wrappers,
        }
        out = dm(x_in, torch.tensor([float(s) * 1000.0]), context, transformer_options=t_opts)
        assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
    assert eng_cg.stats["anchor_steps"] >= 5 and eng_cg.stats["cached_steps"] >= 1


def test_v2_spark_dense_layers_and_percent_warmup():
    ha = _h3_accel()
    assert ha.parse_dense_layers("39-42, 49") == frozenset({39, 40, 41, 42, 49})
    assert ha.parse_dense_layers("0-1, 37-43, 49") == frozenset({0, 1, 37, 38, 39, 40, 41, 42, 43, 49})
    assert ha.parse_dense_layers("") == frozenset()

    if not torch.cuda.is_available():
        return
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    device = torch.device("cuda")
    s, h, d = 512, 4, 128
    layout = SimpleNamespace(seq_len=s, segments=[(0, 64, "text"), (64, 128, "audio"), (128, s, "video")])
    q = torch.randn(1, h, s, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, h, s, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, h, s, d, device=device, dtype=torch.bfloat16)
    patcher = _make_tiny_h3_patcher()
    sig10 = torch.linspace(1.0, 0.0, 11)

    m = ha.apply_h3_spark_attn(
        patcher, kind="spark", topk_ratio=0.20, protect_audio=True, min_tokens=64,
        dense_layers="39-42, 49", dense_warmup_percent=0.20, pin_all_cond_queries=True,
    )
    to = {**m.model_options["transformer_options"], "minimax_h3_layout": layout, "sample_sigmas": sig10}
    # Step 1 (< 20% of 10 = 2) on block 10 -> dense!
    to["sigmas"] = sig10[1:2]
    to["block_index"] = 10
    optimized_attention(AttentionTensorContainer(q.clone()), AttentionTensorContainer(k.clone()), AttentionTensorContainer(v.clone()), h, skip_reshape=True, transformer_options=to)
    assert to["mainodes_h3_attn_stats"]["dense_calls"] == 1 and to["mainodes_h3_attn_stats"]["accel_calls"] == 0
    # Step 5 on protected block 49 -> dense!
    to["sigmas"] = sig10[5:6]
    to["block_index"] = 49
    optimized_attention(AttentionTensorContainer(q.clone()), AttentionTensorContainer(k.clone()), AttentionTensorContainer(v.clone()), h, skip_reshape=True, transformer_options=to)
    assert to["mainodes_h3_attn_stats"]["dense_calls"] == 2 and to["mainodes_h3_attn_stats"]["accel_calls"] == 0
    # Step 5 on non-protected block 10 -> sparse!
    to["block_index"] = 10
    out = optimized_attention(AttentionTensorContainer(q.clone()), AttentionTensorContainer(k.clone()), AttentionTensorContainer(v.clone()), h, skip_reshape=True, transformer_options=to)
    assert to["mainodes_h3_attn_stats"]["accel_calls"] == 1
    assert torch.isfinite(out).all()
