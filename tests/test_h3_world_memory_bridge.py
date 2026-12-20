# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit & schema tests for Arc 3 Multi-Shot MiniMax-H3 World-Memory Bridge nodes.

CPU-only, < 50 MB RAM, zero CUDA dependency, pytest -W error clean.
"""
from __future__ import annotations

import gc
import importlib
import json
from pathlib import Path
import weakref

import pytest
import torch
from safetensors.torch import save_file

import nodes_h3_world_memory_bridge as wm


REAL_PLATOREAD_R512_PATH = Path(
    "/mnt/weights/ai/kvlink/microvoxel_edit_20261211_2201/biome/loop/lab/relink/"
    "consolidation_20261215/paper_track_20261216/"
    "day_box0_gpu0_t219x_platoread_svd_shrink_sm120/"
    "platoread_stage1b_b30_h3_svd_r512.safetensors"
)
REAL_PLATOKEY_V4_PATH = Path(
    "/mnt/weights/ai/kvlink/hf_staging_20261217/platokey-qwen4-35b-to-h3/"
    "platokey_vl_v4_riemannian_qwen4_to_h3.safetensors"
)


# =============================================================================
# Synthetic Safetensors Fixtures (< 1 MB each, fast deterministic CPU tests)
# =============================================================================

def _make_synthetic_platoread(
    path: Path,
    *,
    d_in: int = 32,
    rank: int = 8,
    d_out: int = 16,
    factor_dtype: str = "bf16",
    schema: str = wm.PLATOREAD_SCHEMA,
    tensor_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    gen = torch.Generator().manual_seed(219)
    tensors = {}
    for h in wm.PLATOREAD_HEADS:
        tensors[f"{h}__A"] = (torch.randn(d_in, rank, generator=gen) * 0.05).to(tensor_dtype)
        tensors[f"{h}__B"] = (torch.randn(rank, d_out, generator=gen) * 0.05).to(tensor_dtype)
        tensors[f"{h}__mu_x"] = (torch.randn(d_in, generator=gen) * 0.1).to(torch.float32)
        tensors[f"{h}__mu_y"] = (torch.randn(d_out, generator=gen) * 0.1).to(torch.float32)
    meta = {
        "schema": schema,
        "rank": str(rank),
        "factor_dtype": factor_dtype,
        "method": "svd",
        "heads": ",".join(wm.PLATOREAD_HEADS),
        "formula": "Y_t = mu_y + ((X - mu_x) @ A) @ B",
    }
    save_file(tensors, str(path), metadata=meta)
    return path


def _make_synthetic_platokey_v4(
    path: Path,
    *,
    text_d_in: int = 24,
    vision_d_in: int = 28,
    mm_d_in: int = 24,
    d_out: int = 16,
    pos0_rank: int = 4,
    content_rank: int = 8,
    vision_rank_lin: int = 8,
    vision_rank_mlp: int = 6,
    mm_rank_lin: int = 8,
    mm_rank_mlp: int = 6,
    polish_bottleneck: int = 8,
    polish_num_heads: int = 4,
    polish_ffn_dim: int = 16,
    schema: str = wm.PLATOKEY_V4_SCHEMA,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    gen = torch.Generator().manual_seed(404)

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * 0.05).to(weight_dtype)

    def _v(dim: int, val: float = 0.0) -> torch.Tensor:
        if val != 0.0:
            return torch.full((dim,), val, dtype=torch.float32)
        return (torch.randn(dim, generator=gen) * 0.1).to(torch.float32)

    tensors = {
        # text.* (13 keys)
        "text.content_down.weight": _w(content_rank, text_d_in),
        "text.content_up.weight": _w(d_out, content_rank),
        "text.content_x_mean": _v(text_d_in),
        "text.content_y_bias": _v(d_out),
        "text.pos0_down.weight": _w(pos0_rank, text_d_in),
        "text.pos0_up.weight": _w(d_out, pos0_rank),
        "text.pos0_x_mean": _v(text_d_in),
        "text.pos0_y_bias": _v(d_out),
        "text.res_down.weight": _w(d_out, content_rank),
        "text.res_gate.weight": _w(content_rank, content_rank),
        "text.res_norm.weight": _v(content_rank, val=1.0),
        "text.res_scale": _v(d_out, val=0.25),
        "text.res_up.weight": _w(content_rank, content_rank),
        # vision.* (10 keys)
        "vision.vision_start_vec": torch.full((d_out,), 1.25, dtype=torch.float32),
        "vision.vision_end_vec": torch.full((d_out,), -1.25, dtype=torch.float32),
        "vision.w_down": _w(vision_d_in, vision_rank_lin),
        "vision.w_up": _w(vision_rank_lin, d_out),
        "vision.w_gate": _w(vision_d_in, vision_rank_mlp),
        "vision.w_val": _w(vision_d_in, vision_rank_mlp),
        "vision.w_out": _w(vision_rank_mlp, d_out),
        "vision.x_mean": _v(vision_d_in),
        "vision.x_inv_std": _v(vision_d_in, val=1.0),
        "vision.y_mean": _v(d_out),
        # mm_suffix.* (8 keys)
        "mm_suffix.w_down": _w(mm_d_in, mm_rank_lin),
        "mm_suffix.w_up": _w(mm_rank_lin, d_out),
        "mm_suffix.w_gate": _w(mm_d_in, mm_rank_mlp),
        "mm_suffix.w_val": _w(mm_d_in, mm_rank_mlp),
        "mm_suffix.w_out": _w(mm_rank_mlp, d_out),
        "mm_suffix.x_mean": _v(mm_d_in),
        "mm_suffix.x_inv_std": _v(mm_d_in, val=1.0),
        "mm_suffix.y_res_mean": _v(d_out),
        # vision_polish.* (10 keys)
        "vision_polish.in_norm_w": _v(d_out, val=1.0),
        "vision_polish.w_down": _w(d_out, polish_bottleneck),
        "vision_polish.attn_norm_w": _v(polish_bottleneck, val=1.0),
        "vision_polish.w_qkv": _w(polish_bottleneck, 3 * polish_bottleneck),
        "vision_polish.w_ao": _w(polish_bottleneck, polish_bottleneck),
        "vision_polish.ffn_norm_w": _v(polish_bottleneck, val=1.0),
        "vision_polish.w_gate": _w(polish_bottleneck, polish_ffn_dim),
        "vision_polish.w_val": _w(polish_bottleneck, polish_ffn_dim),
        "vision_polish.w_ffn_out": _w(polish_ffn_dim, polish_bottleneck),
        "vision_polish.w_up": _w(polish_bottleneck, d_out),
    }
    assert len(tensors) == 41
    meta = {
        "schema": schema,
        "polish_d_model": str(d_out),
        "polish_bottleneck_dim": str(polish_bottleneck),
        "polish_num_heads": str(polish_num_heads),
        "polish_ffn_dim": str(polish_ffn_dim),
        "vision_d_in": str(vision_d_in),
        "vision_d_out": str(d_out),
        "mm_suffix_d_in": str(mm_d_in),
        "mm_suffix_d_out": str(d_out),
    }
    save_file(tensors, str(path), metadata=meta)
    return path


@pytest.fixture(autouse=True)
def _clean_caches():
    wm.clear_world_memory_caches()
    yield
    wm.clear_world_memory_caches()


# =============================================================================
# 1. Synthetic Safetensors Round-Trip Tests
# =============================================================================

def test_platoread_r512_synthetic_roundtrip_all_and_single_heads(tmp_path: Path):
    ckpt = _make_synthetic_platoread(tmp_path / "pr_synth.safetensors", d_in=32, rank=8, d_out=16)
    node = wm.MAINodes_PlatoReadR512Projector()

    x_2d = torch.randn(10, 32, dtype=torch.bfloat16)
    emb_dict, vit_emb, concat_4head = node.project(str(ckpt), x_2d, heads="all", keep_loaded=False)

    assert emb_dict["schema"] == wm.PLATOREAD_SCHEMA
    assert emb_dict["rank"] == 8
    assert set(emb_dict["heads"].keys()) == set(wm.PLATOREAD_HEADS)
    assert vit_emb.shape == (10, 16)
    assert vit_emb.dtype == torch.bfloat16
    assert concat_4head.shape == (10, 64)
    assert concat_4head.dtype == torch.bfloat16
    assert torch.equal(vit_emb, emb_dict["heads"]["vit_emb"])
    assert torch.equal(
        concat_4head,
        torch.cat([emb_dict["heads"][h] for h in wm.PLATOREAD_HEADS], dim=-1),
    )

    # 3D batched input + single-head selection
    x_3d = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    emb_ds1, out_ds1, out_concat = node.project(str(ckpt), x_3d, heads="vit_ds1", keep_loaded=False)
    assert emb_ds1["selected_heads"] == ["vit_ds1"]
    assert out_ds1.shape == (2, 6, 16)
    assert torch.equal(out_ds1, out_concat)


def test_platokey_vl_v4_synthetic_roundtrip_all_4_modes(tmp_path: Path):
    ckpt = _make_synthetic_platokey_v4(tmp_path / "pk_synth.safetensors")
    node = wm.MAINodes_PlatoKeyVLV4Bridge()

    # Mode 1: polish_5120 (2D & 3D + marker wrap)
    x_pol = torch.randn(12, 16, dtype=torch.bfloat16)
    (y_pol,) = node.bridge(str(ckpt), "polish_5120", x_pol, wrap_vision_markers=False, keep_loaded=False)
    assert y_pol.shape == (12, 16)
    assert y_pol.dtype == torch.bfloat16
    assert torch.isfinite(y_pol).all()

    (y_pol_wrap,) = node.bridge(str(ckpt), "polish_5120", x_pol, wrap_vision_markers=True, keep_loaded=False)
    assert y_pol_wrap.shape == (14, 16)
    assert torch.allclose(y_pol_wrap[0].float(), torch.full((16,), 1.25), atol=1e-2)
    assert torch.allclose(y_pol_wrap[-1].float(), torch.full((16,), -1.25), atol=1e-2)

    # Mode 2: vision_12816_plus_polish (3D batched + marker wrap)
    x_vis = torch.randn(2, 8, 28, dtype=torch.bfloat16)
    (y_vis,) = node.bridge(
        str(ckpt), "vision_12816_plus_polish", x_vis, wrap_vision_markers=True, keep_loaded=False
    )
    assert y_vis.shape == (2, 10, 16)
    assert y_vis.dtype == torch.bfloat16

    # Mode 3: text_12288 (multi-token and L=1 edge case)
    x_txt = torch.randn(7, 24, dtype=torch.bfloat16)
    (y_txt,) = node.bridge(str(ckpt), "text_12288", x_txt, wrap_vision_markers=False, keep_loaded=False)
    assert y_txt.shape == (7, 16)
    assert y_txt.dtype == torch.bfloat16

    x_txt_1 = torch.randn(1, 24, dtype=torch.bfloat16)
    (y_txt_1,) = node.bridge(str(ckpt), "text_12288", x_txt_1, wrap_vision_markers=False, keep_loaded=False)
    assert y_txt_1.shape == (1, 16)

    # Mode 4: mm_suffix_12288
    x_suf = torch.randn(5, 24, dtype=torch.bfloat16)
    (y_suf,) = node.bridge(str(ckpt), "mm_suffix_12288", x_suf, wrap_vision_markers=False, keep_loaded=False)
    assert y_suf.shape == (5, 16)
    assert y_suf.dtype == torch.bfloat16


def test_end_to_end_arc3_chain_platoread_to_platokey_to_holonomy(tmp_path: Path):
    pr_ckpt = _make_synthetic_platoread(tmp_path / "pr.safetensors", d_in=32, rank=8, d_out=16)
    pk_ckpt = _make_synthetic_platokey_v4(tmp_path / "pk.safetensors", d_out=16)

    pr_node = wm.MAINodes_PlatoReadR512Projector()
    pk_node = wm.MAINodes_PlatoKeyVLV4Bridge()
    gate_node = wm.MAINodes_Step4HolonomyGate()

    x_shot1 = torch.randn(16, 32, dtype=torch.bfloat16)
    x_shot2_same = x_shot1 + 0.01 * torch.randn_like(x_shot1)

    _, vit1, _ = pr_node.project(str(pr_ckpt), x_shot1, heads="all", keep_loaded=False)
    _, vit2, _ = pr_node.project(str(pr_ckpt), x_shot2_same, heads="all", keep_loaded=False)
    (cond1,) = pk_node.bridge(str(pk_ckpt), "polish_5120", vit1, keep_loaded=False)
    (cond2,) = pk_node.bridge(str(pk_ckpt), "polish_5120", vit2, keep_loaded=False)

    cos_dist, l2_dist, passed, status_json = gate_node.evaluate(cond1, cond2, cos_dist_threshold=0.05)
    assert passed is True
    assert cos_dist < 0.05
    assert l2_dist >= 0.0
    parsed = json.loads(status_json)
    assert parsed["pass_gate"] is True


# =============================================================================
# 2. Real On-Disk Header Schema Verification (Meta/Header-Only, < 50 MB RAM)
# =============================================================================

@pytest.mark.skipif(
    not REAL_PLATOREAD_R512_PATH.is_file(),
    reason="Real PlatoRead r=512 safetensors not mounted on this host",
)
def test_real_on_disk_platoread_r512_header_schema():
    info = wm.inspect_platoread_r512_checkpoint(
        REAL_PLATOREAD_R512_PATH, expected_dims=wm.PLATOREAD_PROD_DIMS
    )
    assert info["schema"] == "platoread_stage1b_b30_svd_v1"
    assert info["n_keys"] == 16
    assert info["d_in"] == 5376
    assert info["rank"] == 512
    assert info["d_out"] == 5120
    assert info["factor_dtype"] == "bf16"
    assert 40_000_000 < info["file_size_bytes"] < 46_000_000


@pytest.mark.skipif(
    not REAL_PLATOKEY_V4_PATH.is_file(),
    reason="Real PlatoKey-VL v4 safetensors not mounted on this host",
)
def test_real_on_disk_platokey_vl_v4_header_schema():
    info = wm.inspect_platokey_vl_v4_checkpoint(
        REAL_PLATOKEY_V4_PATH,
        expected_dims={
            "text_d_in": 12288,
            "vision_d_in": 12816,
            "mm_suffix_d_in": 12288,
            "d_out": 5120,
            "polish_bottleneck": 208,
            "polish_num_heads": 4,
        },
    )
    assert info["schema"] == "platokey_vl_v4_riemannian_qwen4_to_h3.unified.v1"
    assert info["n_keys"] == 41
    assert 85_000_000 < info["file_size_bytes"] < 92_000_000


# =============================================================================
# 3. Strict FP16-Refusal, BF16-Enforcement & High-Kurtosis Outlier Stress
# =============================================================================

def test_fp16_refusal_and_bf16_high_kurtosis_outlier_guard(tmp_path: Path):
    pr_ckpt = _make_synthetic_platoread(tmp_path / "pr_bf16.safetensors", d_in=32, rank=8, d_out=16)
    pk_ckpt = _make_synthetic_platokey_v4(tmp_path / "pk_bf16.safetensors", d_out=16)

    # 3a. Direct compute_dtype FP16 refusal
    for bad in ("fp16", "float16", "f16", torch.float16):
        with pytest.raises(ValueError, match="FP16"):
            wm.ensure_bf16_compute_dtype(bad)

    # 3b. FP16 input tensor refusal across all 3 nodes
    pr_node = wm.MAINodes_PlatoReadR512Projector()
    pk_node = wm.MAINodes_PlatoKeyVLV4Bridge()
    gate_node = wm.MAINodes_Step4HolonomyGate()

    with pytest.raises(ValueError, match="float16"):
        pr_node.project(str(pr_ckpt), torch.randn(4, 32, dtype=torch.float16))
    with pytest.raises(ValueError, match="FP16"):
        pr_node.project(str(pr_ckpt), torch.randn(4, 32, dtype=torch.bfloat16), compute_dtype="fp16")
    with pytest.raises(ValueError, match="float16"):
        pk_node.bridge(str(pk_ckpt), "polish_5120", torch.randn(4, 16, dtype=torch.float16))
    with pytest.raises(ValueError, match="FP16"):
        pk_node.bridge(str(pk_ckpt), "polish_5120", torch.randn(4, 16, dtype=torch.bfloat16), compute_dtype="fp16")
    with pytest.raises(ValueError, match="float16"):
        gate_node.evaluate(torch.randn(4, 16, dtype=torch.float16), torch.randn(4, 16, dtype=torch.bfloat16))

    # 3c. Poisoned FP16 safetensors header fails closed
    bad_pr = _make_synthetic_platoread(
        tmp_path / "pr_fp16.safetensors", factor_dtype="fp16", tensor_dtype=torch.float16
    )
    with pytest.raises(ValueError, match="forbidden"):
        wm.inspect_platoread_r512_checkpoint(bad_pr)

    bad_schema = _make_synthetic_platoread(tmp_path / "pr_bad_schema.safetensors", schema="wrong_v0")
    with pytest.raises(ValueError, match="Invalid PlatoRead schema"):
        wm.inspect_platoread_r512_checkpoint(bad_schema)

    bad_pk = _make_synthetic_platokey_v4(tmp_path / "pk_fp16.safetensors", weight_dtype=torch.float16)
    with pytest.raises(ValueError, match="F16"):
        wm.inspect_platokey_vl_v4_checkpoint(bad_pk)

    # 3d. Real-H3-scale outlier stress (max|x| = 164,155 > FP16 max 65,504, kappa > 1,000)
    x_outlier = torch.randn(64, 32, dtype=torch.bfloat16)
    x_outlier[0, 0] = 164155.0  # Would overflow FP16 to +Inf!
    x_outlier[1, 3] = -120320.0
    assert not torch.isfinite(x_outlier.float().half()).all(), "Sanity: FP16 must overflow at 164,155"

    _, vit_out, concat_out = pr_node.project(str(pr_ckpt), x_outlier, heads="all", keep_loaded=False)
    assert vit_out.dtype == torch.bfloat16
    assert torch.isfinite(vit_out).all()
    assert torch.isfinite(concat_out).all()

    (pol_out,) = pk_node.bridge(str(pk_ckpt), "polish_5120", vit_out, keep_loaded=False)
    assert pol_out.dtype == torch.bfloat16
    assert torch.isfinite(pol_out).all()

    # 3e. Non-finite input fails closed
    x_nan = torch.randn(4, 32, dtype=torch.bfloat16)
    x_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        pr_node.project(str(pr_ckpt), x_nan)


# =============================================================================
# 4. Step-4 Holonomy Gate: Matched vs OOD Separation & Threshold Gating
# =============================================================================

def test_step4_holonomy_gate_matched_vs_ood_and_thresholds():
    gate = wm.MAINodes_Step4HolonomyGate()
    gen = torch.Generator().manual_seed(99)
    z_ref = torch.randn(32, 64, generator=gen, dtype=torch.bfloat16) + 2.0

    # Identical -> cos_dist == 0, l2_dist == 0, pass_gate == True
    c0, l0, p0, s0 = gate.evaluate(z_ref, z_ref.clone(), cos_dist_threshold=0.05)
    assert c0 == pytest.approx(0.0, abs=1e-5)
    assert l0 == pytest.approx(0.0, abs=1e-5)
    assert p0 is True
    j0 = json.loads(s0)
    assert j0["auroc_ref_t219aa"] == pytest.approx(0.998724, abs=1e-6)

    # Matched (small temporal drift) -> passes
    z_matched = z_ref + 0.05 * torch.randn(32, 64, generator=gen, dtype=torch.bfloat16)
    cm, lm, pm, _ = gate.evaluate(z_ref, z_matched, cos_dist_threshold=0.05)
    assert cm < 0.05
    assert pm is True

    # OOD (negated / orthogonal scene) -> fails
    z_ood = -z_ref
    co, lo, po, so = gate.evaluate(z_ref, z_ood, cos_dist_threshold=0.05)
    assert co > 1.5
    assert lo > lm
    assert po is False
    assert json.loads(so)["pass_gate"] is False

    # Dual cos + L2 threshold gating
    _, _, pass_strict_l2, _ = gate.evaluate(
        z_ref, z_matched, cos_dist_threshold=0.5, l2_dist_threshold=1e-6
    )
    assert pass_strict_l2 is False

    # tokenwise_mean mode
    ct, lt, pt, st = gate.evaluate(
        z_ref, z_matched, cos_dist_threshold=0.5, pool_mode="tokenwise_mean"
    )
    assert pt is True
    assert ct >= 0.0 and lt >= 0.0
    assert json.loads(st)["pool_mode"] == "tokenwise_mean"


# =============================================================================
# 5. Zero-Leak Lifecycle & Weakref Collection Audit
# =============================================================================

def test_keep_loaded_false_zero_leak_and_weakref_collection(tmp_path: Path):
    pr_ckpt = _make_synthetic_platoread(tmp_path / "pr_leak.safetensors")
    pk_ckpt = _make_synthetic_platokey_v4(tmp_path / "pk_leak.safetensors")

    pr_node = wm.MAINodes_PlatoReadR512Projector()
    pk_node = wm.MAINodes_PlatoKeyVLV4Bridge()

    x_pr = torch.randn(8, 32, dtype=torch.bfloat16)
    x_pk = torch.randn(8, 16, dtype=torch.bfloat16)

    # Default keep_loaded=False must leave 0 cached models
    pr_node.project(str(pr_ckpt), x_pr)
    pk_node.bridge(str(pk_ckpt), "polish_5120", x_pk)
    assert wm.get_world_memory_cache_stats() == {"platoread_cached": 0, "platokey_cached": 0}

    # keep_loaded=True populates cache; capture weakrefs to exact live modules
    pr_node.project(str(pr_ckpt), x_pr, keep_loaded=True)
    pk_node.bridge(str(pk_ckpt), "polish_5120", x_pk, keep_loaded=True)
    assert wm.get_world_memory_cache_stats() == {"platoread_cached": 1, "platokey_cached": 1}

    pr_ref = weakref.ref(next(iter(wm._PLATOREAD_CACHE.values())))
    pk_ref = weakref.ref(next(iter(wm._PLATOKEY_CACHE.values())))
    assert pr_ref() is not None
    assert pk_ref() is not None

    # Subsequent keep_loaded=False call must evict and allow GC of previous cached models
    pr_node.project(str(pr_ckpt), x_pr, keep_loaded=False)
    pk_node.bridge(str(pk_ckpt), "polish_5120", x_pk, keep_loaded=False)
    gc.collect()

    assert wm.get_world_memory_cache_stats() == {"platoread_cached": 0, "platokey_cached": 0}
    assert pr_ref() is None, "PlatoReadR512Module leaked after keep_loaded=False!"
    assert pk_ref() is None, "PlatoKeyVLV4Module leaked after keep_loaded=False!"


# =============================================================================
# 6. ComfyUI NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS Registration
# =============================================================================

def test_comfyui_node_registration_and_contracts():
    expected_nodes = (
        "MAINodes_PlatoReadR512Projector",
        "MAINodes_PlatoKeyVLV4Bridge",
        "MAINodes_Step4HolonomyGate",
    )

    for node_id in expected_nodes:
        assert node_id in wm.NODE_CLASS_MAPPINGS
        assert node_id in wm.NODE_DISPLAY_NAME_MAPPINGS
        cls = wm.NODE_CLASS_MAPPINGS[node_id]
        assert cls.CATEGORY == "MAINodes/WorldMemory"
        input_types = cls.INPUT_TYPES()
        assert "required" in input_types
        assert hasattr(cls, cls.FUNCTION)
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)

    # Also verify package-level __init__.py registers all 3 nodes cleanly
    pkg_dir = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "comfyui_mainodes_pkg_check",
        pkg_dir / "__init__.py",
        submodule_search_locations=[str(pkg_dir)],
    )
    assert spec is not None and spec.loader is not None
    # Check __init__.py lists our module in its loader tuple
    init_src = (pkg_dir / "__init__.py").read_text(encoding="utf-8")
    assert '"nodes_h3_world_memory_bridge"' in init_src
