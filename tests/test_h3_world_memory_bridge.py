# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit & schema tests for Arc 3 Multi-Shot MiniMax-H3 World-Memory Bridge nodes.

CPU-only, < 50 MB RAM, zero CUDA dependency, pytest -W error clean.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
from pathlib import Path
import weakref

import pytest
import torch
from safetensors.torch import save_file

import nodes_h3_world_memory_bridge as wm


_REAL_PLATOREAD_R512_ENV = os.environ.get("MAINODES_REAL_PLATOREAD_R512_PATH", "").strip()
_REAL_PLATOKEY_V4_ENV = os.environ.get("MAINODES_REAL_PLATOKEY_V4_PATH", "").strip()
REAL_PLATOREAD_R512_PATH: Path | None = Path(_REAL_PLATOREAD_R512_ENV) if _REAL_PLATOREAD_R512_ENV else None
REAL_PLATOKEY_V4_PATH: Path | None = Path(_REAL_PLATOKEY_V4_ENV) if _REAL_PLATOKEY_V4_ENV else None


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
    REAL_PLATOREAD_R512_PATH is None or not REAL_PLATOREAD_R512_PATH.is_file(),
    reason="Set MAINODES_REAL_PLATOREAD_R512_PATH to run real PlatoRead r=512 header schema test",
)
def test_real_on_disk_platoread_r512_header_schema():
    assert REAL_PLATOREAD_R512_PATH is not None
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
    REAL_PLATOKEY_V4_PATH is None or not REAL_PLATOKEY_V4_PATH.is_file(),
    reason="Set MAINODES_REAL_PLATOKEY_V4_PATH to run real PlatoKey-VL v4 header schema test",
)
def test_real_on_disk_platokey_vl_v4_header_schema():
    assert REAL_PLATOKEY_V4_PATH is not None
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
        "MAINodes_SnapWorldMemoryRecord",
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

    # Also verify package-level __init__.py registers all 4 nodes cleanly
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


# =============================================================================
# 7. MAINodes_SnapWorldMemoryRecord: Atomic Round-Trip & Fail-Closed Tamper
# =============================================================================

class _DummyBrick:
    def __init__(self, name: str) -> None:
        self.name = name


class _DummySlot:
    def __init__(self, brick_name: str, has_latent: bool, ref_metadata: dict) -> None:
        self.text_brick = _DummyBrick(brick_name)
        self.visual_latent = {"samples": torch.zeros(1, 16, 1, 8, 8)} if has_latent else None
        self.ref_metadata = ref_metadata


class _DummySceneBank:
    def __init__(self) -> None:
        self.active_location_id = "room_a"
        self.pinned_t0 = [_DummyBrick("world_kyoto_night"), _DummyBrick("cast_protagonist")]
        self.locations_t1 = {
            "room_a": _DummySlot("room_a_study", True, {"set": "Room A Study", "lighting": "brass desk lamp"})
        }


def test_snap_world_memory_record_atomic_roundtrip_and_versioning(tmp_path: Path):
    pr_ckpt = _make_synthetic_platoread(tmp_path / "pr_rec.safetensors", d_in=32, rank=8, d_out=16)
    pr_node = wm.MAINodes_PlatoReadR512Projector()
    gate_node = wm.MAINodes_Step4HolonomyGate()
    rec_node = wm.MAINodes_SnapWorldMemoryRecord()

    x_s1 = torch.randn(10, 32, dtype=torch.bfloat16)
    emb_s1, vit_s1, _ = pr_node.project(str(pr_ckpt), x_s1, heads="all", keep_loaded=False)
    bank = _DummySceneBank()

    # Save Shot 1 (v1) with snap_faces / snap_voice / snap_iris identity payloads
    rec_dir = tmp_path / "snap_world"
    face_payload = json.dumps({"arcface_cos": 0.74, "dino_char": 0.89})
    voice_payload = json.dumps({"wavlm_cos": 0.94, "pitch_hz": 212.5})
    iris_sha = "a" * 64

    body_v1_json, ref_v1, hash_v1, ok_v1, path_v1 = rec_node.execute(
        mode="save",
        record_dir=str(rec_dir),
        record_kind="set_snapshot",
        record_id="room_a_study",
        scene_bank=bank,
        plato_read_emb=emb_s1,
        vit_emb=vit_s1,
        snap_faces_hash=face_payload,
        snap_voice_hash=voice_payload,
        snap_iris_hash=iris_sha,
        shot_label="shot_1",
        note="Shot 1 canonical world anchor",
    )
    assert ok_v1 is True
    assert ref_v1 == "set_snapshot:room_a_study@1"
    assert len(hash_v1) == 64
    assert Path(path_v1).is_file()

    body_v1 = json.loads(body_v1_json)
    assert body_v1["schema"] == wm.SNAP_WORLD_MEMORY_SCHEMA
    assert body_v1["compute_dtype"] == "bf16"
    assert body_v1["fp16_forbidden"] is True
    assert body_v1["scene_bank_ref"]["active_location_id"] == "room_a"
    assert body_v1["scene_bank_ref"]["pinned_t0_names"] == ["world_kyoto_night", "cast_protagonist"]
    assert body_v1["platoread_vit_summary"]["dtype"] == "bf16"
    assert body_v1["platoread_vit_summary"]["shape"] == [10, 16]
    assert body_v1["identity_hashes"]["snap_iris_sha256"] == iris_sha
    assert len(body_v1["identity_hashes"]["snap_faces_sha256"]) == 64
    assert len(body_v1["identity_hashes"]["snap_voice_sha256"]) == 64

    # Idempotent save with identical body must stay at @1 (matching snap_world.py)
    _, ref_dedup, hash_dedup, ok_dedup, _ = rec_node.execute(
        mode="save",
        record_dir=str(rec_dir),
        record_kind="set_snapshot",
        record_id="room_a_study",
        scene_bank=bank,
        plato_read_emb=emb_s1,
        vit_emb=vit_s1,
        snap_faces_hash=face_payload,
        snap_voice_hash=voice_payload,
        snap_iris_hash=iris_sha,
        shot_label="shot_1",
        note="duplicate save",
    )
    assert ok_dedup is True
    assert ref_dedup == "set_snapshot:room_a_study@1"
    assert hash_dedup == hash_v1

    # Shot 2: append v2 with H3DynamicRoomBrick report + Step-4 Holonomy status
    x_s2 = x_s1 + 0.01 * torch.randn_like(x_s1)
    emb_s2, vit_s2, _ = pr_node.project(str(pr_ckpt), x_s2, heads="all", keep_loaded=False)
    _, _, passed, hol_json = gate_node.evaluate(vit_s1, vit_s2, cos_dist_threshold=0.05)
    assert passed is True

    body_v2_json, ref_v2, hash_v2, ok_v2, _ = rec_node.execute(
        mode="save",
        record_dir=str(rec_dir),
        record_kind="set_snapshot",
        record_id="room_a_study",
        scene_bank=bank,
        room_brick_report="H3DynamicRoomBrick: wide_lock_free_subject ok",
        plato_read_emb=emb_s2,
        vit_emb=vit_s2,
        holonomy_status_json=hol_json,
        snap_faces_hash=face_payload,
        snap_voice_hash=voice_payload,
        snap_iris_hash=iris_sha,
        shot_label="shot_2",
        note="Shot 2 return verified",
    )
    assert ok_v2 is True
    assert ref_v2 == "set_snapshot:room_a_study@2"
    assert hash_v2 != hash_v1
    assert json.loads(body_v2_json)["step4_holonomy"]["pass_gate"] is True

    # Shot 3: load @1 explicitly and verify head (@2) cleanly
    loaded_v1_json, loaded_ref_v1, loaded_hash_v1, loaded_ok_v1, _ = rec_node.execute(
        mode="load",
        record_dir=str(rec_dir),
        record_kind="set_snapshot",
        record_id="room_a_study",
        version_n=1,
    )
    assert loaded_ok_v1 is True
    assert loaded_ref_v1 == "set_snapshot:room_a_study@1"
    assert loaded_hash_v1 == hash_v1
    assert json.loads(loaded_v1_json)["shot_label"] == "shot_1"

    _, ver_ref_head, ver_hash_head, ver_ok_head, _ = rec_node.execute(
        mode="verify",
        record_dir=str(rec_dir),
        record_kind="set_snapshot",
        record_id="room_a_study",
        version_n=0,
    )
    assert ver_ok_head is True
    assert ver_ref_head == "set_snapshot:room_a_study@2"
    assert ver_hash_head == hash_v2


def test_snap_world_memory_record_fails_closed_on_tamper_and_fp16(tmp_path: Path):
    rec_node = wm.MAINodes_SnapWorldMemoryRecord()
    rec_dir = tmp_path / "snap_tamper"
    vit = torch.randn(6, 16, dtype=torch.bfloat16)

    # FP16 vit_emb or compute_dtype must fail closed
    with pytest.raises(ValueError, match="float16"):
        rec_node.execute(
            mode="save",
            record_dir=str(rec_dir),
            record_kind="set_snapshot",
            record_id="room_fp16",
            vit_emb=torch.randn(6, 16, dtype=torch.float16),
        )
    with pytest.raises(ValueError, match="FP16"):
        rec_node.execute(
            mode="save",
            record_dir=str(rec_dir),
            record_kind="set_snapshot",
            record_id="room_fp16",
            vit_emb=vit,
            compute_dtype="fp16",
        )

    # Save valid v1
    _, _, _, _, rec_path_str = rec_node.execute(
        mode="save",
        record_dir=str(rec_dir),
        record_kind="set_snapshot",
        record_id="room_tamper",
        vit_emb=vit,
        shot_label="shot_1",
    )
    rec_path = Path(rec_path_str)

    # Tamper body field without updating hash -> load, verify, and subsequent save MUST fail closed
    raw = json.loads(rec_path.read_text(encoding="utf-8"))
    raw["versions"][0]["body"]["shot_label"] = "shot_999_tampered"
    rec_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    for mode in ("load", "verify"):
        with pytest.raises(ValueError, match="SHA-256 integrity mismatch"):
            rec_node.execute(
                mode=mode,
                record_dir=str(rec_dir),
                record_kind="set_snapshot",
                record_id="room_tamper",
            )
    with pytest.raises(ValueError, match="SHA-256 integrity mismatch"):
        rec_node.execute(
            mode="save",
            record_dir=str(rec_dir),
            record_kind="set_snapshot",
            record_id="room_tamper",
            vit_emb=vit,
            shot_label="shot_2",
        )

    # Even if an attacker recomputes the hash after setting compute_dtype='fp16', BF16 policy fails closed
    raw["versions"][0]["body"]["compute_dtype"] = "fp16"
    raw["versions"][0]["hash"] = wm.snap_world_canonical_digest(raw["versions"][0]["body"])
    rec_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="FP16"):
        rec_node.execute(
            mode="verify",
            record_dir=str(rec_dir),
            record_kind="set_snapshot",
            record_id="room_tamper",
        )


# =============================================================================
# 8. Drag-and-Drop 3-Shot Workflow JSON & Companion README Validation
# =============================================================================

STOCK_COMFYUI_NODE_CONTRACTS = {
    "UNETLoader": {"outputs": ("MODEL",)},
    "CLIPLoader": {"outputs": ("CLIP",)},
    "VAELoader": {"outputs": ("VAE",)},
    "LoadLatent": {"outputs": ("LATENT",)},
    "Note": {"outputs": ()},
    "H3ClownKeyframe": {
        "inputs": {"latent": "LATENT", "keyframe": "LATENT", "model": "MODEL"},
        "outputs": ("LATENT", "MODEL"),
    },
}


def test_multishot_prior_scene_memory_workflow_json_contracts():
    repo_root = Path(__file__).resolve().parent.parent
    wf_path = repo_root / "examples" / "kvdeck_multishot_prior_scene_memory.json"
    readme_path = repo_root / "examples" / "README_MULTISHOT_WORLD_MEMORY.md"
    assert wf_path.is_file(), f"Missing workflow JSON: {wf_path}"
    assert readme_path.is_file(), f"Missing companion README: {readme_path}"

    readme_text = readme_path.read_text(encoding="utf-8")
    assert "comfy_kitchen" in readme_text
    assert "Alpha v0.4" in readme_text
    assert "BF16" in readme_text
    assert "H3ClownKeyframe" in readme_text
    assert "MAINodes_H3RetconShear" in readme_text

    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    assert isinstance(wf.get("nodes"), list) and len(wf["nodes"]) >= 10
    assert isinstance(wf.get("links"), list) and len(wf["links"]) >= 10

    # Gather real registered ComfyUI-MAINodes classes (CPU-safe imports only)
    import kvdeck_text_bricks as ktb

    mainodes_registry = {}
    mainodes_registry.update(ktb.NODE_CLASS_MAPPINGS)
    mainodes_registry.update(wm.NODE_CLASS_MAPPINGS)

    nodes_by_id = {}
    seen_types = set()
    for node in wf["nodes"]:
        nid = node["id"]
        assert nid not in nodes_by_id, f"Duplicate node id {nid}"
        nodes_by_id[nid] = node
        ntype = node["type"]
        seen_types.add(ntype)

        is_mainode = ntype in mainodes_registry
        is_stock = ntype in STOCK_COMFYUI_NODE_CONTRACTS
        assert is_mainode or is_stock, f"Unregistered node class_type={ntype!r} in workflow JSON"

        if is_mainode:
            cls = mainodes_registry[ntype]
            spec = cls.INPUT_TYPES()
            all_inputs = {}
            all_inputs.update(spec.get("required", {}))
            all_inputs.update(spec.get("optional", {}))

            # Validate every declared input slot against real INPUT_TYPES
            for inp in node.get("inputs", []):
                iname = inp["name"]
                itype = inp["type"]
                assert iname in all_inputs, f"Node #{nid} ({ntype}) unknown input {iname!r}"
                expected_type = all_inputs[iname][0]
                if isinstance(expected_type, str):
                    assert itype == expected_type, (
                        f"Node #{nid} ({ntype}) input {iname!r} type {itype!r} != {expected_type!r}"
                    )

            # Validate every declared output slot against real RETURN_TYPES
            outs = node.get("outputs", [])
            assert len(outs) == len(cls.RETURN_TYPES), (
                f"Node #{nid} ({ntype}) outputs len {len(outs)} != {len(cls.RETURN_TYPES)}"
            )
            for idx, (out, exp_t) in enumerate(zip(outs, cls.RETURN_TYPES)):
                assert out["type"] == exp_t, (
                    f"Node #{nid} ({ntype}) output[{idx}] type {out['type']!r} != {exp_t!r}"
                )
        else:
            contract = STOCK_COMFYUI_NODE_CONTRACTS[ntype]
            if "inputs" in contract:
                for inp in node.get("inputs", []):
                    iname = inp["name"]
                    assert iname in contract["inputs"], f"Node #{nid} ({ntype}) unknown input {iname!r}"
                    assert inp["type"] == contract["inputs"][iname]
            exp_outs = contract["outputs"]
            outs = node.get("outputs", [])
            assert len(outs) == len(exp_outs)
            for out, exp_t in zip(outs, exp_outs):
                assert out["type"] == exp_t

    assert wf["last_node_id"] == max(nodes_by_id)

    # Verify all links have valid endpoints, matching types, and zero dangling references
    link_ids = set()
    for link in wf["links"]:
        lid, src_id, src_slot, dst_id, dst_slot, ltype = link
        assert lid not in link_ids, f"Duplicate link id {lid}"
        link_ids.add(lid)
        assert src_id in nodes_by_id, f"Link {lid} references missing src node {src_id}"
        assert dst_id in nodes_by_id, f"Link {lid} references missing dst node {dst_id}"

        src_outs = nodes_by_id[src_id].get("outputs", [])
        dst_inps = nodes_by_id[dst_id].get("inputs", [])
        assert 0 <= src_slot < len(src_outs), f"Link {lid} invalid src_slot {src_slot}"
        assert 0 <= dst_slot < len(dst_inps), f"Link {lid} invalid dst_slot {dst_slot}"

        assert src_outs[src_slot]["type"] == ltype, (
            f"Link {lid} type {ltype!r} != src output type {src_outs[src_slot]['type']!r}"
        )
        assert dst_inps[dst_slot]["type"] == ltype, (
            f"Link {lid} type {ltype!r} != dst input type {dst_inps[dst_slot]['type']!r}"
        )
        assert lid in (src_outs[src_slot].get("links") or []), (
            f"Link {lid} missing from src node #{src_id} output[{src_slot}].links"
        )
        assert dst_inps[dst_slot].get("link") == lid, (
            f"Link {lid} mismatch on dst node #{dst_id} input[{dst_slot}].link"
        )

    assert wf["last_link_id"] == max(link_ids)

    # Reverse check: no node input/output references a nonexistent link id
    for nid, node in nodes_by_id.items():
        for inp in node.get("inputs", []):
            if inp.get("link") is not None:
                assert inp["link"] in link_ids, f"Dangling input link {inp['link']} on node #{nid}"
        for out in node.get("outputs", []):
            for lid in out.get("links") or []:
                assert lid in link_ids, f"Dangling output link {lid} on node #{nid}"

    # Verify full 3-shot Arc 3 loop nodes are present (including RetconShear + H3ClownKeyframe)
    required_loop_nodes = {
        "MAINodes_H3SceneBankStore",
        "MAINodes_H3XAttnSalienceTap",
        "MAINodes_H3RetconShear",
        "H3ClownKeyframe",
        "MAINodes_H3DynamicRoomBrick",
        "MAINodes_PlatoReadR512Projector",
        "MAINodes_PlatoKeyVLV4Bridge",
        "MAINodes_Step4HolonomyGate",
        "MAINodes_SnapWorldMemoryRecord",
        "MAINodes_H3SurgicalRetake",
    }
    missing_loop = required_loop_nodes - seen_types
    assert not missing_loop, f"Workflow missing required 3-shot loop nodes: {sorted(missing_loop)}"

    # Regression: H3ClownKeyframe MUST use keystone/capstone front placement and wire BEFORE
    # MAINodes_H3DynamicRoomBrick on both MODEL and LATENT (otherwise DynamicRoomBrick falls back
    # to silent passthrough because clown_keyframe_slots is empty).
    clown_nodes = [n for n in wf["nodes"] if n["type"] == "H3ClownKeyframe"]
    room_brick_nodes = [n for n in wf["nodes"] if n["type"] == "MAINodes_H3DynamicRoomBrick"]
    retcon_nodes = [n for n in wf["nodes"] if n["type"] == "MAINodes_H3RetconShear"]
    assert len(clown_nodes) >= 1
    assert len(room_brick_nodes) >= 1
    assert len(retcon_nodes) >= 1

    clown_node = clown_nodes[0]
    room_brick_node = room_brick_nodes[0]
    retcon_node = retcon_nodes[0]

    clown_vals = clown_node.get("widgets_values") or []
    assert any(
        isinstance(v, str) and v.strip().lower() in ("keystone front", "capstone front")
        for v in clown_vals
    ), f"H3ClownKeyframe must use 'keystone front' or 'capstone front' placement, got {clown_vals!r}"
    assert room_brick_node["widgets_values"][0] == "wide_lock_free_subject"

    clown_to_brick_types = {
        ltype
        for _, src_id, _, dst_id, _, ltype in wf["links"]
        if src_id == clown_node["id"] and dst_id == room_brick_node["id"]
    }
    assert {"MODEL", "LATENT"}.issubset(clown_to_brick_types), (
        f"H3ClownKeyframe (#{clown_node['id']}) must wire BOTH MODEL and LATENT into "
        f"MAINodes_H3DynamicRoomBrick (#{room_brick_node['id']}), got {clown_to_brick_types!r}"
    )

    # Verify RetconShear wires cleaned_prompt and exit_latent (lat_post) into the return shot
    retcon_out_types = {
        ltype
        for _, src_id, _, _, _, ltype in wf["links"]
        if src_id == retcon_node["id"]
    }
    assert {"STRING", "LATENT"}.issubset(retcon_out_types), (
        f"MAINodes_H3RetconShear must wire cleaned_prompt (STRING) and exit_latent (LATENT), "
        f"got {retcon_out_types!r}"
    )

    # Verify Room B detour slot exists in SceneBank stores (true 3-shot Room A -> Room B -> Room A loop)
    scene_bank_slots = {
        n["widgets_values"][1]
        for n in wf["nodes"]
        if n["type"] == "MAINodes_H3SceneBankStore" and len(n.get("widgets_values") or []) >= 2
    }
    assert "room_a" in scene_bank_slots and "room_b" in scene_bank_slots, (
        f"Workflow must model Room A -> Room B -> Mutated Room A loop, got slots {sorted(scene_bank_slots)}"
    )


def test_h3_salience_handle_summary_no_deadlock():
    """Regression: H3SalienceHandle.summary() calls memory_bytes() under self._lock (must be RLock)."""
    import concurrent.futures
    import time
    import kvdeck_text_bricks as ktb

    handle = ktb.H3SalienceHandle(
        prompt="apprentice alchemist golden chalice",
        entity_keywords=("alchemist", "chalice"),
        entity_match={"matched_keywords": {"alchemist": [1], "chalice": [3]}},
    )
    handle.accumulate_cpu(
        torch.rand(4, 8, 8, dtype=torch.float32),
        grid_thw=(4, 8, 8),
        block_idx=16,
        step_idx=0,
    )

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(handle.summary)
        summary_str = fut.result(timeout=1.0)
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0, f"H3SalienceHandle.summary() took {elapsed:.3f}s"
    assert "H3SalienceHandle(" in summary_str
    assert "cpu_mem=" in summary_str
    assert "count=1" in summary_str


def test_astra019_surgical_retake_workflow_provenance_and_17k_plus_5_frames():
    """ASTRA-019 regression: every MAINodes_H3SurgicalRetake across examples/*.json must:
    (a) never trace base_latent back to a 1-frame exit_latent / select_exit_frame / RetconShear output,
    (b) declare an exact 17*k + 5 causal-VAE total_frames count (F >= 22, (F - 5) % 17 == 0), and
    (c) keep keyframe link 34 (20.active_latent -> 23.keyframe) intact in the 3-shot workflow.
    """
    import h3_surgical_retake_math as srm

    repo_root = Path(__file__).resolve().parent.parent
    examples_dir = repo_root / "examples"
    wf_paths = sorted(examples_dir.glob("*.json"))
    assert wf_paths, f"No workflow JSON files found under {examples_dir}"

    retake_nodes_checked = 0
    for wf_path in wf_paths:
        raw = json.loads(wf_path.read_text(encoding="utf-8"))
        nodes = raw.get("nodes")
        links = raw.get("links")
        if not isinstance(nodes, list) or not isinstance(links, list):
            continue

        nodes_by_id = {n["id"]: n for n in nodes if isinstance(n, dict) and "id" in n}
        links_by_id = {lk[0]: lk for lk in links if isinstance(lk, list) and len(lk) >= 6}

        for node in nodes:
            if node.get("type") != "MAINodes_H3SurgicalRetake":
                continue
            retake_nodes_checked += 1
            nid = node["id"]

            # (a) Trace base_latent upstream provenance transitively across LATENT edges
            base_inp = next((i for i in node.get("inputs", []) if i.get("name") == "base_latent"), None)
            assert base_inp is not None and base_inp.get("link") is not None, (
                f"{wf_path.name} node #{nid}: base_latent must be wired"
            )
            visited_links: set[int] = set()
            queue = [base_inp["link"]]
            while queue:
                lid = queue.pop(0)
                if lid in visited_links:
                    continue
                visited_links.add(lid)
                lk = links_by_id[lid]
                _, src_id, src_slot, _, _, ltype = lk
                src_node = nodes_by_id[src_id]
                src_type = str(src_node.get("type", ""))
                src_outs = src_node.get("outputs", [])
                src_out_name = str(src_outs[src_slot].get("name", "")) if src_slot < len(src_outs) else ""

                assert src_out_name != "exit_latent", (
                    f"{wf_path.name} node #{nid}: base_latent traces to 1-frame exit_latent on #{src_id} ({src_type})"
                )
                assert src_type != "MAINodes_H3RetconShear", (
                    f"{wf_path.name} node #{nid}: base_latent traces to MAINodes_H3RetconShear (#{src_id})"
                )
                assert "select_exit_frame" not in src_type.lower() and "exit_latent" not in src_type.lower(), (
                    f"{wf_path.name} node #{nid}: base_latent traces to exit-frame slicer #{src_id} ({src_type})"
                )

                for up_inp in src_node.get("inputs", []):
                    if up_inp.get("type") == "LATENT" and up_inp.get("link") is not None:
                        queue.append(up_inp["link"])

            # (b) Exact 17*k + 5 frame count predicate from h3_surgical_retake_math.py
            wvals = node.get("widgets_values") or []
            assert len(wvals) > 8, f"{wf_path.name} node #{nid}: missing total_frames widget at index 8"
            total_frames = int(wvals[8])
            assert total_frames >= 22 and (total_frames - 5) % 17 == 0, (
                f"{wf_path.name} node #{nid}: illegal total_frames={total_frames} (must satisfy 17*k + 5, F >= 22)"
            )
            n_lat = 2 + 5 * ((total_frames - 5) // 17)
            assert srm._is_standard_h3_causal_vae_geometry(total_frames, n_lat) is True

    assert retake_nodes_checked >= 1, "Expected at least one MAINodes_H3SurgicalRetake node in examples/*.json"

    # (c) Verify link 34 (20.active_latent -> 23.keyframe) remains intact in 3-shot workflow
    ms_wf = json.loads((examples_dir / "kvdeck_multishot_prior_scene_memory.json").read_text(encoding="utf-8"))
    link_34 = next((lk for lk in ms_wf["links"] if lk[0] == 34), None)
    assert link_34 == [34, 20, 2, 23, 1, "LATENT"], f"Link 34 broken: {link_34!r}"
    link_48 = next((lk for lk in ms_wf["links"] if lk[0] == 48), None)
    assert link_48 is not None and link_48[1] != 20 and link_48[3] == 30 and link_48[4] == 1, (
        f"Link 48 must feed full clip latent into 30.base_latent, got {link_48!r}"
    )
