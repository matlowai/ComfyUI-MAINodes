# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU real-contract CPU tests for MiniMax-H3 Speed Multiplier nodes & workflows (< 2 s)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
for _p in (str(REPO_ROOT), str(FIXTURES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h3_true_clock_speed as speed_mod
from h3_real_contract_fixtures import RealContractModelPatcher, make_comfy_audio_32khz
from h3_true_clock_speed import (
    MAINodes_H3SpeedDeRoPEPatch,
    MAINodes_H3SpeedRetimePrewarp,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    legal_h3_target_frames,
)


def _make_moving_clip(num_frames: int = 73, h: int = 24, w: int = 32) -> torch.Tensor:
    """Deterministic `[T, H, W, 3]` IMAGE tensor in [0, 1] with a moving square."""
    clip = torch.zeros((num_frames, h, w, 3), dtype=torch.float32)
    clip[..., 2] = 0.2
    for t in range(num_frames):
        x0 = int(round((t / max(1, num_frames - 1)) * (w - 8)))
        clip[t, 6:18, x0 : x0 + 8, 0] = 0.9
        clip[t, 6:18, x0 : x0 + 8, 1] = 0.5
    return clip


def _is_legal_h3_frames(n: int) -> bool:
    return n >= 39 and (n - 5) % 17 == 0


def test_legal_h3_target_frames_grid() -> None:
    assert legal_h3_target_frames(73, 0.5) == 158
    assert legal_h3_target_frames(73, 1.0) == 73
    assert legal_h3_target_frames(158, 2.0) == 73
    assert legal_h3_target_frames(73, 2.0) == 39
    assert legal_h3_target_frames(158, 3.0) == 56
    assert legal_h3_target_frames(158, 4.0) == 39
    assert legal_h3_target_frames(73, 0.75) == 107
    for src, spd in ((73, 0.5), (73, 0.75), (73, 2.0), (158, 2.0), (158, 3.0), (158, 4.0)):
        assert _is_legal_h3_frames(legal_h3_target_frames(src, spd))


def test_prewarp_normal_bypass_exact_identity() -> None:
    node = MAINodes_H3SpeedRetimePrewarp()
    imgs = _make_moving_clip(73)
    aud = make_comfy_audio_32khz(duration_s=73.0 / 24.0, sample_rate=32000, channels=2)

    out_imgs, out_aud, target_f, spd, inj, blk, klo, khi, rep = node.retime(
        images=imgs, speed_multiplier=1.0, fps=24, audio=aud, full_band_rope=False
    )
    assert out_imgs is imgs
    assert out_aud is aud
    assert target_f == 73
    assert spd == 1.0
    assert inj == 0.0
    assert blk == 0
    assert klo == 1.0 and khi == 5.0
    assert json.loads(rep)["mode"] == "bypass"


@pytest.mark.parametrize(
    "src_f,speed,full_band,exp_f,exp_inj,exp_blk,exp_klo",
    [
        (73, 0.5, False, 158, 0.38, 42, 1.0),   # G2 recommended
        (73, 0.5, True, 158, 0.38, 50, 0.0),    # G3 full-band
        (73, 0.75, False, 107, 0.38, 42, 1.0),  # Custom typed slow
        (158, 2.0, False, 73, 0.28, 42, 1.0),   # D2 fast (158 -> 73)
        (73, 2.0, False, 39, 0.28, 42, 1.0),    # D2 fast (73 -> 39)
        (158, 3.0, False, 56, 0.28, 42, 1.0),   # 3.0x fast
        (158, 4.0, False, 39, 0.28, 42, 1.0),   # 4.0x fast
    ],
)
def test_prewarp_speeds_and_audio_contract(
    src_f: int, speed: float, full_band: bool, exp_f: int, exp_inj: float, exp_blk: int, exp_klo: float
) -> None:
    node = MAINodes_H3SpeedRetimePrewarp()
    imgs = _make_moving_clip(src_f, h=16, w=24)
    aud = make_comfy_audio_32khz(duration_s=float(src_f) / 24.0, sample_rate=32000, channels=2)

    out_imgs, out_aud, target_f, spd, inj, blk, klo, khi, rep = node.retime(
        images=imgs, speed_multiplier=speed, fps=24, audio=aud, full_band_rope=full_band
    )
    assert target_f == exp_f and _is_legal_h3_frames(target_f)
    assert tuple(out_imgs.shape) == (exp_f, 16, 24, 3)
    assert torch.isfinite(out_imgs).all()
    assert float(out_imgs.min()) >= 0.0 and float(out_imgs.max()) <= 1.0
    exp_delta_u = float(src_f - 1) / float(exp_f - 1)
    assert spd == pytest.approx(exp_delta_u, abs=1e-6)
    assert inj == pytest.approx(exp_inj)
    assert blk == exp_blk
    assert klo == pytest.approx(exp_klo)
    assert khi == pytest.approx(5.0)

    exp_samples = int(round((float(exp_f) / 24.0) * 32000.0))
    assert out_aud is not None and out_aud["sample_rate"] == 32000
    wav = out_aud["waveform"]
    assert tuple(wav.shape) == (1, 2, exp_samples)
    assert torch.isfinite(wav).all()
    assert float(wav.abs().max()) <= 1.0
    meta = json.loads(rep)
    assert meta["target_frames"] == exp_f and meta["full_band_rope"] is full_band
    assert meta["speed_used"] == pytest.approx(exp_delta_u, abs=1e-5)
    assert meta["speed_requested"] == pytest.approx(speed, abs=1e-4)
    if speed_mod._HAS_CV2:
        # Both slow (<1.0x) and fast (>1.0x) route through DIS optical-flow Z-splat (BUG-1 fix)
        assert meta["method"].startswith("dis_optical_flow_zsplat")


def test_prewarp_cv2_missing_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speed_mod, "_HAS_CV2", False)
    node = MAINodes_H3SpeedRetimePrewarp()
    imgs = _make_moving_clip(39, h=16, w=24)
    out_imgs, out_aud, target_f, *_rest, rep = node.retime(images=imgs, speed_multiplier=0.5, fps=24, audio=None)
    assert out_aud is None
    assert target_f == 90 and tuple(out_imgs.shape) == (90, 16, 24, 3)
    assert torch.isfinite(out_imgs).all()
    assert json.loads(rep)["method"] == "torch_linear_fallback"

    # Fast speed (>1.0x) without cv2 uses nearest-frame sampling (zero linear ghosting)
    imgs_fast = _make_moving_clip(73, h=16, w=24)
    out_fast, _, target_fast, spd_fast, *_r2, rep_fast = node.retime(
        images=imgs_fast, speed_multiplier=2.0, fps=24, audio=None
    )
    assert target_fast == 39 and tuple(out_fast.shape) == (39, 16, 24, 3)
    assert spd_fast == pytest.approx(72.0 / 38.0, abs=1e-6)
    assert json.loads(rep_fast)["method"] == "torch_nearest_fallback"


def test_prewarp_halfres_dis_parity() -> None:
    """Half-res DIS optical flow (H>=64, W>=64) matches full-res DIS closely without ghosting."""
    if not speed_mod._HAS_CV2:
        pytest.skip("cv2 not installed")
    clip = _make_moving_clip(17, h=64, w=96)
    out_half, method_half = speed_mod._dis_flow_prewarp_tensor(clip, 39, half_res=True)
    out_full, method_full = speed_mod._dis_flow_prewarp_tensor(clip, 39, half_res=False)
    assert method_half == "dis_optical_flow_zsplat_halfres"
    assert method_full == "dis_optical_flow_zsplat"
    assert out_half.shape == out_full.shape == (39, 64, 96, 3)
    assert torch.isfinite(out_half).all()
    # Mean absolute difference between half-res and full-res DIS on synthetic moving box stays very small
    mad = float((out_half - out_full).abs().mean().item())
    assert mad < 0.03, f"Half-res DIS diverged too far from full-res DIS: MAD={mad:.4f}"


def test_derope_patch_identity_and_block_stratification() -> None:
    base = RealContractModelPatcher(num_blocks=50, heads=4, head_dim=128)
    # Add realistic rope.inv_freq on diffusion_model
    k_idx = torch.arange(16, dtype=torch.float64)
    base.model.diffusion_model.rope = SimpleNamespace(inv_freq=torch.pow(10000.0, -k_idx / 16.0).to(torch.float32))
    node = MAINodes_H3SpeedDeRoPEPatch()

    # 1.0x -> exact identity
    (out_id,) = node.patch(model=base, speed_multiplier=1.0, block_end=42, k_lo=1.0, k_hi=5.0)
    assert out_id is base
    assert "patches_replace" not in base.model_options

    # 0.5x & 2.0x -> cloned, non-mutating, block-stratified
    for spd in (0.5, 2.0):
        (patched,) = node.patch(model=base, speed_multiplier=spd, block_end=42, k_lo=1.0, k_hi=5.0)
        assert patched is not base
        assert "patches_replace" not in base.model_options
        dit_patches = patched.model_options["transformer_options"]["patches_replace"]["dit"]
        assert len(dit_patches) == 42
        assert ("double_block", 0) in dit_patches
        assert ("double_block", 41) in dit_patches
        assert ("double_block", 42) not in dit_patches

        # Execute block 0 hook on a real-contract PackedLayout stub
        latent_t, rows_per_f = 7, 2  # 22f -> 7 tokens, 14 video rows
        s_total = 4 + latent_t * rows_per_f
        pos_ids = torch.zeros((s_total, 3), dtype=torch.float64)
        stock_t = speed_mod._stock_t_grid(latent_t, 0.0).repeat_interleave(rows_per_f)
        pos_ids[4:, 0] = stock_t
        layout = SimpleNamespace(signature=(4, latent_t, 2, 2, 0), segments=[(0, 4, "text"), (4, s_total, "video")], position_ids=pos_ids)
        captured: Dict[str, Any] = {}

        def _orig_block(call_args: Dict[str, Any]) -> Dict[str, Any]:
            captured["rope_freqs"] = call_args["rope_freqs"]
            return {"img": call_args["img"]}

        out = dit_patches[("double_block", 0)](
            {"img": torch.zeros((s_total, 16), dtype=torch.float32), "layout": layout, "rope_freqs": None},
            {"original_block": _orig_block},
        )
        assert "img" in out
        rf = captured["rope_freqs"]
        assert tuple(rf.shape) == (1, s_total, 1, 48, 2, 2)
        assert torch.isfinite(rf).all()


def test_showcase_workflows_api_and_webui_contract() -> None:
    api_path = REPO_ROOT / "examples" / "h3_speed_multiplier_slow_normal_fast_api.json"
    gui_path = REPO_ROOT / "examples" / "h3_speed_multiplier_slow_normal_fast.json"
    assert api_path.is_file() and gui_path.is_file()

    api_text = api_path.read_text(encoding="utf-8")
    gui_text = gui_path.read_text(encoding="utf-8")
    for raw in (api_text, gui_text):
        assert "/mnt/weights" not in raw
        assert "H3ClownLateLock" not in raw

    api = json.loads(api_text)
    gui = json.loads(gui_text)
    assert len(api) == len(gui["nodes"]) and len(api) >= 30

    # Verify zero dangling links in API workflow
    valid_api_ids = set(api.keys())
    found_speeds = set()
    for nid, node in api.items():
        ct = node["class_type"]
        if ct.startswith("MAINodes_"):
            assert ct in NODE_CLASS_MAPPINGS
            assert ct in NODE_DISPLAY_NAME_MAPPINGS
        if ct == "MAINodes_H3SpeedRetimePrewarp":
            found_speeds.add(node["inputs"]["speed_multiplier"])
        for inp_name, val in node["inputs"].items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                assert val[0] in valid_api_ids, f"Dangling API link {nid}.{inp_name} -> {val[0]}"
    assert found_speeds == {0.5, 1.0, 2.0}

    # Verify zero dangling links & exact widget counts for MAINodes_* in Web UI workflow
    gui_nodes_by_id = {n["id"]: n for n in gui["nodes"]}
    for lid, src_id, src_slot, dst_id, dst_slot, _ltype in gui["links"]:
        assert src_id in gui_nodes_by_id and dst_id in gui_nodes_by_id, f"Dangling GUI link {lid}"
        assert 0 <= src_slot < len(gui_nodes_by_id[src_id]["outputs"])
        assert 0 <= dst_slot < len(gui_nodes_by_id[dst_id]["inputs"])

    conn_types = {"MODEL", "CONDITIONING", "LATENT", "IMAGE", "VAE", "CLIP", "AUDIO", "VIDEO", "MASK", "NOISE", "GUIDER", "SAMPLER", "SIGMAS"}
    for n in gui["nodes"]:
        ct = n["type"]
        if ct.startswith("MAINodes_"):
            cls = NODE_CLASS_MAPPINGS[ct]
            it = cls.INPUT_TYPES()
            expected_widgets = []
            for sec in ("required", "optional"):
                for k, spec in (it.get(sec) or {}).items():
                    if not (isinstance(spec[0], str) and spec[0] in conn_types):
                        expected_widgets.append(k)
            assert len(n["widgets_values"]) == len(expected_widgets), (
                f"{ct} widget count mismatch: {len(n['widgets_values'])} vs {len(expected_widgets)}"
            )


def test_speed_create_video_presets():
    """Keep both examples aligned with the numeric 8-bit and sRGB input types."""
    for folder in (REPO_ROOT / "examples", REPO_ROOT / "examples" / "experimental"):
        stem = "h3_speed_multiplier_slow_normal_fast"
        api = json.loads((folder / (stem + "_api.json")).read_text(encoding="utf-8"))
        canvas = json.loads((folder / (stem + ".json")).read_text(encoding="utf-8"))
        widgets = {str(n["id"]): n["widgets_values"] for n in canvas["nodes"] if n["type"] == "CreateVideo"}
        assert len(widgets) == 3
        for key, values in widgets.items():
            args = api[key]["inputs"]
            assert args["bit_depth"] == 8 and args["color_space"] == "sRGB"
            assert values == [args[k] for k in ("fps", "bit_depth", "color_space", "chroma_subsampling", "codec")]
