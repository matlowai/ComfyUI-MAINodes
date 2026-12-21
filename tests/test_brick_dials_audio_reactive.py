# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only `-W error` tests for Audio-Reactive Dials & 2D/3D Spatio-Temporal SAM2/SAM3 Masking."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Optional

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import brick_dials.clock as bdc
import brick_dials.schema as bds
import brick_dials_audio_reactive as bdar
import brick_dials_nodes as bdn
import brick_dials_ops as bdo
import brick_dials_receipts as bdr
import brick_dials_runtime as bdrt


def _make_sine_audio(freq_hz: float, *, duration_s: float = 3.2, sr: int = 48000, channels: int = 2) -> dict:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = np.sin(2.0 * math.pi * float(freq_hz) * t).astype(np.float32)
    wf = torch.from_numpy(sig).view(1, 1, n).repeat(1, channels, 1)
    return {"waveform": wf, "sample_rate": sr}


def _make_click_train_audio(click_frames: list[int], *, num_frames: int = 73, fps: float = 24.0, sr: int = 48000) -> dict:
    n = int(round((num_frames + 2) * sr / fps))
    wf = torch.zeros((1, 2, n), dtype=torch.float32)
    for f in click_frames:
        idx = int(round(f * sr / fps))
        if 0 <= idx < n:
            wf[:, :, idx] = 1.0
    return {"waveform": wf, "sample_rate": sr}


def _make_row_dict(rid: str = "r1", *, strength: float = 0.8) -> dict:
    return {
        "id": rid, "on": True, "solo": False,
        "source": {"kind": "text", "text": f"concept {rid}"},
        "strength": strength, "eq": [1.0, 1.0, 1.0], "receive": ["video"],
        "mask": {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }


def _make_layout(
    *, text_n: int = 8, audio_n: int = 12, lt: int = 22, lh: int = 48, lw: int = 84, expose_hw: bool = False
) -> Any:
    vid_n = lt * lh * lw
    ns = types.SimpleNamespace(
        segments=[(0, text_n, "text"), (text_n, text_n + audio_n, "audio"), (text_n + audio_n, text_n + audio_n + vid_n, "video")],
        seq_len=text_n + audio_n + vid_n, latent_t=lt, block_size=64,
    )
    if expose_hw:
        ns.latent_h = lh
        ns.latent_w = lw
    return ns


# =============================================================================
# 1. SAM2/SAM3 2D & 3D Spatio-Temporal Mask Adaptation in Runtime
# =============================================================================

def test_presized_latent_mask_exact_zero_identity():
    lt, lh, lw = 22, 12, 21
    n_vid = lt * lh * lw
    gen = torch.Generator().manual_seed(123)
    full = torch.rand((n_vid,), generator=gen, dtype=torch.float32)
    out_full = bdo.adapt_spatial_temporal_mask_to_video_tokens(full, n_vid, lt)
    assert torch.equal(out_full, full)

    per_frame = torch.rand((lh, lw), generator=gen, dtype=torch.float32)
    out_pf = bdo.adapt_spatial_temporal_mask_to_video_tokens(per_frame, n_vid, lt)
    assert torch.equal(out_pf, per_frame.reshape(-1).repeat(lt))


def test_sam2_2d_and_1hw_pixel_mask_auto_adaptation():
    lt, lh, lw = 22, 48, 84
    n_vid = lt * lh * lw
    mask_2d = torch.zeros((768, 1344), dtype=torch.float32)
    mask_2d[:384, :672] = 1.0  # top-left quadrant

    out_2d = bdo.adapt_spatial_temporal_mask_to_video_tokens(mask_2d, n_vid, lt)
    out_1hw = bdo.adapt_spatial_temporal_mask_to_video_tokens(mask_2d.unsqueeze(0), n_vid, lt)
    assert out_2d.shape == (n_vid,)
    assert torch.equal(out_2d, out_1hw)

    vol = out_2d.view(lt, lh, lw)
    assert float(vol[:, :24, :42].min().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(vol[:, 24:, :].max().item()) == pytest.approx(0.0, abs=1e-6)
    assert float(vol[:, :, 42:].max().item()) == pytest.approx(0.0, abs=1e-6)


def test_sam2_3d_73f_and_4d_moving_box_exact_h3_causal_grid():
    """Verify moving box across 73 pixel frames tracks H3's exact (1,4,4,4,4) latent frames t=0..21."""
    lt, lh, lw = 22, 48, 84
    n_vid = lt * lh * lw
    spans = bdc.video_latent_frame_spans(lt)
    assert spans[-1][1] == 73

    # Paint a 128x128 (8x8 latent) box at a distinct column per H3 latent group!
    mask_73 = torch.zeros((73, 768, 1344), dtype=torch.float32)
    for t_lat, (s, e) in enumerate(spans):
        col_lat = (t_lat * 3) % (lw - 4)
        c0, c1 = col_lat * 16, (col_lat + 4) * 16
        mask_73[s:e, 160:224, c0:c1] = 1.0  # latent rows 10..14, cols col_lat..col_lat+4

    adapted = bdo.adapt_spatial_temporal_mask_to_video_tokens(mask_73, n_vid, lt)
    adapted_4d = bdo.adapt_spatial_temporal_mask_to_video_tokens(mask_73.unsqueeze(1), n_vid, lt)
    assert torch.equal(adapted, adapted_4d)

    vol = adapted.view(lt, lh, lw)
    for t_lat in range(lt):
        col_lat = (t_lat * 3) % (lw - 4)
        inside = vol[t_lat, 10:14, col_lat : col_lat + 4]
        assert float(inside.min().item()) == pytest.approx(1.0, abs=1e-6)
        assert float(vol[t_lat].sum().item()) == pytest.approx(16.0, abs=1e-5)

    # Also verify runtime `_build_row_gate_q` consumes [73, 768, 1344] seamlessly
    row = bds.DialSpec.from_raw(_make_row_dict("r1", strength=0.75), 0)
    stack = bds.canonicalize_stack(True, (row,))
    receipt = bdr.BrickDialReceipt(plan_id="p_sam2", status="pending")
    ctx = bdrt.BrickDialRuntimeContext(stack, receipt, spatial_mask=mask_73)
    layout = _make_layout(lt=lt, lh=lh, lw=lw)
    spans_rt = bdo.extract_layout_spans(layout, layout.seq_len)
    gate_q = ctx._build_row_gate_q(row, 10, spans_rt, torch.device("cpu"), torch.float32)
    va, vb = spans_rt["video_span"]
    assert torch.allclose(gate_q[va:vb], adapted * 0.75, atol=1e-6)


def test_sam2_3d_158f_and_arbitrary_f_and_nan_fail_closed():
    # 158 frames -> lt=47 exact H3 (1,4,4,4,4) grid
    lt, lh, lw = 47, 12, 21
    n_vid = lt * lh * lw
    assert bdc.video_latent_frame_spans(lt)[-1][1] == 158
    m158 = torch.zeros((158, 192, 336), dtype=torch.float32)
    m158[0] = 1.0  # latent 0 only
    out158 = bdo.adapt_spatial_temporal_mask_to_video_tokens(m158, n_vid, lt).view(lt, lh, lw)
    assert float(out158[0].mean().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(out158[1:].max().item()) == pytest.approx(0.0, abs=1e-6)

    # Arbitrary F_pix fallback (e.g. 50 frames -> 22 latents) + 1:1 identity (22 -> 22)
    m50 = torch.ones((50, 96, 168), dtype=torch.float32) * 0.6
    out50 = bdo.adapt_spatial_temporal_mask_to_video_tokens(m50, 22 * 12 * 21, 22)
    assert float(out50.mean().item()) == pytest.approx(0.6, abs=1e-5)

    m22 = torch.linspace(0.0, 1.0, 22, dtype=torch.float32).view(22, 1, 1).expand(22, 24, 42)
    out22 = bdo.adapt_spatial_temporal_mask_to_video_tokens(m22, 22 * 12 * 21, 22).view(22, 12, 21)
    for t_i in range(22):
        assert float(out22[t_i].mean().item()) == pytest.approx(t_i / 21.0, abs=1e-5)

    # NaN / Inf fail-closed
    bad_nan = torch.zeros((16, 16), dtype=torch.float32)
    bad_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        bdo.adapt_spatial_temporal_mask_to_video_tokens(bad_nan, 22 * 12 * 21, 22)

    bad_inf = torch.zeros((16, 16), dtype=torch.float32)
    bad_inf[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        bdo.adapt_spatial_temporal_mask_to_video_tokens(bad_inf, 22 * 12 * 21, 22)


# =============================================================================
# 2. Spectral Band Discrimination & Onset Flux Peak Localization
# =============================================================================

def test_spectral_band_discrimination_and_click_onsets():
    node = bdar.MAINodes_H3AudioReactiveDialMask()

    # 40 Hz sine -> sub_bass >> high
    aud_40 = _make_sine_audio(40.0)
    t0 = time.perf_counter()
    _, _, cj_sub = node.generate(audio=aud_40, band="sub_bass", num_frames=73)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, _, cj_hi = node.generate(audio=aud_40, band="high", num_frames=73)
    d_sub, d_hi = json.loads(cj_sub), json.loads(cj_hi)
    assert d_sub["mean_value"] > 0.75
    assert d_hi["mean_value"] < 0.05
    assert elapsed_ms < 250.0  # generous CI bound; typically < 5 ms

    # 8 kHz sine -> high >> sub_bass
    aud_8k = _make_sine_audio(8000.0)
    _, _, cj_8k_hi = node.generate(audio=aud_8k, band="high", num_frames=73)
    _, _, cj_8k_sub = node.generate(audio=aud_8k, band="sub_bass", num_frames=73)
    assert json.loads(cj_8k_hi)["mean_value"] > 0.75
    assert json.loads(cj_8k_sub)["mean_value"] < 0.05

    # Click train -> onset_flux peaks at exact impulse frames
    clicks = [10, 25, 40, 55]
    aud_clicks = _make_click_train_audio(clicks, num_frames=73, fps=24.0)
    _, _, cj_onset = node.generate(
        audio=aud_clicks, band="onset_flux", curve_mode="envelope",
        attack_ms=0.0, release_ms=0.0, threshold=0.5, num_frames=73, fps=24.0,
    )
    d_on = json.loads(cj_onset)
    assert d_on["onset_frames"] == clicks
    for c in clicks:
        assert d_on["values"][c] > 0.9
    assert d_on["values"][15] < 0.05


# =============================================================================
# 3. Curve Modes, Temporal Windowing, Spatial Modes & Rack JSON Injection
# =============================================================================

def test_curve_modes_temporal_window_spatial_modes_and_rack_injection():
    node = bdar.MAINodes_H3AudioReactiveDialMask()
    clicks = [12, 36, 60]
    aud = _make_click_train_audio(clicks, num_frames=73, fps=24.0)

    # All 5 curve modes
    for cm in bdar.CURVE_MODES:
        m, r, cj = node.generate(audio=aud, band="full", curve_mode=cm, num_frames=73, mask_width=32, mask_height=18)
        assert m.shape == (73, 18, 32) and m.dtype == torch.float32
        assert float(m.min().item()) >= 0.0 and float(m.max().item()) <= 1.0
        assert r == bdar.EMPTY_RACK_JSON
        parsed_cj = json.loads(cj)
        assert parsed_cj["curve_mode"] == cm and len(parsed_cj["values"]) == 73
        if cm == "constant_one":
            assert all(v == pytest.approx(1.0) for v in parsed_cj["values"])
        elif cm == "gate_binary":
            assert all(v in (0.0, 1.0) for v in parsed_cj["values"])

    # Temporal windowing + cosine fade
    _, _, cj_win = node.generate(
        curve_mode="constant_one", num_frames=40,
        temporal_start_frame=10, temporal_end_frame=30, fade_frames=5,
    )
    vals_w = json.loads(cj_win)["values"]
    assert all(v == 0.0 for v in vals_w[:10])
    assert all(v == 0.0 for v in vals_w[30:])
    assert vals_w[10] < vals_w[12] < vals_w[14] <= vals_w[20] == pytest.approx(1.0)
    assert vals_w[29] < vals_w[27] < vals_w[25]

    # Spatial modes + dilate / erode / feather / invert
    box = torch.zeros((24, 32), dtype=torch.float32)
    box[8:16, 12:20] = 1.0
    m_base, _, _ = node.generate(base_mask=box, spatial_mode="base_mask_multiply", curve_mode="constant_one", num_frames=5)
    m_dil, _, _ = node.generate(base_mask=box, spatial_mode="base_mask_multiply", curve_mode="constant_one", num_frames=5, dilate_px=2)
    m_ero, _, _ = node.generate(base_mask=box, spatial_mode="base_mask_multiply", curve_mode="constant_one", num_frames=5, dilate_px=-2)
    m_fea, _, _ = node.generate(base_mask=box, spatial_mode="base_mask_multiply", curve_mode="constant_one", num_frames=5, feather_px=3.0)
    m_inv, _, _ = node.generate(base_mask=box, spatial_mode="base_mask_invert", curve_mode="constant_one", num_frames=5)
    assert m_dil.sum() > m_base.sum() > m_ero.sum()
    assert 0.0 < float(m_fea[0, 7, 15].item()) < 1.0
    assert torch.allclose(m_base + m_inv, torch.ones_like(m_base), atol=1e-6)

    for sm in ("radial_center", "radial_edge_vignette", "bottom_up_eq", "horizontal_sweep", "full_frame", "auto_base_or_full"):
        m_sp, _, _ = node.generate(audio=aud, spatial_mode=sm, num_frames=16, mask_width=32, mask_height=18)
        assert m_sp.shape == (16, 18, 32)
        assert float(m_sp.min().item()) >= 0.0 and float(m_sp.max().item()) <= 1.0

    # Rack JSON curve injection (all rows & specific row_index)
    rack_in = json.dumps({"v": 1, "enabled": True, "rows": [_make_row_dict("r1"), _make_row_dict("r2")]})
    _, rack_all, _ = node.generate(audio=aud, band="onset_flux", num_frames=20, rack=rack_in, row_index=-1)
    en_all, rows_all = bds.parse_rack_json(rack_all)
    assert en_all and len(rows_all) == 2
    assert len(rows_all[0].curve.points) == 20 and rows_all[0].curve == rows_all[1].curve

    _, rack_one, _ = node.generate(audio=aud, band="onset_flux", num_frames=20, rack=rack_in, row_index=0)
    _, rows_one = bds.parse_rack_json(rack_one)
    assert len(rows_one[0].curve.points) == 20 and len(rows_one[1].curve.points) == 2


# =============================================================================
# 4. End-to-End Chain: Tracked 3D SAM2 [73, 768, 1344] + AUDIO -> AudioReactive -> H3BrickDial
# =============================================================================

def test_end_to_end_sam2_audio_reactive_to_h3_brick_dial():
    assert bdn.NODE_CLASS_MAPPINGS["MAINodes_H3AudioReactiveDialMask"] is bdar.MAINodes_H3AudioReactiveDialMask
    assert bdn.NODE_DISPLAY_NAME_MAPPINGS["MAINodes_H3AudioReactiveDialMask"] == "H3 Audio-Reactive Dial & Mask"
    assert len((REPO_ROOT / "brick_dials_audio_reactive.py").read_text(encoding="utf-8").splitlines()) <= 450

    # Tracked 3D SAM2 mask [73, 768, 1344] + 40 Hz sub-bass audio
    sam2_mask = torch.zeros((73, 768, 1344), dtype=torch.float32)
    sam2_mask[:, 192:576, 336:1008] = 1.0
    aud = _make_sine_audio(40.0, duration_s=3.2)
    rack_in = json.dumps({"v": 1, "enabled": True, "rows": [_make_row_dict("bass_glow", strength=0.6)]})

    ar_node = bdar.MAINodes_H3AudioReactiveDialMask()
    mask_out, rack_out, cj_out = ar_node.generate(
        audio=aud, base_mask=sam2_mask, rack=rack_in, band="sub_bass",
        curve_mode="envelope", spatial_mode="auto_base_or_full", num_frames=73,
    )
    assert mask_out.shape == (73, 768, 1344)
    assert json.loads(cj_out)["mean_value"] > 0.75

    # Feed mask_out + rack_out directly into MAINodes_H3BrickDial
    class _MiniPatcher:
        def __init__(self) -> None:
            self.model_options = {"transformer_options": {}}
            self.object_patches = {}
            self.wrappers = {}
        def clone(self):
            c = _MiniPatcher()
            c.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
            return c
        def get_model_object(self, _name): return None
        def add_wrapper_with_key(self, _w, k, fn): self.wrappers[k] = fn

    dial_node = bdn.MAINodes_H3BrickDial()
    patched, plan_str = dial_node.apply(
        model=_MiniPatcher(), rack=rack_out, spatial_mask=mask_out, unique_id="e2e_ar_1",
    )
    plan = json.loads(plan_str)
    assert plan["state"] == "configured"
    assert patched.model_options["transformer_options"][bdr.BRICK_DIALS_RECEIPT_KEY].plan_id == plan["plan_id"]

    # Verify the runtime context adapts the [73, 768, 1344] mask cleanly onto H3's 22x48x84 video tokens
    en, rows = bds.parse_rack_json(rack_out)
    stack = bds.canonicalize_stack(en, rows)
    ctx = bdrt.BrickDialRuntimeContext(stack, bdr.BrickDialReceipt(plan_id="p_e2e"), spatial_mask=mask_out)
    layout = _make_layout(lt=22, lh=48, lw=84)
    spans = bdo.extract_layout_spans(layout, layout.seq_len)
    gate_q = ctx._build_row_gate_q(rows[0], 15, spans, torch.device("cpu"), torch.float32)
    va, vb = spans["video_span"]
    v_gate = gate_q[va:vb].view(22, 48, 84)
    assert float(v_gate[:, 12:36, 21:63].mean().item()) > 0.3
    assert float(v_gate[:, :12, :].max().item()) == pytest.approx(0.0, abs=1e-6)
