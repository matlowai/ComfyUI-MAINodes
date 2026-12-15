"""Headless unit & workflow-integrity tests for `h3_fast_antispaghetti.py` (Exp 83 & Exp 84 nodes/workflows).

Runs cleanly on CPU with zero GPU, zero model loads, and zero running ComfyUI server.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch

PACK_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = Path(os.environ["COMFYUI_DIR"]) if os.environ.get("COMFYUI_DIR") else PACK_ROOT.parent.parent
EXAMPLES_DIR = PACK_ROOT / "examples"

if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))


def _load_mainodes():
    mod_name = "mai_test_fast_antispaghetti_pkg"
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


def _measure_seam_ratio_16(img: torch.Tensor) -> float:
    """Ratio of mean |grad| on 0 mod 16 boundaries vs non-boundary interior pixels."""
    x = img.float()
    dx = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=-1)
    idx = torch.arange(dx.shape[2])
    seam = (idx % 16) == 15
    interior = ~seam
    return float(dx[:, :, seam].mean() / dx[:, :, interior].mean().clamp(min=1e-6))


EXPECTED_NODES = (
    "H3DualShiftSigmas",
    "H3VirtualMicroDeRoPE",
    "H3MiniJerkGuide",
    "H3AnimeHold4Prepare",
    "H3Anime48fpsK3Clock",
    "H3AnimeHold4Recover",
    "H3AntiBrickVAEDecode",
    "H3AutoBurstInpaintMask",
    "H3StripNoiseMask",
)


def test_all_9_v3_nodes_registered_in_mainodes():
    pkg = _load_mainodes()
    for nid in EXPECTED_NODES:
        assert nid in pkg.NODE_CLASS_MAPPINGS, f"Missing node in NODE_CLASS_MAPPINGS: {nid}"
        assert nid in pkg.NODE_DISPLAY_NAME_MAPPINGS, f"Missing display name: {nid}"
        cls = pkg.NODE_CLASS_MAPPINGS[nid]
        it = cls.INPUT_TYPES()
        assert "required" in it


def test_dual_shift_sigmas_monotonic_and_tail_density():
    pkg = _load_mainodes()
    cls = pkg.NODE_CLASS_MAPPINGS["H3DualShiftSigmas"]
    sig = cls.execute(steps=25, early_shift=12.0, tail_shift=4.5, split_frac=0.40, denoise=1.0).result[0]
    assert sig.shape == (26,)
    assert float(sig[0]) == pytest.approx(1.0)
    assert float(sig[-1]) == pytest.approx(0.0)
    assert torch.all(sig[:-1] > sig[1:]), "Sigmas must be strictly decreasing"

    # Compare tail step density below sigma=0.75 vs uniform shift=12.0 (9 vs 5 steps = 1.8x denser)
    sig_unif = cls.execute(steps=25, early_shift=12.0, tail_shift=12.0, split_frac=0.40, denoise=1.0).result[0]
    n_tail_dual = int(((sig[:-1] <= 0.75) & (sig[:-1] > 0.0)).sum())
    n_tail_unif = int(((sig_unif[:-1] <= 0.75) & (sig_unif[:-1] > 0.0)).sum())
    assert n_tail_dual >= n_tail_unif + 4

    sig_part = cls.execute(steps=8, early_shift=12.0, tail_shift=4.5, split_frac=0.40, denoise=0.5).result[0]
    assert sig_part.shape == (9,)
    assert float(sig_part[-1]) == pytest.approx(0.0)


@pytest.mark.parametrize("n_orig", [39, 56, 73, 124])
def test_uniform_hold_prepare_and_recover_anime_and_live(n_orig: int):
    pkg = _load_mainodes()
    prep = pkg.NODE_CLASS_MAPPINGS["H3AnimeHold4Prepare"]
    rec = pkg.NODE_CLASS_MAPPINGS["H3AnimeHold4Recover"]

    # Unique per-frame constant color so we can verify exact frame indices recovered
    vals = torch.linspace(0.0, 1.0, n_orig).view(n_orig, 1, 1, 1).expand(n_orig, 8, 8, 3).clone()

    # 1. Anime 12fps on-twos (step_stride=2, hold_factor=4, cel_offset=2)
    dil_a, orig_a = prep.execute(images=vals, step_stride=2, hold_factor=4).result
    assert orig_a == n_orig
    assert (dil_a.shape[0] - 5) % 17 == 0, f"Anime dilated len {dil_a.shape[0]} is not 17k+5"
    if n_orig == 73:
        assert dil_a.shape[0] == 158
    out_a = rec.execute(images=dil_a, orig_frame_count=orig_a, step_stride=2, hold_factor=4, cel_offset=2).result[0]
    assert out_a.shape == vals.shape
    # Adjacent 24fps pairs must hold the same 12fps cel
    for i in range(0, n_orig - 1, 2):
        assert torch.allclose(out_a[i], out_a[i + 1])

    # 2. Live-Action FULL 24fps (step_stride=1, hold_factor=2, cel_offset=0)
    dil_l, orig_l = prep.execute(images=vals, step_stride=1, hold_factor=2).result
    assert orig_l == n_orig
    assert (dil_l.shape[0] - 5) % 17 == 0, f"Live dilated len {dil_l.shape[0]} is not 17k+5"
    if n_orig == 73:
        assert dil_l.shape[0] == 158
    out_l = rec.execute(images=dil_l, orig_frame_count=orig_l, step_stride=1, hold_factor=2, cel_offset=0).result[0]
    assert out_l.shape == vals.shape
    # Every single unique frame 0..n_orig-1 must survive intact!
    assert torch.allclose(out_l, vals)


def test_antibrick_crushes_vit16_seams_while_preserving_ink_edges():
    pkg = _load_mainodes()
    ab = pkg.NODE_CLASS_MAPPINGS["H3AntiBrickVAEDecode"]

    # Build smooth 64x64 gradient + alternating ViT-16 disjoint tile offset (+/-0.015)
    H, W = 64, 64
    yy = torch.linspace(0.2, 0.5, H).view(1, H, 1, 1).expand(2, H, W, 3).clone()
    xx = torch.linspace(0.0, 0.15, W).view(1, 1, W, 1).expand(2, H, W, 3)
    img = yy + xx
    for ty in range(0, H, 16):
        for tx in range(0, W, 16):
            sign = 1.0 if ((ty // 16) + (tx // 16)) % 2 == 0 else -1.0
            img[:, ty:ty + 16, tx:tx + 16, :] += sign * 0.014
    # Add a crisp high-contrast ink line strictly inside a tile (x=23..24) and across a seam (y=31..32)
    img[:, :, 23, :] = 0.02
    img[:, :, 24, :] = 0.92
    img.clamp_(0.0, 1.0)

    # Measure seam ratio on the smooth region (excluding the artificial ink column x=22..25)
    s16_before = _measure_seam_ratio_16(img[:, :, 32:, :])
    out = ab.execute(images=img, patch_size=16, ramp_radius=6, edge_tau=0.055, seam_smooth=0.25, passes=2).result[0]
    s16_after = _measure_seam_ratio_16(out[:, :, 32:, :])

    assert out.shape == img.shape
    assert out.dtype == img.dtype
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert s16_before > 1.8
    assert s16_after < 1.15, f"Expected AntiBrick to crush s16 -> ~1.0, got {s16_after:.3f}"

    # Verify crisp ink edge contrast (x=23 vs x=24) stayed >98% intact
    ink_before = float((img[:, :, 24, :] - img[:, :, 23, :]).abs().mean())
    ink_after = float((out[:, :, 24, :] - out[:, :, 23, :]).abs().mean())
    assert ink_after / ink_before > 0.98


@pytest.mark.parametrize("mode", ["burst_4f_cels", "surgical_3d_motion_jerk"])
@pytest.mark.parametrize("stride,hold", [(2, 4), (1, 2)])
def test_auto_burst_inpaint_mask_strictly_binary_and_strip_clean(mode: str, stride: int, hold: int):
    import comfy.nested_tensor

    pkg = _load_mainodes()
    n_mask = pkg.NODE_CLASS_MAPPINGS["H3AutoBurstInpaintMask"]
    n_strip = pkg.NODE_CLASS_MAPPINGS["H3StripNoiseMask"]

    # Synthetic 73-frame clip with a sharp fast-motion burst around frames 28..36
    imgs = torch.zeros((73, 64, 64, 3), dtype=torch.float32)
    for f in range(26, 38):
        x0 = min(48, 8 + (f - 26) * 4)
        imgs[f, 20:44, x0:x0 + 12, :] = 1.0

    # 158f -> 47 temporal video tokens (1 + 9*5 + 1 = 47)
    vid_lat = torch.zeros((1, 24, 47, 4, 4), dtype=torch.float32)
    aud_lat = torch.zeros((1, 32, 2, 160), dtype=torch.float32)
    v2v = {"samples": comfy.nested_tensor.NestedTensor((vid_lat, aud_lat))}

    masked, preview = n_mask.execute(
        step1_images=imgs,
        v2v_latent=v2v,
        mode=mode,
        step_stride=stride,
        hold_factor=hold,
        burst_cel_frac=0.22,
        spatial_quantile=0.90,
        dilation_cells=1,
    ).result

    assert "noise_mask" in masked
    assert getattr(masked["noise_mask"], "is_nested", False)
    vm, am = masked["noise_mask"].unbind()
    assert vm.shape == (1, 1, 47, 4, 4)
    assert am.shape == aud_lat.shape

    # STRICTLY BINARY 0/1 CONTRACT (no fractional DifferentialDiffusion values!)
    uniq = set(vm.unique().tolist())
    assert uniq.issubset({0.0, 1.0}), f"Non-binary mask values found: {uniq}"
    assert float(vm.sum()) > 0.0, "Mask should flag at least one high-jerk region"

    # In burst_4f_cels mode, 1f singleton anchors (k % 5 == 0) MUST stay pinned at 0.0
    if mode == "burst_4f_cels":
        for k in range(0, 47, 5):
            assert float(vm[:, :, k].sum()) == 0.0, f"Singleton anchor token k={k} must remain unmasked!"

    # Preview tensor sanity
    assert preview.ndim == 4 and preview.shape[-1] == 3
    assert float(preview.min()) >= 0.0 and float(preview.max()) <= 1.0

    # H3StripNoiseMask removes noise_mask without mutating original dict
    stripped = n_strip.execute(latent=masked).result[0]
    assert "noise_mask" not in stripped
    assert "noise_mask" in masked
    assert stripped["samples"] is masked["samples"]


def test_minijerk_guide_module_norm_cap_and_v2_file():
    pkg = _load_mainodes()
    mod = sys.modules[pkg.NODE_CLASS_MAPPINGS["H3MiniJerkGuide"].__module__]
    g = mod.MiniJerkGuideModule(hidden_dim=64, bottleneck=16, has_s_conv2=True)
    h = torch.randn(5 * 4 * 4, 64)
    m_tok = torch.ones(5, 4, 4, 1)
    dh = g(h, T=5, H=4, W=4, m_tok=m_tok, sigma_val=0.8, max_rel_norm=0.25)
    assert dh.shape == h.shape
    rel = (dh.norm(dim=-1) / h.norm(dim=-1).clamp(min=1.0)).max().item()
    assert rel <= 0.251

    # If the real v2 guide weights exist on this workstation, verify clean loading
    v2 = COMFY_ROOT / "models" / "loras" / "dials" / "jerk_guides" / "h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors"
    if v2.is_file():
        bundle = mod._load_guide_bundle(v2)
        assert set(bundle.keys()) == {30, 38, 44}


@pytest.mark.parametrize(
    "stem",
    [
        "motion_pipeline_exp83_fast_lcm_antibrick",
        "motion_pipeline_exp84_minijerk_lcm_58s",
        "motion_pipeline_exp84_auto_burst_infill_90s",
    ],
)
def test_exp83_84_workflows_schema_and_ui_api_integrity(stem: str):
    import nodes as core_nodes
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_custom_sampler as n_cs
    import comfy_extras.nodes_minimax_h3 as n_h3

    pkg = _load_mainodes()
    registry = dict(core_nodes.NODE_CLASS_MAPPINGS)
    for extra_mod in (n_aud, n_cs, n_h3):
        for nm in dir(extra_mod):
            obj = getattr(extra_mod, nm)
            if isinstance(obj, type) and (hasattr(obj, "INPUT_TYPES") or hasattr(obj, "GET_SCHEMA")):
                nid = obj.GET_SCHEMA().node_id if hasattr(obj, "GET_SCHEMA") else nm
                registry[nid] = obj
    registry.update(pkg.NODE_CLASS_MAPPINGS)

    ui_path = EXAMPLES_DIR / f"{stem}.json"
    api_path = EXAMPLES_DIR / f"{stem}_api.json"
    assert ui_path.is_file(), f"Missing UI workflow: {ui_path}"
    assert api_path.is_file(), f"Missing API workflow: {api_path}"

    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    api = json.loads(api_path.read_text(encoding="utf-8"))

    # 1. API graph checks: every node exists, required inputs present, links valid
    found_mai_out = False
    for nid, node in api.items():
        ct = node["class_type"]
        assert ct in registry, f"{stem}_api: unknown class_type '{ct}'"
        cls = registry[ct]
        it = cls.INPUT_TYPES()
        req = it.get("required") or {}
        opt = it.get("optional") or {}
        valid_keys = set(req) | set(opt)
        ins = node["inputs"]
        for k in ins:
            assert k in valid_keys, f"{stem}_api node {nid} ({ct}): unknown input '{k}'"
        for k in req:
            assert k in ins, f"{stem}_api node {nid} ({ct}): missing required input '{k}'"
        for k, v in ins.items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in api, f"{stem}_api node {nid}.{k}: dangling link to node {v[0]}"
        if ct == "MAIVideoOut":
            found_mai_out = True
            assert ins.get("crf") == 12, f"{stem}_api MAIVideoOut must enforce crf=12 to avoid x264 dark-sky bricks!"
            assert isinstance(ins.get("audio"), list), f"{stem}_api MAIVideoOut must wire untouched Step-1 audio!"
    assert found_mai_out, f"{stem}_api must export via MAIVideoOut"

    # 2. UI graph checks: node count matches API + Note, all links valid, widgets_values count exact
    ui_exec_nodes = [n for n in ui["nodes"] if n["type"] != "Note"]
    assert len(ui_exec_nodes) == len(api)
    by_id = {n["id"]: n for n in ui_exec_nodes}
    for link in ui["links"]:
        _lid, s_id, s_slot, t_id, t_slot, ltype = link
        assert s_id in by_id and t_id in by_id
        assert by_id[s_id]["outputs"][s_slot]["type"] == ltype
        assert by_id[t_id]["inputs"][t_slot]["type"] == ltype

    socket_types = {
        "MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "MASK",
        "AUDIO", "NOISE", "GUIDER", "SAMPLER", "SIGMAS", "VIDEO",
    }
    for n in ui_exec_nodes:
        cls = registry[n["type"]]
        it = cls.INPUT_TYPES()
        ordered = list((it.get("required") or {}).items()) + list((it.get("optional") or {}).items())
        expected_wv = 0
        for _wname, spec_v in ordered:
            t = spec_v[0]
            meta = spec_v[1] if len(spec_v) > 1 and isinstance(spec_v[1], dict) else {}
            if isinstance(t, str) and (t in socket_types or meta.get("forceInput")):
                continue
            expected_wv += 1
            if meta.get("control_after_generate"):
                expected_wv += 1
        assert len(n["widgets_values"]) == expected_wv, (
            f"{stem}.json node {n['id']} ({n['type']}): widgets_values len {len(n['widgets_values'])} != {expected_wv}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main(["--rootdir", str(PACK_ROOT / "tests"), "--import-mode=importlib", "-v", __file__]))
