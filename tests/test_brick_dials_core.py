# SPDX-License-Identifier: GPL-3.0-or-later
"""P1 Pure-Python/NumPy Core Acceptance Tests (C01–C08 + C10 GuardedSpark + Hygiene).

CPU-only, zero CUDA, zero torch dependency in `brick_dials/`, pytest -W error clean.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import brick_dials as bd
import h3_surgical_retake_math as srm


# =============================================================================
# 0. Module Hygiene: Zero-Torch Subprocess Import & <= 500 LOC Cap
# =============================================================================

def test_hygiene_zero_torch_import_and_loc_cap():
    repo_root = Path(__file__).resolve().parent.parent
    pkg_dir = repo_root / "brick_dials"
    expected_modules = (
        "__init__.py",
        "schema.py",
        "clock.py",
        "mass.py",
        "coupling.py",
        "mask_geometry.py",
    )
    for fname in expected_modules:
        fpath = pkg_dir / fname
        assert fpath.is_file(), f"Missing P1 module: {fpath}"
        n_lines = len(fpath.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 500, f"{fname} has {n_lines} LOC (> 500 LOC cap)"

    # Fresh subprocess import check: neither torch nor comfy may be imported
    code = (
        "import sys; "
        "import brick_dials, brick_dials.schema, brick_dials.clock, "
        "brick_dials.mass, brick_dials.coupling, brick_dials.mask_geometry; "
        "bad = [m for m in ('torch', 'comfy', 'comfy_kitchen') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports loaded: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess zero-torch check failed:\n{proc.stderr}"


# =============================================================================
# C01 · Schema, Canonicalization, Solo/Mute, Duplicate Keys/IDs & Validation
# =============================================================================

def _make_row_dict(
    rid: str = "r1",
    *,
    on: bool = True,
    solo: bool = False,
    source: dict | None = None,
    strength: float = 0.5,
    eq: list[float] | None = None,
    receive: list[str] | None = None,
    mask: dict | None = None,
    curve: dict | None = None,
) -> dict:
    return {
        "id": rid,
        "on": on,
        "solo": solo,
        "source": source if source is not None else {"kind": "text", "text": f"concept {rid}"},
        "strength": strength,
        "eq": eq if eq is not None else [1.0, 1.0, 1.0],
        "receive": receive if receive is not None else ["video"],
        "mask": mask if mask is not None else {"kind": "all", "target": [], "contrast": [], "invert": False},
        "curve": curve if curve is not None else {"kind": "linear", "points": [[0.0, 1.0], [1.0, 1.0]]},
    }


def test_c01_schema_defaults_multi_rows_solo_reorder_and_errors():
    # Defaults: empty rack and neutral coupler
    en, rows = bd.parse_rack_json('{"v":1,"enabled":true,"rows":[]}')
    stack = bd.canonicalize_stack(en, rows)
    assert stack.is_globally_neutral is True
    assert stack.active_rows == ()

    # 1, 3, and 5 rows with reverse authoring order -> canonicalized ID order
    for count in (1, 3, 5):
        raw_rows = [_make_row_dict(f"r{count - i}", strength=0.4) for i in range(count)]
        en, parsed = bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": raw_rows}))
        st = bd.canonicalize_stack(en, parsed)
        assert [r.id for r in st.authored_rows] == [f"r{count - i}" for i in range(count)]
        assert [r.id for r in st.active_rows] == [f"r{i + 1}" for i in range(count)]
        # Round-trip canonical JSON preserves authored order losslessly
        en2, parsed2 = bd.parse_rack_json(st.to_canonical_rack_json())
        assert en2 is True and parsed2 == parsed

    # 6 active rows rejected (v1 cap = 5)
    raw6 = [_make_row_dict(f"r{i + 1}", strength=0.2) for i in range(6)]
    en6, parsed6 = bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": raw6}))
    with pytest.raises(ValueError, match="at most 5"):
        bd.canonicalize_stack(en6, parsed6)

    # Wired brick socket: inactive disconnected is OK; active disconnected fails
    wired_rows = [
        _make_row_dict("b_off", on=False, source={"kind": "brick", "socket": "brick_2"}, strength=0.5),
        _make_row_dict("b_on", on=True, source={"kind": "brick", "socket": "brick_1"}, strength=0.5),
    ]
    en_w, parsed_w = bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": wired_rows}))
    st_ok = bd.canonicalize_stack(en_w, parsed_w, connected_sockets=frozenset({"brick_1"}))
    assert [r.id for r in st_ok.active_rows] == ["b_on"]
    with pytest.raises(ValueError, match="brick_1"):
        bd.canonicalize_stack(en_w, parsed_w, connected_sockets=frozenset())

    # Solo on a zero-strength row suppresses all other rows -> globally neutral audition!
    solo_rows = [
        _make_row_dict("r_active", strength=0.8, solo=False),
        _make_row_dict("r_solo_zero", strength=0.0, solo=True),
    ]
    en_s, parsed_s = bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": solo_rows}))
    st_solo = bd.canonicalize_stack(en_s, parsed_s)
    assert st_solo.is_globally_neutral is True
    assert st_solo.active_rows == ()

    # Duplicate JSON keys, duplicate IDs, non-finite numbers, unknown version, strength > 1.0
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        bd.parse_rack_json('{"v":1,"v":1,"enabled":true,"rows":[]}')
    with pytest.raises(ValueError, match="Non-finite"):
        bd.parse_rack_json('{"v":1,"enabled":true,"rows":[{"id":"r1","on":true,"solo":false,"source":{"kind":"text","text":"a"},"strength":NaN,"eq":[1,1,1],"receive":["video"],"mask":{"kind":"all","target":[],"contrast":[],"invert":false},"curve":{"kind":"linear","points":[[0,1],[1,1]]}}]}')
    with pytest.raises(ValueError, match="unsupported version"):
        bd.parse_rack_json('{"v":2,"enabled":true,"rows":[]}')
    with pytest.raises(ValueError, match="out of"):
        bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": [_make_row_dict("r1", strength=1.2)]}))
    with pytest.raises(ValueError, match="duplicate row id"):
        bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": [_make_row_dict("r1"), _make_row_dict("r1")]}))
    # Spatial phrase mask on audio receiver is forbidden
    with pytest.raises(ValueError, match="spatial phrase mask requires receive"):
        bd.parse_rack_json(json.dumps({
            "v": 1, "enabled": True,
            "rows": [_make_row_dict(
                "r1", receive=["video", "audio_l"],
                mask={"kind": "phrase", "target": ["woman"], "contrast": [], "invert": False},
            )],
        }))
    # Duplicate source on overlapping receiver/block domain rejected; disjoint blocks allowed
    dup_overlap = [_make_row_dict("a", source={"kind": "text", "text": "fog"}, eq=[1, 0, 0]),
                   _make_row_dict("b", source={"kind": "text", "text": "fog"}, eq=[1, 0, 0])]
    en_d, parsed_d = bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": dup_overlap}))
    with pytest.raises(ValueError, match="duplicate source"):
        bd.canonicalize_stack(en_d, parsed_d)

    dup_disjoint = [_make_row_dict("a", source={"kind": "text", "text": "fog"}, eq=[1, 0, 0]),
                    _make_row_dict("b", source={"kind": "text", "text": "fog"}, eq=[0, 0, 1])]
    en_dj, parsed_dj = bd.parse_rack_json(json.dumps({"v": 1, "enabled": True, "rows": dup_disjoint}))
    st_dj = bd.canonicalize_stack(en_dj, parsed_dj)
    assert len(st_dj.active_rows) == 2


# =============================================================================
# C02 · Structural Neutral Bypass & Identity Preservation
# =============================================================================

def test_c02_neutral_bypass_and_exact_identity():
    # Master switch off bypasses BOTH rows and active couplers
    c_active = bd.CouplerSpec(id="beat1", on=True, kind="beat", gain=1.5, blocks=(15, 29), channels=("audio_l",))
    r_active = bd.DialSpec(id="r1", on=True, source=bd.SourceSpec("text", "warm light"), strength=0.7)
    st_off = bd.canonicalize_stack(False, [r_active], couplers_enabled=True, couplers=[c_active])
    assert st_off.is_globally_neutral is True
    assert st_off.active_rows == () and st_off.active_couplers == ()

    # All-zero EQ, zero strength, globally-zero curve, gain == 1.0 -> globally neutral
    r_zero_eq = bd.DialSpec(id="r_eq", source=bd.SourceSpec("text", "x"), strength=0.5, eq=bd.BandEQ(0, 0, 0))
    r_zero_curve = bd.DialSpec(
        id="r_cv", source=bd.SourceSpec("text", "y"), strength=0.5,
        curve=bd.TemporalCurve("linear", ((0.0, 0.0), (1.0, 0.0))),
    )
    c_neutral = bd.CouplerSpec(id="b1", on=True, kind="beat", gain=1.0, blocks=(15, 29), channels=("audio_l",))
    st_n = bd.canonicalize_stack(True, [r_zero_eq, r_zero_curve], couplers=[c_neutral])
    assert st_n.is_globally_neutral is True

    # Bit-exact identity at s == 0 in mix_lse_stems (returns exact base_out object!)
    rng = np.random.default_rng(42)
    base_out = rng.standard_normal((8, 16))
    base_lse = rng.standard_normal((8,))
    stem_out = rng.standard_normal((8, 16))
    stem_lse = rng.standard_normal((8,))
    res = bd.mix_lse_stems(base_out, base_lse, [stem_out], [stem_lse], [0.0])
    assert res["bypassed"] is True
    assert res["output"] is base_out
    assert float(np.max(np.abs(res["output"] - base_out))) == 0.0

    # Active partial plan: globally inactive zero row leaves ZERO keys in active partition
    res_partial = bd.mix_lse_stems(
        base_out, base_lse,
        [stem_out, rng.standard_normal((8, 16))],
        [stem_lse, np.full((8,), 50.0)],  # huge LSE on globally inactive row must NOT affect p_natural!
        [0.5, 0.0],
        active_stem_mask=[True, False],
    )
    res_single = bd.mix_lse_stems(base_out, base_lse, [stem_out], [stem_lse], [0.5])
    assert np.array_equal(res_partial["p_natural"], res_single["p_natural"])
    assert np.array_equal(res_partial["output"], res_single["output"])


# =============================================================================
# C03 · Exact LSE Partition, Indicator Cross-Check & Numerical Extremes
# =============================================================================

def test_c03_lse_partition_conservation_and_extremes():
    rng = np.random.default_rng(123)
    for n_stems in (1, 3, 5):
        q_len, d_dim = 12, 8
        k_counts = [20] + [3 + 2 * i for i in range(n_stems)]
        scores_list = [rng.standard_normal((q_len, k)) for k in k_counts]
        vals_list = [rng.standard_normal((k, d_dim)) for k in k_counts]

        # Test with extreme +-1000 score offsets
        for offset in (0.0, 1000.0, -1000.0):
            shifted_scores = [s + offset for s in scores_list]
            lse_list, out_list = [], []
            for s, v in zip(shifted_scores, vals_list):
                lg, og = bd.compute_group_lse_and_output(s, v)
                lse_list.append(lg)
                out_list.append(og)

            # Independent union softmax reference
            union_sc = np.concatenate(shifted_scores, axis=-1)
            union_v = np.concatenate(vals_list, axis=-2)
            _, union_out = bd.compute_group_lse_and_output(union_sc, union_v)

            # Dense indicator-V shares must match compute_natural_shares to < 1e-12
            slices = []
            cur = 0
            for k in k_counts:
                slices.append((cur, cur + k))
                cur += k
            p_lse = bd.compute_natural_shares(lse_list)
            p_ind = bd.dense_indicator_shares(union_sc, slices)
            assert np.max(np.abs(p_lse - p_ind)) < 1e-12
            assert np.all(p_lse >= 0.0)
            assert np.max(np.abs(np.sum(p_lse, axis=0) - 1.0)) < 1e-12

            # Full gate (s_i = 1.0) recovers exact union softmax to < 1e-11
            res_full = bd.mix_lse_stems(
                out_list[0], lse_list[0], out_list[1:], lse_list[1:], [1.0] * n_stems
            )
            assert res_full["max_conservation_err"] < 1e-12
            assert np.max(np.abs(res_full["output"] - union_out)) < 1e-11

            # Permutation invariance of stems
            perm = list(reversed(range(n_stems)))
            gates = [0.15 * (i + 1) for i in range(n_stems)]
            res_a = bd.mix_lse_stems(out_list[0], lse_list[0], out_list[1:], lse_list[1:], gates)
            res_b = bd.mix_lse_stems(
                out_list[0], lse_list[0],
                [out_list[1 + p] for p in perm],
                [lse_list[1 + p] for p in perm],
                [gates[p] for p in perm],
            )
            assert np.max(np.abs(res_a["output"] - res_b["output"])) < 1e-12

    # Missing base / NaN / all-masked errors fail closed
    with pytest.raises(ValueError, match="missing base"):
        bd.compute_natural_shares([np.array([-np.inf]), np.array([0.0])])
    with pytest.raises(ValueError, match="All-masked"):
        bd.compute_group_lse_and_output(
            np.zeros((2, 4)), np.zeros((4, 3)), valid_mask=np.zeros((2, 4), dtype=bool)
        )
    bad_sc = np.zeros((2, 4))
    bad_sc[0, 1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        bd.compute_group_lse_and_output(bad_sc, np.zeros((4, 3)))


# =============================================================================
# C04 · Exact Algebraic Endpoints, Soft-Mask Continuity & Retake Composition
# =============================================================================

def test_c04_algebraic_endpoints_multiplier_counterexample_and_retake():
    # Spec §3.3 exact example: (base, A, B) = (0.20, 0.50, 0.30), gates = (0.40, 0.50) -> (0.65, 0.20, 0.15)
    l_base = np.array([math.log(0.20)])
    l_a = np.array([math.log(0.50)])
    l_b = np.array([math.log(0.30)])
    o_base = np.array([[1.0, 0.0, 0.0]])
    o_a = np.array([[0.0, 1.0, 0.0]])
    o_b = np.array([[0.0, 0.0, 1.0]])

    res = bd.mix_lse_stems(o_base, l_base, [o_a, o_b], [l_a, l_b], [0.40, 0.50])
    assert res["w_base"][0] == pytest.approx(0.65, abs=1e-12)
    assert res["w_stems"][0, 0] == pytest.approx(0.20, abs=1e-12)
    assert res["w_stems"][1, 0] == pytest.approx(0.15, abs=1e-12)
    assert res["output"][0] == pytest.approx([0.65, 0.20, 0.15], abs=1e-12)

    # Multiplier counterexample: p=0.9, s=0.1 -> linear share MUST be 0.09, NOT 0.4737!
    res_m = bd.mix_lse_stems(
        np.array([[0.0]]), np.array([math.log(0.10)]),
        [np.array([[1.0]])], [np.array([math.log(0.90)])],
        [0.10],
    )
    assert res_m["w_stems"][0, 0] == pytest.approx(0.09, abs=1e-12)
    assert res_m["w_base"][0] == pytest.approx(0.91, abs=1e-12)

    # Soft-mask edge continuity: locally s_A = 0 keeps fixed block union p_B unchanged!
    res_soft = bd.mix_lse_stems(
        np.repeat(o_base, 3, axis=0),
        np.repeat(l_base, 3, axis=0),
        [np.repeat(o_a, 3, axis=0), np.repeat(o_b, 3, axis=0)],
        [np.repeat(l_a, 3, axis=0), np.repeat(l_b, 3, axis=0)],
        [np.array([0.0, 1e-6, 0.5]), np.array([0.5, 0.5, 0.5])],
    )
    assert res_soft["w_stems"][1, 0] == pytest.approx(0.15, abs=1e-12)
    assert res_soft["w_stems"][1, 1] == pytest.approx(0.15, abs=1e-12)
    assert abs(res_soft["w_base"][0] - res_soft["w_base"][1]) < 1e-5

    # Retake composition: O_final = O_U + R(q)*(O_mix - O_U), no double multiplication by R!
    o_u = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    o_mix = np.array([[14.0, 24.0], [34.0, 44.0], [54.0, 64.0]])
    r_gate = np.array([0.0, 0.5, 1.0])
    o_final = bd.compose_retake_output(o_u, o_mix, r_gate)
    assert np.array_equal(o_final[0], o_u[0])  # exact locked opening passthrough
    assert o_final[1] == pytest.approx([32.0, 42.0], abs=1e-12)
    assert o_final[2] == pytest.approx(o_mix[2], abs=1e-12)


# =============================================================================
# C05 · Receiver Clock, 3-Band EQ Breakpoints, Curves & Stereo Validation
# =============================================================================

def test_c05_receiver_clock_eq_breakpoints_curves_and_stereo():
    eq = bd.BandEQ(0.2, 0.6, 0.9)
    assert bd.resolve_band_eq_gain(eq, 0) == 0.2
    assert bd.resolve_band_eq_gain(eq, 14) == 0.2
    assert bd.resolve_band_eq_gain(eq, 15) == 0.6
    assert bd.resolve_band_eq_gain(eq, 29) == 0.6
    assert bd.resolve_band_eq_gain(eq, 30) == 0.9
    assert bd.resolve_band_eq_gain(eq, 49) == 0.9
    with pytest.raises(ValueError, match="Unsupported block count"):
        bd.resolve_band_eq_gain(eq, 0, num_blocks=40)

    # Exact H3 frame/latent pairs: still=1, 73->22, 107->32, 124->37, 141->42; reject 121!
    for f, lat in ((1, 1), (73, 22), (107, 32), (124, 37), (141, 42)):
        assert bd.frames_to_latent_t(f) == lat
        assert bd.latent_t_to_frames(lat) == f
        if f > 1:
            assert bd.is_standard_h3_causal_clip(f, lat) is True
    with pytest.raises(ValueError, match="Non-standard H3 frame count 121"):
        bd.frames_to_latent_t(121)

    # Stereo audio layout rejects odd / mono
    half, l_rng, r_rng = bd.validate_stereo_audio_layout(470)
    assert half == 235 and l_rng == (0, 235) and r_rng == (235, 470)
    with pytest.raises(ValueError, match="even row count"):
        bd.validate_stereo_audio_layout(235)
    with pytest.raises(ValueError, match="Unknown time base"):
        bd.clip_duration_seconds(0, 0)

    # Linear + monotonic Bezier curve endpoints, knots, flat spans, and retimed rejection
    lin = bd.TemporalCurve("linear", ((0.0, 0.0), (0.5, 1.0), (1.0, 0.5)))
    vals = bd.eval_temporal_curve(lin, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert vals == pytest.approx([0.0, 0.5, 1.0, 0.75, 0.5], abs=1e-12)

    bez = bd.TemporalCurve("bezier", ((0.0, 0.0), (1.0, 1.0)), ((0.25, 0.0, 0.75, 1.0),))
    bvals = bd.eval_temporal_curve(bez, np.array([0.0, 0.5, 1.0]))
    assert bvals == pytest.approx([0.0, 0.5, 1.0], abs=1e-12)

    # Crossed Bezier handles rejected
    with pytest.raises(ValueError, match="crossed"):
        bd.TemporalCurve("bezier", ((0.0, 0.0), (1.0, 1.0)), ((0.7, 0.5, 0.3, 0.5),))

    # Retimed without hold map blocks non-constant curve
    with pytest.raises(ValueError, match="retimed"):
        bd.eval_video_latent_curve(lin, 22, is_retimed=True)
    # Still uses u=0.0
    assert bd.eval_video_latent_curve(lin, 1) == pytest.approx([0.0], abs=1e-12)


# =============================================================================
# C06 · Phrase Map, Fred Bliss 797379b9 Head Atlas & Inversion Guard
# =============================================================================

def test_c06_phrase_map_head_atlas_and_inversion_guard():
    # Head atlas constants match Fred Bliss 797379b9
    assert bd.VIDEO_MOVER_HEAD == (45, 43)
    assert bd.VIDEO_CONTRAST_HEADS == ((46, 13), (48, 3), (48, 29), (47, 17))
    assert bd.STILL_SEMANTIC_BLOCKS == (35, 40)

    vid_atlas = bd.select_head_atlas(is_still=False, has_contrast=True)
    assert vid_atlas["preset"] == "movers_b45_h43"
    assert vid_atlas["stage1_heads"] == ((45, 43),)
    assert vid_atlas["contrast_heads"] == bd.VIDEO_CONTRAST_HEADS

    still_atlas = bd.select_head_atlas(is_still=True, has_contrast=False)
    assert still_atlas["preset"] == "shipped_b35_b40"
    with pytest.raises(ValueError, match="forbidden on t=1 stills"):
        bd.select_head_atlas(is_still=True, requested_preset="movers_b45_h43")

    # Unicode chips, repeated phrase, shared-token contrast stripping, missing target
    pieces = ["<ref>", "Ġcafé", "Ġwoman", "Ġin", "Ġred", "Ġcoat", "Ġand", "Ġman", "Ġin", "Ġyellow", "Ġcoat", "Ġcafé"]
    resolved = bd.resolve_phrase_tokens(
        ["café", "red", "coat"], pieces,
        contrast_chips=["yellow", "coat"],
        excluded_indices=frozenset({0}),
    )
    assert resolved["shared_stripped"] == [5, 10]
    assert resolved["target_indices"] == [1, 4, 11]
    assert resolved["contrast_indices"] == [9]

    with pytest.raises(ValueError, match="Unresolved target"):
        bd.resolve_phrase_tokens(["dragon"], pieces)
    with pytest.raises(ValueError, match="completely overlap"):
        bd.resolve_phrase_tokens(["coat"], pieces, contrast_chips=["coat"])

    # Contrastive 4D mask: zero outside Stage-1 support, valid inversion, empty-invert refusal
    mover = np.zeros((4, 10, 10), dtype=np.float32)
    mover[:, 2:5, 2:5] = 5.0  # subject A
    mover[:, 6:9, 6:9] = 5.0  # bystander B
    diff = np.zeros((4, 10, 10), dtype=np.float32)
    diff[:, 2:5, 2:5] = 6.0   # A - B positive on A
    diff[:, 6:9, 6:9] = -6.0  # A - B negative on B

    mask_a, stats_a = bd.synthesize_contrastive_mask_np(mover, [diff, diff, diff, diff])
    assert mask_a[:, 3, 3].mean() > 0.8
    assert mask_a[:, 7, 7].max() == 0.0  # bystander cleanly suppressed
    assert mask_a[:, 0, 0].max() == 0.0  # background exact zero outside Stage-1 support
    assert stats_a["inverted"] is False

    mask_bg, stats_bg = bd.synthesize_contrastive_mask_np(mover, [diff], invert=True)
    assert np.allclose(mask_bg, 1.0 - mask_a, atol=1e-6)
    assert stats_bg["inverted"] is True

    # Zero-variance / empty map MUST refuse inversion (never become full-frame edit!)
    zero_map = np.zeros((2, 8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="Refusing to invert empty"):
        bd.synthesize_attention_mask_np(zero_map, invert=True)


# =============================================================================
# C07 · Relationship Couplers: Direct vs Tiled, A=0 NaN-Free & Before L_0
# =============================================================================

def test_c07_coupling_reference_vs_tiled_zero_exclusion_and_l0_order():
    rng = np.random.default_rng(77)
    q_len, k_len, d_dim = 24, 30, 8
    base_sc = rng.standard_normal((q_len, k_len))
    vals = rng.standard_normal((k_len, d_dim))

    # Neutral gain == 1.0 preserves input by exact identity
    sc_id, vm_id = bd.apply_coupling_to_scores(base_sc, [("b1", 1.0, np.ones((q_len, k_len)))])
    assert sc_id is base_sc and vm_id is None

    # Beat + Bidirectional Pair (bounded union) + Temporal Viscosity
    f_beat = bd.compute_beat_eligibility(
        q_len, k_len,
        video_query_mask=(np.arange(q_len) >= 4),
        selected_audio_key_mask=(np.arange(k_len) < 4),
    )
    ma = np.clip(rng.random(q_len), 0.0, 1.0)
    mb = np.clip(rng.random(k_len), 0.0, 1.0)
    ma_k = np.clip(rng.random(k_len), 0.0, 1.0)
    mb_q = np.clip(rng.random(q_len), 0.0, 1.0)
    f_pair = bd.compute_pair_eligibility(ma, mb, direction="both", mask_b_q=mb_q, mask_a_k=ma_k)
    assert np.all(f_pair >= 0.0) and np.all(f_pair <= 1.0)

    t_q = np.arange(q_len, dtype=np.float64) * 2.0
    t_k = np.arange(k_len, dtype=np.float64) * 2.0
    assert bd.check_viscosity_support(t_q, radius_frames=1) is False
    assert bd.check_viscosity_support(t_q, radius_frames=4) is True
    f_visc = bd.compute_viscosity_eligibility(t_q, t_k, radius_frames=5)
    assert np.all(np.diag(f_visc[:, :q_len]) == 0.0)  # same-time keys strictly 0

    rules_abc = [("z_visc", 1.8, f_visc), ("a_beat", 0.0, f_beat), ("m_pair", 0.4, f_pair)]
    rules_perm = [rules_abc[1], rules_abc[2], rules_abc[0]]

    # Exact log-domain A=0 exclusion without NaN + direct vs tiled equality + permutation invariance
    o_ref, l_ref = bd.coupled_attention_reference(base_sc, vals, rules_abc)
    o_ref_p, l_ref_p = bd.coupled_attention_reference(base_sc, vals, rules_perm)
    o_tile, l_tile = bd.coupled_attention_tiled(base_sc, vals, rules_abc, q_tile=7, k_tile=9)

    assert np.all(np.isfinite(o_ref)) and np.all(np.isfinite(l_ref))
    assert np.max(np.abs(o_ref - o_ref_p)) < 1e-13
    assert np.max(np.abs(l_ref - l_ref_p)) < 1e-13
    assert np.max(np.abs(o_ref - o_tile)) < 1e-12
    assert np.max(np.abs(l_ref - l_tile)) < 1e-12

    # Coupled L_0 feeds directly into stem partitioning
    stem_lse, stem_out = bd.compute_group_lse_and_output(rng.standard_normal((q_len, 6)), rng.standard_normal((6, d_dim)))
    mixed = bd.mix_lse_stems(o_ref, l_ref, [stem_out], [stem_lse], [0.5])
    assert mixed["max_conservation_err"] < 1e-12

    # All-excluded query row raises zero-denominator error (never uniform fallback!)
    with pytest.raises(ValueError, match="zero-denominator"):
        bd.apply_coupling_to_scores(base_sc, [("kill_all", 0.0, np.ones((q_len, k_len)))])


# =============================================================================
# C08 · Surgical Retake Causal Boundaries & C10 · Dynamic GuardedSpark Alignment
# =============================================================================

def test_c08_retake_boundaries_and_c10_dynamic_guard_end():
    # C08: Cross-check authoritative h3_surgical_retake_math.py exact boundaries
    b124 = srm.snap_pixel_frame_to_h3_latent_boundary(24, n_frames=124, n_lat=37, snap_to_chunk_boundary=True)
    assert b124["snapped_frame"] == 22
    assert b124["latent_index"] == 7
    assert b124["locked_frames_end"] == 21
    assert b124["is_exact_causal_chunk_boundary"] is True

    b141 = srm.snap_pixel_frame_to_h3_latent_boundary(56, n_frames=141, n_lat=42, snap_to_chunk_boundary=True)
    assert b141["snapped_frame"] == 56
    assert b141["latent_index"] == 17
    assert b141["is_exact_causal_chunk_boundary"] is True

    # Non-standard 121 frames cannot claim exact causal boundary
    b121 = srm.snap_pixel_frame_to_h3_latent_boundary(24, n_frames=121, n_lat=36, snap_to_chunk_boundary=True)
    assert b121["is_exact_causal_chunk_boundary"] is False

    # C10: Dynamic guard_end -> ceil(guard_end / block_size), ZERO hardcoded 64/464
    cases_64 = ((63, 1), (64, 1), (65, 2), (372, 6), (464, 8), (479, 8), (513, 9))
    for ge, exp_n in cases_64:
        n_sink, sb, sq = bd.compute_guard_sink_blocks(ge, block_size=64)
        assert n_sink == exp_n
        assert sb == (0, exp_n) and sq == (0, exp_n)

    # Alternate block sizes work identically without hardcoded 64
    assert bd.compute_guard_sink_blocks(479, block_size=128)[0] == 4
    assert bd.compute_guard_sink_blocks(479, block_size=32)[0] == 15

    # Packed segment guard_end extraction & interleaved-segment rejection
    segs = [("text", 0, 120), ("ref_img", 120, 240), ("audio", 240, 475), ("video", 475, 10000)]
    assert bd.compute_guard_end_from_segments(segs) == 475
    with pytest.raises(ValueError, match="interleaved"):
        bd.compute_guard_end_from_segments([("text", 0, 100), ("video", 100, 500), ("audio", 500, 600)])
