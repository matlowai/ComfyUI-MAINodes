#!/usr/bin/env python3
"""Unit tests for H3Stage2Clock and the three motion.py clock bug fixes.

Synthetic, no GPU, no model weights, no ComfyUI install required.
Covers:
  1. resolve_rys_window presets & bounds
  2. split_two_pass_sigmas on Pika 6-step (0.973, 0.923, 0.80, handoff=0, empty)
  3. RYS middle-block loop math: exact h_save + alpha * (h_loop - h_save),
     no-op when disarmed, idempotent patch install
  4. _Stage2ClockSampler arm & guaranteed disarm (normal + exception)
  5. Bug fix #1: H3TrueClock fine bands -> H3DyRoPE -> H3TrueClock again in one
     session never double-wraps rope_freqs or raises
  6. Bug fix #2: stale _GUIDE_LAYOUTS entry cleared when a same-length layout
     carries no guide condition rows
  7. Bug fix #3: same-length reference video in PackedLayout keeps pure stock
     temporal spans while only the final target video segment gets True Clock
"""
import importlib.util
import json
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
BANDS = 16


class _Rope(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(BANDS, dtype=torch.float32) / BANDS)))


class _AddConstBlock(torch.nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.idx = idx

    def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        return h + float(self.idx + 1)


def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _ref_t_span(blk):
    if blk["kind"] in ("video", "video_audio"):
        return max(float(blk.get("ref_audio_t", 0)), sum(_mm._video_t_spans(blk["latent_t"])))
    return 1.0


class _PackedLayout:
    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        rpf = latent_h * latent_w
        rows = []
        cursor = 0.0
        for i in range(text_len):
            rows.append([float(i), 0.0, 0.0])
        cursor += float(text_len)
        if refs:
            for blk in refs:
                vt = blk["latent_t"]
                sp = _mm._video_t_spans(vt)
                t = cursor
                for s in sp:
                    for r in range(rpf):
                        rows.append([t, 0.1 * r, 0.2 * r])
                    t += s
                cursor += sum(sp)
        if keyframes:
            # Put keyframe cond rows with distinct high h/w flags
            for k_idx in range(keyframes):
                for r in range(rpf):
                    rows.append([cursor + float(k_idx), 0.1 * r, 0.2 * r])
        sp_tgt = _mm._video_t_spans(latent_t)
        t = cursor
        for s in sp_tgt:
            for r in range(rpf):
                rows.append([t, 0.1 * r, 0.2 * r])
            t += s
        self.position_ids = torch.tensor(rows, dtype=torch.float64)
        self.seq_len = len(rows)
        self.img_update = torch.zeros(self.seq_len, dtype=torch.bool)
        self.img_update[-latent_t * rpf:] = True
        self.segments = []
        if text_len:
            self.segments.append((0, text_len, "text"))
        if keyframes:
            ks = self.seq_len - (latent_t + keyframes) * rpf
            self.segments.append((ks, ks + keyframes * rpf, "cond_img"))
        self.segments.append((self.seq_len - latent_t * rpf, self.seq_len, "video"))


class MiniMaxH3Model(torch.nn.Module):
    def __init__(self, n_blocks=50):
        super().__init__()
        self.rope = _Rope()
        self.blocks = torch.nn.ModuleList([_AddConstBlock(i) for i in range(n_blocks)])

    def rope_freqs(self, position_ids, device):
        pos = position_ids.to(torch.float32).to(device)
        inv = self.rope.inv_freq.to(device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        rf = rope_rotation_table(self.rope_freqs(layout.position_ids, h.device), h.dtype)
        for i, blk in enumerate(self.blocks):
            h = blk(h, t_emb, mod_segments, rf, transformer_options=transformer_options)
        return h


def rope_rotation_table(angles, dtype):
    return angles.to(dtype)


_mm = types.ModuleType("comfy.ldm.minimax.model")
_mm.FRAME_PER_TOKEN = FRAME_PER_TOKEN
_mm.FRAME_RESCALE = FRAME_RESCALE
_mm.MiniMaxH3Model = MiniMaxH3Model
_mm._video_t_spans = _video_t_spans
_mm._ref_t_span = _ref_t_span
_mm.PackedLayout = _PackedLayout
_mm.rope_rotation_table = rope_rotation_table
for _n in ("comfy", "comfy.ldm", "comfy.ldm.minimax"):
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["comfy.ldm.minimax.model"] = _mm
sys.modules["comfy.ldm.minimax"].model = _mm

# Load motion + h3_stage2_clock as a proper package so relative imports work cleanly
pkg = types.ModuleType("_test_mainodes_pkg")
pkg.__path__ = [ROOT]
sys.modules["_test_mainodes_pkg"] = pkg

spec_m = importlib.util.spec_from_file_location("_test_mainodes_pkg.motion", os.path.join(ROOT, "motion.py"))
motion = importlib.util.module_from_spec(spec_m)
sys.modules["_test_mainodes_pkg.motion"] = motion
spec_m.loader.exec_module(motion)

spec_s = importlib.util.spec_from_file_location("_test_mainodes_pkg.h3_stage2_clock", os.path.join(ROOT, "h3_stage2_clock.py"))
s2 = importlib.util.module_from_spec(spec_s)
sys.modules["_test_mainodes_pkg.h3_stage2_clock"] = s2
spec_s.loader.exec_module(s2)


def test_rys_presets():
    assert s2.resolve_rys_window("16-32 (balanced, best w/ SelfRefine+)", alpha=0.20) == (16, 32, 0.20)
    assert s2.resolve_rys_window("20-36 (fluid stride, best w/o SelfRefine+)", alpha=0.20) == (20, 36, 0.20)
    assert s2.resolve_rys_window("off", alpha=0.20) == (0, 0, 0.0)
    assert s2.resolve_rys_window("custom", custom_start=18, custom_end=34, alpha=0.15) == (18, 34, 0.15)
    assert s2.resolve_rys_window("16-32 (balanced, best w/ SelfRefine+)", alpha=0.0) == (0, 0, 0.0)


def test_split_two_pass_sigmas():
    pika = torch.tensor([1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0])
    # Enter 0.973 -> 3 Pass-1 steps + 2 Pass-2 steps
    p1, p2 = s2.split_two_pass_sigmas(pika[1:], 0.65)
    assert p1.numel() == 4 and abs(float(p1[-1]) - 0.571429) < 1e-5
    assert p2.numel() == 3 and abs(float(p2[0]) - 0.571429) < 1e-5 and float(p2[-1]) == 0.0
    # Enter 0.923 -> 2 Pass-1 steps + 2 Pass-2 steps
    p1, p2 = s2.split_two_pass_sigmas(pika[2:], 0.65)
    assert p1.numel() == 3 and p2.numel() == 3
    # Enter 0.800 -> 1 Pass-1 step + 2 Pass-2 steps
    p1, p2 = s2.split_two_pass_sigmas(pika[3:], 0.65)
    assert p1.numel() == 2 and p2.numel() == 3
    # handoff=0 -> single pass
    p1, p2 = s2.split_two_pass_sigmas(pika[1:], 0.0)
    assert torch.equal(p1, pika[1:]) and p2.numel() == 1
    # None -> empty tensors
    e1, e2 = s2.split_two_pass_sigmas(None, 0.65)
    assert e1.numel() == 0 and e2.numel() == 0


def test_rys_loop_math_and_disarm():
    s2._install_rys_loop_patch()
    patched_fn = _mm.MiniMaxH3Model._run_blocks
    s2._install_rys_loop_patch()
    assert _mm.MiniMaxH3Model._run_blocks is patched_fn  # idempotent

    model = MiniMaxH3Model(n_blocks=50)
    layout = _PackedLayout(text_len=4, latent_t=12, latent_h=2, latent_w=2, audio_t=0)
    h0 = torch.zeros(layout.seq_len, 8)
    base_sum = sum(range(1, 51))

    # Disarmed -> exact base sum
    s2._RYS_LOOP["active"] = False
    out_off = model._run_blocks(h0, None, None, layout, {})
    assert torch.allclose(out_off, torch.full_like(h0, float(base_sum)))

    # Armed [16..32) alpha=0.20 -> adds 0.20 * sum(17..32)
    s2._RYS_LOOP.update(active=True, start=16, end=32, alpha=0.20)
    out_on = model._run_blocks(h0, None, None, layout, {})
    extra = 0.20 * sum(range(17, 33))
    assert torch.allclose(out_on, torch.full_like(h0, float(base_sum) + extra), atol=1e-4)
    s2._RYS_LOOP["active"] = False


def test_stage2_node_arm_disarm_and_report():
    holds = [1] * 20 + [4] * 10 + [1] * 15
    hm = json.dumps({"holds": holds})
    pika = torch.tensor([0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0])

    class _Inner:
        def __init__(self, fail=False):
            self.fail = fail
            self.seen = None

        def sample(self, *a, **k):
            self.seen = (motion._TRUE_CLOCK["fine_bands"], s2._RYS_LOOP["active"], s2._RYS_LOOP["start"], s2._RYS_LOOP["end"])
            if self.fail:
                raise RuntimeError("boom")
            return "ok"

    node = s2.H3Stage2Clock()
    inner = _Inner(False)
    samp, p1, p2, rep = node.wrap(inner, hm, keep_fine_bands=3, rys_window="16-32 (balanced, best w/ SelfRefine+)", rys_alpha=0.20, sigmas=pika, handoff_sigma=0.65)
    assert p1.numel() == 4 and p2.numel() == 3
    assert "K=3" in rep and "blocks 16..32" in rep
    assert samp.sample() == "ok"
    assert inner.seen == (3, True, 16, 32)
    assert motion._TRUE_CLOCK["spans"] is None and motion._TRUE_CLOCK["fine_bands"] == 0 and not s2._RYS_LOOP["active"]

    inner_fail = _Inner(True)
    samp2, _, _, _ = node.wrap(inner_fail, hm, keep_fine_bands=3, rys_window="20-36 (fluid stride, best w/o SelfRefine+)", rys_alpha=0.20)
    try:
        samp2.sample()
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
    assert motion._TRUE_CLOCK["spans"] is None and motion._TRUE_CLOCK["fine_bands"] == 0 and not s2._RYS_LOOP["active"]


def test_bugfix1_no_rope_patch_stacking():
    # Running fine-bands -> dyrope -> fine-bands again must not double-wrap rope_freqs
    motion._install_fine_band_patch()
    motion._install_dyrope_rope_patch()
    after_dyrope = _mm.MiniMaxH3Model.rope_freqs
    motion._install_fine_band_patch()
    assert _mm.MiniMaxH3Model.rope_freqs is after_dyrope
    motion._install_dyrope_rope_patch()
    assert _mm.MiniMaxH3Model.rope_freqs is after_dyrope

    # Verify fine-band splice still executes cleanly without raising
    holds = [1] * 10 + [4] * 10 + [1] * 10
    spans = motion.true_clock_spans(holds)
    n = len(spans)
    rpf = 4
    rows = [[float(i), 0.0, 0.0] for i in range(5)]
    for t in motion.dyrope_grid(spans, 5.0):
        for r in range(rpf):
            rows.append([t, 0.1 * r, -0.1 * r])
    pos = torch.tensor(rows, dtype=torch.float64)
    motion._TRUE_CLOCK["spans"], motion._TRUE_CLOCK["fine_bands"] = spans, 3
    try:
        out = MiniMaxH3Model().rope_freqs(pos, "cpu")
        assert out.shape == (pos.shape[0], BANDS * 6)
    finally:
        motion._TRUE_CLOCK["spans"], motion._TRUE_CLOCK["fine_bands"] = None, 0


def test_bugfix2_stale_guide_layouts_cleared():
    motion._TRUE_CLOCK["stage2"] = True
    motion._install_guide_layout_patch()
    # Build a layout WITH cond_img rows -> populates _GUIDE_LAYOUTS[seq_len]
    l_guide = _PackedLayout(text_len=4, latent_t=7, latent_h=2, latent_w=2, audio_t=0, keyframes=7)
    seq_len = l_guide.seq_len
    # Simulate a guide record stored for seq_len, then build a SAME-length layout with NO keyframes
    motion._GUIDE_LAYOUTS[seq_len] = {"dummy": True}
    # Same seq_len without keyframes: text_len = 4 + 7*4 = 32, latent_t = 7, keyframes = None
    l_plain = _PackedLayout(text_len=32, latent_t=7, latent_h=2, latent_w=2, audio_t=0, keyframes=None)
    assert l_plain.seq_len == seq_len
    motion._TRUE_CLOCK["stage2"] = False
    assert seq_len not in motion._GUIDE_LAYOUTS


def test_bugfix3_same_length_ref_video_stays_stock():
    motion._TRUE_CLOCK["stage2"] = True
    motion._install_true_clock_patch()
    holds = [1] * 12 + [4] * 10 + [1] * 10
    spans = motion.true_clock_spans(holds)
    n = len(spans)
    stock = motion.dyrope_stock_spans(n)
    assert spans != stock

    motion._TRUE_CLOCK["spans"] = spans
    try:
        # _ref_t_span must always return stock duration even when latent_t == len(spans)
        ref_blk = {"kind": "video", "latent_t": n, "ref_audio_t": 0}
        assert abs(_mm._ref_t_span(ref_blk) - sum(stock)) < 1e-6

        # PackedLayout with same-length reference video: ref keeps stock grid, target gets true clock!
        rpf = 4
        pl = _PackedLayout(text_len=5, latent_t=n, latent_h=2, latent_w=2, audio_t=0, refs=[ref_blk])
        ref_t = pl.position_ids[5 : 5 + n * rpf : rpf, 0].tolist()
        tgt_start = 5 + n * rpf
        tgt_t = pl.position_ids[tgt_start::rpf, 0].tolist()
        want_ref = motion.dyrope_grid(stock, 5.0)
        want_tgt = motion.dyrope_grid(spans, 5.0 + sum(stock))
        assert max(abs(a - b) for a, b in zip(ref_t, want_ref)) < 1e-6
        assert max(abs(a - b) for a, b in zip(tgt_t, want_tgt)) < 1e-6
    finally:
        motion._TRUE_CLOCK["spans"] = None
        motion._TRUE_CLOCK["stage2"] = False


def test_legacy_ref_after_stage2():
    assert not motion._TRUE_CLOCK.get("stage2")
    spans = motion.true_clock_spans([4] * 20)
    motion._TRUE_CLOCK["spans"] = spans
    try:
        ref = {"kind": "video", "latent_t": len(spans), "ref_audio_t": 0}
        assert abs(_mm._ref_t_span(ref) - sum(spans)) < 1e-6
    finally:
        motion._TRUE_CLOCK["spans"] = None


if __name__ == "__main__":
    for fn in [
        test_rys_presets,
        test_split_two_pass_sigmas,
        test_rys_loop_math_and_disarm,
        test_stage2_node_arm_disarm_and_report,
        test_bugfix1_no_rope_patch_stacking,
        test_bugfix2_stale_guide_layouts_cleared,
        test_bugfix3_same_length_ref_video_stays_stock,
        test_legacy_ref_after_stage2,
    ]:
        fn()
        print(f"  PASS  {fn.__name__}")
    print("\nall stage2 clock tests passed")
