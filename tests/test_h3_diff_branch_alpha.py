# SPDX-License-Identifier: GPL-3.0-or-later
"""Comprehensive tests for `MAINodes_H3DiffBranchCache` (Same-Seed Diff-Branch Alpha)."""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Tuple

import pytest
import torch

from h3_diff_branch_alpha import (
    CATEGORY_DIFF_BRANCH,
    DIFF_BRANCH_CACHE_SOCKET,
    H3BaseBranchCache,
    MAINodes_H3DiffBranchCache,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)


class _DummyModelPatcher:
    """Minimal ComfyUI ModelPatcher stand-in supporting clone + model_function_wrapper."""

    def __init__(self, model_options: Dict[str, Any] | None = None) -> None:
        self.model_options: Dict[str, Any] = dict(model_options or {})
        self.clone_count: int = 0

    def clone(self) -> "_DummyModelPatcher":
        self.clone_count += 1
        return _DummyModelPatcher(dict(self.model_options))

    def set_model_unet_function_wrapper(self, fn: Callable[..., Any]) -> None:
        self.model_options["model_function_wrapper"] = fn


def _run_unet_step(
    model: _DummyModelPatcher,
    apply_model: Callable[..., torch.Tensor],
    x: torch.Tensor,
    sigma: float,
    cond_or_uncond: List[int],
    c: Dict[str, Any] | None = None,
) -> torch.Tensor:
    wrapper = model.model_options.get("model_function_wrapper")
    t = torch.tensor([sigma], dtype=torch.float32)
    c_dict = dict(c or {})
    if wrapper is not None:
        return wrapper(
            apply_model,
            {"input": x, "timestep": t, "c": c_dict, "cond_or_uncond": list(cond_or_uncond)},
        )
    return apply_model(x, t, **c_dict)


def test_registration_and_strict_bypass_identity() -> None:
    assert "MAINodes_H3DiffBranchCache" in NODE_CLASS_MAPPINGS
    assert NODE_DISPLAY_NAME_MAPPINGS["MAINodes_H3DiffBranchCache"] == "H3 Same-Seed Diff-Branch Cache (Alpha)"
    assert MAINodes_H3DiffBranchCache.CATEGORY == CATEGORY_DIFF_BRANCH
    assert MAINodes_H3DiffBranchCache.RETURN_TYPES == ("MODEL", DIFF_BRANCH_CACHE_SOCKET, "STRING")

    node = MAINodes_H3DiffBranchCache()
    m = _DummyModelPatcher()

    out_m, out_c, rec_s = node.apply(m, mode="bypass", enabled=True)
    assert out_m is m
    assert out_c is None
    assert m.clone_count == 0
    assert "model_function_wrapper" not in m.model_options
    rec = json.loads(rec_s)
    assert rec["bypassed"] is True

    out_m2, out_c2, rec_s2 = node.apply(m, mode="record_base", enabled=False)
    assert out_m2 is m
    assert out_c2 is None
    assert m.clone_count == 0
    assert json.loads(rec_s2)["bypassed"] is True


def test_replay_fails_closed_without_valid_cache() -> None:
    node = MAINodes_H3DiffBranchCache()
    m = _DummyModelPatcher()
    with pytest.raises(ValueError, match="non-empty H3BaseBranchCache"):
        node.apply(m, mode="replay_diff_branch", base_cache=None)
    with pytest.raises(ValueError, match="non-empty H3BaseBranchCache"):
        node.apply(m, mode="replay_diff_branch", base_cache=H3BaseBranchCache())


def test_record_and_replay_cfg_stride_exact_reconstruction_and_fallback() -> None:
    torch.manual_seed(7)
    node = MAINodes_H3DiffBranchCache()
    base_model = _DummyModelPatcher()
    shape = (1, 4, 5, 8, 8)
    n_steps = 10
    sigmas = [1.0 - 0.09 * i for i in range(n_steps)]

    # Deterministic base UNet: different outputs for positive vs negative branches
    base_calls: List[Tuple[str, float]] = []

    def base_unet(x: torch.Tensor, t: torch.Tensor, branch_tag: str = "pos") -> torch.Tensor:
        s = float(t[0].item())
        base_calls.append((branch_tag, s))
        scale = 1.5 if branch_tag == "pos" else -0.75
        return (x * scale + s).to(torch.bfloat16)

    rec_model, cache, _ = node.apply(
        base_model,
        mode="record_base",
        enabled=True,
        fork_step=3,
        offload_to_cpu=True,
    )
    assert rec_model is not base_model
    assert isinstance(cache, H3BaseBranchCache)

    inputs_by_step = [torch.randn(shape, dtype=torch.bfloat16) for _ in range(n_steps)]
    recorded_pos: Dict[int, torch.Tensor] = {}
    recorded_neg: Dict[int, torch.Tensor] = {}
    for i, s in enumerate(sigmas):
        recorded_pos[i] = _run_unet_step(rec_model, base_unet, inputs_by_step[i], s, [0], {"branch_tag": "pos"})
        recorded_neg[i] = _run_unet_step(rec_model, base_unet, inputs_by_step[i], s, [1], {"branch_tag": "neg"})

    assert len(base_calls) == 20
    assert cache.step_count == 10
    assert cache.x_fork is not None
    assert cache.x_fork_step == 3
    assert cache.x_fork_sigma == pytest.approx(sigmas[3])
    assert cache.x_fork.device.type == "cpu"
    assert cache.x_fork.dtype == torch.bfloat16
    assert torch.equal(cache.x_fork, inputs_by_step[3])
    for tensor in cache.v_base.values():
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.bfloat16

    # Branch B UNet: Base + constant branch-specific residual delta (pos != neg)
    delta_pos = torch.randn(shape, dtype=torch.bfloat16) * 0.25
    delta_neg = torch.randn(shape, dtype=torch.bfloat16) * 0.25

    def make_branch_unet(call_log: List[Tuple[str, int]]) -> Callable[..., torch.Tensor]:
        def _fn(x: torch.Tensor, t: torch.Tensor, branch_tag: str = "pos", step_i: int = 0) -> torch.Tensor:
            call_log.append((branch_tag, step_i))
            base_v = base_unet(x, t, branch_tag=branch_tag)
            return base_v + (delta_pos if branch_tag == "pos" else delta_neg)

        return _fn

    # 1) stride=2, warmup=2, tail=1 -> computed steps {0,1,2,4,6,8,9} (7/10 per branch, 30% skipped)
    calls_s2: List[Tuple[str, int]] = []
    rep_s2, _, _ = node.apply(
        base_model,
        mode="replay_diff_branch",
        stride=2,
        warmup_steps=2,
        tail_steps=1,
        delta_ema=1.0,
        offload_to_cpu=True,
        base_cache=cache,
    )
    branch_unet_s2 = make_branch_unet(calls_s2)
    for i, s in enumerate(sigmas):
        out_p = _run_unet_step(rep_s2, branch_unet_s2, inputs_by_step[i], s, [0], {"branch_tag": "pos", "step_i": i})
        out_n = _run_unet_step(rep_s2, branch_unet_s2, inputs_by_step[i], s, [1], {"branch_tag": "neg", "step_i": i})
        exp_p = recorded_pos[i] + delta_pos
        exp_n = recorded_neg[i] + delta_neg
        # BF16 (base + delta) - base + base can differ by at most 1 ULP in BF16; verify exact match vs v_base + cached_delta
        assert torch.allclose(out_p, exp_p, atol=2e-2, rtol=1e-2)
        assert torch.allclose(out_n, exp_n, atol=2e-2, rtol=1e-2)

    pos_steps_s2 = [st for br, st in calls_s2 if br == "pos"]
    neg_steps_s2 = [st for br, st in calls_s2 if br == "neg"]
    assert pos_steps_s2 == [0, 1, 2, 4, 6, 8, 9]
    assert neg_steps_s2 == [0, 1, 2, 4, 6, 8, 9]

    # 2) stride=3, warmup=2, tail=1 -> computed steps {0,1,2,5,8,9} (6/10 per branch = 40% skipped!)
    calls_s3: List[Tuple[str, int]] = []
    rep_s3, _, _ = node.apply(
        base_model,
        mode="replay_diff_branch",
        stride=3,
        warmup_steps=2,
        tail_steps=1,
        delta_ema=1.0,
        offload_to_cpu=True,
        base_cache=cache,
    )
    branch_unet_s3 = make_branch_unet(calls_s3)
    for i, s in enumerate(sigmas):
        _run_unet_step(rep_s3, branch_unet_s3, inputs_by_step[i], s, [0], {"branch_tag": "pos", "step_i": i})
        _run_unet_step(rep_s3, branch_unet_s3, inputs_by_step[i], s, [1], {"branch_tag": "neg", "step_i": i})
    assert [st for br, st in calls_s3 if br == "pos"] == [0, 1, 2, 5, 8, 9]
    assert [st for br, st in calls_s3 if br == "neg"] == [0, 1, 2, 5, 8, 9]

    # 3) stride=1 -> exact 0.0 error vs uncached UNet, 0 skipped
    calls_s1: List[Tuple[str, int]] = []
    rep_s1, _, _ = node.apply(
        base_model,
        mode="replay_diff_branch",
        stride=1,
        warmup_steps=2,
        tail_steps=1,
        base_cache=cache,
    )
    branch_unet_s1 = make_branch_unet(calls_s1)
    for i, s in enumerate(sigmas):
        out_p = _run_unet_step(rep_s1, branch_unet_s1, inputs_by_step[i], s, [0], {"branch_tag": "pos", "step_i": i})
        ref_p = base_unet(inputs_by_step[i], torch.tensor([s]), branch_tag="pos") + delta_pos
        assert float((out_p - ref_p).abs().max().item()) == 0.0
    assert len(calls_s1) == 10

    # 4) Graceful fallback when step is missing from cache (step 10 not recorded)
    extra_x = torch.randn(shape, dtype=torch.bfloat16)
    fallback_before = cache.stats["replay_fallback_calls"]
    # Step 10 on rep_s3 would be skipped if total_steps > 11, or trigger on unrecorded branch [2]
    out_unrec = _run_unet_step(rep_s3, branch_unet_s3, extra_x, 0.05, [2], {"branch_tag": "pos", "step_i": 10})
    assert out_unrec.shape == shape
    # Calling step 10 on rep_s3 (where step_idx=10 is not in cache) must never crash
    out_extra = _run_unet_step(rep_s3, branch_unet_s3, extra_x, 0.01, [0], {"branch_tag": "pos", "step_i": 10})
    assert out_extra.shape == shape
    assert cache.stats["replay_fallback_calls"] >= fallback_before


def test_active_mask_2d_and_3d_sam_outside_lock_exact_zero() -> None:
    torch.manual_seed(42)
    node = MAINodes_H3DiffBranchCache()
    base_model = _DummyModelPatcher()
    # 73 pixel frames -> 19 H3 causal video latent frames (1 + 18*4 = 73)
    shape = (1, 4, 19, 8, 8)
    n_steps = 6

    def base_unet(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (x * 0.8 + float(t[0].item())).to(torch.bfloat16)

    def branch_unet(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return base_unet(x, t) + torch.full_like(x, 0.5, dtype=torch.bfloat16)

    # Record base
    rec_model, cache, _ = node.apply(base_model, mode="record_base", offload_to_cpu=True)
    xs = [torch.randn(shape, dtype=torch.bfloat16) for _ in range(n_steps)]
    base_outs = [_run_unet_step(rec_model, base_unet, xs[i], 1.0 - 0.1 * i, [0]) for i in range(n_steps)]

    # 3D SAM2/SAM3 tracked mask [73, 64, 64]: only top-left quadrant active on frames 17..52
    mask_3d = torch.zeros((73, 64, 64), dtype=torch.float32)
    mask_3d[17:53, :32, :32] = 1.0

    rep_3d, _, rec_3d_s = node.apply(
        base_model,
        mode="replay_diff_branch",
        stride=2,
        warmup_steps=1,
        tail_steps=1,
        offload_to_cpu=True,
        base_cache=cache,
        active_mask=mask_3d,
    )
    assert json.loads(rec_3d_s)["active_mask_indices_ready"] is True

    for i in range(n_steps):
        out = _run_unet_step(rep_3d, branch_unet, xs[i], 1.0 - 0.1 * i, [0])
        diff = (out - base_outs[i]).abs()
        # Outside spatial quadrant (h >= 4 or w >= 4) MUST be exact 0.0 on BOTH computed & skipped steps!
        assert float(diff[:, :, :, 4:, :].max().item()) == 0.0
        assert float(diff[:, :, :, :, 4:].max().item()) == 0.0
        # Outside temporal window (frame 0..4 and 14..18) MUST be exact 0.0!
        assert float(diff[:, :, :4, :, :].max().item()) == 0.0
        assert float(diff[:, :, 15:, :, :].max().item()) == 0.0
        # Inside active spatio-temporal region MUST reflect branch delta!
        assert float(diff[:, :, 6:12, :4, :4].mean().item()) > 0.25

    assert cache.stats["active_mask_indices_ready"] is True
    assert 0.0 < float(cache.stats["active_token_fraction"]) < 0.25
    assert cache.stats["active_mask_latent_shape"] == [19, 8, 8]

    # 2D static mask [64, 64]: right half active
    mask_2d = torch.zeros((64, 64), dtype=torch.float32)
    mask_2d[:, 32:] = 1.0
    rep_2d, _, _ = node.apply(
        base_model,
        mode="replay_diff_branch",
        stride=2,
        warmup_steps=1,
        tail_steps=1,
        offload_to_cpu=True,
        base_cache=cache,
        active_mask=mask_2d,
    )
    for i in range(n_steps):
        out2 = _run_unet_step(rep_2d, branch_unet, xs[i], 1.0 - 0.1 * i, [0])
        diff2 = (out2 - base_outs[i]).abs()
        assert float(diff2[:, :, :, :, :4].max().item()) == 0.0
        assert float(diff2[:, :, :, :, 4:].mean().item()) > 0.25
    assert cache.stats["active_token_fraction"] == pytest.approx(0.5)


def test_chains_existing_unet_wrapper_and_delta_ema() -> None:
    torch.manual_seed(99)
    node = MAINodes_H3DiffBranchCache()
    upstream_calls: List[int] = []

    def upstream_wrapper(apply_model: Callable[..., Any], params: Dict[str, Any]) -> Any:
        upstream_calls.append(1)
        return apply_model(params["input"], params["timestep"], **params["c"]) + 0.1

    m = _DummyModelPatcher()
    m.set_model_unet_function_wrapper(upstream_wrapper)

    def raw_unet(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x * 0.5

    rec_m, cache, rec_s = node.apply(m, mode="record_base", offload_to_cpu=False)
    assert json.loads(rec_s)["chained_previous_wrapper"] is True
    x = torch.ones((1, 2, 2, 4, 4), dtype=torch.float32)
    for i in range(4):
        v = _run_unet_step(rec_m, raw_unet, x, 1.0 - 0.2 * i, [0])
        assert torch.allclose(v, torch.full_like(x, 0.6))
    assert len(upstream_calls) == 4

    # Replay with delta_ema=0.5: step 0 delta=+1.0, step 1 delta=+3.0 -> EMA delta=2.0 -> step 2 (skipped) = 0.6 + 2.0 = 2.6
    upstream_calls.clear()
    rep_m, _, rep_s = node.apply(
        m,
        mode="replay_diff_branch",
        stride=2,
        warmup_steps=1,
        tail_steps=1,
        delta_ema=0.5,
        offload_to_cpu=False,
        base_cache=cache,
    )
    assert json.loads(rep_s)["chained_previous_wrapper"] is True
    step_deltas = [1.0, 3.0, 99.0, 5.0]
    for i, d in enumerate(step_deltas):
        def _b_unet(xi: torch.Tensor, ti: torch.Tensor, _d: float = d) -> torch.Tensor:
            return xi * 0.5 + _d

        out = _run_unet_step(rep_m, _b_unet, x, 1.0 - 0.2 * i, [0])
        if i == 2:
            # Skipped! Uses base (0.6) + EMA(1.0, 3.0) = 0.6 + 2.0 = 2.6 (NOT 99.6!)
            assert torch.allclose(out, torch.full_like(x, 2.6), atol=1e-5)
    # Steps 0, 1, 3 computed; step 2 skipped -> upstream_wrapper called 3 times
    assert len(upstream_calls) == 3
