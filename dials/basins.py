"""Residual-stream Basin Dials for Step-1 multi-minima navigation in few-step Turbo DiTs.

Loads compact (~50-500 KB) `.basin.safetensors` files compiled from either:
  - Counterfactual Base-vs-Turbo rollout covariance (e.g. MOSS B26+B30+B34 4x4 spatial PCA), or
  - Zero-Base-Rollout Cross-Turbo PCA across community Turbo checkpoints.

At inference (Step 1 only, dynamically gated via the sampler's actual sigma schedule), adds
a resolution-agnostic bilinearly interpolated 4x4 spatial (and/or global channel) delta
to the DiT residual stream at the target blocks, orthogonal to the Turbo mean shift.

Supports three artist workflows:
  1. Manual basin sliders (dial_1 .. dial_6) for deliberate local-minimum exploration.
  2. Auto-Spread (seed-keyed isotropic sampling with radius slider) for zero-teacher-pass
     random diversity across seeds.
  3. Permute Corner (0..7) for deterministic 2^3 sign-corner sweeps on a fixed seed.
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import folder_paths
from comfy.patcher_extension import WrappersMP

from . import turbo_unclamp


BASIN_SAMPLER_KEY = "mai_dial_basin_sampler"
BASIN_FWD_KEY = "mai_dial_basin_fwd"
BASIN_FORMAT = "dials_basin_v1"
BASIN_SUBDIRS = ("dials/basins", "dials")

_BASIN_CACHE: collections.OrderedDict[tuple, dict] = collections.OrderedDict()
_BASIN_CACHE_MAX = 8


def list_basin_files() -> list[str]:
    """Return sorted loras-relative paths of `.basin.safetensors` files (and files in dials/basins/)."""
    found = []
    try:
        names = folder_paths.get_filename_list("loras")
    except Exception:
        return []
    for raw in names:
        name = raw.replace("\\", "/")
        low = name.lower()
        if not low.endswith(".safetensors"):
            continue
        if low.endswith(".basin.safetensors") or name.startswith("dials/basins/"):
            found.append(name)
    return sorted(found)


def resolve_basin_path(name: str) -> str:
    if os.path.isfile(name):
        return name
    return folder_paths.get_full_path_or_raise("loras", name)


def _infer_grid_side(n_slots: int) -> int:
    side = int(round(math.sqrt(n_slots)))
    if side * side != n_slots:
        raise ValueError(f"spatial basin basis must have G*G slots, got {n_slots}")
    return side


def load_basin_file(path: str) -> dict[str, Any]:
    """Load a `dials_basin_v1` (or legacy Exp 2/5 single-block) `.basin.safetensors` file."""
    real = os.path.realpath(path)
    st = os.stat(real)
    ck = (real, st.st_mtime_ns, st.st_size)
    cached = _BASIN_CACHE.get(ck)
    if cached is not None:
        _BASIN_CACHE.move_to_end(ck)
        return cached

    per_block: dict[int, dict[str, torch.Tensor]] = {}
    with safe_open(real, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        meta = dict(f.metadata() or {})

        # v1 multi-block schema: basis_sp4_b{B}, stds_sp4_b{B}, basis_ch_b{B}, stds_ch_b{B}
        blk_re = re.compile(r"^(basis|stds)_(sp\d+|ch)_b(\d+)$")
        for k in sorted(keys):
            m = blk_re.match(k)
            if not m:
                continue
            kind, space, bi = m.group(1), m.group(2), int(m.group(3))
            slot = "sp" if space.startswith("sp") else "ch"
            per_block.setdefault(bi, {})[f"{kind}_{slot}"] = f.get_tensor(k).float().contiguous()

        # Backward compatibility with Exp 2 (moss_b34.basin.safetensors) and Exp 5 (cross_turbo_basins.safetensors)
        if not per_block and ("basis_sp4" in keys or "basis_ch" in keys):
            bi = int(meta.get("block", meta.get("collapsed_block", 34)))
            entry: dict[str, torch.Tensor] = {}
            if "basis_sp4" in keys:
                entry["basis_sp"] = f.get_tensor("basis_sp4").float().contiguous()
                entry["stds_sp"] = (
                    f.get_tensor("stds_sp4").float().contiguous()
                    if "stds_sp4" in keys
                    else torch.ones(entry["basis_sp"].shape[0], dtype=torch.float32)
                )
            if "basis_ch" in keys:
                entry["basis_ch"] = f.get_tensor("basis_ch").float().contiguous()
                entry["stds_ch"] = (
                    f.get_tensor("stds_ch").float().contiguous()
                    if "stds_ch" in keys
                    else torch.ones(entry["basis_ch"].shape[0], dtype=torch.float32)
                )
            per_block[bi] = entry

    if not per_block:
        raise ValueError(f"{os.path.basename(path)} is not a valid basin file (no basis_sp4_b*/basis_sp4/basis_ch keys)")

    # Validate shapes & infer dimensions
    hidden_dim = None
    max_k_sp = 0
    max_k_ch = 0
    grid_side = None
    for bi, entry in sorted(per_block.items()):
        if "basis_sp" in entry:
            bsp = entry["basis_sp"]
            if bsp.ndim != 3:
                raise ValueError(f"block {bi} spatial basis must be [K, G*G, D], got {tuple(bsp.shape)}")
            side = _infer_grid_side(bsp.shape[1])
            grid_side = side if grid_side is None else grid_side
            hidden_dim = bsp.shape[2] if hidden_dim is None else hidden_dim
            if "stds_sp" not in entry:
                entry["stds_sp"] = torch.ones(bsp.shape[0], dtype=torch.float32)
            max_k_sp = max(max_k_sp, int(bsp.shape[0]))
        if "basis_ch" in entry:
            bch = entry["basis_ch"]
            if bch.ndim != 2:
                raise ValueError(f"block {bi} channel basis must be [K, D], got {tuple(bch.shape)}")
            hidden_dim = bch.shape[1] if hidden_dim is None else hidden_dim
            if "stds_ch" not in entry:
                entry["stds_ch"] = torch.ones(bch.shape[0], dtype=torch.float32)
            max_k_ch = max(max_k_ch, int(bch.shape[0]))

    family = meta.get("model_family", "MOSS-Image")
    axis_labels = []
    if "axis_labels" in meta:
        try:
            axis_labels = json.loads(meta["axis_labels"])
        except Exception:
            axis_labels = []

    dropped_blocks: list[int] = []
    if "dropped_blocks" in meta:
        try:
            dropped_blocks = [int(x) for x in json.loads(meta["dropped_blocks"])]
        except Exception:
            dropped_blocks = []

    basin = {
        "name": os.path.basename(path),
        "family": family,
        "method": meta.get("method", "unknown"),
        "blocks": sorted(per_block.keys()),
        "per_block": per_block,
        "hidden_dim": hidden_dim,
        "grid_side": grid_side,
        "max_k_sp": max_k_sp,
        "max_k_ch": max_k_ch,
        "axis_labels": axis_labels,
        "dropped_blocks": dropped_blocks,
        "meta": meta,
    }
    _BASIN_CACHE[ck] = basin
    while len(_BASIN_CACHE) > _BASIN_CACHE_MAX:
        _BASIN_CACHE.popitem(last=False)
    return basin


def save_basin_file(
    path: str,
    per_block: dict[int, dict[str, torch.Tensor]],
    model_family: str = "MOSS-Image",
    method: str = "counterfactual_rollout",
    collapsed_block: int | None = None,
    axis_labels: list[str] | None = None,
    extra_meta: dict[str, str] | None = None,
) -> str:
    """Write a canonical `dials_basin_v1` `.basin.safetensors` file atomically."""
    blocks = sorted(int(b) for b in per_block.keys())
    tensors: dict[str, torch.Tensor] = {"blocks": torch.tensor(blocks, dtype=torch.int64)}
    for b in blocks:
        entry = per_block[b]
        if "basis_sp" in entry:
            bsp = entry["basis_sp"].float().contiguous()
            side = _infer_grid_side(bsp.shape[1])
            tensors[f"basis_sp{side}_b{b}"] = bsp
            stds = entry.get("stds_sp")
            if stds is None:
                stds = torch.ones(bsp.shape[0], dtype=torch.float32)
            tensors[f"stds_sp{side}_b{b}"] = stds.float().contiguous()
        if "basis_ch" in entry:
            bch = entry["basis_ch"].float().contiguous()
            tensors[f"basis_ch_b{b}"] = bch
            stds = entry.get("stds_ch")
            if stds is None:
                stds = torch.ones(bch.shape[0], dtype=torch.float32)
            tensors[f"stds_ch_b{b}"] = stds.float().contiguous()

    meta = {
        "format": BASIN_FORMAT,
        "model_family": model_family,
        "method": method,
        "collapsed_block": str(blocks[-1] if collapsed_block is None else collapsed_block),
        "blocks": json.dumps(blocks),
    }
    if axis_labels:
        meta["axis_labels"] = json.dumps(list(axis_labels))
    if extra_meta:
        for k, v in extra_meta.items():
            meta[str(k)] = str(v)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata=meta)
    os.replace(tmp, path)
    return path


def compute_effective_coeffs(
    manual: list[float],
    n_axes: int,
    permute_corner: int = -1,
    permute_scale: float = 1.0,
    auto_spread_radius: float = 0.0,
    auto_spread_seed: int = 0,
    auto_spread_dims: int = 6,
) -> list[float]:
    """Combine manual sliders, optional 2^3 corner permutation, and optional seed-keyed Auto-Spread."""
    k = max(int(n_axes), 0)
    coeffs = [0.0] * k
    for i in range(min(len(manual), k)):
        coeffs[i] += float(manual[i])

    if permute_corner >= 0 and k > 0:
        corner = int(permute_corner) & 7
        for bit in range(min(3, k)):
            sign = 1.0 if ((corner >> bit) & 1) else -1.0
            coeffs[bit] += sign * float(permute_scale)

    if auto_spread_radius > 0.0 and k > 0:
        d_use = min(max(int(auto_spread_dims), 1), k)
        gen = torch.Generator(device="cpu").manual_seed(int(auto_spread_seed) & 0x7FFFFFFFFFFFFFFF)
        z = torch.randn(d_use, generator=gen, dtype=torch.float32)
        # Scale onto shell of mean radius `auto_spread_radius` per active dimension (isotropic Gaussian / sqrt(d) * sqrt(d) = N(0, r^2))
        z = z * float(auto_spread_radius)
        for i in range(d_use):
            coeffs[i] += float(z[i].item())

    return coeffs


def _spatial_delta_for_grid(
    basis_sp: torch.Tensor,
    stds_sp: torch.Tensor,
    coeffs: list[float],
    h: int,
    w: int,
    gain: float,
    device: torch.device,
) -> torch.Tensor | None:
    """Build [1, h*w, D] float32 spatial delta via bilinear upsampling from GxG basis."""
    k_use = min(len(coeffs), basis_sp.shape[0])
    if k_use == 0 or gain == 0.0 or not any(abs(coeffs[i]) > 1e-9 for i in range(k_use)):
        return None
    c_vec = torch.tensor(coeffs[:k_use], dtype=torch.float32) * stds_sp[:k_use].float() * float(gain)
    # [G*G, D]
    grid_flat = torch.einsum("k,ksd->sd", c_vec, basis_sp[:k_use].float())
    side = _infer_grid_side(grid_flat.shape[0])
    d = grid_flat.shape[1]
    grid_2d = grid_flat.view(side, side, d).permute(2, 0, 1).unsqueeze(0).to(device=device)  # [1, D, G, G]
    up = F.interpolate(grid_2d, size=(h, w), mode="bilinear", align_corners=False)  # [1, D, H, W]
    return up.flatten(2).transpose(1, 2).contiguous()  # [1, H*W, D]


def _channel_delta(
    basis_ch: torch.Tensor,
    stds_ch: torch.Tensor,
    coeffs: list[float],
    gain: float,
    device: torch.device,
) -> torch.Tensor | None:
    k_use = min(len(coeffs), basis_ch.shape[0])
    if k_use == 0 or gain == 0.0 or not any(abs(coeffs[i]) > 1e-9 for i in range(k_use)):
        return None
    c_vec = torch.tensor(coeffs[:k_use], dtype=torch.float32) * stds_ch[:k_use].float() * float(gain)
    vec = torch.einsum("k,kd->d", c_vec, basis_ch[:k_use].float())
    return vec.to(device=device)  # [D]


class _MossBasinBlockPatch:
    """single_block post-block residual patch for MOSS-Image."""

    def __init__(self, delta_hw: torch.Tensor | None, delta_ch: torch.Tensor | None, hw: int, previous=None):
        self.delta_hw = delta_hw  # [1, hw, D]
        self.delta_ch = delta_ch  # [D]
        self.hw = hw
        self.previous = previous

    def __call__(self, args, extra):
        out = self.previous(args, extra) if self.previous is not None else extra["original_block"](args)
        img = out["img"]
        if img.shape[1] >= self.hw:
            if self.delta_hw is not None:
                img[:, :self.hw] = img[:, :self.hw] + self.delta_hw.to(device=img.device, dtype=img.dtype)
            if self.delta_ch is not None:
                img[:, :self.hw] = img[:, :self.hw] + self.delta_ch.to(device=img.device, dtype=img.dtype).view(1, 1, -1)
        return out


class _H3BasinBlockPatch:
    """double_block post-block residual patch for MiniMax H3 (video target segment)."""

    def __init__(self, delta_hw: torch.Tensor | None, delta_ch: torch.Tensor | None, latent_t: int, previous=None):
        self.delta_hw = delta_hw  # [1, hp*wp, D]
        self.delta_ch = delta_ch  # [D]
        self.latent_t = latent_t
        self.previous = previous

    def __call__(self, args, extra):
        out = self.previous(args, extra) if self.previous is not None else extra["original_block"](args)
        h = out["img"]  # [S, D]
        layout = args.get("layout")
        if layout is None:
            return out
        seg = next((s for s in layout.segments if s[2] == "video"), None)
        if seg is None:
            return out
        va, vb, _ = seg
        n_vid = vb - va
        if self.delta_hw is not None:
            frame_delta = self.delta_hw[0].to(device=h.device, dtype=h.dtype)  # [hp*wp, D]
            if frame_delta.shape[0] * self.latent_t == n_vid:
                full = frame_delta.unsqueeze(0).expand(self.latent_t, -1, -1).reshape(n_vid, -1)
                h[va:vb] = h[va:vb] + full
        if self.delta_ch is not None:
            h[va:vb] = h[va:vb] + self.delta_ch.to(device=h.device, dtype=h.dtype).unsqueeze(0)
        return out


class BasinForward:
    """Diffusion-model wrapper injecting Step-1 residual-stream basin deltas via patches_replace."""

    def __init__(
        self,
        family: str,
        basin: dict[str, Any],
        coeffs: list[float],
        strength: float = 1.0,
        space: str = "spatial",
        gate_steps: int = 1,
        blocks_override: list[int] | None = None,
    ):
        self.family = family
        self.basin = basin
        self.coeffs = list(coeffs)
        self.strength = float(strength)
        self.space = space  # "spatial", "channel", "both"
        self.gate_steps = int(gate_steps)
        self.blocks = blocks_override if blocks_override is not None else list(basin["blocks"])

    def to(self, device_or_dtype):
        return self

    def __call__(self, executor, x, timestep, context, *args, **kwargs):
        if self.family == "Krea 2" and len(args) >= 3:
            transformer_options = args[2] if args[2] is not None else {}
        elif self.family == "Ideogram 4.6" and len(args) >= 2:
            transformer_options = args[1] if args[1] is not None else {}
        elif args:
            transformer_options = args[0] if args[0] is not None else {}
        else:
            transformer_options = kwargs.get("transformer_options") or {}

        step_idx = turbo_unclamp.resolve_step_index(transformer_options, timestep)
        if step_idx >= self.gate_steps or self.strength == 0.0 or not any(abs(c) > 1e-9 for c in self.coeffs):
            return executor(x, timestep, context, *args, **kwargs)

        if self.family == "Ideogram 4.6":
            dm = executor.class_obj
            device = x.device
            hp, wp = int(x.shape[-2]), int(x.shape[-1])
            hw = int(hp * wp)
            active = [b for b in self.blocks if b in self.basin["per_block"] and b < len(dm.layers)]
            per_block_gain = self.strength / math.sqrt(max(len(active), 1))
            handles = []
            try:
                for b in active:
                    entry = self.basin["per_block"][b]
                    d_hw = None
                    d_ch = None
                    if self.space in ("spatial", "both") and "basis_sp" in entry:
                        d_hw = _spatial_delta_for_grid(entry["basis_sp"], entry["stds_sp"], self.coeffs, hp, wp, per_block_gain, device)
                    if self.space in ("channel", "both") and "basis_ch" in entry:
                        d_ch = _channel_delta(entry["basis_ch"], entry["stds_ch"], self.coeffs, per_block_gain, device)
                    if d_hw is None and d_ch is None:
                        continue

                    def _mk_ig4_hook(dhw, dch):
                        def _hk(_mod, _inp, out):
                            if out.shape[1] < hw:
                                return out
                            res = out.clone()
                            sl = res[:, -hw:, :]
                            if dhw is not None:
                                sl = sl + dhw.to(device=res.device, dtype=res.dtype)
                            if dch is not None:
                                sl = sl + dch.to(device=res.device, dtype=res.dtype).view(1, 1, -1)
                            res[:, -hw:, :] = sl
                            return res
                        return _hk

                    handles.append(dm.layers[b].register_forward_hook(_mk_ig4_hook(d_hw, d_ch)))
                return executor(x, timestep, context, *args, **kwargs)
            finally:
                for h in handles:
                    h.remove()

        if self.family == "Krea 2":
            dm = executor.class_obj
            device = x.device
            patch = int(getattr(dm, "patch", 2))
            hp = (int(x.shape[-2]) + patch - 1) // patch
            wp = (int(x.shape[-1]) + patch - 1) // patch
            hw = int(hp * wp)
            txtlen = int(context.shape[1])
            active = [b for b in self.blocks if b in self.basin["per_block"] and b < len(dm.blocks)]
            per_block_gain = self.strength / math.sqrt(max(len(active), 1))
            handles = []
            prev_graphs = getattr(dm, "diffusion_graphs", False)
            if hasattr(dm, "diffusion_graphs"):
                dm.diffusion_graphs = False
            try:
                for b in active:
                    entry = self.basin["per_block"][b]
                    d_hw = None
                    d_ch = None
                    if self.space in ("spatial", "both") and "basis_sp" in entry:
                        d_hw = _spatial_delta_for_grid(entry["basis_sp"], entry["stds_sp"], self.coeffs, hp, wp, per_block_gain, device)
                    if self.space in ("channel", "both") and "basis_ch" in entry:
                        d_ch = _channel_delta(entry["basis_ch"], entry["stds_ch"], self.coeffs, per_block_gain, device)
                    if d_hw is None and d_ch is None:
                        continue

                    def _mk_k2_hook(dhw, dch):
                        def _hk(_mod, _inp, out):
                            if out.shape[1] < txtlen + hw:
                                return out
                            res = out.clone()
                            sl = res[:, txtlen:txtlen + hw, :]
                            if dhw is not None:
                                sl = sl + dhw.to(device=res.device, dtype=res.dtype)
                            if dch is not None:
                                sl = sl + dch.to(device=res.device, dtype=res.dtype).view(1, 1, -1)
                            res[:, txtlen:txtlen + hw, :] = sl
                            return res
                        return _hk

                    handles.append(dm.blocks[b].register_forward_hook(_mk_k2_hook(d_hw, d_ch)))
                return executor(x, timestep, context, *args, **kwargs)
            finally:
                if hasattr(dm, "diffusion_graphs"):
                    dm.diffusion_graphs = prev_graphs
                for h in handles:
                    h.remove()

        options = transformer_options.copy()
        replace = options["patches_replace"] = dict(options.get("patches_replace", {}))
        dit = replace["dit"] = dict(replace.get("dit", {}))

        if self.family == "MOSS-Image":
            _, _, h, w = x.shape
            hw = int(h * w)
            device = x.device
            active = [b for b in self.blocks if b in self.basin["per_block"]]
            per_block_gain = self.strength / math.sqrt(max(len(active), 1))
            for b in active:
                entry = self.basin["per_block"][b]
                d_hw = None
                d_ch = None
                if self.space in ("spatial", "both") and "basis_sp" in entry:
                    d_hw = _spatial_delta_for_grid(entry["basis_sp"], entry["stds_sp"], self.coeffs, h, w, per_block_gain, device)
                if self.space in ("channel", "both") and "basis_ch" in entry:
                    d_ch = _channel_delta(entry["basis_ch"], entry["stds_ch"], self.coeffs, per_block_gain, device)
                if d_hw is None and d_ch is None:
                    continue
                dit[("single_block", b)] = _MossBasinBlockPatch(d_hw, d_ch, hw, dit.get(("single_block", b)))
        else:
            vid_x = x[0] if isinstance(x, (list, tuple)) else x
            device = vid_x.device
            latent_t = int(vid_x.shape[2])
            # Pad to patch size (1, 2, 2) just like MiniMaxH3Model._forward
            hp = (int(vid_x.shape[3]) + 1) // 2
            wp = (int(vid_x.shape[4]) + 1) // 2
            active = [b for b in self.blocks if b in self.basin["per_block"]]
            per_block_gain = self.strength / math.sqrt(max(len(active), 1))
            for b in active:
                entry = self.basin["per_block"][b]
                d_hw = None
                d_ch = None
                if self.space in ("spatial", "both") and "basis_sp" in entry:
                    d_hw = _spatial_delta_for_grid(entry["basis_sp"], entry["stds_sp"], self.coeffs, hp, wp, per_block_gain, device)
                if self.space in ("channel", "both") and "basis_ch" in entry:
                    d_ch = _channel_delta(entry["basis_ch"], entry["stds_ch"], self.coeffs, per_block_gain, device)
                if d_hw is None and d_ch is None:
                    continue
                dit[("double_block", b)] = _H3BasinBlockPatch(d_hw, d_ch, latent_t, dit.get(("double_block", b)))

        return executor(x, timestep, context, options, **kwargs)


HYPERFLOW_DROPPED_BLOCKS = (6, 21, 22)


def _maybe_remap_pruned_basin(model, family: str, basin: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Automatically remap 50-block MiniMax H3 basins to physical blocks on 47-block pruned HyperFlowModel."""
    if family != "MiniMax H3" or basin.get("dropped_blocks"):
        return basin, ""
    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dm is None or type(dm).__name__ != "HyperFlowModel":
        return basin, ""
    n_blks = len(getattr(dm, "blocks", ()))
    if n_blks != 50 - len(HYPERFLOW_DROPPED_BLOCKS):
        return basin, ""

    dropped = set(HYPERFLOW_DROPPED_BLOCKS)
    remapped_per_block: dict[int, dict[str, torch.Tensor]] = {}
    orig_blocks = basin["blocks"]
    for b in orig_blocks:
        if b in dropped:
            continue
        nb = b - sum(1 for d in HYPERFLOW_DROPPED_BLOCKS if d < b)
        if 0 <= nb < n_blks:
            remapped_per_block[nb] = basin["per_block"][b]
    if not remapped_per_block:
        return basin, ""

    new_blocks = sorted(remapped_per_block.keys())
    new_basin = dict(basin)
    new_basin["per_block"] = remapped_per_block
    new_basin["blocks"] = new_blocks
    new_basin["dropped_blocks"] = list(HYPERFLOW_DROPPED_BLOCKS)
    note = f"  auto-remapped 50->47 blocks for HyperFlow (dropped {list(HYPERFLOW_DROPPED_BLOCKS)}): {orig_blocks} -> {new_blocks}"
    return new_basin, note


def apply_basin_rack(
    model,
    basin_path: str,
    manual_coeffs: list[float],
    strength: float = 1.0,
    space: str = "spatial",
    gate_steps: int = 1,
    permute_corner: int = -1,
    permute_scale: float = 1.0,
    auto_spread_radius: float = 0.0,
    auto_spread_seed: int = 0,
    auto_spread_dims: int = 6,
    blocks_csv: str = "",
) -> tuple[Any, str]:
    """Clone model, attach Step-1 residual-stream Basin Dials, and return (model, report)."""
    family = turbo_unclamp.detect_family(model)
    basin = load_basin_file(basin_path)
    if basin["family"] != family:
        raise ValueError(f"basin file {basin['name']} was built for {basin['family']}; this model is {family}")

    basin, remap_note = _maybe_remap_pruned_basin(model, family, basin)

    n_axes = basin["max_k_sp"] if space in ("spatial", "both") and basin["max_k_sp"] > 0 else basin["max_k_ch"]
    coeffs = compute_effective_coeffs(
        manual=manual_coeffs,
        n_axes=n_axes,
        permute_corner=permute_corner,
        permute_scale=permute_scale,
        auto_spread_radius=auto_spread_radius,
        auto_spread_seed=auto_spread_seed,
        auto_spread_dims=auto_spread_dims,
    )

    blocks_override = None
    if blocks_csv.strip():
        req = [int(tok.strip()) for tok in blocks_csv.split(",") if tok.strip()]
        missing = [b for b in req if b not in basin["per_block"]]
        if missing:
            raise ValueError(
                f"requested block(s) {missing} not in {basin['name']} (available: {basin['blocks']})"
            )
        blocks_override = req

    active_blocks = blocks_override if blocks_override is not None else basin["blocks"]
    if strength == 0.0 or not any(abs(c) > 1e-9 for c in coeffs):
        return model, f"Basin Rack ({basin['name']}): inactive (all zero)"

    m = model.clone()
    m.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, BASIN_SAMPLER_KEY, turbo_unclamp.TurboUnclampSampler())
    m.add_wrapper_with_key(
        WrappersMP.DIFFUSION_MODEL,
        BASIN_FWD_KEY,
        BasinForward(
            family=family,
            basin=basin,
            coeffs=coeffs,
            strength=strength,
            space=space,
            gate_steps=gate_steps,
            blocks_override=active_blocks,
        ),
    )

    c_str = ", ".join(f"d{i+1}={v:+.2f}" for i, v in enumerate(coeffs[:6]))
    mode_bits = []
    if permute_corner >= 0:
        bits = "".join("+" if ((permute_corner >> i) & 1) else "-" for i in range(3))
        mode_bits.append(f"corner={permute_corner} ({bits}) x{permute_scale:g}")
    if auto_spread_radius > 0.0:
        mode_bits.append(f"auto_spread(r={auto_spread_radius:g}, seed={auto_spread_seed}, dims={auto_spread_dims})")
    mode_tag = " | " + ", ".join(mode_bits) if mode_bits else ""

    report_lines = [
        f"Basin Rack ({family}): {basin['name']} [{basin['method']}]",
        f"  blocks: {active_blocks} | space={space} | Step 1..{gate_steps} | strength={strength:g}{mode_tag}",
        f"  effective coeffs: {c_str}",
    ]
    if remap_note:
        report_lines.append(remap_note)
    return m, "\n".join(report_lines)
