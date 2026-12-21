# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-GPU, zero-weights real-contract CPU fixtures for MiniMax-H3 & ComfyUI runtime tests.

Replays exact ComfyUI production container & wrapper contracts on CPU in < 100 ms:
  - `DuckNestedTensor`: exact mirror of `comfy.nested_tensor.NestedTensor`
    (`torch.is_tensor(nt) == False`, no `.detach()`, `.unbind()` -> `[video_5d, audio_4d]`).
  - `make_nested_av_latent`: returns real `comfy.nested_tensor.NestedTensor` when importable,
    falling back to `DuckNestedTensor` for bare CI environments.
  - `make_comfy_audio_32khz`: real 32 kHz stereo ComfyUI `AUDIO` dict (`[1, 2, S]`).
  - `make_sam2_720p_mask`: pixel-space `[F_pix, 768, 1344]` (56/73 frames) & 2D SAM2/SAM3 `MASK`.
  - `RealContractModelPatcher`: lightweight CPU `ModelPatcher` executing chained
    `model_function_wrapper` hooks with real ComfyUI CFG `cond_or_uncond = [1]` / `[0]` / `[1, 0]`.
"""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch


class DuckNestedTensor:
    """Exact duck-typed mirror of ComfyUI `comfy.nested_tensor.NestedTensor` (no `.detach()`)."""

    def __init__(self, tensors: Sequence[torch.Tensor]) -> None:
        self.tensors: List[torch.Tensor] = list(tensors)
        self.is_nested: bool = True

    def _copy(self) -> "DuckNestedTensor":
        return DuckNestedTensor(self.tensors)

    def apply_operation(self, other: Any, operation: Callable[[torch.Tensor, Any], torch.Tensor]) -> "DuckNestedTensor":
        out = self._copy()
        if isinstance(other, DuckNestedTensor):
            for i, t in enumerate(out.tensors):
                out.tensors[i] = operation(t, other.tensors[i])
        else:
            for i, t in enumerate(out.tensors):
                out.tensors[i] = operation(t, other)
        return out

    def __add__(self, other: Any) -> "DuckNestedTensor":
        return self.apply_operation(other, lambda x, y: x + y)

    def __sub__(self, other: Any) -> "DuckNestedTensor":
        return self.apply_operation(other, lambda x, y: x - y)

    def __mul__(self, other: Any) -> "DuckNestedTensor":
        return self.apply_operation(other, lambda x, y: x * y)

    def __truediv__(self, other: Any) -> "DuckNestedTensor":
        return self.apply_operation(other, lambda x, y: x / y)

    def unbind(self) -> List[torch.Tensor]:
        return self.tensors

    def to(self, *args: Any, **kwargs: Any) -> "DuckNestedTensor":
        return DuckNestedTensor([t.to(*args, **kwargs) for t in self.tensors])

    def cpu(self) -> "DuckNestedTensor":
        return self.to(device="cpu")

    @property
    def shape(self) -> torch.Size:
        return self.tensors[0].shape

    @property
    def ndim(self) -> int:
        return max((t.ndim for t in self.tensors), default=0)

    @property
    def device(self) -> torch.device:
        return self.tensors[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.tensors[0].dtype

    def __repr__(self) -> str:
        return f"DuckNestedTensor({[tuple(t.shape) for t in self.tensors]!r})"


def _resolve_nested_tensor_cls(prefer_comfy: bool = True) -> type:
    if prefer_comfy:
        try:
            from comfy.nested_tensor import NestedTensor  # type: ignore
            return NestedTensor
        except Exception:
            pass
    return DuckNestedTensor


def make_nested_av_latent(
    *,
    batch: int = 1,
    vid_channels: int = 4,
    lt: int = 4,
    lh: int = 6,
    lw: int = 8,
    aud_channels: int = 32,
    aud_stereo: int = 2,
    aud_len: int = 16,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    prefer_comfy: bool = True,
) -> Any:
    """Create a real-contract ComfyUI NestedTensor AV latent `[video_5d, audio_4d_stereo]`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    video_5d = torch.randn((batch, vid_channels, lt, lh, lw), generator=gen, dtype=dtype)
    audio_4d = torch.randn((batch, aud_channels, aud_stereo, aud_len), generator=gen, dtype=dtype)
    nt_cls = _resolve_nested_tensor_cls(prefer_comfy=prefer_comfy)
    return nt_cls([video_5d, audio_4d])


def make_packed_av_latent(
    *,
    batch: int = 1,
    vid_channels: int = 4,
    lt: int = 4,
    lh: int = 6,
    lw: int = 8,
    aud_channels: int = 32,
    aud_stereo: int = 2,
    aud_len: int = 16,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> Tuple[torch.Tensor, List[Tuple[int, ...]]]:
    """Create a flat packed 3D AV latent `(B, 1, N_v + N_a)` + `latent_shapes` mirroring live ComfyUI H3."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    v_shape = (int(batch), int(vid_channels), int(lt), int(lh), int(lw))
    a_shape = (int(batch), int(aud_channels), int(aud_stereo), int(aud_len))
    video_5d = torch.randn(v_shape, generator=gen, dtype=dtype)
    audio_4d = torch.randn(a_shape, generator=gen, dtype=dtype)
    packed = torch.cat([video_5d.reshape(int(batch), 1, -1), audio_4d.reshape(int(batch), 1, -1)], dim=-1)
    return packed, [v_shape, a_shape]


def make_comfy_audio_32khz(
    *,
    duration_s: float = 2.4,
    sample_rate: int = 32000,
    channels: int = 2,
) -> Dict[str, Any]:
    """Create a deterministic 32 kHz stereo ComfyUI `AUDIO` dict with pulsed bass energy."""
    n_samples = int(round(float(duration_s) * int(sample_rate)))
    t = torch.arange(n_samples, dtype=torch.float32) / float(sample_rate)
    # 100 Hz bass modulated by a 2 Hz beat envelope (clean spectral peak in bass band)
    env = 0.5 * (1.0 + torch.sin(2.0 * math.pi * 2.0 * t))
    mono = (0.8 * env * torch.sin(2.0 * math.pi * 100.0 * t)).unsqueeze(0)
    waveform = mono.repeat(int(channels), 1).unsqueeze(0).contiguous()  # [1, C, S]
    return {"waveform": waveform, "sample_rate": int(sample_rate)}


def make_sam2_720p_mask(
    *,
    num_frames: int = 56,
    height: int = 768,
    width: int = 1344,
    spatial_only_2d: bool = False,
) -> torch.Tensor:
    """Create a pixel-space SAM2/SAM3 `MASK` tensor (`[F_pix, 768, 1344]` or `[768, 1344]`)."""
    if spatial_only_2d:
        m = torch.zeros((height, width), dtype=torch.float32)
        m[height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4] = 1.0
        return m
    m = torch.zeros((int(num_frames), height, width), dtype=torch.float32)
    h0, h1 = height // 4, (3 * height) // 4
    w_box = width // 3
    for f in range(int(num_frames)):
        x0 = int((f / max(1, int(num_frames) - 1)) * (width - w_box))
        m[f, h0:h1, x0 : x0 + w_box] = 1.0
    return m


class _MiniH3Attn:
    """Minimal H3 attention stub matching `blocks[i].attn` contract."""

    def __init__(self, heads: int = 4, head_dim: int = 128) -> None:
        self.heads = heads
        self.head_dim = head_dim

    def forward(self, x: Any, rope_freqs: Any = None, transformer_options: Optional[Dict[str, Any]] = None) -> Any:
        return x


def _clone_model_options(opts: Dict[str, Any]) -> Dict[str, Any]:
    """Mirror ComfyUI `comfy.model_patcher.create_model_options_clone` (recursive dict/list shallow copy)."""
    out: Dict[str, Any] = {}
    for k, v in opts.items():
        if isinstance(v, dict):
            out[k] = _clone_model_options(v)
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


class RealContractModelPatcher:
    """Lightweight CPU ModelPatcher mirroring ComfyUI cloning, wrapper chaining & CFG calls."""

    def __init__(self, num_blocks: int = 2, heads: int = 4, head_dim: int = 128) -> None:
        self.model_options: Dict[str, Any] = {}
        self.object_patches: Dict[str, Any] = {}
        blocks = [SimpleNamespace(attn=_MiniH3Attn(heads=heads, head_dim=head_dim)) for _ in range(num_blocks)]
        self.model = SimpleNamespace(diffusion_model=SimpleNamespace(blocks=blocks))

    def clone(self) -> "RealContractModelPatcher":
        cloned = RealContractModelPatcher.__new__(RealContractModelPatcher)
        cloned.model_options = _clone_model_options(self.model_options)
        cloned.object_patches = dict(self.object_patches)
        cloned.model = self.model
        return cloned

    def set_model_unet_function_wrapper(self, wrapper: Any) -> None:
        self.model_options["model_function_wrapper"] = wrapper

    def add_object_patch(self, key: str, value: Any) -> None:
        self.object_patches[key] = value

    def invoke_unet(
        self,
        apply_model: Callable[..., Any],
        x_in: Any,
        sigma: float,
        *,
        cond_or_uncond: Sequence[int],
        c_extra: Optional[Dict[str, Any]] = None,
    ) -> Any:
        ts = torch.tensor([float(sigma)], dtype=torch.float32)
        c_dict = dict(c_extra or {})
        c_dict.setdefault("transformer_options", {})
        params: Dict[str, Any] = {
            "input": x_in,
            "timestep": ts,
            "c": c_dict,
            "cond_or_uncond": list(cond_or_uncond),
        }
        wrapper = self.model_options.get("model_function_wrapper")
        if wrapper is not None:
            return wrapper(apply_model, params)
        return apply_model(x_in, ts, **c_dict)

    def run_cfg_step(
        self,
        apply_model: Callable[..., Any],
        x_in: Any,
        sigma: float,
        *,
        batched: bool = False,
        c_extra: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, ...]:
        """Run realistic ComfyUI CFG calls: `cond_or_uncond=[1]` (neg) -> `[0]` (pos) or `[1, 0]`."""
        if batched:
            return (self.invoke_unet(apply_model, x_in, sigma, cond_or_uncond=[1, 0], c_extra=c_extra),)
        v_neg = self.invoke_unet(apply_model, x_in, sigma, cond_or_uncond=[1], c_extra=c_extra)
        v_pos = self.invoke_unet(apply_model, x_in, sigma, cond_or_uncond=[0], c_extra=c_extra)
        return (v_neg, v_pos)
