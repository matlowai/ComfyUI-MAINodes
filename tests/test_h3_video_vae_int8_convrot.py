# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only unit test suite for `MiniMaxH3Int8ConvRotVAELoader` & `h3_video_vae_int8_convrot.py`.

Run with:
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 pytest -W error tests/test_h3_video_vae_int8_convrot.py
"""
from __future__ import annotations

import json
import logging
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

PACK_ROOT = Path(__file__).resolve().parent.parent
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

import h3_video_vae_int8_convrot as vae_mod  # noqa: E402


# =============================================================================
# Synthetic MiniMax-H3 Video VAE Checkpoint Builders (Tiny, < 10 MB RAM, CPU)
# =============================================================================

def _build_synthetic_h3_vae_checkpoint(
    path: Path,
    *,
    mode: str = "int8_convrot",
    include_encoder: bool = True,
    num_layers: int = 2,
    dim: int = 64,
    heads: int = 4,
    dim_head: int = 16,
    in_channels: int = 24,
    out_channels: int = 3,
    patch_size: int = 4,
    patch_size_t: int = 4,
    group_size: int = 16,
    seed: int = 20261220,
) -> Path:
    """Create a schema-faithful MiniMax-H3 Video VAE safetensors checkpoint for fast CPU tests."""
    gen = torch.Generator().manual_seed(seed)
    tensors: Dict[str, torch.Tensor] = {}

    tensors["latents_mean"] = torch.tensor(vae_mod.LATENTS_MEAN[:in_channels], dtype=torch.float32)
    tensors["latents_std"] = torch.tensor(vae_mod.LATENTS_STD[:in_channels], dtype=torch.float32)

    tensors["post_quant_conv.weight"] = (torch.randn((in_channels, in_channels, 1, 1, 1), generator=gen) * 0.05).half()
    tensors["post_quant_conv.bias"] = (torch.randn((in_channels,), generator=gen) * 0.01).half()

    tensors["decoder.x_embedder.weight"] = (torch.randn((dim, in_channels), generator=gen) * 0.05).half()
    tensors["decoder.x_embedder.bias"] = (torch.randn((dim,), generator=gen) * 0.01).half()
    tensors["decoder.register_tokens"] = (torch.randn((1, 4, dim), generator=gen) * 0.02).half()
    tensors["decoder.mask_token"] = torch.zeros((1, 1, dim), dtype=torch.float16)
    tensors["decoder.norm_out.weight"] = torch.ones((dim,), dtype=torch.float16)
    tensors["decoder.norm_out.bias"] = torch.zeros((dim,), dtype=torch.float16)
    proj_out_dim = out_channels * patch_size_t * patch_size * patch_size
    tensors["decoder.proj_out.weight"] = (torch.randn((proj_out_dim, dim), generator=gen) * 0.05).half()
    tensors["decoder.proj_out.bias"] = (torch.randn((proj_out_dim,), generator=gen) * 0.01).half()

    comfy_quant_payload = json.dumps(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group_size}
    ).encode("utf-8")
    comfy_quant_tensor = torch.tensor(list(comfy_quant_payload), dtype=torch.uint8)

    def add_linear(prefix: str, in_f: int, out_f: int) -> None:
        w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.04
        b = torch.randn((out_f,), generator=gen, dtype=torch.float32) * 0.01
        if mode == "int8_convrot":
            w_q, w_s = vae_mod.quantize_linear_int8_convrot(w, group_size=group_size)
            tensors[f"{prefix}.weight"] = w_q
            tensors[f"{prefix}.weight_scale"] = w_s
            tensors[f"{prefix}.bias"] = b
            tensors[f"{prefix}.comfy_quant"] = comfy_quant_tensor.clone()
        else:
            tensors[f"{prefix}.weight"] = w.half()
            tensors[f"{prefix}.bias"] = b.half()

    for i in range(num_layers):
        p = f"decoder.transformer_blocks.{i}"
        tensors[f"{p}.norm1.weight"] = torch.ones((dim,), dtype=torch.float32)
        tensors[f"{p}.norm2.weight"] = torch.ones((dim,), dtype=torch.float32)
        tensors[f"{p}.scale1"] = torch.full((dim,), 0.1, dtype=torch.float32)
        tensors[f"{p}.scale2"] = torch.full((dim,), 0.1, dtype=torch.float32)
        add_linear(f"{p}.attn.to_qkv", dim, 3 * dim)
        add_linear(f"{p}.attn.to_out", dim, dim)
        add_linear(f"{p}.ff.w1", dim, 4 * dim * 2)
        add_linear(f"{p}.ff.w2", 4 * dim, dim)

    # Tiny EncoderFCN3D stored in FP32 on disk (matching real INT8-ConvRot checkpoint!)
    enc_ch = 8
    enc_ch_mult = [1, 2]
    enc_space_down = [2, 2]  # 2 * 2 = 4 == patch_size
    enc_time_down = [2, 2]   # 2 * 2 = 4 == patch_size_t
    if include_encoder:
        enc_ref = vae_mod.EncoderFCN3D(
            ch=enc_ch,
            ch_mult=tuple(enc_ch_mult),
            space_down=tuple(enc_space_down),
            time_down=tuple(enc_time_down),
            num_res_blocks=1,
            in_channels=out_channels,
            z_channels=in_channels,
            num_groups=4,
            clip_length=17,
            token_drop=3,
        )
        # Re-initialize deterministically and map exact ComfyUI safetensors key names
        with torch.no_grad():
            for p_param in enc_ref.parameters():
                p_param.copy_(torch.randn(p_param.shape, generator=gen, dtype=torch.float32) * 0.02)

        def save_c(mod: vae_mod.CausalConv3d, prefix: str) -> None:
            tensors[f"{prefix}.weight"] = mod.conv.weight.detach().float().contiguous()
            tensors[f"{prefix}.bias"] = mod.conv.bias.detach().float().contiguous()

        def save_gn(mod: vae_mod.TemporalIsolatedGroupNorm, prefix: str) -> None:
            tensors[f"{prefix}.weight"] = mod.gn.weight.detach().float().contiguous()
            tensors[f"{prefix}.bias"] = mod.gn.bias.detach().float().contiguous()

        save_c(enc_ref.conv_in, "encoder.conv_in")
        for i_l, lvl in enumerate(enc_ref.down):
            for j, blk in enumerate(lvl.block):
                p = f"encoder.down.{i_l}.block.{j}"
                save_gn(blk.norm1, f"{p}.norm1")
                save_c(blk.conv1, f"{p}.conv1")
                save_gn(blk.norm2, f"{p}.norm2")
                save_c(blk.conv2, f"{p}.conv2")
                if blk.nin_shortcut is not None:
                    save_c(blk.nin_shortcut, f"{p}.nin_shortcut")
            if hasattr(lvl, "downsample"):
                save_c(lvl.downsample.conv, f"encoder.down.{i_l}.downsample.conv")
        save_gn(enc_ref.norm_out, "encoder.norm_out")
        save_c(enc_ref.conv_out, "encoder.conv_out")
        tensors["quant_conv.weight"] = enc_ref.quant_conv.weight.detach().float().contiguous()
        tensors["quant_conv.bias"] = enc_ref.quant_conv.bias.detach().float().contiguous()

    meta_blob = {
        "latents_mean": list(vae_mod.LATENTS_MEAN[:in_channels]),
        "latents_std": list(vae_mod.LATENTS_STD[:in_channels]),
        "vae_clip_length": 17,
        "vae_token_drop": 3,
        "source_config": {
            "ch": enc_ch,
            "ch_mult": enc_ch_mult,
            "space_down": enc_space_down,
            "time_down": enc_time_down,
            "num_res_blocks": 1,
            "in_channels": out_channels,
            "out_ch": out_channels,
            "z_channels": in_channels,
            "vae_ratio": patch_size,
            "vae_ratio_t": patch_size_t,
            "vit_decoder_kwargs": {
                "heads": heads,
                "dim_head": dim_head,
                "num_layers": num_layers,
                "rope_dim_ratio": 0.75,
                "rope_theta": 100.0,
            },
        },
    }
    metadata = {
        "minimax_h3_video_vae": json.dumps(meta_blob),
        "encoder_num_groups": "4",
    }
    save_file(tensors, str(path), metadata=metadata)
    return path


# =============================================================================
# Test 1: Node Metadata, Registration & Widget Schema
# =============================================================================

def test_node_registration_and_widget_schema() -> None:
    """Verify `MiniMaxH3Int8ConvRotVAELoader` metadata, mappings, __init__.py registration & schema."""
    assert "MiniMaxH3Int8ConvRotVAELoader" in vae_mod.NODE_CLASS_MAPPINGS
    assert vae_mod.NODE_CLASS_MAPPINGS["MiniMaxH3Int8ConvRotVAELoader"] is vae_mod.MiniMaxH3Int8ConvRotVAELoader
    assert "MiniMaxH3Int8ConvRotVAELoader" in vae_mod.NODE_DISPLAY_NAME_MAPPINGS

    cls = vae_mod.MiniMaxH3Int8ConvRotVAELoader
    assert cls.RETURN_TYPES == ("VAE",)
    assert cls.RETURN_NAMES == ("vae",)
    assert cls.FUNCTION == "load_vae"
    assert cls.CATEGORY == "MAINodes/Quantization"

    schema = cls.INPUT_TYPES()
    req = schema["required"]
    opt = schema["optional"]

    assert "vae_name" in req
    assert req["compile_backend"][0] == [
        "auto_compile",
        "aot_inductor_cache",
        "eager_int8_slow_optin",
    ]
    assert req["compile_backend"][1]["default"] == "auto_compile"

    assert opt["fallback_policy"][0] == ["error_or_fp16", "allow_slow_eager_int8"]
    assert opt["fallback_policy"][1]["default"] == "error_or_fp16"
    assert opt["allow_slow_eager_int8"][0] == "BOOLEAN"
    assert opt["allow_slow_eager_int8"][1]["default"] is False
    assert opt["fp16_fallback_vae_name"][1]["default"] == "none"
    assert opt["aot_cache_dir"][0] == "STRING"
    assert opt["sdpa_mode"][0] == ["cudnn", "default"]
    assert opt["sdpa_mode"][1]["default"] == "cudnn"
    assert opt["tile_batch"][0] == "INT"
    assert opt["tile_batch"][1]["default"] == 1

    # Verify __init__.py registers `h3_video_vae_int8_convrot`
    init_text = (PACK_ROOT / "__init__.py").read_text(encoding="utf-8")
    assert '"h3_video_vae_int8_convrot"' in init_text


# =============================================================================
# Test 2: INT8-ConvRot Linear Math Parity vs FP32 / FP16 Reference
# =============================================================================

@pytest.mark.parametrize("group_size", [4, 16, 64, 256])
def test_regular_hadamard_symmetry_and_orthogonality(group_size: int) -> None:
    """Verify normalized Regular Hadamard `H_g` is symmetric and orthogonal (`H @ H^T == I`)."""
    h = vae_mod.build_regular_hadamard(group_size, device="cpu", dtype=torch.float32)
    assert h.shape == (group_size, group_size)
    assert float((h - h.t()).abs().max().item()) < 1e-6
    eye = torch.eye(group_size, dtype=torch.float32)
    assert float((h @ h.t() - eye).abs().max().item()) < 1e-5


def test_regular_hadamard_rejects_non_power_of_4() -> None:
    for bad in (0, 2, 8, 12, 32, 128):
        with pytest.raises(ValueError, match="power of 4"):
            vae_mod.build_regular_hadamard(bad)


def test_int8_convrot_linear_math_parity_vs_fp32_and_fp16() -> None:
    """Verify `INT8ConvRotLinear` matches dense FP32/FP16 reference tightly even with channel outliers."""
    gen = torch.Generator().manual_seed(42)
    in_f, out_f, g = 256, 128, 256
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.05
    # Inject strong channel outliers (where ConvRot H_256 shines!)
    w[:, 7] *= 15.0
    w[:, 113] *= -12.0
    b = torch.randn((out_f,), generator=gen, dtype=torch.float32) * 0.02

    w_q, w_s = vae_mod.quantize_linear_int8_convrot(w, group_size=g)
    assert w_q.dtype == torch.int8
    assert w_s.dtype == torch.float32
    assert w_s.shape == (out_f, 1)

    layer = vae_mod.INT8ConvRotLinear(w_q, w_s, b, group_size=g, compute_dtype=torch.float16)
    # Non-persistent h_mat buffer check
    assert "h_mat" in layer._buffers
    assert "h_mat" not in layer.state_dict()
    assert "weight" in layer.state_dict()
    assert "weight_scale" in layer.state_dict()

    # Guard precision-critical float32 weight_scale against .to(torch.float16)
    layer.to(torch.float16)
    assert layer.weight.dtype == torch.int8
    assert layer.weight_scale.dtype == torch.float32
    assert layer.h_mat.dtype == torch.float16
    assert layer.bias is not None and layer.bias.dtype == torch.float16

    # Activation tensor with outlier channel
    x = torch.randn((2, 17, in_f), generator=gen, dtype=torch.float32) * 0.5
    x[..., 7] *= 10.0

    y_ref_fp32 = F.linear(x, w, b)
    y_ref_fp16 = F.linear(x.half(), w.half(), b.half()).float()
    y_i8 = layer(x.half()).float()

    # Check high cosine similarity & SQNR (> 35 dB) vs both FP32 and FP16
    for ref_name, y_ref in (("fp32", y_ref_fp32), ("fp16", y_ref_fp16)):
        cos = float(F.cosine_similarity(y_i8.reshape(1, -1), y_ref.reshape(1, -1)).item())
        mse = float(((y_i8 - y_ref) ** 2).mean().item())
        sig = float((y_ref**2).mean().item())
        sqnr_db = 10.0 * torch.log10(torch.tensor(sig / max(mse, 1e-12))).item()
        assert cos > 0.9995, f"{ref_name} cosine_sim={cos} too low"
        assert sqnr_db > 35.0, f"{ref_name} SQNR={sqnr_db:.2f} dB too low"

    # Verify dequantize_weight reconstructs W closely
    w_deq = layer.dequantize_weight(dtype=torch.float32)
    w_cos = float(F.cosine_similarity(w_deq.reshape(1, -1), w.reshape(1, -1)).item())
    assert w_cos > 0.999


# =============================================================================
# Test 3: Law #1 — B=1 Single-Graph & Upstream Clip-Level T=7 Padding
# =============================================================================

def test_law1_clip_level_t7_padding_and_single_graph_tile_shapes(tmp_path: Path) -> None:
    """Verify upstream clip-level T=7 padding across non-aligned clips and B=1 tile shape invariance."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=16,
        patch_size_t=4,
    )
    ok_preflight = lambda **_kw: vae_mod.CompilePreflightResult(
        ok=True, reason="ok", has_int_mm=True, has_inductor=True, has_aoti_load=True, has_aoti_package=True
    )
    vae = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="auto_compile",
        device="cpu",
        preflight_fn=ok_preflight,
    )
    model = vae.first_stage_model

    # Verify Law #1 defaults
    assert model.tile_batch == 1
    assert model._lazy_compile is True
    assert model._compile_dynamic is False
    assert model._compile_mode == "default"
    assert model.canonical_tile_shape == (1, 24, 7, 16, 16)

    # Verify exact upstream clip-level temporal padding math (matching Table 219o Gate 1)
    assert model._decode_temporal_chunks(2) == (5, 1)    # z=2 -> pad=5 -> T=7, 1 chunk
    assert model._decode_temporal_chunks(7) == (0, 1)    # z=7 -> pad=0 -> T=7, 1 chunk
    assert model._decode_temporal_chunks(15) == (2, 3)   # 832x480x49f-target -> pad=2 -> 3 chunks of T=7 -> 51f
    assert model._decode_temporal_chunks(22) == (0, 4)   # 73f -> pad=0 -> 4 chunks of T=7
    assert model._decode_temporal_chunks(37) == (0, 7)   # 124f -> pad=0 -> 7 chunks of T=7

    assert model.decode_output_frames(1) == 1
    assert model.decode_output_frames(7) == 22
    assert model.decode_output_frames(15) == 51
    assert model.decode_output_frames(22) == 73
    assert model.decode_output_frames(37) == 124

    # Decode two distinct workloads sequentially (non-aligned z=2 with pad=5, and z=15 with pad=2)
    # on 256x256 (H_lat=16, W_lat=16) and 384x256 (H_lat=24, W_lat=16 -> 2x1 tiles of 16x16)!
    gen = torch.Generator().manual_seed(77)
    for z_t, z_h, z_w, exp_f in ((2, 16, 16, 5), (15, 24, 16, 51)):
        model.seen_tile_shapes.clear()
        z = torch.randn((1, 24, z_t, z_h, z_w), generator=gen, dtype=torch.float32)
        out = vae.decode(z)  # [1, F, H, W, 3]
        assert out.shape == (1, exp_f, z_h * 16, z_w * 16, 3)
        assert out.dtype == torch.float32
        assert float(out.min().item()) >= 0.0 and float(out.max().item()) <= 1.0
        # EVERY single tile must be exact canonical (1, 24, 7, 16, 16)!
        assert set(model.seen_tile_shapes) == {(1, 24, 7, 16, 16)}

    # Still frame (z_len == 1) works cleanly too
    z1 = torch.randn((1, 24, 1, 16, 16), generator=gen, dtype=torch.float32)
    out1 = vae.decode(z1)
    assert out1.shape == (1, 1, 256, 256, 3)


# =============================================================================
# Test 4: Law #2 — Non-Persistent RoPE Buffers & object.__setattr__ Offload Lifecycle
# =============================================================================

def test_law2_non_persistent_rope_and_compiled_stack_offload_lifecycle(tmp_path: Path) -> None:
    """Verify non-persistent `(7, 16, 16)` RoPE buffers, `object.__setattr__` compiled stack,
    zero duplicate module visits, and zero recompiles across 5 offload cycles + Diag 6."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8_g2.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=16,
        patch_size_t=4,
    )
    ok_preflight = lambda **_kw: vae_mod.CompilePreflightResult(
        ok=True, reason="ok", has_int_mm=True, has_inductor=True, has_aoti_load=True, has_aoti_package=True
    )
    vae = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="auto_compile",
        device="cpu",
        preflight_fn=ok_preflight,
    )
    model = vae.first_stage_model

    # 1. Verify (7, 16, 16) RoPE buffers are registered as NON-PERSISTENT buffers (0 B leak on .to('cpu'))
    assert "rope_cos_7_16_16" in model._buffers
    assert "rope_sin_7_16_16" in model._buffers
    assert "rope_cos_7_16_16" not in model.state_dict()
    assert "rope_sin_7_16_16" not in model.state_dict()
    assert model.rope_cos_7_16_16.shape == (1, 7 * 16 * 16 + 5, 1, 6)  # dim_head=16, rot_dim=12 -> half=6
    assert model.rope_cos_7_16_16.dtype == torch.float16

    # Verify zero leftover meta tensors after meta-skeleton load!
    for name, p in model.named_parameters():
        assert p.device.type != "meta", f"Parameter {name} still on meta device!"
    for name, b in model.named_buffers():
        assert b.device.type != "meta", f"Buffer {name} still on meta device!"

    # 2. Trigger _ensure_compiled with an instrumented mock compiler (CPU-only, deterministic)
    compile_calls = [0]

    def _mock_compiler(mod: nn.Module, *, mode: str, dynamic: bool) -> Any:
        compile_calls[0] += 1
        assert mode == "default"
        assert dynamic is False
        assert isinstance(mod, vae_mod._BlockStack)
        return mod

    model._ensure_compiled(compiler_fn=_mock_compiler)
    assert compile_calls[0] == 1
    assert model._compile_count == 1
    assert "_block_stack" not in model._modules
    assert "_compiled_blocks" not in model._modules
    assert model._block_stack.blocks is model.blocks

    # Verify named_modules does NOT double-visit `blocks`
    block_ids = [id(m) for m in model.modules() if isinstance(m, vae_mod.ViT3DBlock)]
    assert len(block_ids) == len(set(block_ids)) == model.num_layers

    # 3. 5 offload/reload cycles + Diag 6 (param.data & _buffers reassignment)
    gen = torch.Generator().manual_seed(99)
    z = torch.randn((1, 24, 7, 16, 16), generator=gen, dtype=torch.float32)
    ref_out = vae.decode(z)

    for _cycle in range(5):
        vae.patcher.unpatch_model(torch.device("cpu"))
        vae.patcher.load(torch.device("cpu"))
        # Calling _ensure_compiled again must be a no-op (0 recompiles!)
        model._ensure_compiled(compiler_fn=_mock_compiler)
        out = vae.decode(z)
        assert torch.equal(out, ref_out)

    # Diag 6: ComfyUI partially_unload simulation (per-module param.data & _buffers reassignment)
    for m in model.modules():
        for pname, p in list(m._parameters.items()):
            if p is not None:
                p.data = p.data.to("cpu")
        for bname, b in list(m._buffers.items()):
            if b is not None:
                m._buffers[bname] = b.to("cpu")
    model._ensure_compiled(compiler_fn=_mock_compiler)
    out_d6 = vae.decode(z)
    assert torch.equal(out_d6, ref_out)
    assert compile_calls[0] == 1
    assert model._compile_count == 1
    assert "_block_stack" not in model._modules
    assert "_compiled_blocks" not in model._modules


# =============================================================================
# Test 5: Law #3 — Strict Startup Preflight (ZERO Silent 0.70x Eager Regression)
# =============================================================================

def test_law3_fail_closed_preflight_and_fallback_policies(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify strict preflight blocks silent 0.70x eager INT8, supports FP16 fallback & explicit opt-in."""
    int8_ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
    )
    fp16_ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_fp16.safetensors",
        mode="fp16",
        include_encoder=False,
        patch_size=4,
    )

    fail_preflight = lambda **_kw: vae_mod.CompilePreflightResult(
        ok=False,
        reason="ImportError: No module named 'triton'",
        has_int_mm=True,
        has_inductor=True,
        has_aoti_load=False,
        has_aoti_package=False,
        cuda_available=False,
    )

    # 1. Default fail-closed: refuses silent 0.70x eager INT8!
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="MAINodes.h3_video_vae_int8_convrot"):
        with pytest.raises(RuntimeError, match="0.70x"):
            vae_mod.load_h3_int8_convrot_vae(
                int8_ckpt,
                compile_backend="auto_compile",
                fallback_policy="error_or_fp16",
                allow_slow_eager_int8=False,
                device="cpu",
                preflight_fn=fail_preflight,
            )
    assert any("0.70x" in rec.message for rec in caplog.records)

    # 2. Companion FP16 fallback succeeds cleanly with explicit warning!
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="MAINodes.h3_video_vae_int8_convrot"):
        vae_fp16 = vae_mod.load_h3_int8_convrot_vae(
            int8_ckpt,
            compile_backend="auto_compile",
            fallback_policy="error_or_fp16",
            allow_slow_eager_int8=False,
            fp16_fallback_vae_path=fp16_ckpt,
            device="cpu",
            preflight_fn=fail_preflight,
        )
    assert vae_fp16.first_stage_model.decoder_mode == "fp16"
    assert vae_fp16.first_stage_model.compile_backend == "fp16_fallback"
    assert vae_fp16.first_stage_model._lazy_compile is False
    assert isinstance(vae_fp16.first_stage_model.blocks[0].to_qkv, nn.Linear)
    assert any("Falling back cleanly to companion FP16 VAE" in rec.message for rec in caplog.records)
    z_small = torch.randn((1, 24, 2, 4, 4))
    out_fp16 = vae_fp16.decode(z_small)
    assert out_fp16.shape == (1, 5, 16, 16, 3)

    # 3. Explicit user opt-in (`allow_slow_eager_int8=True`) logs 0.70x warning & runs eager INT8
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="MAINodes.h3_video_vae_int8_convrot"):
        vae_optin = vae_mod.load_h3_int8_convrot_vae(
            int8_ckpt,
            compile_backend="auto_compile",
            fallback_policy="error_or_fp16",
            allow_slow_eager_int8=True,
            device="cpu",
            preflight_fn=fail_preflight,
        )
    assert vae_optin.first_stage_model.decoder_mode == "int8_convrot"
    assert vae_optin.first_stage_model.compile_backend == "eager_int8_slow_optin"
    assert vae_optin.first_stage_model._lazy_compile is False
    assert any("0.70x" in rec.message for rec in caplog.records)

    # 4. Direct `compile_backend="eager_int8_slow_optin"` logs 0.70x warning explicitly
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="MAINodes.h3_video_vae_int8_convrot"):
        vae_direct_eager = vae_mod.load_h3_int8_convrot_vae(
            int8_ckpt,
            compile_backend="eager_int8_slow_optin",
            device="cpu",
        )
    assert vae_direct_eager.first_stage_model._lazy_compile is False
    assert any("0.70x" in rec.message for rec in caplog.records)


def test_law3_preflight_narrow_exception_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify preflight catches ONLY `(ImportError, RuntimeError)` and does not swallow bugs."""
    # RuntimeError on CUDA unavailable is caught cleanly
    res = vae_mod.run_triton_inductor_preflight(device=torch.device("cuda:0"), require_cuda=True)
    assert res.ok is False
    assert "RuntimeError" in res.reason

    # Unexpected TypeError inside torch.compile check must NOT be swallowed
    monkeypatch.setattr(torch, "compile", lambda *a, **k: None)
    import builtins

    real_import = builtins.__import__

    def _boom_type_error(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "triton":
            raise TypeError("unexpected internal bug")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _boom_type_error)
    with pytest.raises(TypeError, match="unexpected internal bug"):
        vae_mod.run_triton_inductor_preflight(device=torch.device("cpu"), require_cuda=False)


# =============================================================================
# Test 6: Law #4 — Lazy FP16 EncoderFCN3D Only on encode() + Clean Offload
# =============================================================================

def test_law4_lazy_fp16_encoder_only_on_encode_and_clean_offload(tmp_path: Path) -> None:
    """Verify T2V pays 0 B encoder RAM/VRAM; I2V/V2V lazily loads FP16 encoder and offloads cleanly."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8_with_enc.safetensors",
        mode="int8_convrot",
        include_encoder=True,
        patch_size=4,
        patch_size_t=4,
    )
    vae = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="eager_int8_slow_optin",
        device="cpu",
    )
    model = vae.first_stage_model

    # 1. T2V startup: ZERO encoder tensors loaded!
    assert model.encoder is None
    assert model._encoder_load_count == 0
    assert model._encoder_offload_count == 0
    assert not any(k.startswith("encoder.") or k.startswith("quant_conv.") for k in model.state_dict())

    # Decode-only never loads encoder
    z_in = torch.randn((1, 24, 2, 4, 4), dtype=torch.float32)
    _ = vae.decode(z_in)
    assert model.encoder is None
    assert model._encoder_load_count == 0

    # 2. First encode() (ComfyUI IMAGE [F, H, W, 3] in [0, 1]) lazily loads FP16 encoder & offloads!
    gen = torch.Generator().manual_seed(321)
    img_17f = torch.rand((17, 16, 16, 3), generator=gen, dtype=torch.float32)
    lat_17f = vae.encode(img_17f)
    assert lat_17f.shape == (1, 24, 2, 4, 4)  # 17f -> 5 tokens - token_drop(3) = 2 latents; 16/4=4
    assert torch.isfinite(lat_17f).all()
    assert model._encoder_load_count == 1
    assert model._encoder_offload_count == 1
    assert model._last_encoder_dtype == torch.float16
    assert model.encoder is None  # Offloaded cleanly after encode!

    # 3. Single-frame encode() + RGBA alpha cropping check
    img_1f_rgba = torch.rand((1, 18, 18, 4), generator=gen, dtype=torch.float32)
    lat_1f = vae.encode(img_1f_rgba)
    assert lat_1f.shape == (1, 24, 1, 4, 4)  # 18 cropped to 16 -> /4 = 4; 4ch stripped to 3ch
    assert model._encoder_load_count == 2
    assert model._encoder_offload_count == 2
    assert model.encoder is None

    # 4. Verify encode() matches direct load_lazy_fp16_encoder bit-for-bit
    enc_direct = vae_mod.load_lazy_fp16_encoder(ckpt, device="cpu", dtype=torch.float16)
    for p in enc_direct.parameters():
        assert p.dtype == torch.float16
    lat_tiled = vae.encode_tiled(img_17f)
    assert torch.equal(lat_tiled, lat_17f)

    # 5. Decoder-only checkpoint fails cleanly on encode()
    dec_only_ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8_dec_only.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
    )
    vae_dec_only = vae_mod.load_h3_int8_convrot_vae(
        dec_only_ckpt,
        compile_backend="eager_int8_slow_optin",
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="does not contain EncoderFCN3D weights"):
        vae_dec_only.encode(img_17f)


# =============================================================================
# Test 7: Law #5 — AOTInductor `.pt2` Local Cache Keying & Lifecycle
# =============================================================================

def test_law5_aoti_cache_keying_and_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `.pt2` cache keying (`sm_arch + torch_version + os + header_fp`), cached load & offload."""
    ckpt_a = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "vae_a.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
        seed=1,
    )
    ckpt_b = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "vae_b.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
        dim=64,
        num_layers=3,
        seed=2,
    )

    k_sm120 = vae_mod.build_aoti_cache_key(ckpt_a, sm_arch="sm_120", torch_version="2.13.0+cu130", os_name="linux", machine="x86_64")
    k_sm89 = vae_mod.build_aoti_cache_key(ckpt_a, sm_arch="sm_89", torch_version="2.13.0+cu130", os_name="linux", machine="x86_64")
    k_torch214 = vae_mod.build_aoti_cache_key(ckpt_a, sm_arch="sm_120", torch_version="2.14.0+cu132", os_name="linux", machine="x86_64")
    k_win = vae_mod.build_aoti_cache_key(ckpt_a, sm_arch="sm_120", torch_version="2.13.0+cu130", os_name="win32", machine="AMD64")
    k_ckpt_b = vae_mod.build_aoti_cache_key(ckpt_b, sm_arch="sm_120", torch_version="2.13.0+cu130", os_name="linux", machine="x86_64")

    assert "sm_120" in k_sm120
    assert "2.13.0" in k_sm120
    assert "linux" in k_sm120
    assert len({k_sm120, k_sm89, k_torch214, k_win, k_ckpt_b}) == 5

    # Pre-populated .pt2 cache path allows loading even when Triton compiler preflight is False,
    # as long as aoti_load_package is available!
    cache_dir = tmp_path / "aoti_cache"
    info_a = vae_mod.inspect_h3_vae_checkpoint(ckpt_a)
    expected_pt2 = vae_mod.resolve_aoti_cache_path(
        ckpt_a,
        cache_dir=cache_dir,
        group_size=int(info_a["group_size"]),
        tile_shape=(1, 24, 7, 16, 16),
        device=torch.device("cpu"),
        header_fingerprint=str(info_a["header_fingerprint"]),
    )
    expected_pt2.parent.mkdir(parents=True, exist_ok=True)
    expected_pt2.write_bytes(b"mock-pt2")

    load_only_preflight = lambda **_kw: vae_mod.CompilePreflightResult(
        ok=False,
        reason="ImportError: No module named 'triton'",
        has_int_mm=True,
        has_inductor=True,
        has_aoti_load=True,
        has_aoti_package=False,
    )
    vae_aoti = vae_mod.load_h3_int8_convrot_vae(
        ckpt_a,
        compile_backend="aot_inductor_cache",
        aot_cache_dir=cache_dir,
        device="cpu",
        preflight_fn=load_only_preflight,
    )
    model = vae_aoti.first_stage_model
    assert model.compile_backend == "aot_inductor_cache"
    assert model._aoti_cache_path == expected_pt2

    # Mock load_aoti_tile_package and verify build-skip on hit + clean unload on CPU offload
    loads = [0]
    sentinel_runner = lambda z: z

    def _mock_load_pkg(p: Path | str) -> Any:
        assert Path(p) == expected_pt2
        loads[0] += 1
        return sentinel_runner

    monkeypatch.setattr(vae_mod, "load_aoti_tile_package", _mock_load_pkg)
    runner = model._ensure_aoti_runner(torch.device("cpu"))
    assert runner is sentinel_runner
    assert loads[0] == 1
    assert model._aoti_load_count == 1
    assert model._aoti_build_count == 0
    assert "_aoti_runner" not in model._modules

    # Offloading to CPU releases the AOTI C++ runner cleanly
    model.to("cpu")
    assert model._aoti_runner is None

    # When .pt2 does NOT exist and has_aoti_package is False, fail closed!
    expected_pt2.unlink()
    with pytest.raises(RuntimeError, match="0.70x"):
        vae_mod.load_h3_int8_convrot_vae(
            ckpt_a,
            compile_backend="aot_inductor_cache",
            aot_cache_dir=cache_dir,
            device="cpu",
            preflight_fn=load_only_preflight,
        )


# =============================================================================
# Test 8: Genuine ComfyUI `comfy.sd.VAE` Integration & Node Execution
# =============================================================================

def test_genuine_comfy_vae_contract_and_node_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify genuine `comfy.sd.VAE` instance creation when ComfyUI is present + end-to-end node call."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8_comfy.safetensors",
        mode="int8_convrot",
        include_encoder=True,
        patch_size=4,
    )

    # 1. Standalone node execution via direct path
    node = vae_mod.MiniMaxH3Int8ConvRotVAELoader()
    (vae_standalone,) = node.load_vae(
        vae_name=str(ckpt),
        compile_backend="eager_int8_slow_optin",
    )
    assert isinstance(vae_standalone, vae_mod.StandaloneComfyVAE)
    assert vae_standalone.latent_channels == 24
    assert vae_standalone.latent_dim == 3
    assert vae_standalone.output_channels == 3
    assert vae_standalone.spacial_compression_decode() == 4
    assert vae_standalone.spacial_compression_encode() == 4
    assert vae_standalone.temporal_compression_decode() == 3
    assert vae_standalone.handles_tiling is True
    assert vae_standalone.is_dynamic() is False
    assert vae_standalone.model_size() > 0
    assert vae_standalone.prepare_decode((1, 24, 2, 4, 4)) >= 1
    cloned = vae_standalone.clone()
    assert cloned is not vae_standalone
    assert cloned.first_stage_model is vae_standalone.first_stage_model

    # 2. Inject realistic fake `comfy.sd.VAE`, `comfy.model_patcher.ModelPatcher`, `comfy.model_management`
    class FakeComfyModelPatcher:
        def __init__(self, model: nn.Module, load_device: Any, offload_device: Any) -> None:
            self.model = model
            self.load_device = load_device
            self.offload_device = offload_device

        def is_dynamic(self) -> bool:
            return False

        def clone(self) -> "FakeComfyModelPatcher":
            return FakeComfyModelPatcher(self.model, self.load_device, self.offload_device)

    class FakeComfyVAE:
        def __init__(self, no_init: bool = False) -> None:
            assert no_init is True

        def model_size(self) -> int:
            if self.size is not None:
                return self.size
            self.size = sum(t.nbytes for t in self.first_stage_model.state_dict().values())
            return self.size

        def clone(self) -> "FakeComfyVAE":
            n = FakeComfyVAE(no_init=True)
            for attr in (
                "first_stage_model",
                "memory_used_encode",
                "memory_used_decode",
                "downscale_ratio",
                "upscale_ratio",
                "latent_channels",
                "latent_dim",
                "output_channels",
                "pad_channel_value",
                "process_input",
                "process_output",
                "working_dtypes",
                "disable_offload",
                "not_video",
                "size",
                "downscale_index_formula",
                "upscale_index_formula",
                "extra_1d_channel",
                "crop_input",
                "handles_tiling",
                "format_encoded",
                "audio_sample_rate",
                "device",
                "vae_dtype",
                "output_device",
            ):
                setattr(n, attr, getattr(self, attr))
            n.patcher = self.patcher.clone()
            return n

    fake_comfy = types.ModuleType("comfy")
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.vae_device = lambda: torch.device("cpu")  # type: ignore[attr-defined]
    fake_mm.vae_offload_device = lambda: torch.device("cpu")  # type: ignore[attr-defined]
    fake_mm.intermediate_device = lambda: torch.device("cpu")  # type: ignore[attr-defined]
    fake_mm.dtype_size = lambda dt: torch.empty((), dtype=dt).element_size()  # type: ignore[attr-defined]
    fake_mp = types.ModuleType("comfy.model_patcher")
    fake_mp.ModelPatcher = FakeComfyModelPatcher  # type: ignore[attr-defined]
    fake_sd = types.ModuleType("comfy.sd")
    fake_sd.VAE = FakeComfyVAE  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    monkeypatch.setitem(sys.modules, "comfy.model_patcher", fake_mp)
    monkeypatch.setitem(sys.modules, "comfy.sd", fake_sd)

    vae_real = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="eager_int8_slow_optin",
    )
    assert isinstance(vae_real, FakeComfyVAE)
    assert isinstance(vae_real.patcher, FakeComfyModelPatcher)
    assert vae_real.first_stage_model.current_patcher is vae_real.patcher
    assert vae_real.size > 0
    assert vae_real.memory_used_decode((1, 24, 7, 16, 16), torch.float16) > 0
    assert vae_real.memory_used_encode((1, 3, 17, 256, 256), torch.float16) > 0
    vae_cloned = vae_real.clone()
    assert isinstance(vae_cloned, FakeComfyVAE)
    assert vae_cloned.first_stage_model is vae_real.first_stage_model


def test_single_frame_causal_conv3d_and_single_tile_export_wrapper_parity(tmp_path: Path) -> None:
    """Verify `CausalConv3d` T=1 causal-zero matches explicit front-zero padding, and
    `SingleTileViT3DDecoder` matches `decode_pixels_raw` bit-for-bit on canonical `(1, 24, 7, 16, 16)`."""
    gen = torch.Generator().manual_seed(555)
    conv = vae_mod.CausalConv3d(3, 8, kernel_size=3, stride=1, padding=1).half()
    x1 = torch.randn((1, 3, 1, 8, 8), generator=gen, dtype=torch.float16)
    y_fast = conv(x1)
    x_pad = F.pad(F.pad(x1, (1, 1, 1, 1, 0, 0), mode="reflect"), (0, 0, 0, 0, 2, 0), mode="constant")
    y_ref = conv.conv(x_pad)
    assert float((y_fast - y_ref).abs().max().item()) < 1e-3

    # Verify SingleTileViT3DDecoder exact parity vs decode_pixels_raw
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8_tile.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=16,
        patch_size_t=4,
    )
    vae = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="eager_int8_slow_optin",
        device="cpu",
    )
    model = vae.first_stage_model
    tile_mod = vae_mod.SingleTileViT3DDecoder(model).eval()
    z_tile = torch.randn((1, 24, 7, 16, 16), generator=gen, dtype=torch.float16)
    with torch.inference_mode():
        y_raw = model.decode_pixels_raw(z_tile)
        y_single = tile_mod(z_tile)
    assert y_single.shape == (1, 3, 28, 256, 256)
    assert torch.equal(y_single, y_raw)


def test_apply_preserves_exact_fp32_buffer_bits_across_half_cast(tmp_path: Path) -> None:
    """SM120 regression: `.to(dtype=torch.float16)` / `.half()` must NOT destructively downcast
    `float32` `weight_scale`, `latents_mean`, `latents_std`, `pixel_mean`, `pixel_std`, or `inv_freq`
    before restoring `float32`."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_fp32_guard.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
    )
    vae = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="eager_int8_slow_optin",
        device="cpu",
    )
    model = vae.first_stage_model

    # Inject sub-FP16-precision float32 values that would be visibly corrupted by an FP16 round-trip
    int8_layers = [m for m in model.modules() if isinstance(m, vae_mod.INT8ConvRotLinear)]
    assert int8_layers
    orig_scales = []
    for idx, layer in enumerate(int8_layers):
        # 1e-4 + small fp32 mantissa bits that cannot be represented in fp16
        precise = torch.linspace(1.0001234e-4, 2.0005678e-4, layer.out_features, dtype=torch.float32).reshape(1, -1)
        layer._buffers["weight_scale"] = precise.clone()
        orig_scales.append(precise.clone())

    orig_stats = {
        name: model._buffers[name].clone()
        for name in ("inv_freq", "latents_mean", "latents_std", "pixel_mean", "pixel_std")
    }
    # Verify our test values actually lose precision under fp16 round-trip
    assert not torch.equal(orig_scales[0].half().float(), orig_scales[0])
    assert not torch.equal(orig_stats["latents_mean"].half().float(), orig_stats["latents_mean"])

    # Trigger both `.to(dtype=torch.float16)` and `.half()`
    model.to(dtype=torch.float16)
    model.half()

    for layer, expected in zip(int8_layers, orig_scales):
        assert layer.weight_scale.dtype == torch.float32
        assert torch.equal(layer.weight_scale, expected)

    for name, expected in orig_stats.items():
        buf = model._buffers[name]
        assert buf.dtype == torch.float32
        assert torch.equal(buf, expected)


def test_export_and_package_aoti_tile_uses_pt2_temp_suffix_and_atomic_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM120 PyTorch 2.13 regression: `aoti_compile_and_package` asserts `package_path.endswith('.pt2')`."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_aoti_suffix.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=16,
        patch_size_t=4,
    )
    vae = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="eager_int8_slow_optin",
        device="cpu",
    )
    model = vae.first_stage_model

    captured_pkg_paths: List[str] = []

    def _fake_export(mod: torch.nn.Module, args: Tuple[torch.Tensor, ...], strict: bool = False) -> Any:
        assert not strict
        assert len(args) == 1
        return "fake_exported_program"

    def _fake_compile_and_package(ep: Any, package_path: str) -> str:
        assert ep == "fake_exported_program"
        # Exact PyTorch 2.13 invariant: temp package_path MUST end in ".pt2"
        assert package_path.endswith(".pt2"), f"Expected .pt2 suffix, got {package_path}"
        captured_pkg_paths.append(package_path)
        Path(package_path).write_bytes(b"fake-aoti-pt2-payload")
        return package_path

    import torch._inductor as inductor_mod  # noqa: PLC0415

    monkeypatch.setattr(torch.export, "export", _fake_export)
    monkeypatch.setattr(inductor_mod, "aoti_compile_and_package", _fake_compile_and_package)

    target_pt2 = tmp_path / "cache" / "model_sm_120.pt2"
    out = vae_mod.export_and_package_aoti_tile(model, target_pt2, device="cpu")
    assert out == target_pt2
    assert target_pt2.is_file()
    assert target_pt2.read_bytes() == b"fake-aoti-pt2-payload"
    assert len(captured_pkg_paths) == 1
    assert Path(captured_pkg_paths[0]) != target_pt2
    assert not Path(captured_pkg_paths[0]).exists()  # atomically replaced & cleaned up


def test_aoti_subprocess_export_helper_propagates_error_and_builds_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_export_aoti_tile_in_subprocess` invokes Python cleanly and fails closed on non-zero exit."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_subproc.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=16,
        patch_size_t=4,
    )
    target_pt2 = tmp_path / "aoti_out" / "tile.pt2"
    seen_cmds: List[List[str]] = []

    class _FakeCompleted:
        def __init__(self, rc: int, stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = ""
            self.stderr = stderr

    def _fake_run_ok(cmd: List[str], **_kw: Any) -> _FakeCompleted:
        seen_cmds.append(cmd)
        target_pt2.parent.mkdir(parents=True, exist_ok=True)
        target_pt2.write_bytes(b"pt2-ok")
        return _FakeCompleted(0)

    monkeypatch.setattr(vae_mod.subprocess, "run", _fake_run_ok)
    out = vae_mod._export_aoti_tile_in_subprocess(
        ckpt,
        target_pt2,
        device=torch.device("cpu"),
        tile_shape=(1, 24, 7, 16, 16),
        compute_dtype=torch.float16,
    )
    assert out == target_pt2
    assert target_pt2.read_bytes() == b"pt2-ok"
    assert len(seen_cmds) == 1
    assert str(ckpt) in seen_cmds[0]
    assert str(target_pt2) in seen_cmds[0]

    def _fake_run_fail(cmd: List[str], **_kw: Any) -> _FakeCompleted:
        return _FakeCompleted(1, stderr="simulated export failure")

    monkeypatch.setattr(vae_mod.subprocess, "run", _fake_run_fail)
    with pytest.raises(RuntimeError, match="simulated export failure"):
        vae_mod._export_aoti_tile_in_subprocess(
            ckpt,
            tmp_path / "aoti_out" / "missing.pt2",
            device=torch.device("cpu"),
            tile_shape=(1, 24, 7, 16, 16),
            compute_dtype=torch.float16,
        )


# =============================================================================
# Test 9: P1-1 — AOTI Cache Fingerprint Detects Same-Arch Weight Replacement
# =============================================================================

def test_p1_1_aoti_fingerprint_detects_same_arch_weight_replacement(tmp_path: Path) -> None:
    """Verify `compute_safetensors_header_fingerprint` & `build_aoti_cache_key` invalidate on
    same-architecture re-quantized/fine-tuned checkpoints with identical header bytes & file size,
    including large (> 256 KiB) payloads mutated at 0%, 33%, 66%, or end-64KiB."""
    import struct as _struct

    # 1. Identical architecture + identical file size + identical header, different weights (seed)
    ckpt_v1 = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_v1.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
        seed=101,
    )
    ckpt_v2 = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_v2.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
        seed=202,
    )
    assert ckpt_v1.stat().st_size == ckpt_v2.stat().st_size
    with ckpt_v1.open("rb") as f1, ckpt_v2.open("rb") as f2:
        h1_len = _struct.unpack("<Q", f1.read(8))[0]
        h2_len = _struct.unpack("<Q", f2.read(8))[0]
        assert h1_len == h2_len
        assert f1.read(h1_len) == f2.read(h2_len)

    fp1 = vae_mod.compute_safetensors_header_fingerprint(ckpt_v1)
    fp2 = vae_mod.compute_safetensors_header_fingerprint(ckpt_v2)
    assert fp1 == vae_mod.compute_safetensors_header_fingerprint(ckpt_v1)
    assert fp1 != fp2
    k1 = vae_mod.build_aoti_cache_key(ckpt_v1, sm_arch="sm_120", torch_version="2.13.0", os_name="linux", machine="x86_64")
    k2 = vae_mod.build_aoti_cache_key(ckpt_v2, sm_arch="sm_120", torch_version="2.13.0", os_name="linux", machine="x86_64")
    assert k1 != k2

    # 2. Large (> 256 KiB) safetensors payload exercising the 4x 64 KiB sampled-slice path
    big_base = tmp_path / "big_base.safetensors"
    payload_t = torch.arange(512 * 1024, dtype=torch.uint8)  # 512 KiB payload (> 4 * 64 KiB)
    save_file({"w": payload_t}, str(big_base))
    base_bytes = bytearray(big_base.read_bytes())
    hdr_len = _struct.unpack("<Q", bytes(base_bytes[:8]))[0]
    payload_start = 8 + hdr_len
    payload_len = len(base_bytes) - payload_start
    assert payload_len > 4 * vae_mod._FINGERPRINT_SAMPLE_BYTES

    fp_big_base = vae_mod.compute_safetensors_header_fingerprint(big_base)
    sample_probes = (
        ("0pct", 16),
        ("33pct", (payload_len // 3) + 16),
        ("66pct", ((2 * payload_len) // 3) + 16),
        ("end_64k", payload_len - 16),
    )
    seen_fps = {fp_big_base}
    for label, rel_pos in sample_probes:
        mutated = bytearray(base_bytes)
        mutated[payload_start + rel_pos] ^= 0xFF
        mut_path = tmp_path / f"big_mut_{label}.safetensors"
        mut_path.write_bytes(bytes(mutated))
        assert mut_path.stat().st_size == big_base.stat().st_size
        fp_mut = vae_mod.compute_safetensors_header_fingerprint(mut_path)
        assert fp_mut != fp_big_base, f"Mutation at {label} was not detected!"
        seen_fps.add(fp_mut)
    assert len(seen_fps) == 5


# =============================================================================
# Test 10: P1-2 — `make_linear` Fails Closed on Missing/Invalid INT8 `weight_scale`
# =============================================================================

def test_p1_2_make_linear_fails_closed_on_missing_or_invalid_int8_weight_scale(tmp_path: Path) -> None:
    """Verify INT8 linear weights without valid companion `*.weight_scale` fail closed with
    `ValueError` naming the exact key instead of silently casting raw int8 codes to FP16."""
    from safetensors import safe_open as _safe_open

    base_ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_int8_valid.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
    )
    with _safe_open(str(base_ckpt), framework="pt", device="cpu") as sf:
        base_meta = dict(sf.metadata() or {})
        base_tensors = {k: sf.get_tensor(k) for k in sf.keys()}

    # Case 1: Missing scale on a later layer (block 1 ff.w2) -> load_decoder_model_from_checkpoint raises
    missing_key = "decoder.transformer_blocks.1.ff.w2.weight_scale"
    sd_missing_later = {k: v for k, v in base_tensors.items() if k != missing_key}
    ckpt_missing_later = tmp_path / "h3_missing_later_scale.safetensors"
    save_file(sd_missing_later, str(ckpt_missing_later), metadata=base_meta)
    with pytest.raises(ValueError, match=missing_key.replace(".", r"\.")):
        vae_mod.load_decoder_model_from_checkpoint(ckpt_missing_later, device="cpu")

    # Case 2: Missing scale on block 0 to_qkv -> inspect_h3_vae_checkpoint fails immediately
    blk0_scale = "decoder.transformer_blocks.0.attn.to_qkv.weight_scale"
    sd_missing_blk0 = {k: v for k, v in base_tensors.items() if k != blk0_scale}
    ckpt_missing_blk0 = tmp_path / "h3_missing_blk0_scale.safetensors"
    save_file(sd_missing_blk0, str(ckpt_missing_blk0), metadata=base_meta)
    with pytest.raises(ValueError, match=blk0_scale.replace(".", r"\.")):
        vae_mod.inspect_h3_vae_checkpoint(ckpt_missing_blk0)

    # Case 3: Non-finite scale tensor (NaN) -> fails closed naming the exact key
    nan_scale_key = "decoder.transformer_blocks.1.attn.to_out.weight_scale"
    sd_nan_scale = dict(base_tensors)
    bad_scale = base_tensors[nan_scale_key].clone()
    bad_scale.view(-1)[0] = float("nan")
    sd_nan_scale[nan_scale_key] = bad_scale
    ckpt_nan_scale = tmp_path / "h3_nan_scale.safetensors"
    save_file(sd_nan_scale, str(ckpt_nan_scale), metadata=base_meta)
    with pytest.raises(ValueError, match=nan_scale_key.replace(".", r"\.")):
        vae_mod.load_decoder_model_from_checkpoint(ckpt_nan_scale, device="cpu")


# =============================================================================
# Test 11: P1-3 — `ViT3DBlock` Non-Finite Guard (0 Graph Breaks + Outer Boundary Fail-Closed)
# =============================================================================

def test_p1_3_vit3d_nonfinite_guard_zero_graph_breaks_and_outer_decode_boundary(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify (1) `_BlockStack` compiles with 0 Dynamo graph breaks, (2) eager `ViT3DBlock`
    logs a throttled warning on non-finite attention output while preserving upstream FP16
    `torch.nan_to_num` ±Inf clamping, and (3) outer `decode`/`decode_tiled` fails closed on NaN/Inf."""
    ckpt = _build_synthetic_h3_vae_checkpoint(
        tmp_path / "h3_nonfinite.safetensors",
        mode="int8_convrot",
        include_encoder=False,
        patch_size=4,
    )
    vae = vae_mod.load_h3_int8_convrot_vae(
        ckpt,
        compile_backend="eager_int8_slow_optin",
        device="cpu",
    )
    model = vae.first_stage_model

    # 1. Verify 0 graph breaks in TorchDynamo trace of `_BlockStack`
    stack = vae_mod._BlockStack(model.blocks).eval()
    h = torch.randn((1, 21, model.dim), dtype=torch.float16)
    cos, sin = model._build_rope_tensors(1, 4, 4, torch.device("cpu"), torch.float16)
    with torch.inference_mode():
        expl = torch._dynamo.explain(stack)(h, cos, sin)
    assert expl.graph_break_count == 0, f"Unexpected Dynamo graph breaks: {expl.break_reasons}"

    # 2. Eager ViT3DBlock throttled warning on non-finite attention output (+Inf clamped cleanly)
    blk0 = model.blocks[0]
    orig_sdpa = blk0._sdpa

    def _inf_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out = orig_sdpa(q, k, v).contiguous().clone()
        out.view(-1)[0] = float("inf")
        return out

    monkeypatch.setattr(blk0, "_sdpa", _inf_sdpa)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="MAINodes.h3_video_vae_int8_convrot"):
        with torch.inference_mode():
            for _ in range(5):
                y_blk = blk0(h, cos, sin)
                assert torch.isfinite(y_blk).all()
    assert blk0._nonfinite_attn_events == 5
    warn_recs = [r for r in caplog.records if "Non-finite attention output" in r.message]
    assert len(warn_recs) == blk0._nonfinite_attn_warn_limit
    monkeypatch.setattr(blk0, "_sdpa", orig_sdpa)

    # 3. Outer decode / decode_tiled boundary fails closed on NaN or Inf (never silently clamps Inf!)
    z_nan = torch.randn((1, 24, 2, 4, 4), dtype=torch.float32)
    z_nan[0, 0, 0, 0, 0] = float("nan")
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="MAINodes.h3_video_vae_int8_convrot"):
        with pytest.raises(RuntimeError, match="Non-finite values detected in tiled_decode"):
            vae.decode_tiled(z_nan)
    assert any("Non-finite values detected in tiled_decode" in r.message for r in caplog.records)

    # Also catch +Inf injected in proj_out BEFORE `_finalize_pixels` `.clamp_(0.0, 1.0)` could mask it!
    orig_bias = model.proj_out.bias.detach().clone()
    try:
        with torch.no_grad():
            model.proj_out.bias.fill_(float("inf"))
        z_ok = torch.randn((1, 24, 2, 4, 4), dtype=torch.float32)
        with pytest.raises(RuntimeError, match="Non-finite values detected in tiled_decode"):
            vae.decode(z_ok)
    finally:
        with torch.no_grad():
            model.proj_out.bias.copy_(orig_bias)




