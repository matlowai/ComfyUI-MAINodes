# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only pre-flight test suite for `E8 ∩ E2M1 18b` (`6.25 GB`) ComfyUI Loader & Packager.

Run with:
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 pytest -p no:anyio -W error tests/test_e8_e2m1_comfy_node.py
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

PACK_ROOT = Path(__file__).resolve().parent.parent
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

import e8_e2m1_ops as ops  # noqa: E402
import nodes_e8_e2m1_loader as loader_mod  # noqa: E402
from scripts.export_h3_e8_e2m1_checkpoint import (  # noqa: E402
    export_h3_e8_e2m1_checkpoint,
    main as exporter_cli_main,
)


# =============================================================================
# Test 1: Exact 18-bit Bit-Packing Round-Trip (0 Bit Loss Across 0..257648)
# =============================================================================

def test_18bit_pack_unpack_exact_roundtrip_and_boundaries() -> None:
    """Zero bit loss across boundary indices (0..257648, 262143) and random multi-dim tensors."""
    boundary = torch.tensor(
        [
            0, 1, 2, 3,
            255, 256, 65534, 65535,
            65536, 65537, 131071, 131072,
            196607, 196608, 257647, 257648,
            262140, 262141, 262142, 262143,
        ],
        dtype=torch.int32,
    )
    packed_b = ops.pack_18bit_codes(boundary)
    assert packed_b.dtype == torch.uint8
    assert packed_b.shape == ((20 // 4) * 9,)
    unpacked_b = ops.unpack_18bit_codes(packed_b)
    assert unpacked_b.dtype == torch.int32
    assert torch.equal(unpacked_b, boundary)

    # Full 2D matrix shape matching real RHT-256 chunks (32 blocks = 8 chunks = 72 bytes per group)
    gen = torch.Generator().manual_seed(20261219)
    codes_2d = torch.randint(0, ops.CODEBOOK_NUM_POINTS, (64, 96), generator=gen, dtype=torch.int32)
    packed_2d = ops.pack_18bit_codes(codes_2d)
    assert packed_2d.shape == (64, (96 // 4) * 9)
    # Exact 2.2500 bpw for packed codes (9 bytes per 32 weights)
    weights_count = 64 * 96 * 8
    assert 8.0 * packed_2d.numel() / weights_count == pytest.approx(2.25, abs=0.0)
    assert torch.equal(ops.unpack_18bit_codes(packed_2d), codes_2d)

    # Out-of-range guard
    with pytest.raises(ValueError, match="out of range"):
        ops.pack_18bit_codes(torch.tensor([0, 1, 2, ops.CODEBOOK_BUDGET], dtype=torch.int32))
    with pytest.raises(ValueError, match="multiple of 4"):
        ops.pack_18bit_codes(torch.tensor([0, 1, 2], dtype=torch.int32))


# =============================================================================
# Test 2: Exact `E8 ∩ E2M1 18b` Codebook (`257,649` pts, `41` orbits, `0.00000000` E2M1 err)
# =============================================================================

def test_codebook_all_41_orbits_exact_e2m1_zero_error_and_bijection() -> None:
    """Verify ALL 257,649 codebook points across all 41 orbits have 0.00000000 E2M1 cast error
    and round-trip bijectively through x2 <-> code and unpack_to_e2m1_nibbles."""
    cb = ops.get_e8_e2m1_18b_codebook()
    assert cb.n_orbits == 41
    assert cb.total_points == 257_649
    assert abs(cb.alpha - 1.23) < 0.02

    # 1. Exhaustive E2M1 cast error check across EVERY SINGLE ONE of the 257,649 points!
    all_codes = torch.arange(cb.total_points, dtype=torch.int32)
    all_floats = cb.decode_codes_to_float(all_codes, dtype=torch.float32)  # [257649, 8]
    e2m1_cast = ops.e2m1_quantize_torch(all_floats)
    max_cast_err = float((all_floats - e2m1_cast).abs().max().item())
    assert max_cast_err == 0.0, f"Expected exact 0.00000000 E2M1 cast error, got {max_cast_err}"

    # 2. Exhaustive E8 lattice validity across ALL 257,649 points:
    #    same parity per row (all even D8 or all odd D8+1/2) AND sum(x2) % 4 == 0
    x2_all = torch.from_numpy(cb.x2_table_np.astype(np.int32))
    par = x2_all & 1
    assert bool((par == par[:, :1]).all().item())
    assert bool(((x2_all.sum(dim=-1) & 3) == 0).all().item())

    # 3. Exhaustive bijective encode_x2_to_codes round-trip across ALL 257,649 points!
    re_encoded = cb.encode_x2_to_codes(x2_all)
    assert torch.equal(re_encoded, all_codes)

    # 4. Exhaustive packed E2M1 nibble parity across ALL 257,649 points!
    nibbles_all = cb.decode_codes_to_e2m1_nibbles(all_codes)  # [257649, 4] uint8
    decoded_from_nib = ops.decode_e2m1_nibbles(nibbles_all, dtype=torch.float32)
    assert float((all_floats - decoded_from_nib).abs().max().item()) == 0.0

    # 5. Also verify unpack_to_e2m1_nibbles on 18-bit packed tensor (pad to multiple of 4)
    padded_codes = torch.cat([all_codes, torch.zeros((3,), dtype=torch.int32)], dim=0).reshape(1, -1)
    packed = ops.pack_18bit_codes(padded_codes)
    nib_unpacked = ops.unpack_to_e2m1_nibbles(packed)
    assert nib_unpacked.dtype == torch.uint8
    assert nib_unpacked.shape == (1, padded_codes.shape[1] * 4)
    decoded_u = ops.decode_e2m1_nibbles(nib_unpacked, dtype=torch.float32).reshape(-1, 8)[: cb.total_points]
    assert float((all_floats - decoded_u).abs().max().item()) == 0.0


# =============================================================================
# Test 3: Activation-Side RHT-256 Equivalence + Pluggable Backends + Exact 6.25 GB H3 Budget
# =============================================================================

@pytest.mark.parametrize("in_features", [512, 300])
@pytest.mark.parametrize("use_ldlq", [False, True])
def test_activation_rht256_forward_equivalence_and_backends(in_features: int, use_ldlq: bool) -> None:
    """Verify `E8E2M1Linear(x)` (activation-side RHT-256) matches dense `F.linear(x, W_dequant, bias)`
    to < 1e-4 (FP32) / < 1e-2 (BF16) across both unpadded (512) and padded (300) dims,
    both zero-shot SVD-RHT and H-SVD + 8D-LDLQ, and all pluggable backends + LoRA hooks!"""
    gen = torch.Generator().manual_seed(1234 + in_features + (100 if use_ldlq else 0))
    out_features = 96
    w = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) * 0.02
    # Inject a strong low-rank outlier component so Rank-32 SVD / H-SVD rescue is exercised
    # while keeping layer output RMS near ~1.0 (realistic DiT linear scaling for BF16 ULP checks)
    u_true = torch.randn((out_features, 8), generator=gen) * 0.06
    v_true = torch.randn((in_features, 8), generator=gen) * 0.06
    w = w + u_true @ v_true.T
    bias = torch.randn((out_features,), generator=gen, dtype=torch.float32) * 0.02

    hessian = None
    if use_ldlq:
        x_cal = torch.randn((256, in_features), generator=gen, dtype=torch.float32)
        # Anisotropic activation scaling to exercise H-SVD + 8D-LDLQ
        col_scale = torch.linspace(0.5, 2.5, in_features)
        x_cal = x_cal * col_scale.unsqueeze(0)
        hessian = (x_cal.T @ x_cal) / x_cal.shape[0]

    packed_dict, tel = ops.quantize_linear_e8_e2m1(
        w,
        rank=16,
        group_size=256,
        hessian=hessian,
        use_ldlq=use_ldlq,
        n_iters=2,
        lr_dtype=torch.bfloat16,
        exact_svd=True,
    )
    assert tel["max_abs_e2m1_cast_err"] == 0.0
    if use_ldlq:
        assert tel["sqnr_db"] > 11.0
        assert tel["h_sqnr_db"] > 15.0
    else:
        assert tel["sqnr_db"] > 12.5

    # Verify Sylvester H matrix matches butterfly FWHT
    h_mat, signs = ops.build_rht_matrix_and_signs(256)
    probe = torch.randn((4, 256), generator=gen)
    assert float(((probe * signs) @ h_mat - ops.fwht_last_dim(probe * signs)).abs().max().item()) < 1e-5

    layer = ops.E8E2M1Linear(in_features, out_features, bias=True, compute_dtype=torch.bfloat16)
    layer.load_quantized_tensors(
        packed_dict["weight"],
        packed_dict["weight_scale"],
        weight_lr_u=packed_dict["weight_lr_u"],
        weight_lr_v=packed_dict["weight_lr_v"],
        bias=bias,
    )
    assert layer.is_quantized is True
    assert layer.verify_e2m1_parity() == 0.0

    # Dense reconstructed reference weight
    w_dense_fp32 = layer.dequantize_weight(dtype=torch.float32)
    assert w_dense_fp32.shape == (out_features, in_features)

    # 3D activation tensor [B, T, in_features]
    x_fp32 = torch.randn((2, 7, in_features), generator=gen, dtype=torch.float32)
    y_ref_fp32 = F.linear(x_fp32, w_dense_fp32, bias)

    # Check ALL pluggable backends in FP32 (< 1e-4) and BF16 (< 1e-2)
    for backend in ("auto", "pytorch_bf16", "triton_bf16", "nvfp4_e2m1_direct"):
        layer.unpack_backend = backend
        y_fp32 = layer(x_fp32)
        err_fp32 = float((y_fp32 - y_ref_fp32).abs().max().item())
        assert err_fp32 < 1e-4, f"backend={backend} FP32 max err {err_fp32} >= 1e-4"

        x_bf16 = x_fp32.to(torch.bfloat16)
        w_dense_bf16 = layer.dequantize_weight(dtype=torch.bfloat16)
        y_ref_bf16 = F.linear(x_bf16, w_dense_bf16, bias.to(torch.bfloat16))
        y_bf16 = layer(x_bf16)
        err_bf16 = float((y_bf16.float() - y_ref_bf16.float()).abs().max().item())
        assert err_bf16 < 1e-2, f"backend={backend} BF16 max err {err_bf16} >= 1e-2"

    # Verify custom SM120 NVFP4 GEMM hook seam works identically!
    hook_calls = [0]

    def _mock_sm120_nvfp4_gemm(x_rot, nibbles, scale, b_t, *, group_size, compute_dtype):
        hook_calls[0] += 1
        assert nibbles.dtype == torch.uint8
        q_u = ops.decode_e2m1_nibbles(nibbles, dtype=compute_dtype)
        n_g = q_u.shape[1] // group_size
        q_r = (q_u.reshape(q_u.shape[0], n_g, group_size) * scale.to(compute_dtype).unsqueeze(-1)).reshape_as(q_u)
        return F.linear(x_rot, q_r, b_t)

    try:
        ops.register_nvfp4_e2m1_gemm_hook(_mock_sm120_nvfp4_gemm)
        layer.unpack_backend = "nvfp4_e2m1_direct"
        y_hook = layer(x_fp32)
        assert hook_calls[0] == 1
        assert float((y_hook - y_ref_fp32).abs().max().item()) < 1e-4
    finally:
        ops.register_nvfp4_e2m1_gemm_hook(None)

    # Verify ComfyUI ModelPatcher LoRA (`weight_function` + `bias_function`) compatibility!
    lora_delta = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) * 0.01
    bias_delta = torch.randn((out_features,), generator=gen, dtype=torch.float32) * 0.005
    layer.unpack_backend = "auto"
    layer.weight_function = [lambda w_in: w_in + lora_delta.to(w_in.dtype)]
    layer.bias_function = [lambda b_in: b_in + bias_delta.to(b_in.dtype)]
    y_lora = layer(x_fp32)
    y_lora_ref = F.linear(x_fp32, w_dense_fp32 + lora_delta, bias + bias_delta)
    assert float((y_lora - y_lora_ref).abs().max().item()) < 1e-4


def _build_real_minimax_h3_header_spec() -> Dict[str, Dict[str, Any]]:
    """Exact tensor shapes & dtypes of MiniMax-H3 (532 tensors = 208 bulk + 324 spine, 40.23 GB BF16)."""
    hdr: Dict[str, Dict[str, Any]] = {
        "audio_patch_proj.bias": {"shape": [5376], "dtype": "F32"},
        "audio_patch_proj.weight": {"shape": [5376, 32], "dtype": "F32"},
        "condition_proj.bias": {"shape": [5376], "dtype": "BF16"},
        "condition_proj.weight": {"shape": [5376, 5120], "dtype": "BF16"},
        "final_layer.audio_out.bias": {"shape": [32], "dtype": "F32"},
        "final_layer.audio_out.weight": {"shape": [32, 5376], "dtype": "F32"},
        "final_layer.norm.weight": {"shape": [5376], "dtype": "BF16"},
        "final_layer.video_out.bias": {"shape": [96], "dtype": "F32"},
        "final_layer.video_out.weight": {"shape": [96, 5376], "dtype": "F32"},
        "rope.inv_freq": {"shape": [16], "dtype": "F32"},
        "token_refiner.final_norm.weight": {"shape": [5376], "dtype": "BF16"},
        "video_patch_proj.bias": {"shape": [5376], "dtype": "F32"},
        "video_patch_proj.weight": {"shape": [5376, 96], "dtype": "F32"},
        "adaln_t_table": {"shape": [1025, 8], "dtype": "F32"},
        "final_layer.adaln_proj.linear.bias": {"shape": [10752], "dtype": "F16"},
        "final_layer.adaln_proj.linear.weight": {"shape": [10752, 8], "dtype": "F16"},
    }
    for bi in range(50):
        p = f"blocks.{bi}"
        hdr[f"{p}.attn.k_norm.weight"] = {"shape": [128], "dtype": "BF16"}
        hdr[f"{p}.attn.q_norm.weight"] = {"shape": [128], "dtype": "BF16"}
        hdr[f"{p}.attn.qkv_proj.weight"] = {"shape": [21504, 5376], "dtype": "BF16"}
        hdr[f"{p}.attn.out_proj.weight"] = {"shape": [5376, 7168], "dtype": "BF16"}
        hdr[f"{p}.mlp.fc1.weight"] = {"shape": [28672, 5376], "dtype": "BF16"}
        hdr[f"{p}.mlp.fc2.weight"] = {"shape": [5376, 14336], "dtype": "BF16"}
        hdr[f"{p}.norm1.weight"] = {"shape": [5376], "dtype": "BF16"}
        hdr[f"{p}.norm2.weight"] = {"shape": [5376], "dtype": "BF16"}
        hdr[f"{p}.adaln_proj.linear.bias"] = {"shape": [96768], "dtype": "F16"}
        hdr[f"{p}.adaln_proj.linear.weight"] = {"shape": [96768, 8], "dtype": "F16"}
    for ri in range(2):
        p = f"token_refiner.blocks.{ri}"
        hdr[f"{p}.attn.k_norm.weight"] = {"shape": [128], "dtype": "BF16"}
        hdr[f"{p}.attn.q_norm.weight"] = {"shape": [128], "dtype": "BF16"}
        hdr[f"{p}.attn.qkv_proj.weight"] = {"shape": [21504, 5376], "dtype": "BF16"}
        hdr[f"{p}.attn.out_proj.weight"] = {"shape": [5376, 7168], "dtype": "BF16"}
        hdr[f"{p}.mlp.fc1.weight"] = {"shape": [28672, 5376], "dtype": "BF16"}
        hdr[f"{p}.mlp.fc2.weight"] = {"shape": [5376, 14336], "dtype": "BF16"}
        hdr[f"{p}.norm1.weight"] = {"shape": [5376], "dtype": "BF16"}
        hdr[f"{p}.norm2.weight"] = {"shape": [5376], "dtype": "BF16"}
    return hdr


def test_real_minimax_h3_exact_625gb_byte_footprint() -> None:
    """Verify exact 6.25 GB (2.3125 bpw E8 core / ~2.45 bpw total) budget on real MiniMax-H3 shapes."""
    hdr = _build_real_minimax_h3_header_spec()
    budget = ops.compute_h3_checkpoint_budget(hdr, rank=32, group_size=256)

    assert budget["total_tensors"] == 532
    assert budget["bulk_tensors"] == 208
    assert budget["spine_tensors"] == 324
    assert budget["orig_total_gb"] == pytest.approx(40.225, abs=0.01)
    assert budget["spine_pct"] == pytest.approx(0.37, abs=0.02)
    assert budget["e8_core_bpw"] == pytest.approx(2.3125, abs=1e-6)
    assert budget["total_packed_gb"] == pytest.approx(6.25, abs=0.01)
    assert budget["compression_ratio_vs_bf16"] > 6.4

    # Also verify resident_nbytes() on an actual packed E8E2M1Linear matches exact formula
    out_f, in_f = 64, 512
    packed_dict, _ = ops.quantize_linear_e8_e2m1(torch.randn(out_f, in_f), rank=32, group_size=256)
    lin = ops.E8E2M1Linear(in_f, out_f, bias=False)
    lin.load_quantized_tensors(
        packed_dict["weight"],
        packed_dict["weight_scale"],
        weight_lr_u=packed_dict["weight_lr_u"],
        weight_lr_v=packed_dict["weight_lr_v"],
    )
    expected_bytes = out_f * (in_f // 32) * 9 + out_f * (in_f // 256) * 2 + 32 * (out_f + in_f) * 2
    assert lin.resident_nbytes() == expected_bytes


# =============================================================================
# Test 4: Full Safetensors Round-Trip + CLI Exporter + ComfyUI Node Schema & Load
# =============================================================================

class _MiniH3Model(nn.Module):
    """Tiny H3-shaped model mixing bulk linears (quantized) and protected spine linears (BF16/F32)."""

    def __init__(self, ops_cls: type, hidden: int = 256):
        super().__init__()
        self.video_patch_proj = ops_cls.Linear(16, hidden, bias=True)
        self.condition_proj = ops_cls.Linear(32, hidden, bias=True)
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].attn = nn.Module()
        self.blocks[0].attn.qkv_proj = ops_cls.Linear(hidden, hidden * 3, bias=False)
        self.blocks[0].attn.out_proj = ops_cls.Linear(hidden, hidden, bias=False)
        self.blocks[0].mlp = nn.Module()
        self.blocks[0].mlp.fc1 = ops_cls.Linear(hidden, hidden * 2, bias=False)
        self.blocks[0].mlp.fc2 = ops_cls.Linear(hidden * 2, hidden, bias=False)
        self.blocks[0].norm1 = nn.LayerNorm(hidden)
        self.final_layer = nn.Module()
        self.final_layer.video_out = ops_cls.Linear(hidden, 16, bias=True)

    def forward(self, x_patch: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.video_patch_proj(x_patch) + self.condition_proj(cond)
        h = self.blocks[0].norm1(h)
        qkv = self.blocks[0].attn.qkv_proj(h)
        q = qkv[..., : h.shape[-1]]
        h = h + self.blocks[0].attn.out_proj(q)
        m = self.blocks[0].mlp.fc1(h)
        h = h + self.blocks[0].mlp.fc2(F.silu(m))
        return self.final_layer.video_out(h)


def test_safetensors_exporter_roundtrip_and_comfy_node_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full end-to-end test:
      1. Build synthetic mini-H3 BF16 safetensors (bulk + spine keys) + Hessians safetensors.
      2. Export via CLI (`hsvd_ldlq`) and verify header metadata, spine preservation, and repack mode.
      3. Load into `_MiniH3Model(E8E2M1Ops)` with BOTH `assign=False` and `assign=True` -> ZERO missing/unexpected keys.
      4. Verify ComfyUI node registration (`MAINodes_H3E8E2M1Loader`) and end-to-end `load_model` with parity audit!
    """
    torch.manual_seed(42)
    hidden = 256
    ref_model = _MiniH3Model(ops._StandaloneOpsBase, hidden=hidden)
    bf16_sd: Dict[str, torch.Tensor] = {}
    for k, v in ref_model.state_dict().items():
        if "video_patch_proj" in k or "final_layer.video_out" in k:
            bf16_sd[k] = v.float().contiguous()
        else:
            bf16_sd[k] = v.bfloat16().contiguous()

    src_path = tmp_path / "mini_h3_bf16.safetensors"
    save_file(bf16_sd, str(src_path), metadata={"config": json.dumps({"transformer": {"pdd_steps": 1}})})

    # Build synthetic SPD Hessians for the 4 bulk linears
    hess_sd: Dict[str, torch.Tensor] = {}
    for k, t in bf16_sd.items():
        if ops.is_h3_bulk_quantizable_key(k):
            in_f = t.shape[1]
            a = torch.randn((in_f, in_f), dtype=torch.float32) * 0.05
            base = k[: -len(".weight")]
            hess_sd[f"{base}.hessian"] = (a.T @ a + torch.eye(in_f)).contiguous()
    hess_path = tmp_path / "mini_h3_hessians.safetensors"
    save_file(hess_sd, str(hess_path))

    # Run CLI exporter in `hsvd_ldlq` mode
    out_path = tmp_path / "mini_h3_e8_e2m1_v1.safetensors"
    audit_path = tmp_path / "mini_h3_audit.json"
    rc = exporter_cli_main([
        "--source", str(src_path),
        "--output", str(out_path),
        "--mode", "hsvd_ldlq",
        "--hessians", str(hess_path),
        "--rank", "16",
        "--n-iters", "2",
        "--exact-svd",
        "--audit-json", str(audit_path),
        "--verify",
        "--quiet",
    ])
    assert rc == 0
    assert out_path.is_file() and audit_path.is_file()

    audit_json = json.loads(audit_path.read_text())
    assert audit_json["format"] == ops.FORMAT_VERSION
    assert audit_json["quantized_layers"] == 4
    assert audit_json["max_abs_e2m1_cast_err"] == 0.0

    # Inspect header & load state dict
    insp = ops.inspect_e8_e2m1_checkpoint(out_path)
    assert insp["is_valid_e8_e2m1_v1"] is True
    assert insp["quantized_layer_count"] == 4
    assert insp["metadata"]["codebook_points"] == "257649"
    assert insp["metadata"]["codebook_orbits"] == "41"
    assert "config" in insp["metadata"]

    loaded_sd, meta = ops.load_e8_e2m1_state_dict(out_path, device="cpu", require_format=True)
    assert meta["format"] == ops.FORMAT_VERSION
    # Verify shape[0] == out_features on packed weights (required by ComfyUI detect_unet_config!)
    assert loaded_sd["blocks.0.attn.qkv_proj.weight"].dtype == torch.uint8
    assert loaded_sd["blocks.0.attn.qkv_proj.weight"].shape[0] == hidden * 3
    assert loaded_sd["blocks.0.mlp.fc1.weight"].shape[0] == hidden * 2
    # Verify protected spine tensors stayed bit-identical in native F32/BF16
    assert torch.equal(loaded_sd["video_patch_proj.weight"], bf16_sd["video_patch_proj.weight"])
    assert torch.equal(loaded_sd["condition_proj.weight"], bf16_sd["condition_proj.weight"])
    assert torch.equal(loaded_sd["final_layer.video_out.weight"], bf16_sd["final_layer.video_out.weight"])

    # Load into `_MiniH3Model` with BOTH assign=False and assign=True -> ZERO missing/unexpected keys!
    ops_cls = ops.make_e8_e2m1_ops(compute_dtype=torch.bfloat16, group_size=256)
    x_in = torch.randn((2, 4, 16), dtype=torch.bfloat16)
    c_in = torch.randn((2, 4, 32), dtype=torch.bfloat16)
    outputs = []
    for assign_flag in (False, True):
        m = _MiniH3Model(ops_cls, hidden=hidden)
        missing, unexpected = m.load_state_dict(dict(loaded_sd), strict=False, assign=assign_flag)
        assert missing == [], f"assign={assign_flag} missing keys: {missing}"
        assert unexpected == [], f"assign={assign_flag} unexpected keys: {unexpected}"
        audit = loader_mod.audit_loaded_e8_e2m1_module(m)
        assert audit["quantized_layers"] == 4
        assert audit["spine_linear_layers"] == 3
        assert audit["max_abs_e2m1_cast_err"] == 0.0
        outputs.append(m(x_in, c_in))
    assert torch.equal(outputs[0], outputs[1])

    # Verify repack mode round-trips bit-identically
    repack_path = tmp_path / "mini_h3_repacked.safetensors"
    repack_res = export_h3_e8_e2m1_checkpoint(
        out_path, repack_path, mode="repack", rank=16, verify=True, verbose=False
    )
    assert repack_res["quantized_layers"] == 4
    assert repack_res["max_abs_e2m1_cast_err"] == 0.0
    sd_repacked, _ = ops.load_e8_e2m1_state_dict(repack_path)
    for k in loaded_sd:
        assert torch.equal(loaded_sd[k], sd_repacked[k])

    # Verify ComfyUI Node registration & schema
    assert "MAINodes_H3E8E2M1Loader" in loader_mod.NODE_CLASS_MAPPINGS
    assert "MAINodes_H3E8E2M1Loader" in loader_mod.NODE_DISPLAY_NAME_MAPPINGS
    node_cls = loader_mod.MAINodes_H3E8E2M1Loader
    assert node_cls.CATEGORY == "MAINodes/Quantization"
    assert node_cls.RETURN_TYPES == ("MODEL",)
    assert node_cls.RETURN_NAMES == ("model",)
    assert node_cls.FUNCTION == "load_model"
    inp = node_cls.INPUT_TYPES()
    assert "unet_name" in inp["required"]
    assert "compute_dtype" in inp["required"]
    assert "use_triton_if_available" in inp["required"]
    assert "verify_e2m1_parity" in inp["required"]
    assert "unpack_backend" in inp["optional"]

    # End-to-end mocked `comfy.sd.load_diffusion_model_state_dict` load through the node
    fake_comfy = types.ModuleType("comfy")
    fake_comfy_ops = types.ModuleType("comfy.ops")
    fake_comfy_ops.manual_cast = ops._StandaloneOpsBase
    fake_comfy_sd = types.ModuleType("comfy.sd")

    class _FakePatcher:
        def __init__(self, diffusion_model: nn.Module):
            self.model = types.SimpleNamespace(diffusion_model=diffusion_model)

    def _fake_load_sd(sd: Dict[str, torch.Tensor], model_options: Dict[str, Any] = {}, metadata: Any = None):
        c_ops = model_options["custom_operations"]
        m = _MiniH3Model(c_ops, hidden=hidden)
        miss, unexp = m.load_state_dict(sd, strict=False, assign=True)
        assert miss == [] and unexp == []
        return _FakePatcher(m)

    fake_comfy_sd.load_diffusion_model_state_dict = _fake_load_sd
    fake_comfy.ops = fake_comfy_ops
    fake_comfy.sd = fake_comfy_sd

    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.ops", fake_comfy_ops)
    monkeypatch.setitem(sys.modules, "comfy.sd", fake_comfy_sd)

    node = node_cls()
    (patcher,) = node.load_model(
        unet_name=str(out_path),
        compute_dtype="bf16",
        use_triton_if_available=True,
        verify_e2m1_parity=True,
        unpack_backend="auto",
    )
    y_node = patcher.model.diffusion_model(x_in, c_in)
    assert torch.equal(y_node, outputs[0])

    # Fail-closed check: rejecting raw BF16 checkpoint lacking format="mainodes_e8_e2m1_18b_v1"
    with pytest.raises(ValueError, match="mainodes_e8_e2m1_18b_v1"):
        node.load_model(unet_name=str(src_path), compute_dtype="bf16")


def test_hsvd_ldlq_improves_h_sqnr_and_repo_hygiene() -> None:
    """Verify H-SVD + 8D-LDLQ strictly beats isotropic SVD+RHT in H-SQNR on anisotropic activations,
    and enforce ComfyUI-MAINodes portability & safetensors-only rules."""
    gen = torch.Generator().manual_seed(777)
    out_f, in_f = 64, 256
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.03
    x_cal = torch.randn((512, in_f), generator=gen, dtype=torch.float32)
    # Steep anisotropic channel spectrum (100x dynamic range across input channels)
    scales = torch.logspace(-1.0, 1.0, in_f)
    x_cal = x_cal * scales.unsqueeze(0)
    h_mat = (x_cal.T @ x_cal) / x_cal.shape[0]

    p_iso, tel_iso = ops.quantize_linear_e8_e2m1(
        w, rank=16, group_size=256, hessian=None, use_ldlq=False, exact_svd=True
    )
    p_ldlq, tel_ldlq = ops.quantize_linear_e8_e2m1(
        w, rank=16, group_size=256, hessian=h_mat, use_ldlq=True, n_iters=3, exact_svd=True
    )
    assert tel_iso["max_abs_e2m1_cast_err"] == 0.0
    assert tel_ldlq["max_abs_e2m1_cast_err"] == 0.0

    # Measure true output SQNR on x_cal via E8E2M1Linear forward pass
    lin_iso = ops.E8E2M1Linear(in_f, out_f, bias=False)
    lin_iso.load_quantized_tensors(
        p_iso["weight"], p_iso["weight_scale"], weight_lr_u=p_iso["weight_lr_u"], weight_lr_v=p_iso["weight_lr_v"]
    )
    lin_ldlq = ops.E8E2M1Linear(in_f, out_f, bias=False)
    lin_ldlq.load_quantized_tensors(
        p_ldlq["weight"], p_ldlq["weight_scale"], weight_lr_u=p_ldlq["weight_lr_u"], weight_lr_v=p_ldlq["weight_lr_v"]
    )
    y_ref = F.linear(x_cal, w)
    err_iso = float((y_ref - lin_iso(x_cal)).pow(2).mean().item())
    err_ldlq = float((y_ref - lin_ldlq(x_cal)).pow(2).mean().item())
    assert err_ldlq < err_iso * 0.5, f"Expected H-SVD + 8D-LDLQ to cut output MSE >2x, got {err_ldlq:.6f} vs {err_iso:.6f}"

    # Repo hygiene: __init__.py registers nodes_e8_e2m1_loader, zero machine-specific paths, zero torch.load/pickle
    init_text = (PACK_ROOT / "__init__.py").read_text()
    assert '"nodes_e8_e2m1_loader"' in init_text
    for rel in ("e8_e2m1_ops.py", "nodes_e8_e2m1_loader.py", "scripts/export_h3_e8_e2m1_checkpoint.py"):
        src = (PACK_ROOT / rel).read_text()
        assert "/mnt/" not in src, f"Machine-specific /mnt/ path found in {rel}"
        assert "/home/" not in src, f"Machine-specific /home/ path found in {rel}"
        assert "torch.load(" not in src, f"Disallowed torch.load found in {rel}"
        assert "import pickle" not in src, f"Disallowed pickle import found in {rel}"


# =============================================================================
# Test 5: Table 211b SM120 Dual-Triton v2 CPU-Safe Invariants & AST Guard
# =============================================================================

def test_sm120_v2_triton_ast_lut_i32_and_preswizzled_fp8_scales() -> None:
    """Verify Table 211b SM120 v2 primitives on CPU:
      1. Compact 1.05 MB `int32 [262144]` nibble LUT bit-exact parity with `e2m1_packed_table_np`.
      2. Pre-swizzled `float8_e4m3fn` `128x4` `tcgen05` checkpoint scales + CPU expansion parity.
      3. `get_h16_matrix` orthogonality (`H16 @ H16^T == 16 * I`) and CPU fallback guards.
      4. AST regression guard confirming ZERO Triton 3.5+ tuple-of-tuples `for` loops in any `@triton.jit` kernel.
    """
    import ast

    # 1. Compact 1.05 MB L2-resident int32 [262144] nibble LUT
    cb = ops.get_e8_e2m1_18b_codebook()
    lut_i32 = ops.get_e8_e2m1_lut_i32("cpu")
    assert lut_i32.dtype == torch.int32
    assert lut_i32.shape == (ops.CODEBOOK_BUDGET,)
    assert lut_i32.numel() * lut_i32.element_size() == 262_144 * 4
    lut_u8 = lut_i32[: ops.CODEBOOK_NUM_POINTS].view(torch.uint8).reshape(ops.CODEBOOK_NUM_POINTS, 4)
    assert torch.equal(lut_u8, cb.get_e2m1_packed_lut("cpu"))
    assert int(lut_i32[ops.CODEBOOK_NUM_POINTS :].abs().sum().item()) == 0

    # 2. Pre-swizzled float8_e4m3fn 128x4 tcgen05 scales (odd & aligned shapes)
    def _swizzle_ref(scales: torch.Tensor) -> torch.Tensor:
        r, kb_dim = scales.shape
        r_pad = ((r + 127) // 128) * 128
        kb_pad = ((kb_dim + 3) // 4) * 4
        out = torch.zeros((r_pad, kb_pad), dtype=scales.dtype, device=scales.device)
        out[:r, :kb_dim] = scales
        out = out.view(r_pad // 128, 4, 32, kb_pad // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
        return out.view(r_pad, kb_pad)

    for out_f, n_groups in ((333, 2), (1024, 21)):
        gen = torch.Generator().manual_seed(out_f + n_groups)
        s_f16 = (torch.rand((out_f, n_groups), generator=gen, dtype=torch.float32) * 0.05 + 1e-4).to(torch.float16)
        ps = ops.pack_preswizzled_fp8_scales(s_f16)
        out_pad = ((out_f + 127) // 128) * 128
        assert ps.compact_fp8_sw.dtype == torch.float8_e4m3fn
        assert ps.tcgen05_sw.dtype == torch.float8_e4m3fn
        assert ps.compact_fp8_sw.shape == (out_pad // 128, n_groups, 32, 4)
        assert ps.tcgen05_sw.shape == (out_pad, n_groups * 16)
        if out_f % 128 == 0:
            assert ps.compact_nbytes * 2 == s_f16.numel() * 2

        s_rep = s_f16.float().repeat_interleave(16, dim=1)
        s_f8_ref = torch.clamp(s_rep * (1.0 / ps.alpha_w), max=448.0).to(torch.float8_e4m3fn)
        sw_ref = _swizzle_ref(s_f8_ref)
        assert torch.equal(ps.tcgen05_sw.view(torch.uint8), sw_ref.view(torch.uint8))

        exp_cpu = ops.expand_compact_fp8_scales_to_tcgen05(ps.compact_fp8_sw)
        assert torch.equal(exp_cpu.view(torch.uint8), ps.tcgen05_sw.view(torch.uint8))

    # 3. Kronecker H16 matrix orthogonality & CPU fallback guards
    h16 = ops.get_h16_matrix("cpu", dtype=torch.float32)
    assert h16.shape == (16, 16)
    assert float((h16 @ h16.T - 16.0 * torch.eye(16)).abs().max().item()) == 0.0

    cpu_t = torch.zeros((4, 72), dtype=torch.uint8)
    assert ops.triton_is_usable(cpu_t) is False
    assert ops.nvfp4_native_available("cpu") is False
    if not torch.cuda.is_available():
        assert ops.nvfp4_native_available() is False
    lin_auto = ops.E8E2M1Linear(256, 32, bias=False, unpack_backend="auto")
    assert lin_auto._resolve_backend(cpu_t, run_dtype=torch.bfloat16) == "pytorch_bf16"
    lin_triton = ops.E8E2M1Linear(256, 32, bias=False, unpack_backend="triton_bf16")
    assert lin_triton._resolve_backend(cpu_t, run_dtype=torch.bfloat16) == "pytorch_bf16"
    lin_nvfp4 = ops.E8E2M1Linear(256, 32, bias=False, unpack_backend="nvfp4_e2m1_direct")
    assert lin_nvfp4._resolve_backend(cpu_t, run_dtype=torch.bfloat16) == "nvfp4_e2m1_direct"

    # 4. AST regression guard: every @triton.jit kernel must be Triton 3.5+ AST-safe (zero tuple-literal loops)
    tree = ast.parse((PACK_ROOT / "e8_e2m1_ops.py").read_text())
    jit_kernels = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            is_jit = any(
                isinstance(d, ast.Attribute)
                and d.attr == "jit"
                and isinstance(d.value, ast.Name)
                and d.value.id == "triton"
                for d in node.decorator_list
            )
            if is_jit:
                jit_kernels.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.For):
                        assert not isinstance(sub.iter, ast.Tuple), (
                            f"Triton 3.5+ AST-incompatible tuple loop found in @triton.jit kernel {node.name}!"
                        )
    expected_kernels = {
        "_triton_unpack_e8_18b_to_float_kernel",
        "_triton_unpack_e8_18b_nibbles_v2_kernel",
        "_triton_unpack_e8_18b_to_nvfp4_kernel",
        "_swizzle_weight_group256_scales_kernel",
        "_expand_compact_fp8_sw_kernel",
        "_triton_rht256_act_kernel",
        "_triton_rht256_tc_quant_nvfp4_v2_kernel",
        "_fused_scale_lr_bias_epilogue_kernel",
    }
    assert expected_kernels.issubset(jit_kernels), f"Missing SM120 v2 Triton kernels: {expected_kernels - jit_kernels}"
