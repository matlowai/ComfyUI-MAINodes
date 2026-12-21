"""Pure-CPU verification suite for `kvdeck_text_bricks` (ComfyUI-MAINodes).

Runs cleanly with zero GPU, zero network, and zero ComfyUI core dependency:
    CUDA_VISIBLE_DEVICES="" pytest -p no:anyio -q -W error tests/test_kvdeck_text_bricks.py
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import kvdeck_text_bricks as ktb


# =============================================================================
# Pure-CPU Synthetic MiniMax-H3 Qwen3-VL Analog (Matches Real Geometry)
# =============================================================================

@dataclasses.dataclass
class TinyQwen3VLConfig:
    vocab_size: int = 4096
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 32
    rms_norm_eps: float = 1e-6
    rope_theta: float = ktb.QWEN3VL_32B_ROPE_THETA
    rope_dims: Tuple[int, int, int] = (6, 5, 5)
    interleaved_mrope: bool = True
    final_norm: bool = False


class _SimpleRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight.to(x.dtype)


class _TinyAttention(nn.Module):
    def __init__(self, config: TinyQwen3VLConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.inner_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.merged_qkv = False
        self.q_proj = nn.Linear(config.hidden_size, self.inner_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.inner_size, config.hidden_size, bias=False)
        self.q_norm = _SimpleRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = _SimpleRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        optimized_attention: Optional[Callable[..., torch.Tensor]] = None,
        past_key_value: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        b, s, _ = hidden_states.shape
        xq = self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        xk = self.k_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        xv = self.v_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        assert freqs_cis is not None
        xq = ktb.apply_split_half_rope(xq, freqs_cis)
        xk = ktb.apply_split_half_rope(xk, freqs_cis)

        present_kv = None
        if past_key_value is not None:
            if len(past_key_value) > 0:
                pk, pv, idx = past_key_value
                xk = torch.cat((pk[:, :, :idx], xk), dim=2)
                xv = torch.cat((pv[:, :, :idx], xv), dim=2)
                present_kv = (xk, xv, idx + s)
            else:
                present_kv = (xk, xv, s)

        attn_fn = optimized_attention or ktb._default_sdpa_attention
        gqa_kw = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
        out = attn_fn(xq, xk, xv, self.num_heads, mask=attention_mask, skip_reshape=True, **gqa_kw)
        return self.o_proj(out), present_kv


class _TinyMLP(nn.Module):
    def __init__(self, config: TinyQwen3VLConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyTransformerBlock(nn.Module):
    def __init__(self, config: TinyQwen3VLConfig) -> None:
        super().__init__()
        self.input_layernorm = _SimpleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _TinyAttention(config)
        self.post_attention_layernorm = _SimpleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _TinyMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        optimized_attention: Optional[Callable[..., torch.Tensor]] = None,
        past_key_value: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        res = x
        h, present_kv = self.self_attn(
            self.input_layernorm(x),
            attention_mask=attention_mask,
            freqs_cis=freqs_cis,
            optimized_attention=optimized_attention,
            past_key_value=past_key_value,
        )
        x = res + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_kv


class TinyCausalMRoPEModel(nn.Module):
    def __init__(self, config: Optional[TinyQwen3VLConfig] = None, seed: int = 20261218) -> None:
        super().__init__()
        self.config = config or TinyQwen3VLConfig()
        gen = torch.Generator().manual_seed(seed)
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        with torch.no_grad():
            self.embed_tokens.weight.normal_(0.0, 0.25, generator=gen)
        self.layers = nn.ModuleList([_TinyTransformerBlock(self.config) for _ in range(self.config.num_hidden_layers)])
        for m in self.layers.modules():
            if isinstance(m, nn.Linear):
                with torch.no_grad():
                    m.weight.normal_(0.0, 0.15, generator=gen)
        self.norm = _SimpleRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps) if self.config.final_norm else None


class StubClip:
    """Deterministic word-level tokenizer + TinyCausalMRoPEModel CLIP stub."""

    def __init__(self, seed: int = 20261218) -> None:
        self.llama_model = TinyCausalMRoPEModel(seed=seed)
        self.device = torch.device("cpu")
        self.compute_dtype = torch.float32

    def tokenize_text(self, text: str) -> List[int]:
        tokens: List[int] = []
        for word in text.strip().split():
            h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(word))
            tokens.append(10 + (h % 3500))
        return tokens


class StubVAE:
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        b = image.shape[0]
        return torch.full((b, 24, 1, 4, 4), float(image.mean().item()), dtype=torch.float32)


@pytest.fixture(autouse=True)
def _clear_lru_cache():
    ktb.GLOBAL_BRICK_LRU.clear()
    yield
    ktb.GLOBAL_BRICK_LRU.clear()


# =============================================================================
# 1. Node Registration & Schema Contracts
# =============================================================================

def test_node_registration_and_init_hook():
    expected_nodes = {
        "MAINodes_H3TextBrickCompile",
        "MAINodes_H3SceneBankStore",
        "MAINodes_H3TextBrickAssemble",
        "MAINodes_H3TextBrickSaveLoad",
        "MAINodes_H3DiTBrickKeystone",
        "MAINodes_H3PromptCardPatcher",
        "MAINodes_H3RetconShear",
        "MAINodes_H3XAttnSalienceTap",
        "MAINodes_H3DynamicRoomBrick",
        "MAINodes_H3SurgicalRetake",
    }
    assert set(ktb.NODE_CLASS_MAPPINGS.keys()) == expected_nodes
    assert set(ktb.NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected_nodes

    for node_id, cls in ktb.NODE_CLASS_MAPPINGS.items():
        schema = cls.INPUT_TYPES()
        assert "required" in schema
        assert hasattr(cls, "RETURN_TYPES") and len(cls.RETURN_TYPES) >= 1
        assert hasattr(cls, "FUNCTION") and hasattr(cls, cls.FUNCTION)
        assert cls.CATEGORY == "MAINodes/KVDeck Text Bricks"
        assert ktb.NODE_DISPLAY_NAME_MAPPINGS[node_id]

    dit_req = ktb.MAINodes_H3DiTBrickKeystone.INPUT_TYPES()["required"]
    assert dit_req["block_mode"][1]["default"] == "top8_strided"
    assert dit_req["blocks"][1]["default"] == "16,20,24,28,32,36,40,44"
    assert set(dit_req["block_mode"][0]) == {"top8_strided", "top16_strided", "all_50", "custom"}

    # Verify v3 Salience Tap & Dynamic Room Brick display names and winning defaults
    assert ktb.NODE_DISPLAY_NAME_MAPPINGS["MAINodes_H3XAttnSalienceTap"] == "H3 XAttn Subject Salience Tap (Zero-Mask)"
    assert ktb.NODE_DISPLAY_NAME_MAPPINGS["MAINodes_H3DynamicRoomBrick"] == "H3 Dynamic Subject Room Brick (Step-0 Auto-Shear)"

    tap_req = ktb.MAINodes_H3XAttnSalienceTap.INPUT_TYPES()["required"]
    assert tap_req["blocks"][1]["default"] == "16,20,24,28,32,36,40,44"
    assert tap_req["query_chunk_size"][1]["default"] == 1024
    assert tap_req["head_chunk_size"][1]["default"] == 4
    assert "<Subject 1>" in tap_req["entity_keywords"][1]["default"]
    assert "penguin" in tap_req["entity_keywords"][1]["default"]

    drb_req = ktb.MAINodes_H3DynamicRoomBrick.INPUT_TYPES()["required"]
    assert drb_req["preset"][0] == [
        "wide_lock_free_subject",
        "cinematic_reframe",
        "loose_story_beat",
        "static_tripod_lock",
        "custom",
    ]
    assert drb_req["preset"][1]["default"] == "wide_lock_free_subject"
    assert drb_req["balance"][1]["default"] == 20.0
    assert drb_req["ka_blocks"][1]["default"] == "16,20,24,28,32,36,40,44"
    assert drb_req["gate_start_frac"][1]["default"] == 0.0
    assert drb_req["gate_end_frac"][1]["default"] == 0.85
    assert drb_req["taper_out_frac"][1]["default"] == 0.05
    assert drb_req["autoshear_alpha"][1]["default"] == 0.99
    assert drb_req["autoshear_tau"][1]["default"] == 0.42
    assert drb_req["autoshear_temp"][1]["default"] == 0.05
    assert drb_req["shear_all_blocks"][1]["default"] is True

    # Verify v4 Surgical Re-Take node registration, display name, and defaults
    assert (
        ktb.NODE_DISPLAY_NAME_MAPPINGS["MAINodes_H3SurgicalRetake"]
        == "H3 Surgical Re-Take (Zero-SAM Variable-Stiffness)"
    )
    sr_req = ktb.MAINodes_H3SurgicalRetake.INPUT_TYPES()["required"]
    assert sr_req["preset"][0] == [
        "micro_tweak",
        "surgical_retake",
        "bold_reperformance",
        "custom",
    ]
    assert sr_req["preset"][1]["default"] == "surgical_retake"
    assert sr_req["edit_start_frame"][1]["default"] == 56
    assert sr_req["min_component_ratio"][1]["default"] == 0.10
    assert sr_req["use_room_kv"][1]["default"] is True
    assert sr_req["kv_blocks"][1]["default"] == "16,20,24,28,32,36,40,44"

    init_src = (REPO_ROOT / "__init__.py").read_text(encoding="utf-8")
    assert '"kvdeck_text_bricks"' in init_src


# =============================================================================
# 2. H3TextBrickEngine Math (Masks, MRoPE K-Shift, Mode 2A, Primer, Mode 2B)
# =============================================================================

def test_rectangular_and_sparse_causal_masks():
    m_rect = ktb.build_rectangular_causal_mask(seq_len=3, past_len=5, dtype=torch.float32, device=torch.device("cpu"))
    assert m_rect.shape == (3, 8)
    for r in range(3):
        assert torch.all(m_rect[r, : 5 + r + 1] == 0.0)
        if 5 + r + 1 < 8:
            assert torch.all(m_rect[r, 5 + r + 1 :] < -1e30)

    m_sparse = ktb.build_sparse_causal_mask([2, 6, 7], list(range(8)), dtype=torch.float32, device=torch.device("cpu"))
    assert m_sparse.shape == (3, 8)
    assert torch.all(m_sparse[0, :3] == 0.0) and torch.all(m_sparse[0, 3:] < -1e30)
    assert torch.all(m_sparse[1, :7] == 0.0) and torch.all(m_sparse[1, 7:] < -1e30)
    assert torch.all(m_sparse[2, :8] == 0.0)


def test_uniform_delta_interleaved_mrope_k_shift_1d_and_3d():
    gen = torch.Generator().manual_seed(42)
    head_dim = 128
    L = 12
    k_raw = torch.randn(1, 8, L, head_dim, generator=gen, dtype=torch.float32)

    # 3D interleaved MRoPE grid (T=0, H in [0..2], W in [0..3]) shifted by delta = +17
    pos_base = torch.zeros(3, L, dtype=torch.long)
    for i in range(L):
        pos_base[0, i] = 0
        pos_base[1, i] = i // 4
        pos_base[2, i] = i % 4
    delta = 17
    pos_shifted = pos_base + delta

    freqs_base = ktb.compute_interleaved_mrope_freqs(head_dim, pos_base)
    freqs_shifted = ktb.compute_interleaved_mrope_freqs(head_dim, pos_shifted)

    k_rot_base = ktb.apply_split_half_rope(k_raw, freqs_base)
    k_rot_oracle = ktb.apply_split_half_rope(k_raw, freqs_shifted)
    k_rot_uniform = ktb.rotate_keys_uniform_delta(k_rot_base, delta=delta, head_dim=head_dim)

    max_err_uniform = float((k_rot_uniform - k_rot_oracle).abs().max().item())
    assert max_err_uniform < 1e-6, f"3D interleaved MRoPE uniform-delta err {max_err_uniform} >= 1e-6"

    # Pre-RoPE unrotate -> re-apply round-trip equivalence
    k_recovered = ktb.unrotate_keys_to_raw(k_rot_base, pos_base, head_dim=head_dim)
    assert float((k_recovered - k_raw).abs().max().item()) < 1e-6
    k_reapplied = ktb.apply_mrope_from_raw(k_recovered, pos_shifted, head_dim=head_dim)
    assert float((k_reapplied - k_rot_oracle).abs().max().item()) < 1e-6


@pytest.mark.parametrize("store_pre_rope", [False, True])
def test_mode2a_prefix_lock_bit_exact_cosine_one(store_pre_rope: bool):
    model = TinyCausalMRoPEModel(seed=101)
    engine = ktb.H3TextBrickEngine(model, compute_dtype=torch.float32)

    s0 = list(range(20, 32))
    s1 = list(range(50, 60))
    s2 = list(range(80, 88))
    full_ids = s0 + s1 + s2

    h_oracle, _, _ = engine.encode_full(full_ids, capture_kv=False)

    b0 = engine.compile_brick(s0, name="world", store_pre_rope=store_pre_rope)
    b1 = engine.compile_brick(s1, name="cast", parent_bricks=[b0], store_pre_rope=store_pre_rope)
    stitched = engine.encode_stitched([b0, b1], s2, apply_rope_shift=True, recompute_ratio=0.0)
    h_arm = stitched["hidden_out"]

    cos_f64 = float(
        F.cosine_similarity(
            h_arm.double().reshape(1, -1), h_oracle.double().reshape(1, -1), dim=-1
        ).item()
    )
    max_abs = float((h_arm - h_oracle).abs().max().item())
    assert cos_f64 >= 0.99999999, f"Expected Mode 2A cos ~ 1.0, got {cos_f64}"
    assert max_abs < 5e-5, f"Expected Mode 2A max_abs < 5e-5, got {max_abs}"


def test_ram_lru_cache_hit_and_unshifted_rope_negative_control():
    clip = StubClip(seed=707)
    compiler = ktb.MAINodes_H3TextBrickCompile()

    b1, info1 = compiler.compile(
        clip, "world", "world", "warm tungsten street lanterns rain",
        kv_dtype="fp32", strip_t0_primer=False, store_pre_rope=True, use_ram_cache=True,
    )
    assert "[COMPILED]" in info1
    b1_cached, info2 = compiler.compile(
        clip, "world", "world", "warm tungsten street lanterns rain",
        kv_dtype="fp32", strip_t0_primer=False, store_pre_rope=True, use_ram_cache=True,
    )
    assert "[CACHE HIT]" in info2
    assert torch.equal(b1.hidden_out, b1_cached.hidden_out)
    stats = ktb.GLOBAL_BRICK_LRU.stats()
    assert stats["hits"] >= 1 and stats["entries"] == 1

    # Negative control: unshifted RoPE on relocated second brick must diverge vs shifted Mode 2A
    engine = ktb.H3TextBrickEngine(clip.llama_model, compute_dtype=torch.float32)
    s0 = list(range(30, 42))
    s1 = list(range(60, 70))
    s2 = list(range(90, 98))
    h_oracle, _, _ = engine.encode_full(s0 + s1 + s2, capture_kv=False)
    b_s0 = engine.compile_brick(s0, name="s0", store_pre_rope=True)
    b_s1 = engine.compile_brick(s1, name="s1", parent_bricks=[b_s0], store_pre_rope=True)
    res_shifted = engine.encode_stitched([b_s0, b_s1], s2, apply_rope_shift=True, recompute_ratio=0.0)
    res_unshifted = engine.encode_stitched([b_s0, b_s1], s2, apply_rope_shift=False, recompute_ratio=0.0)
    ref_norm = float(torch.linalg.vector_norm(h_oracle).item())
    err_shifted = float(torch.linalg.vector_norm(res_shifted["hidden_out"] - h_oracle).item()) / ref_norm
    err_unshifted = float(torch.linalg.vector_norm(res_unshifted["hidden_out"] - h_oracle).item()) / ref_norm
    assert err_shifted < 1e-5
    assert err_unshifted > err_shifted * 100.0


def test_t0_sink_primer_stripping_and_mode2b_cacheblend():
    model = TinyCausalMRoPEModel(seed=202)
    engine = ktb.H3TextBrickEngine(model, compute_dtype=torch.float32)

    primer = [11, 12, 13, 14, 15, 16]
    s0 = list(range(100, 114))
    s1 = list(range(200, 212))
    s2 = list(range(300, 310))
    s3 = list(range(400, 408))

    b0 = engine.compile_brick(s0, name="world", store_pre_rope=True)
    b1_primed = engine.compile_brick(s1, name="location", primer_token_ids=primer, store_pre_rope=True)
    b2_primed = engine.compile_brick(s2, name="camera", primer_token_ids=primer, store_pre_rope=False)

    assert b1_primed.has_primer_stripped is True
    assert b1_primed.primer_len == len(primer)
    assert b1_primed.base_cursor == len(primer)
    assert b1_primed.seq_len == len(s1)
    assert b2_primed.base_cursor == len(primer)
    assert b2_primed.seq_len == len(s2)

    h_oracle, _, _ = engine.encode_full(s0 + s1 + s2 + s3, capture_kv=False)

    res_1b = engine.encode_stitched([b0, b1_primed, b2_primed], s3, recompute_ratio=0.0)
    res_2b_10 = engine.encode_stitched([b0, b1_primed, b2_primed], s3, recompute_ratio=0.10)
    res_2b_100 = engine.encode_stitched([b0, b1_primed, b2_primed], s3, recompute_ratio=1.0)

    assert res_1b["selected_count"] == 0
    assert res_2b_10["selected_count"] >= 2  # boundary anchors + top divergent
    assert res_2b_10["selected_count"] < res_2b_10["candidate_count"]

    # At recompute_ratio=1.0, sparse scatter must match full single-pass Oracle exactly!
    max_err_full = float((res_2b_100["hidden_out"] - h_oracle).abs().max().item())
    assert max_err_full < 1e-5, f"Mode 2B 100% must equal Oracle, got max_err={max_err_full}"

    # 10% CacheBlend should not degrade below Mode 1B on full sequence L2
    err_1b = float(torch.linalg.vector_norm(res_1b["hidden_out"] - h_oracle).item())
    err_2b = float(torch.linalg.vector_norm(res_2b_10["hidden_out"] - h_oracle).item())
    assert err_2b <= err_1b + 1e-4


def test_minimax_token_tags_and_refs_preserved():
    clip = StubClip(seed=303)
    vae = StubVAE()
    compiler = ktb.MAINodes_H3TextBrickCompile()
    assembler = ktb.MAINodes_H3TextBrickAssemble()

    ref_img_a = torch.full((1, 8, 8, 3), 0.25)
    ref_img_b = torch.full((1, 8, 8, 3), 0.75)

    b_world, _ = compiler.compile(
        clip=clip, brick_name="world", role="world",
        text="rainy kyoto lantern night street", kv_dtype="fp32",
        strip_t0_primer=False, store_pre_rope=True, ref_image=ref_img_a, vae=vae,
    )
    # Mark first 2 tokens as vision (tag=0) to test mixed vision/text tag preservation
    b_world.token_tags[:2] = 0

    b_cast, _ = compiler.compile(
        clip=clip, brick_name="cast", role="cast",
        text="woman burgundy coat satchel umbrella", kv_dtype="fp32",
        strip_t0_primer=True, store_pre_rope=True, ref_image=ref_img_b, vae=vae,
    )

    cond, _ = assembler.assemble(
        clip=clip,
        shot_action_text="she turns slowly toward camera",
        mode="mode1b_mid_swap_0pct",
        brick_1=b_world,
        brick_2=b_cast,
    )
    cond_tensor, cond_dict = cond[0]
    tags = cond_dict["minimax_token_tags"]
    refs = cond_dict["minimax_refs"]
    spans = cond_dict["kvdeck_brick_spans"]

    assert tags.shape == (cond_tensor.shape[1],)
    assert tags[:2].tolist() == [0, 0]
    assert tags[2:].tolist() == [1] * (cond_tensor.shape[1] - 2)
    assert len(refs) == 2
    assert refs[0]["brick"] == "world" and refs[1]["brick"] == "cast"
    assert torch.is_tensor(refs[0]["latent"]) and torch.is_tensor(refs[1]["latent"])
    assert len(spans) == 3  # world, cast, shot_action_t2
    assert spans[-1]["end"] == cond_tensor.shape[1]


# =============================================================================
# 3. SceneBank T1 Yoink-to-RAM & Return-to-Room-A Lifecycle
# =============================================================================

def test_scene_bank_room_a_to_hallway_b_and_return():
    clip = StubClip(seed=404)
    compiler = ktb.MAINodes_H3TextBrickCompile()
    bank_node = ktb.MAINodes_H3SceneBankStore()
    assembler = ktb.MAINodes_H3TextBrickAssemble()

    b_world, _ = compiler.compile(clip, "world", "world", "quiet rainy night lighting", kv_dtype="fp32", strip_t0_primer=False)
    b_cast, _ = compiler.compile(clip, "cast", "cast", "detective dark trenchcoat", kv_dtype="fp32", strip_t0_primer=False, parent_brick=b_world)
    b_room_a, _ = compiler.compile(clip, "room_a", "location", "cedar study tatami brass lamp", kv_dtype="fp32", strip_t0_primer=True)
    b_hall_b, _ = compiler.compile(clip, "hallway_b", "location", "narrow wooden corridor amber sconces", kv_dtype="fp32", strip_t0_primer=True)

    lat_room_a = {"samples": torch.ones(1, 24, 1, 4, 4) * 0.33, "clown_keyframe_slots": [0]}
    lat_hall_b = {"samples": torch.ones(1, 24, 1, 4, 4) * 0.77, "clown_keyframe_slots": [0]}

    bank, _, _, _ = bank_node.update_bank("pin_t0", "world", text_brick=b_world)
    bank, _, _, _ = bank_node.update_bank("pin_t0", "cast", scene_bank=bank, text_brick=b_cast)
    bank, _, lat_out_1, _ = bank_node.update_bank(
        "store_location_t1", "room_a", scene_bank=bank, text_brick=b_room_a, location_latent=lat_room_a
    )
    assert bank.active_location_id == "room_a"
    assert torch.allclose(lat_out_1["samples"], lat_room_a["samples"])

    # Capture shot 1 in Room A
    cond_room_before, _ = assembler.assemble(clip, "she checks the desk drawer", mode="mode2b_cacheblend_10pct", scene_bank=bank)

    # Walk into Hallway B -> Room A must be yoinked cleanly to CPU RAM!
    bank, _, lat_out_2, _ = bank_node.update_bank(
        "store_location_t1", "hallway_b", scene_bank=bank, text_brick=b_hall_b, location_latent=lat_hall_b
    )
    assert bank.active_location_id == "hallway_b"
    assert bank.locations_t1["room_a"].resident_device == "cpu"
    assert bank.locations_t1["room_a"].yoink_count == 1
    assert torch.allclose(lat_out_2["samples"], lat_hall_b["samples"])

    # Return to Room A -> Hallway B yoinked, Room A reloaded bit-identically with zero drift!
    bank, active_b, lat_out_return, summary = bank_node.update_bank("select_location", "room_a", scene_bank=bank)
    assert bank.active_location_id == "room_a"
    assert bank.locations_t1["hallway_b"].yoink_count == 1
    assert bank.locations_t1["room_a"].mount_count == 2
    assert active_b is not None and active_b.name == "room_a"
    assert torch.allclose(lat_out_return["samples"], lat_room_a["samples"])
    assert "*room_a" in summary

    cond_room_after, _ = assembler.assemble(clip, "she checks the desk drawer", mode="mode2b_cacheblend_10pct", scene_bank=bank)
    assert torch.equal(cond_room_before[0][0], cond_room_after[0][0])


# =============================================================================
# 4. Zero-Pickle .kvb.safetensors Save/Load Round-Trip
# =============================================================================

@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8_e4m3fn"])
def test_safetensors_save_load_roundtrip_zero_pickle(tmp_path: Path, kv_dtype: str):
    clip = StubClip(seed=505)
    vae = StubVAE()
    compiler = ktb.MAINodes_H3TextBrickCompile()
    saveload = ktb.MAINodes_H3TextBrickSaveLoad()
    assembler = ktb.MAINodes_H3TextBrickAssemble()

    ref_img = torch.full((1, 8, 8, 3), 0.5)
    brick, info = compiler.compile(
        clip, "hero_sheet", "cast", "silver parka rain neon reflections",
        kv_dtype=kv_dtype, strip_t0_primer=True, store_pre_rope=True,
        weight=1.35, ref_image=ref_img, vae=vae,
    )
    assert "[COMPILED]" in info

    saved_brick, st_path_str, save_info = saveload.run(
        operation="save", brick_filename="hero_sheet", brick=brick, cache_dir=str(tmp_path)
    )
    assert "[SAVED]" in save_info
    st_path = Path(st_path_str)
    js_path = Path(st_path_str.replace(".kvb.safetensors", ".kvb.json"))
    assert st_path.exists() and js_path.exists()

    # Confirm genuine safetensors header (8-byte little-endian header len + JSON '{', NEVER pickle 0x80)
    raw_head = st_path.read_bytes()[:64]
    assert raw_head[0] != 0x80
    hdr_len = int.from_bytes(raw_head[:8], "little")
    assert hdr_len > 0 and raw_head[8:9] == b"{"

    loaded, _, load_info = saveload.run(
        operation="load", brick_filename="hero_sheet", cache_dir=str(tmp_path), target_device="cpu"
    )
    assert "[LOADED]" in load_info
    assert loaded.name == saved_brick.name
    assert loaded.role == saved_brick.role
    assert loaded.token_ids == saved_brick.token_ids
    assert loaded.has_primer_stripped == saved_brick.has_primer_stripped
    assert loaded.primer_len == saved_brick.primer_len
    assert abs(loaded.weight - 1.35) < 1e-6
    assert len(loaded.minimax_refs) == 1
    assert torch.allclose(loaded.minimax_refs[0]["latent"], brick.minimax_refs[0]["latent"])

    cond_orig, _ = assembler.assemble(clip, "steps forward into light", mode="mode1b_mid_swap_0pct", brick_1=brick)
    cond_load, _ = assembler.assemble(clip, "steps forward into light", mode="mode1b_mid_swap_0pct", brick_1=loaded)
    assert torch.allclose(cond_orig[0][0], cond_load[0][0], atol=1e-6)

    # Path traversal must be rejected cleanly
    with pytest.raises(ValueError):
        ktb._resolve_safe_brick_stem("...", cache_dir=str(tmp_path))


# =============================================================================
# 5. Dual-Keystone Pie-Preserving Weight Math & Geiru Orthogonality
# =============================================================================

def test_dual_keystone_pie_preserving_math_and_dit_patch():
    gen = torch.Generator().manual_seed(606)
    B, H, S, D = 1, 4, 20, 32
    q = torch.randn(B, H, S, D, generator=gen)
    k = torch.randn(B, H, S, D, generator=gen)
    v = torch.randn(B, H, S, D, generator=gen)

    # Suppose tokens [0..4) = brick A, [4..10) = brick B, [10..20) = video/audio
    idx_a = torch.arange(0, 4, dtype=torch.long)
    idx_b = torch.arange(4, 10, dtype=torch.long)

    # 1. Neutral weights w=(1,1) -> exact identity
    out_base = F.scaled_dot_product_attention(q, k, v, scale=D ** -0.5)
    out_id, stats_id = ktb.apply_text_brick_keystone_sdpa(q, k, v, [idx_a, idx_b], [1.0, 1.0])
    assert float((out_id - out_base).abs().max().item()) == 0.0
    assert stats_id["pie_preserved_max_err"] == 0.0

    # 2. Non-unit weights w=(3.0, 0.4) -> matches exact explicit reweighted softmax & preserves pie!
    w_a, w_b = 3.0, 0.4
    out_ks, stats_ks = ktb.apply_text_brick_keystone_sdpa(q, k, v, [idx_a, idx_b], [w_a, w_b])
    assert stats_ks["pie_preserved_max_err"] < 1e-6

    # Verify against explicit reference attention matrix
    scores = torch.matmul(q, k.transpose(-2, -1)) * (D ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    p_a = probs[..., idx_a].sum(dim=-1, keepdim=True)
    p_b = probs[..., idx_b].sum(dim=-1, keepdim=True)
    pie_s = p_a + p_b
    denom = w_a * p_a + w_b * p_b
    probs_new = probs.clone()
    probs_new[..., idx_a] = probs[..., idx_a] * (w_a * pie_s / denom)
    probs_new[..., idx_b] = probs[..., idx_b] * (w_b * pie_s / denom)
    # Non-text tokens [10..20) are untouched bit-for-bit!
    assert torch.equal(probs_new[..., 10:], probs[..., 10:])
    out_ref = torch.matmul(probs_new, v)
    assert float((out_ks - out_ref).abs().max().item()) < 1e-5

    # 3. Verify MAINodes_H3DiTBrickKeystone patches ONLY text segment and chains cleanly
    class StubH3Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = 4
            self.head_dim = 16
            dim = self.heads * self.head_dim
            self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
            self.q_norm = _SimpleRMSNorm(self.head_dim)
            self.k_norm = _SimpleRMSNorm(self.head_dim)
            self.out_proj = nn.Linear(dim, dim, bias=False)
            self.called_prev = 0

        def forward(self, x, rope_freqs=None, transformer_options=None):
            self.called_prev += 1
            return x

    class StubH3ModelPatcher:
        def __init__(self) -> None:
            blk = types.SimpleNamespace(attn=StubH3Attn())
            self.diffusion_model = types.SimpleNamespace(blocks=[blk])
            self.object_patches: Dict[str, Any] = {}
            self.wrappers: Dict[str, Any] = {}

        def clone(self):
            c = StubH3ModelPatcher()
            c.diffusion_model = self.diffusion_model
            c.object_patches = dict(self.object_patches)
            c.wrappers = dict(self.wrappers)
            return c

        def get_model_object(self, name: str):
            return self.diffusion_model if name == "diffusion_model" else None

        def add_wrapper_with_key(self, _wtype, key, fn):
            self.wrappers[key] = fn

        def add_object_patch(self, key, fn):
            self.object_patches[key] = fn

    patcher = StubH3ModelPatcher()
    # Pretend geiru_context_suite already registered a wrapper on block 0
    geiru_calls = []
    orig_fwd = types.MethodType(StubH3Attn.forward, patcher.diffusion_model.blocks[0].attn)

    def fake_geiru_fwd(x, rope_freqs=None, transformer_options=None):
        geiru_calls.append(True)
        return orig_fwd(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

    patcher.add_object_patch("diffusion_model.blocks.0.attn.forward", fake_geiru_fwd)

    cond = [[torch.zeros(1, 10, 64), {"kvdeck_brick_spans": [
        {"name": "cast", "role": "cast", "start": 0, "end": 4, "weight": 2.0},
        {"name": "location", "role": "location", "start": 4, "end": 10, "weight": 0.6},
    ]}]]
    node = ktb.MAINodes_H3DiTBrickKeystone()
    patched, report = node.patch(patcher, cond, strength=1.0, blocks="0")
    assert "patched 1 blocks" in report
    assert ktb.DIT_KEYSTONE_WRAPPER_KEY in patched.wrappers

    # Execute patched block with minimax_h3_layout containing both text and video segments
    layout = types.SimpleNamespace(seq_len=16, segments=[(0, 10, "text"), (10, 16, "video")])
    captured_topts: Dict[str, Any] = {}

    def fake_exec(x, ts, ctx, topts):
        captured_topts.update(topts)
        return patched.object_patches["diffusion_model.blocks.0.attn.forward"](
            x, rope_freqs=None, transformer_options=topts
        )

    x_in = torch.randn(16, 64, generator=gen)
    y_out = patched.wrappers[ktb.DIT_KEYSTONE_WRAPPER_KEY](
        fake_exec, x_in, 1.0, None, {"minimax_h3_layout": layout}
    )
    assert y_out.shape == (16, 64)

    # Without minimax_h3_layout, must fall through cleanly to Geiru's previous forward!
    _ = patched.object_patches["diffusion_model.blocks.0.attn.forward"](x_in, rope_freqs=None, transformer_options={})
    assert len(geiru_calls) == 2  # called once during chained composition + once on layout-absent fallback!


def test_dit_brick_keystone_top8_block_modes():
    top8 = ktb.resolve_dit_keystone_blocks("top8_strided", max_blocks=50)
    assert top8 == [16, 20, 24, 28, 32, 36, 40, 44]
    assert len(top8) == 8

    # Verify Top-8 leaves 9/13 of GeiruKeystoneAttention's lighting blocks untouched
    ka_lighting_blocks = {31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 47}
    assert len(ka_lighting_blocks - set(top8)) == 9
    assert sorted(ka_lighting_blocks & set(top8)) == [32, 36, 40, 44]

    top16 = ktb.resolve_dit_keystone_blocks("top16_strided", max_blocks=50)
    assert top16 == [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44]
    assert len(top16) == 16

    all50 = ktb.resolve_dit_keystone_blocks("all_50", max_blocks=50)
    assert all50 == list(range(50))

    custom = ktb.resolve_dit_keystone_blocks("custom", blocks="10-12, 47", max_blocks=50)
    assert custom == [10, 11, 12, 47]

    with pytest.raises(ValueError, match="Unsupported block_mode"):
        ktb.resolve_dit_keystone_blocks("invalid_mode", max_blocks=50)


@pytest.mark.parametrize("out_proj_bias", [False, True])
def test_dit_brick_keystone_chains_safely_with_geiru_ka20_exact_joint_oracle(out_proj_bias: bool):
    """Prove GeiruKeystoneAttention (KA=20) + MAINodes_H3DiTBrickKeystone compose with <1e-5 error."""
    gen = torch.Generator().manual_seed(20261218)
    heads, head_dim = 4, 16
    dim = heads * head_dim

    class RealMathH3Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
            self.q_norm = _SimpleRMSNorm(head_dim)
            self.k_norm = _SimpleRMSNorm(head_dim)
            self.out_proj = nn.Linear(dim, dim, bias=out_proj_bias)
            with torch.no_grad():
                self.qkv_proj.weight.normal_(0.0, 0.2, generator=gen)
                self.out_proj.weight.normal_(0.0, 0.2, generator=gen)
                if self.out_proj.bias is not None:
                    self.out_proj.bias.normal_(0.0, 0.15, generator=gen)

        def forward(self, x, rope_freqs=None, transformer_options=None):
            xt = x.pop() if isinstance(x, list) else x
            s_len = xt.shape[0]
            q, k, v = self.qkv_proj(xt).split(dim, dim=-1)
            q = self.q_norm(q.view(s_len, heads, head_dim)).transpose(0, 1).unsqueeze(0)
            k = self.k_norm(k.view(s_len, heads, head_dim)).transpose(0, 1).unsqueeze(0)
            v = v.view(s_len, heads, head_dim).transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5)
            return self.out_proj(o.transpose(1, 2).reshape(s_len, dim))

    class Stub50BlockModelPatcher:
        def __init__(self) -> None:
            self.diffusion_model = types.SimpleNamespace(
                blocks=[types.SimpleNamespace(attn=RealMathH3Attn()) for _ in range(50)]
            )
            self.object_patches: Dict[str, Any] = {}
            self.wrappers: Dict[str, Any] = {}

        def clone(self):
            c = Stub50BlockModelPatcher()
            c.diffusion_model = self.diffusion_model
            c.object_patches = dict(self.object_patches)
            c.wrappers = dict(self.wrappers)
            return c

        def get_model_object(self, name: str):
            return self.diffusion_model if name == "diffusion_model" else None

        def add_wrapper_with_key(self, _wtype, key, fn):
            self.wrappers[key] = fn

        def add_object_patch(self, key, fn):
            self.object_patches[key] = fn

    patcher = Stub50BlockModelPatcher()
    # Tokens [0..10) = text (brick A=[0..4), brick B=[4..10)), [10..20) = video (key=[10..13), ctx=[13..18), new=[18..20))
    ki = torch.arange(10, 13, dtype=torch.long)
    ci = torch.arange(13, 18, dtype=torch.long)
    ka_balance = 20.0
    ka_calls: List[int] = []

    # Simulate GeiruKeystoneAttention (KA=20) already installed on lighting blocks (including block 32)
    blk32_attn = patcher.diffusion_model.blocks[32].attn

    def geiru_ka20_forward(self_attn, x, rope_freqs=None, transformer_options=None):
        ka_calls.append(32)
        xt = x.pop() if isinstance(x, list) else x
        s_len = xt.shape[0]
        q, k, v = self_attn.qkv_proj(xt).split(dim, dim=-1)
        q = self_attn.q_norm(q.view(s_len, heads, head_dim)).transpose(0, 1).unsqueeze(0)
        k = self_attn.k_norm(k.view(s_len, heads, head_dim)).transpose(0, 1).unsqueeze(0)
        v = v.view(s_len, heads, head_dim).transpose(0, 1).unsqueeze(0)
        scale = head_dim ** -0.5
        ind = v.new_zeros(s_len, 2)
        ind[ki, 0] = 1.0
        ind[ci, 1] = 1.0
        pad = (-(head_dim + 2)) % 8
        v2 = torch.cat([v, ind.view(1, 1, s_len, 2).expand(1, heads, s_len, 2), v.new_zeros(1, heads, s_len, pad)], dim=-1)
        full = F.scaled_dot_product_attention(q, k, v2, scale=scale)
        out = full[..., :head_dim]
        pK = full[..., head_dim : head_dim + 1].float()
        pC = full[..., head_dim + 1 : head_dim + 2].float()
        oK = F.scaled_dot_product_attention(q, k.index_select(2, ki), v.index_select(2, ki), scale=scale)
        oC = F.scaled_dot_product_attention(q, k.index_select(2, ci), v.index_select(2, ci), scale=scale)
        sh = pK + pC
        denom = ka_balance * pK + pC
        new_pK = torch.where(denom > 1e-12, sh * ka_balance * pK / denom.clamp_min(1e-12), pK)
        out = (out.float() + (new_pK - pK) * (oK.float() - oC.float())).to(out.dtype)
        return self_attn.out_proj(out.transpose(1, 2).reshape(s_len, dim))

    ka_bound = types.MethodType(geiru_ka20_forward, blk32_attn)
    patcher.add_object_patch("diffusion_model.blocks.32.attn.forward", ka_bound)

    w_a, w_b = 2.5, 0.5
    cond = [[torch.zeros(1, 10, dim), {"kvdeck_brick_spans": [
        {"name": "cast", "role": "cast", "start": 0, "end": 4, "weight": w_a},
        {"name": "location", "role": "location", "start": 4, "end": 10, "weight": w_b},
    ]}]]

    node = ktb.MAINodes_H3DiTBrickKeystone()
    patched, report = node.patch(patcher, cond, strength=1.0, block_mode="top8_strided")
    assert "mode=top8_strided" in report
    assert "patched 8 blocks" in report
    assert "chained_upstream=[32]" in report

    # Confirm all 8 top8_strided blocks patched and untouched blocks absent
    for b_idx in [16, 20, 24, 28, 32, 36, 40, 44]:
        assert f"diffusion_model.blocks.{b_idx}.attn.forward" in patched.object_patches
    assert "diffusion_model.blocks.31.attn.forward" not in patched.object_patches

    # Execute composed block 32 (both tensor input AND Kijai-style list input!)
    layout = types.SimpleNamespace(seq_len=20, segments=[(0, 10, "text"), (10, 20, "video")])
    x_in = torch.randn(20, dim, generator=gen)

    def run_composed(inp):
        def _exec(x, ts, ctx, topts):
            return patched.object_patches["diffusion_model.blocks.32.attn.forward"](
                x, rope_freqs=None, transformer_options=topts
            )

        return patched.wrappers[ktb.DIT_KEYSTONE_WRAPPER_KEY](
            _exec, inp, 1.0, None, {"minimax_h3_layout": layout}
        )

    y_composed = run_composed(x_in)
    y_composed_list = run_composed([x_in])
    assert ka_calls == [32, 32], "GeiruKeystoneAttention KA(20) MUST NOT be skipped!"
    assert torch.allclose(y_composed, y_composed_list, atol=1e-6)

    # Exact joint oracle: simultaneous KA(20) on video [10..18) AND brick weights (2.5, 0.5) on text [0..10)
    with torch.no_grad():
        q, k, v = blk32_attn.qkv_proj(x_in).split(dim, dim=-1)
        q = blk32_attn.q_norm(q.view(20, heads, head_dim)).transpose(0, 1).unsqueeze(0)
        k = blk32_attn.k_norm(k.view(20, heads, head_dim)).transpose(0, 1).unsqueeze(0)
        v = v.view(20, heads, head_dim).transpose(0, 1).unsqueeze(0)
        probs = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (head_dim ** -0.5), dim=-1)

        idx_a = torch.arange(0, 4)
        idx_b = torch.arange(4, 10)
        p_a = probs[..., idx_a].sum(dim=-1, keepdim=True)
        p_b = probs[..., idx_b].sum(dim=-1, keepdim=True)
        s_txt = p_a + p_b
        d_txt = w_a * p_a + w_b * p_b

        p_k = probs[..., ki].sum(dim=-1, keepdim=True)
        p_c = probs[..., ci].sum(dim=-1, keepdim=True)
        s_vid = p_k + p_c
        d_vid = ka_balance * p_k + p_c

        probs_joint = probs.clone()
        probs_joint[..., idx_a] = probs[..., idx_a] * (w_a * s_txt / d_txt)
        probs_joint[..., idx_b] = probs[..., idx_b] * (w_b * s_txt / d_txt)
        probs_joint[..., ki] = probs[..., ki] * (ka_balance * s_vid / d_vid)
        probs_joint[..., ci] = probs[..., ci] * (1.0 * s_vid / d_vid)
        y_joint_oracle = blk32_attn.out_proj(torch.matmul(probs_joint, v).transpose(1, 2).reshape(20, dim))

        # Compare against KA-only and text-only to confirm BOTH patches are genuinely active!
        y_ka_only = ka_bound(x_in, rope_freqs=None, transformer_options={"minimax_h3_layout": layout})
        probs_txt_only = probs.clone()
        probs_txt_only[..., idx_a] = probs[..., idx_a] * (w_a * s_txt / d_txt)
        probs_txt_only[..., idx_b] = probs[..., idx_b] * (w_b * s_txt / d_txt)
        y_txt_only = blk32_attn.out_proj(torch.matmul(probs_txt_only, v).transpose(1, 2).reshape(20, dim))

    max_err = float((y_composed - y_joint_oracle).abs().max().item())
    assert max_err < 1e-5, f"Chained KA(20)+DiTBrickKeystone diverged from joint oracle: {max_err}"
    assert float((y_composed - y_ka_only).abs().max().item()) > 1e-3, "Text brick weights must be active!"
    assert float((y_composed - y_txt_only).abs().max().item()) > 1e-3, "Geiru KA(20) must NOT be dropped!"


# =============================================================================
# 5.5 RetconShear (B10) — True Omission, ADD -> DELETE, lat_post, Residual & CN Guard
# =============================================================================

def test_retconshear_true_omission_bidirectional_lifecycle_and_s1_geometry():
    node = ktb.MAINodes_H3RetconShear()
    s1_geo = "Through the open cedar doorway, warm lantern light stretches across tatami mats."
    room_base = (
        "Inside the cedar study, a low lacquer desk holds a brass desk lamp, "
        "a red apple, and a porcelain teapot. A glowing green flask sits on the shelf."
    )

    # 1. Excise red apple + green flask, ADD folded paper crane
    cleaned_1, exit_lat_1, meta_1_str, ok_1, diag_1 = node.apply_retconshear(
        room_id="room_a",
        room_prompt=room_base,
        retconned_entities="red apple, green flask",
        added_entities="folded paper crane",
        exit_frame_index=-1,
        doorway_geometry=s1_geo,
    )
    assert ok_1 is True
    assert exit_lat_1 is None
    assert cleaned_1.startswith(s1_geo), "Doorway-Framing Geometry (S1) must be preserved verbatim!"
    low_1 = cleaned_1.lower()
    assert "apple" not in low_1
    assert "flask" not in low_1
    assert "brass desk lamp" in low_1 and "porcelain teapot" in low_1
    assert "folded paper crane" in low_1
    assert ktb.has_pink_elephant_phrasing(cleaned_1, ["red apple", "green flask"]) == []
    for forbidden in ("no red apple", "no apple", "without", "missing", "removed", "gone"):
        assert forbidden not in low_1
    meta_1 = json.loads(meta_1_str)
    receipt_1 = meta_1["retconshear_receipt"]
    assert len(receipt_1["sha256"]) == 64
    assert receipt_1["pink_elephant_free"] is True
    assert receipt_1["doorway_geometry_preserved"] is True
    assert "RetconShear (B10)" in diag_1

    # 2. Bidirectional ADD -> DELETE lifecycle: crane was added earlier, now picked up/retconned!
    cleaned_2, _, meta_2_str, ok_2, diag_2 = node.apply_retconshear(
        room_id="room_a",
        room_prompt=cleaned_1,
        retconned_entities="folded paper crane",
        added_entities="folded paper crane",
        exit_frame_index=-1,
        doorway_geometry=s1_geo,
    )
    assert ok_2 is True
    assert cleaned_2.startswith(s1_geo)
    assert "paper crane" not in cleaned_2.lower()
    assert ktb.has_pink_elephant_phrasing(cleaned_2, ["folded paper crane"]) == []
    meta_2 = json.loads(meta_2_str)
    assert meta_2["retconshear_receipt"]["added_then_excised"] == ["folded paper crane"]
    assert meta_2["retconshear_receipt"]["active_added_entities"] == []
    assert meta_2["retconshear_receipt"]["sha256"] != receipt_1["sha256"]
    assert "ADD -> DELETE" in diag_2

    # 3. Pre-existing accidental pink-elephant input gets sanitized to pure omission!
    dirty_input = "Through the cedar doorway, the desk sits empty without the red apple and with no green flask."
    res_clean = ktb.retcon_excise_entities(dirty_input, "red apple, green flask")
    assert res_clean["pink_elephant_free"] is True
    assert "apple" not in res_clean["cleaned_prompt"].lower()
    assert "flask" not in res_clean["cleaned_prompt"].lower()
    assert "without" not in res_clean["cleaned_prompt"].lower()


def test_retconshear_exit_anchor_zero_residual_and_context_noise_safety():
    node = ktb.MAINodes_H3RetconShear()
    clip = StubClip(seed=808)
    compiler = ktb.MAINodes_H3TextBrickCompile()
    bank_node = ktb.MAINodes_H3SceneBankStore()

    # Build a 5-frame video latent where frame 0 (pre-pickup) differs sharply from frame 4 (post-pickup lat_post)
    samples = torch.zeros(1, 24, 5, 8, 8, dtype=torch.float32)
    samples[:, :, 0] = 0.25   # pre-pickup lat=0 (has apple)
    samples[:, :, 4] = 0.85   # post-pickup lat_post (apple gone!)
    # Also attach a high-mask ContextNoise noise_mask (0.65 on held frame 1) to test automatic detection!
    noise_mask = torch.ones(1, 24, 5, 8, 8, dtype=torch.float32)
    noise_mask[:, :, 0] = 0.0
    noise_mask[:, :, 1] = 0.65
    noise_mask[:, :, 2] = 0.30
    video_latent = {"samples": samples, "noise_mask": noise_mask}

    # Build synthetic 64x64 reference vs post images for eye-safe connected-component residual check
    ref_img = torch.full((1, 64, 64, 3), 0.30, dtype=torch.float32)
    # 1) Eye-safe pass: 2x2 (4 px < 12 px) isolated compression speckle + tiny low-chroma luma shimmer
    post_clean = ref_img.clone()
    post_clean[:, 10:12, 10:12, 0] = 0.90  # 4 px speckle (< min_cluster_pixels=12)
    post_clean[:, 30:40, 30:40, :] += 0.16  # pure grayscale shimmer (chroma_diff=0 < 0.08, luma_diff < 1.5*0.15)

    cleaned, exit_lat, meta_json, ok_clean, diag_clean = node.apply_retconshear(
        room_id="room_a",
        room_prompt="A wooden desk with a brass lamp and a red apple.",
        retconned_entities="red apple",
        added_entities="",
        exit_frame_index=-1,
        video_latent=video_latent,
        post_image=post_clean,
        reference_image=ref_img,
        diff_threshold=0.15,
        min_cluster_pixels=12,
        context_noise_strength=0.0,
        cross_room_return=True,
    )
    assert ok_clean is True
    assert exit_lat is not None
    assert exit_lat["samples"].shape == (1, 24, 1, 8, 8)
    assert torch.allclose(exit_lat["samples"], samples[:, :, 4:5])  # selected lat_post, NOT lat=0!
    assert exit_lat["kvdeck_retconshear_exit_frame_index"] == 4
    meta = json.loads(meta_json)
    assert meta["residual_check"]["zero_residual_verified"] is True
    assert meta["residual_check"]["max_cluster_pixels"] == 4
    # Auto-detected ContextNoise mask=0.65 >= 0.50 -> warning triggered!
    assert meta["context_noise_safety"]["warning"] is True
    assert meta["context_noise_safety"]["severity"] == "high"
    assert "[WARNING] ContextNoise x KeystoneAttention" in diag_clean

    # Deterministic SHA-256 receipt repeatability
    _, _, meta_json_repeat, _, _ = node.apply_retconshear(
        room_id="room_a",
        room_prompt="A wooden desk with a brass lamp and a red apple.",
        retconned_entities="red apple",
        added_entities="",
        exit_frame_index=-1,
        video_latent=video_latent,
        post_image=post_clean,
        reference_image=ref_img,
        diff_threshold=0.15,
        min_cluster_pixels=12,
        context_noise_strength=0.0,
        cross_room_return=True,
    )
    assert json.loads(meta_json_repeat)["retconshear_receipt"]["sha256"] == meta["retconshear_receipt"]["sha256"]

    # Feed RetconShear outputs directly into Compile + SceneBankStore!
    b_room_post, _ = compiler.compile(clip, "room_a_post", "location", cleaned, kv_dtype="fp32", strip_t0_primer=True)
    bank, _, stored_lat, summary = bank_node.update_bank(
        "store_location_t1", "room_a", text_brick=b_room_post, location_latent=exit_lat, ref_metadata_json=meta_json
    )
    assert stored_lat is not None and torch.allclose(stored_lat["samples"], samples[:, :, 4:5])
    assert f"retcon={meta['retconshear_receipt']['sha256'][:8]}" in summary

    # 2) Residual FAIL: contiguous 5x5 (25 px >= 12 px) colored ghost apple patch triggers gate!
    post_ghost = ref_img.clone()
    post_ghost[:, 20:25, 20:25, 0] = 0.95  # bright red 25 px contiguous ghost cluster
    post_ghost[:, 20:25, 20:25, 1] = 0.10
    post_ghost[:, 20:25, 20:25, 2] = 0.10
    _, _, meta_ghost_str, ok_ghost, diag_ghost = node.apply_retconshear(
        room_id="room_a",
        room_prompt="A wooden desk with a brass lamp and a red apple.",
        retconned_entities="red apple",
        added_entities="",
        exit_frame_index=0,  # deliberately test naive lat=0 warning too!
        video_latent={"samples": samples},
        post_image=post_ghost,
        reference_image=ref_img,
        diff_threshold=0.15,
        min_cluster_pixels=12,
        context_noise_strength=0.40,  # safe < 0.50 -> no CN warning
        cross_room_return=True,
    )
    assert ok_ghost is False
    mg = json.loads(meta_ghost_str)
    assert mg["residual_check"]["zero_residual_verified"] is False
    assert mg["residual_check"]["max_cluster_pixels"] == 25
    assert mg["retconshear_receipt"]["is_pre_mutation_zero_risk"] is True
    assert mg["context_noise_safety"]["warning"] is False
    assert "[FAIL] Residual ghost cluster" in diag_ghost
    assert "lat=0" in diag_ghost


# =============================================================================
# 6. Part 2 PromptCardPatcher Dependency DAG Diffing (Mocked HTTP, Zero Net)
# =============================================================================

def test_prompt_card_patcher_dag_diff_tombstones_and_mock_http():
    patcher = ktb.MAINodes_H3PromptCardPatcher()

    cards_v1 = [
        {"id": "world", "text": "Rainy Kyoto night alley.", "depends_on": []},
        {"id": "wardrobe", "text": "Burgundy wool coat.", "depends_on": []},
        {"id": "shot_1", "text": "Wide shot of wet cobblestones in Kyoto.", "depends_on": ["world"]},
        {"id": "shot_2", "text": "Close-up of burgundy wool coat catching rain.", "depends_on": ["world", "wardrobe"]},
        {"id": "shot_3", "text": "Continuation of coat detail from shot 2.", "depends_on": ["shot_2"]},
    ]
    _, manifest_v1_str, _ = patcher.patch_cards(
        json.dumps(cards_v1), "{}", "", dry_run=True
    )

    # 1. Cosmetic whitespace tweak -> 0 tombstones!
    cards_cosmetic = [dict(c) for c in cards_v1]
    cards_cosmetic[1]["text"] = "  Burgundy   wool\n  coat.  "
    _, manifest_cos_str, _ = patcher.patch_cards(
        json.dumps(cards_cosmetic), manifest_v1_str, "", dry_run=True
    )
    m_cos = json.loads(manifest_cos_str)
    assert m_cos["directly_changed"] == []
    assert m_cos["downstream_to_rewrite"] == []

    # 2. Semantic edit to wardrobe -> tombstones ONLY wardrobe + transitive {shot_2, shot_3}, NEVER world or shot_1!
    cards_v2 = [dict(c) for c in cards_v1]
    cards_v2[1]["text"] = "Iridescent silver rain parka with cyan trim."
    _, manifest_v2_str, _ = patcher.patch_cards(
        json.dumps(cards_v2), manifest_v1_str, "Update coat to silver parka", dry_run=True
    )
    m_v2 = json.loads(manifest_v2_str)
    assert m_v2["directly_changed"] == ["wardrobe"]
    assert m_v2["downstream_to_rewrite"] == ["shot_2", "shot_3"]
    assert set(m_v2["unchanged_cards"]) == {"world", "shot_1"}

    # 3. Cycle detection raises ValueError
    cyclic = [
        {"id": "a", "text": "x", "depends_on": ["b"]},
        {"id": "b", "text": "y", "depends_on": ["a"]},
    ]
    with pytest.raises(ValueError, match="Cycle"):
        ktb.compute_card_diff_and_tombstones(cyclic, {})

    # 4. Mocked HTTP call (zero network!) rewrites ONLY shot_2 & shot_3 and leaves shot_1 byte-identical
    fake_api_body = json.dumps({
        "choices": [{
            "message": {
                "content": json.dumps({
                    "shot_2": "Close-up of iridescent silver rain parka catching neon mist.",
                    "shot_3": "Continuation of silver parka cyan trim from shot 2.",
                })
            }
        }]
    }).encode("utf-8")

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return fake_api_body

    captured_reqs: List[Any] = []

    def _fake_urlopen(req, timeout=60.0):
        captured_reqs.append((req, timeout))
        return _FakeResp()

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        updated_str, new_manifest_str, report = patcher.patch_cards(
            json.dumps(cards_v2),
            manifest_v1_str,
            "Update coat to silver parka",
            endpoint_url="http://127.0.0.1:18740/v1/chat/completions",
            dry_run=False,
        )

    assert len(captured_reqs) == 1
    sent_payload = json.loads(captured_reqs[0][0].data.decode("utf-8"))
    sent_user = json.loads(sent_payload["messages"][1]["content"])
    assert [c["id"] for c in sent_user["changed_upstream_cards"]] == ["wardrobe"]
    assert [c["id"] for c in sent_user["cards_to_rewrite"]] == ["shot_2", "shot_3"]

    updated = {c["id"]: c["text"] for c in json.loads(updated_str)}
    assert updated["shot_1"] == cards_v1[2]["text"]  # untouched!
    assert "silver rain parka" in updated["shot_2"]
    assert "cyan trim" in updated["shot_3"]
    assert "rewritten=['shot_2', 'shot_3']" in report
    new_m = json.loads(new_manifest_str)
    assert new_m["card_hashes"]["shot_2"] == ktb.canonical_card_hash(updated["shot_2"])


# =============================================================================
# 6.5 Dynamic Subject Room Brick (v3 — XAttn Salience Tap, Step-0 Auto-Shear & Presets)
# =============================================================================

def _make_stub_50block_h3_patcher(heads: int = 4, head_dim: int = 16, seed: int = 20261218):
    """Build a lightweight 50-block synthetic MiniMax-H3 DiT ModelPatcher on CPU."""
    gen = torch.Generator().manual_seed(seed)
    dim = heads * head_dim

    class _MiniH3Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
            self.q_norm = _SimpleRMSNorm(head_dim)
            self.k_norm = _SimpleRMSNorm(head_dim)
            self.out_proj = nn.Linear(dim, dim, bias=False)
            with torch.no_grad():
                self.qkv_proj.weight.normal_(0.0, 0.20, generator=gen)
                self.out_proj.weight.normal_(0.0, 0.20, generator=gen)

        def forward(self, x, rope_freqs=None, transformer_options=None):
            xt = x.pop() if isinstance(x, list) else x
            s_len = int(xt.shape[0])
            q, k, v = self.qkv_proj(xt).split(dim, dim=-1)
            q = self.q_norm(q.view(s_len, heads, head_dim)).transpose(0, 1).unsqueeze(0)
            k = self.k_norm(k.view(s_len, heads, head_dim)).transpose(0, 1).unsqueeze(0)
            v = v.view(s_len, heads, head_dim).transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5)
            return self.out_proj(o.transpose(1, 2).reshape(s_len, dim))

    class _Stub50Patcher:
        def __init__(self, blocks: Optional[List[Any]] = None) -> None:
            if blocks is None:
                blocks = [types.SimpleNamespace(attn=_MiniH3Attn()) for _ in range(50)]
            self.diffusion_model = types.SimpleNamespace(blocks=blocks)
            self.object_patches: Dict[str, Any] = {}
            self.wrappers: Dict[str, Any] = {}

        def clone(self):
            c = _Stub50Patcher(blocks=self.diffusion_model.blocks)
            c.object_patches = dict(self.object_patches)
            c.wrappers = dict(self.wrappers)
            return c

        def get_model_object(self, name: str):
            return self.diffusion_model if name == "diffusion_model" else None

        def add_wrapper_with_key(self, _wtype, key, fn):
            self.wrappers[key] = fn

        def add_object_patch(self, key, fn):
            self.object_patches[key] = fn

    return _Stub50Patcher()


def _build_flow_sigmas(steps: int = 20, shift: float = 12.0) -> torch.Tensor:
    vals = []
    for i in range(steps):
        t = 1.0 - (i / float(steps))
        vals.append((shift * t) / (1.0 + (shift - 1.0) * t))
    vals.append(0.0)
    return torch.tensor(vals, dtype=torch.float32)


def test_dynamic_room_brick_five_presets():
    # 1. wide_lock_free_subject (default — Step-0 wide lock + log(0.01) all blocks)
    p1 = ktb.resolve_dynamic_room_brick_preset("wide_lock_free_subject")
    assert p1 == {
        "preset": "wide_lock_free_subject",
        "gate_start_frac": 0.0,
        "gate_end_frac": 0.85,
        "ramp_in_frac": 0.0,
        "taper_out_frac": 0.05,
        "autoshear_alpha": 0.99,
        "autoshear_tau": 0.42,
        "autoshear_temp": 0.05,
        "balance": 20.0,
        "shear_all_blocks": True,
    }

    # 2. cinematic_reframe (10%-85% 2-step push-in breath + log(0.01) all blocks)
    p2 = ktb.resolve_dynamic_room_brick_preset("cinematic_reframe")
    assert p2 == {
        "preset": "cinematic_reframe",
        "gate_start_frac": 0.10,
        "gate_end_frac": 0.85,
        "ramp_in_frac": 0.0,
        "taper_out_frac": 0.05,
        "autoshear_alpha": 0.99,
        "autoshear_tau": 0.42,
        "autoshear_temp": 0.05,
        "balance": 20.0,
        "shear_all_blocks": True,
    }

    # 3. loose_story_beat (25%-85% + alpha=0.85, tau=0.50, temp=0.06, all blocks)
    p3 = ktb.resolve_dynamic_room_brick_preset("loose_story_beat")
    assert p3 == {
        "preset": "loose_story_beat",
        "gate_start_frac": 0.25,
        "gate_end_frac": 0.85,
        "ramp_in_frac": 0.05,
        "taper_out_frac": 0.05,
        "autoshear_alpha": 0.85,
        "autoshear_tau": 0.50,
        "autoshear_temp": 0.06,
        "balance": 20.0,
        "shear_all_blocks": True,
    }

    # 4. static_tripod_lock (0%-100%, alpha=0.0, shear_all_blocks=False)
    p4 = ktb.resolve_dynamic_room_brick_preset("static_tripod_lock")
    assert p4 == {
        "preset": "static_tripod_lock",
        "gate_start_frac": 0.0,
        "gate_end_frac": 1.0,
        "ramp_in_frac": 0.0,
        "taper_out_frac": 0.0,
        "autoshear_alpha": 0.0,
        "autoshear_tau": 0.42,
        "autoshear_temp": 0.05,
        "balance": 20.0,
        "shear_all_blocks": False,
    }

    # 5. custom (reads every raw dial verbatim)
    p5 = ktb.resolve_dynamic_room_brick_preset(
        "custom",
        balance=14.5,
        gate_start_frac=0.15,
        gate_end_frac=0.75,
        ramp_in_frac=0.03,
        taper_out_frac=0.08,
        autoshear_alpha=0.77,
        autoshear_tau=0.38,
        autoshear_temp=0.09,
        shear_all_blocks=False,
    )
    assert p5 == {
        "preset": "custom",
        "balance": 14.5,
        "gate_start_frac": 0.15,
        "gate_end_frac": 0.75,
        "ramp_in_frac": 0.03,
        "taper_out_frac": 0.08,
        "autoshear_alpha": 0.77,
        "autoshear_tau": 0.38,
        "autoshear_temp": 0.09,
        "shear_all_blocks": False,
    }

    # Verify named presets override stray raw dials deterministically
    p1_override_check = ktb.resolve_dynamic_room_brick_preset(
        "wide_lock_free_subject", gate_start_frac=0.45, autoshear_alpha=0.10, shear_all_blocks=False
    )
    assert p1_override_check == p1

    with pytest.raises(ValueError, match="Unsupported preset"):
        ktb.resolve_dynamic_room_brick_preset("nonexistent_preset")

    # Verify node-level patching reflects each preset's block count & schedule
    patcher = _make_stub_50block_h3_patcher(seed=1010)
    sal_hw = torch.zeros(4, 4, dtype=torch.float32)
    sal_hw[1:3, 1:3] = 1.0
    handle = ktb.H3SalienceHandle(salience_hw=sal_hw)
    latent = {"samples": torch.zeros(1, 24, 4, 8, 8), "clown_keyframe_slots": [0]}
    node = ktb.MAINodes_H3DynamicRoomBrick()

    m_wide, prev_wide, rep_wide = node.patch(patcher, latent, preset="wide_lock_free_subject", salience_handle=handle)
    assert len(m_wide.object_patches) == 50
    assert "preset=wide_lock_free_subject" in rep_wide
    assert "min_bias=-4.6052" in rep_wide
    assert prev_wide.ndim == 4 and prev_wide.shape[0] == 1 and prev_wide.shape[-1] == 3

    m_cin, _, rep_cin = node.patch(patcher, latent, preset="cinematic_reframe", salience_handle=handle)
    assert len(m_cin.object_patches) == 50
    assert "gate=[0.10..0.85" in rep_cin

    m_loose, _, rep_loose = node.patch(patcher, latent, preset="loose_story_beat", salience_handle=handle)
    assert len(m_loose.object_patches) == 50
    assert "gate=[0.25..0.85, ramp=0.05" in rep_loose
    assert "alpha=0.85" in rep_loose

    m_tripod, _, rep_tripod = node.patch(patcher, latent, preset="static_tripod_lock", salience_handle=handle)
    assert len(m_tripod.object_patches) == 8  # Top-8 KA only, zero shear-only blocks!
    assert "autoshear=off" in rep_tripod

    m_custom, _, rep_custom = node.patch(
        patcher, latent, preset="custom", balance=12.0, gate_start_frac=0.20,
        autoshear_alpha=0.90, shear_all_blocks=False, salience_handle=handle,
    )
    assert len(m_custom.object_patches) == 8
    assert "KA(12.0)" in rep_custom and "alpha=0.90" in rep_custom


def test_xattn_salience_tap_bit_exact_and_sigma_1000_normalization():
    # 1. Verify _resolve_sigma_from_timestep on MiniMax-H3 timestep=sigma*1000, topts["sigmas"], and raw sigma
    sigmas = _build_flow_sigmas(steps=20, shift=12.0)
    s_step5 = float(sigmas[5].item())
    assert abs(ktb._resolve_sigma_from_timestep(torch.tensor([s_step5 * 1000.0]), sigmas) - s_step5) < 1e-5
    assert abs(ktb._resolve_sigma_from_timestep(s_step5 * 1000.0, sigmas) - s_step5) < 1e-5
    assert abs(ktb._resolve_sigma_from_timestep(torch.tensor([999.0]), sigmas, {"sigmas": torch.tensor([s_step5])}) - s_step5) < 1e-5
    assert abs(ktb._resolve_sigma_from_timestep(s_step5, sigmas) - s_step5) < 1e-6

    # 2. Verify chunked compute_xattn_entity_salience_from_qk parity vs unchunked reference
    gen = torch.Generator().manual_seed(2026)
    t_lat, hp, wp = 3, 4, 6
    n_vid = t_lat * hp * wp
    l_text = 20
    q_vid = torch.randn(1, 6, n_vid, 16, generator=gen) * 0.2
    k_txt = torch.randn(1, 6, l_text, 16, generator=gen) * 0.2
    ent_vec = torch.randn(1, 6, 1, 16, generator=gen)
    ent_vec = ent_vec / ent_vec.norm(dim=-1, keepdim=True)
    ent_idx = [14, 15, 18]
    k_txt[:, :, ent_idx, :] = ent_vec * 3.0
    q_grid = q_vid.view(1, 6, t_lat, hp, wp, 16)
    q_grid[:, :, :, 1:3, 1:3, :] = ent_vec.view(1, 6, 1, 1, 1, 16) * 3.5
    q_vid = q_grid.reshape(1, 6, n_vid, 16)

    sal_chunked = ktb.compute_xattn_entity_salience_from_qk(
        q_vid, k_txt, ent_idx, (t_lat, hp, wp), query_chunk_size=13, head_chunk_size=2
    )
    sal_unchunked = ktb.compute_xattn_entity_salience_from_qk(
        q_vid, k_txt, ent_idx, (t_lat, hp, wp), query_chunk_size=n_vid, head_chunk_size=6
    )
    assert float((sal_chunked - sal_unchunked).abs().max().item()) < 1e-6
    assert float(sal_chunked[:, 1:3, 1:3].mean().item()) > float(sal_chunked[:, 0, 5].mean().item()) * 3.0

    # 3. Verify MAINodes_H3XAttnSalienceTap is 100% read-only bit-exact (including Kijai list handoff)
    patcher = _make_stub_50block_h3_patcher(heads=4, head_dim=16, seed=3030)
    tap_node = ktb.MAINodes_H3XAttnSalienceTap()
    prompt = "<Subject 2> penguin stands by the bookshelf while <Subject 1> clown lifts the glowing flask."
    m_tapped, handle, report = tap_node.attach(
        model=patcher,
        prompt=prompt,
        entity_keywords="<Subject 1>, <Subject 2>, penguin, clown, flask",
        blocks="16,20,24,28,32,36,40,44",
        capture_start_frac=0.20,
        capture_end_frac=0.80,
        query_chunk_size=16,
        head_chunk_size=2,
    )
    assert "armed on 8 blocks" in report
    assert len(m_tapped.object_patches) == 8
    assert ktb.SALIENCE_TAP_WRAPPER_KEY in m_tapped.wrappers

    # Video [1, 24, T=2, H=8, W=8] -> patch grid (2, 4, 4) = 32 tokens; text = 30 tokens (includes Ref2VA prefix offset!)
    n_txt = 30
    n_v = 2 * 4 * 4
    seq_len = n_txt + n_v
    layout = types.SimpleNamespace(seq_len=seq_len, segments=[(0, n_txt, "text"), (n_txt, seq_len, "video")])
    x_video_lat = torch.zeros(1, 24, 2, 8, 8)
    x_seq = torch.randn(seq_len, 64, generator=gen)

    # Compare bit-exact outputs across steps: step 1 (frac=0.05 -> skipped), step 6 (frac=0.30 -> captured), step 19 (frac=0.95 -> skipped)
    blk16_orig = patcher.diffusion_model.blocks[16].attn.forward
    y_ref = blk16_orig(x_seq, rope_freqs=None, transformer_options={"minimax_h3_layout": layout})

    for step_idx in (1, 6, 19):
        ts_1000 = torch.tensor([float(sigmas[step_idx].item()) * 1000.0])

        def _exec_step(_x_lat, _ts, _ctx, topts):
            # Test BOTH tensor input AND Kijai list-wrapped input [x_seq]
            y_t = m_tapped.object_patches["diffusion_model.blocks.16.attn.forward"](
                x_seq, rope_freqs=None, transformer_options=topts
            )
            kijai_list = [x_seq]
            y_l = m_tapped.object_patches["diffusion_model.blocks.16.attn.forward"](
                kijai_list, rope_freqs=None, transformer_options=topts
            )
            # Original prev_fn popped kijai_list, NOT the read-only tap before prev_fn!
            assert len(kijai_list) == 0
            assert torch.equal(y_t, y_ref), f"Salience tap mutated output at step {step_idx}!"
            assert torch.equal(y_l, y_ref), f"Salience tap mutated Kijai list output at step {step_idx}!"
            return y_t

        m_tapped.wrappers[ktb.SALIENCE_TAP_WRAPPER_KEY](
            _exec_step, x_video_lat, ts_1000, None, {"sample_sigmas": sigmas, "minimax_h3_layout": layout}
        )

    assert handle.has_data is True
    assert handle.captured_steps == [6]  # ONLY step 6 (frac=0.30) fell inside [0.20..0.80]!
    assert handle.captured_blocks == {16}
    assert handle.grid_thw == (2, 4, 4)

    # Verify ~75 KB CPU footprint for full 141-frame MiniMax-H3 volume [42, 16, 28]
    full_handle = ktb.H3SalienceHandle()
    full_handle.accumulate_cpu(torch.zeros(42, 16, 28, dtype=torch.float32), (42, 16, 28), block_idx=16, step_idx=5)
    assert full_handle.memory_bytes() == 42 * 16 * 28 * 4 == 75264

    # Verify preview heatmap helper produces valid ComfyUI IMAGE [1, H, W, 3] in [0, 1]
    prev = handle.to_preview_image(ktb.SoftShearConfig(), upscale=4)
    assert prev.shape == (1, 16, 34, 3)  # 4*4=16 height, 16 + 2 divider + 16 = 34 width
    assert prev.dtype == torch.float32
    assert float(prev.min().item()) >= 0.0 and float(prev.max().item()) <= 1.0


def test_dynamic_room_brick_log_w_monotonic_negative_qk_and_identity():
    # Construct Q, K where EVERY q . k < 0 (strictly negative dot products!)
    # Naive multiplicative key scaling (w * k) flips sign & INCREASES attention;
    # exact additive softmax logit bias log(w_eff) guarantees strictly monotonic suppression!
    B, H, S, D = 1, 2, 10, 16
    q = torch.full((B, H, S, D), 1.0, dtype=torch.float32)
    k = torch.full((B, H, S, D), -0.5, dtype=torch.float32)
    # Distinguish keys so target key 0 has distinct negative dot product and unique value indicator
    k[:, :, 0, :] = -0.6
    k[:, :, 1, :] = -0.4
    # Confirm EVERY single q . k dot product is strictly negative!
    dots = torch.matmul(q, k.transpose(-2, -1)) * (D ** -0.5)
    assert float(dots.max().item()) < 0.0

    # Value channel 0 is 1.0 ONLY on key 0, so output[..., 0] reads exact attention probability on key 0!
    v = torch.zeros(B, H, S, D, dtype=torch.float32)
    v[:, :, 0, 0] = 1.0
    v[:, :, 1, 1] = 1.0
    v[:, :, 2:, 2] = 1.0

    ki = torch.tensor([0, 1], dtype=torch.long)
    ci = torch.tensor([2, 3, 4], dtype=torch.long)

    # 1. Bit-exact identity at gate == 0.0 and at w == 1.0
    out_plain = F.scaled_dot_product_attention(q, k, v, scale=D ** -0.5)
    out_bias_g0, st_g0 = ktb.apply_autoshear_logit_bias_only_sdpa(
        q, k, v, ki, timestep_gate=0.0, key_patch_weights=torch.tensor([0.01, 1.0])
    )
    assert torch.equal(out_bias_g0, out_plain) and st_g0["identity_shortcut"] == 1.0

    out_bias_w1, st_w1 = ktb.apply_autoshear_logit_bias_only_sdpa(
        q, k, v, ki, timestep_gate=1.0, key_patch_weights=torch.tensor([1.0, 1.0])
    )
    assert torch.equal(out_bias_w1, out_plain) and st_w1["identity_shortcut"] == 1.0

    out_ka_g0, st_ka_g0 = ktb.apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, balance=20.0, timestep_gate=0.0, key_patch_weights=torch.tensor([0.01, 1.0])
    )
    assert torch.equal(out_ka_g0, out_plain) and st_ka_g0["identity_shortcut"] == 1.0

    out_ka_b1_w1, st_ka_id = ktb.apply_dynamic_subject_room_brick_sdpa(
        q, k, v, ki, ci, balance=1.0, timestep_gate=1.0, key_patch_weights=torch.tensor([1.0, 1.0])
    )
    assert torch.equal(out_ka_b1_w1, out_plain) and st_ka_id["identity_shortcut"] == 1.0

    # 2. Strict monotonic suppression on key 0 across w in [1.0, 0.5, 0.15, 0.01] even with all q.k < 0!
    probs_k0_bias = []
    probs_k0_ka = []
    for w_subj in (1.0, 0.5, 0.15, 0.01):
        w_vec = torch.tensor([w_subj, 1.0], dtype=torch.float32)
        out_b, st_b = ktb.apply_autoshear_logit_bias_only_sdpa(
            q, k, v, ki, timestep_gate=1.0, key_patch_weights=w_vec
        )
        # Verify exact match to explicit reference exp(s + log(w)) = w * exp(s)
        bias_ref = torch.zeros(1, 1, 1, S, dtype=torch.float32)
        bias_ref[0, 0, 0, 0] = math.log(w_subj)
        ref_b = torch.matmul(torch.softmax(dots + bias_ref, dim=-1), v)
        assert float((out_b - ref_b).abs().max().item()) < 1e-5
        probs_k0_bias.append(float(out_b[0, 0, 5, 0].item()))

        out_k, st_k = ktb.apply_dynamic_subject_room_brick_sdpa(
            q, k, v, ki, ci, balance=20.0, timestep_gate=1.0, key_patch_weights=w_vec
        )
        probs_k0_ka.append(float(out_k[0, 0, 5, 0].item()))
        if w_subj == 0.01:
            assert abs(st_b["min_logit_bias"] - math.log(0.01)) < 1e-4
            assert abs(st_k["min_logit_bias"] - math.log(0.01)) < 1e-4

    assert probs_k0_bias[0] > probs_k0_bias[1] > probs_k0_bias[2] > probs_k0_bias[3]
    assert probs_k0_ka[0] > probs_k0_ka[1] > probs_k0_ka[2] > probs_k0_ka[3]
    # Static key 1 (w=1.0) stays strongly boosted under KA(20) while sheared key 0 drops dramatically!
    assert probs_k0_bias[3] < probs_k0_bias[0] * 0.02
    assert probs_k0_ka[3] < probs_k0_ka[0] * 0.05


def test_dynamic_room_brick_lowvram_kijai_list_handoff_and_50block_patch():
    gen = torch.Generator().manual_seed(4040)
    patcher = _make_stub_50block_h3_patcher(heads=4, head_dim=16, seed=4040)
    sigmas = _build_flow_sigmas(steps=20, shift=12.0)

    # Synthetic salience map [4, 4]: bottom-left 2x2 = dynamic subject (1.0), rest = static room (0.0)
    sal_hw = torch.zeros(4, 4, dtype=torch.float32)
    sal_hw[2:4, 0:2] = 1.0
    handle = ktb.H3SalienceHandle(salience_hw=sal_hw)

    # Video latent [1, 24, T=4, H=8, W=8] -> patch grid (4, 4, 4) = 64 video tokens
    # Held frames: frame 0 = Room-A capstone front anchor; frame 1 = carried context; frames 2..3 = live generated
    x_video_lat = torch.zeros(1, 24, 4, 8, 8)
    denoise_mask = torch.ones(1, 1, 4, 8, 8, dtype=torch.float32)
    denoise_mask[:, :, 0] = 0.0  # Room-A capstone front anchor
    denoise_mask[:, :, 1] = 0.0  # Carried context frame
    latent_front = {"samples": x_video_lat, "clown_keyframe_slots": [0]}

    drb_node = ktb.MAINodes_H3DynamicRoomBrick()
    m_drb, preview_img, report = drb_node.patch(
        model=patcher,
        latent=latent_front,
        preset="wide_lock_free_subject",
        salience_handle=handle,
    )
    assert len(m_drb.object_patches) == 50
    assert "patched 50/50 blocks" in report
    assert "placement=front-only (recommended)" in report
    assert preview_img.shape[0] == 1 and preview_img.shape[-1] == 3

    n_txt = 10
    n_vid = 4 * 4 * 4
    seq_len = n_txt + n_vid
    layout = types.SimpleNamespace(seq_len=seq_len, segments=[(0, n_txt, "text"), (n_txt, seq_len, "video")])
    x_seq = torch.randn(seq_len, 64, generator=gen)

    # Plain unpatched outputs for block 16 (Top-8 KA+shear) and block 5 (shear-only)
    y16_orig = patcher.diffusion_model.blocks[16].attn.forward(x_seq, rope_freqs=None, transformer_options={"minimax_h3_layout": layout})
    y5_orig = patcher.diffusion_model.blocks[5].attn.forward(x_seq, rope_freqs=None, transformer_options={"minimax_h3_layout": layout})

    # 1. Step 0 (frac=0.00 -> gate=1.0, Step-0 static room lock!): BOTH block 16 and block 5 active, Kijai list handoff works!
    captured_states: List[Dict[str, Any]] = []

    def _exec_step0(_x_lat, _ts, _ctx, topts, **_kw):
        captured_states.append(topts[ktb.DYN_ROOM_BRICK_WRAPPER_KEY])
        assert topts[ktb.DYN_ROOM_BRICK_WRAPPER_KEY]["gate"] == 1.0
        # Block 16 (Top-8 KA + log(0.01) shear) — tensor vs Kijai list-wrapped handoff
        y16_t = m_drb.object_patches["diffusion_model.blocks.16.attn.forward"](
            x_seq, rope_freqs=None, transformer_options=topts
        )
        list16 = [x_seq]
        y16_l = m_drb.object_patches["diffusion_model.blocks.16.attn.forward"](
            list16, rope_freqs=None, transformer_options=topts
        )
        assert len(list16) == 0, "Kijai list handoff must pop() hidden state on active block!"
        assert torch.allclose(y16_t, y16_l, atol=1e-6)
        assert float((y16_t - y16_orig).abs().max().item()) > 1e-4

        # Block 5 (non-KA single-SDPA log(0.01) shear-only) — tensor vs Kijai list-wrapped handoff
        y5_t = m_drb.object_patches["diffusion_model.blocks.5.attn.forward"](
            x_seq, rope_freqs=None, transformer_options=topts
        )
        list5 = [x_seq]
        y5_l = m_drb.object_patches["diffusion_model.blocks.5.attn.forward"](
            list5, rope_freqs=None, transformer_options=topts
        )
        assert len(list5) == 0, "Kijai list handoff must pop() hidden state on shear-only block!"
        assert torch.allclose(y5_t, y5_l, atol=1e-6)
        assert float((y5_t - y5_orig).abs().max().item()) > 1e-4
        return y16_t

    m_drb.wrappers[ktb.DYN_ROOM_BRICK_WRAPPER_KEY](
        _exec_step0,
        x_video_lat,
        torch.tensor([float(sigmas[0].item()) * 1000.0]),  # Real MiniMax-H3 sigma*1000!
        None,
        {"sample_sigmas": sigmas, "minimax_h3_layout": layout},
        denoise_mask=denoise_mask,
    )
    # Zero persistent per-step cache retained after step finishes!
    assert len(captured_states[0]["cache"]) == 0

    # 2. Step 19 (frac=0.95 >= 0.90 -> gate=0.0): BIT-EXACT passthrough on both block 16 & block 5!
    def _exec_step19(_x_lat, _ts, _ctx, topts, **_kw):
        assert topts[ktb.DYN_ROOM_BRICK_WRAPPER_KEY]["gate"] == 0.0
        list16 = [x_seq]
        y16_pass = m_drb.object_patches["diffusion_model.blocks.16.attn.forward"](
            list16, rope_freqs=None, transformer_options=topts
        )
        list5 = [x_seq]
        y5_pass = m_drb.object_patches["diffusion_model.blocks.5.attn.forward"](
            list5, rope_freqs=None, transformer_options=topts
        )
        assert len(list16) == 0 and len(list5) == 0
        assert torch.equal(y16_pass, y16_orig), "gate==0.0 must be bit-exact passthrough on KA block!"
        assert torch.equal(y5_pass, y5_orig), "gate==0.0 must be bit-exact passthrough on shear-only block!"
        return y16_pass

    m_drb.wrappers[ktb.DYN_ROOM_BRICK_WRAPPER_KEY](
        _exec_step19,
        x_video_lat,
        torch.tensor([float(sigmas[19].item()) * 1000.0]),
        None,
        {"sample_sigmas": sigmas, "minimax_h3_layout": layout},
        denoise_mask=denoise_mask,
    )

    # 3. Verify chaining MAINodes_H3DynamicRoomBrick -> MAINodes_H3DiTBrickKeystone cleanly composes!
    cond = [[torch.zeros(1, n_txt, 64), {"kvdeck_brick_spans": [
        {"name": "cast", "role": "cast", "start": 0, "end": 4, "weight": 2.0},
        {"name": "room_a", "role": "location", "start": 4, "end": n_txt, "weight": 0.7},
    ]}]]
    dit_node = ktb.MAINodes_H3DiTBrickKeystone()
    m_chained, dit_rep = dit_node.patch(m_drb, cond, strength=1.0, block_mode="top8_strided")
    assert "chained_upstream=[16, 20, 24, 28, 32, 36, 40, 44]" in dit_rep

    # 4. Verify back capstone tip appears when clown_keyframe_back is set
    latent_front_back = {
        "samples": x_video_lat,
        "clown_keyframe_slots": [0],
        "clown_keyframe_back": torch.zeros(1, 24, 1, 8, 8),
    }
    _, _, rep_fb = drb_node.patch(patcher, latent_front_back, preset="wide_lock_free_subject", salience_handle=handle)
    assert "Back capstone slot detected" in rep_fb


# =============================================================================
# 7. Example Workflow Validity & Zero Host-Path / Internal-Codename Leaks
# =============================================================================

def test_example_workflow_and_hygiene_leak_audit():
    # 1. Validate API workflow JSON
    wf_path = REPO_ROOT / "examples" / "h3_kvdeck_text_bricks_storyboard_api.json"
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    assert isinstance(wf, dict) and len(wf) >= 8
    seen_mainodes = set()
    for node_obj in wf.values():
        ctype = node_obj["class_type"]
        if ctype.startswith("MAINodes_"):
            assert ctype in ktb.NODE_CLASS_MAPPINGS
            seen_mainodes.add(ctype)
    assert {
        "MAINodes_H3TextBrickCompile",
        "MAINodes_H3SceneBankStore",
        "MAINodes_H3TextBrickAssemble",
        "MAINodes_H3TextBrickSaveLoad",
        "MAINodes_H3DiTBrickKeystone",
    }.issubset(seen_mainodes)
    assert wf["41"]["inputs"]["block_mode"] == "top8_strided"

    # 2. Validate Drag-and-Drop ComfyUI LiteGraph UI Workflow JSON (RetconShear + Geiru + Top-8)
    ui_wf_path = REPO_ROOT / "examples" / "kvdeck_retconshear_world_workflow.json"
    ui_wf = json.loads(ui_wf_path.read_text(encoding="utf-8"))
    assert isinstance(ui_wf, dict)
    for req_key in ("id", "nodes", "links", "groups", "version"):
        assert req_key in ui_wf, f"Missing ComfyUI workflow key {req_key!r}"
    nodes_by_id = {n["id"]: n for n in ui_wf["nodes"]}
    assert len(nodes_by_id) == len(ui_wf["nodes"]) and len(nodes_by_id) >= 15

    ui_types = set()
    for n in ui_wf["nodes"]:
        ntype = n["type"]
        ui_types.add(ntype)
        if ntype.startswith("MAINodes_"):
            assert ntype in ktb.NODE_CLASS_MAPPINGS, f"Unregistered MAINodes type {ntype!r}"
    assert {
        "MAINodes_H3TextBrickCompile",
        "MAINodes_H3SceneBankStore",
        "MAINodes_H3TextBrickAssemble",
        "MAINodes_H3RetconShear",
        "MAINodes_H3DiTBrickKeystone",
        "H3ClownKeyframe",
        "GeiruKeystoneAttention",
    }.issubset(ui_types)

    # Validate every link points to real node/slot indices and matching socket types
    link_ids = set()
    ka_node_id = next(n["id"] for n in ui_wf["nodes"] if n["type"] == "GeiruKeystoneAttention")
    dit_node_id = next(n["id"] for n in ui_wf["nodes"] if n["type"] == "MAINodes_H3DiTBrickKeystone")
    assert nodes_by_id[dit_node_id]["widgets_values_named"]["block_mode"] == "top8_strided"
    assert nodes_by_id[dit_node_id]["widgets_values_named"]["blocks"] == "16,20,24,28,32,36,40,44"
    ka_to_dit_linked = False
    for link in ui_wf["links"]:
        lid, src_id, src_slot, dst_id, dst_slot, ltype = link
        assert lid not in link_ids
        link_ids.add(lid)
        src_node = nodes_by_id[src_id]
        dst_node = nodes_by_id[dst_id]
        assert src_node["outputs"][src_slot]["type"] == ltype
        assert lid in src_node["outputs"][src_slot]["links"]
        assert dst_node["inputs"][dst_slot]["type"] == ltype
        assert dst_node["inputs"][dst_slot]["link"] == lid
        if src_id == ka_node_id and dst_id == dit_node_id and ltype == "MODEL":
            ka_to_dit_linked = True
    assert ka_to_dit_linked, "MAINodes_H3DiTBrickKeystone must wire AFTER GeiruKeystoneAttention!"

    # 3. Zero private host-path, unrelated codename, or internal Table-NN jargon leaks
    forbidden_tokens = [
        "ban" + "tam",
        "/mnt/" + "weights",
        "/home/" + "user",
        "/" + "mnt/" + "work",
        "table 81",
        "table 82",
        "table 90",
        "table 91",
        "table 92",
        "table 95",
    ]
    files_to_scan = [
        REPO_ROOT / "h3_surgical_retake_math.py",
        REPO_ROOT / "kvdeck_text_bricks.py",
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "KVDECK_TEXT_BRICKS.md",
        REPO_ROOT / "examples" / "h3_kvdeck_text_bricks_storyboard_api.json",
        REPO_ROOT / "examples" / "kvdeck_retconshear_world_workflow.json",
    ]
    for fpath in files_to_scan:
        low = fpath.read_text(encoding="utf-8").lower()
        for tok in forbidden_tokens:
            assert tok not in low, f"Forbidden token {tok!r} leaked into {fpath.name}"
        assert "/home/" not in low, f"Machine home path leaked into {fpath.name}"
        assert "/mnt/" not in low, f"Machine mount path leaked into {fpath.name}"


def test_salience_handle_summary_reentrant_lock_no_deadlock():
    """Regression test: H3SalienceHandle.summary() calls memory_bytes() while holding _lock."""
    handle = ktb.H3SalienceHandle(
        prompt="Archmage Penguin walks across the moonlit observatory.",
        entity_keywords=["penguin", "archmage"],
        entity_match={"matched_keywords": {"penguin": [1], "archmage": [0]}},
        blocks=(16, 20, 24),
    )
    sal = torch.ones((4, 8, 12), dtype=torch.float32)
    handle.accumulate_cpu(sal, (4, 8, 12), block_idx=16, step_idx=3)
    # Must NOT deadlock on re-entrant _lock acquisition via summary() -> memory_bytes()
    s = handle.summary()
    assert "H3SalienceHandle(" in s
    assert "count=1" in s
    assert "cpu_mem=" in s
    assert handle.memory_bytes() == sal.numel() * sal.element_size()


# =============================================================================
# 8. H3SurgicalRetake (v4) — Pure-Math, CC Satellite Pruner, Presets & Room KV
# =============================================================================

def test_surgical_retake_pure_math_imports_without_torch():
    """Verify in a clean subprocess that `h3_surgical_retake_math.py` imports ZERO torch/scipy."""
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import numpy as np, h3_surgical_retake_math as srm; "
        "sal = np.zeros((42, 16, 28), dtype=np.float32); "
        "sal[:, 4:12, 10:18] = 1.0; "
        "sal[:, 6, 25] = 0.95; "
        "b = srm.snap_pixel_frame_to_h3_latent_boundary(56, n_frames=141, n_lat=42); "
        "m = srm.build_surgical_retake_mask_np(sal, t_split=b['latent_index'], min_component_ratio=0.10); "
        "sig = srm.compute_h3_flow_sigmas_np(20, shift=12.0); "
        "sl = srm.slice_flow_sigmas_for_t_edit(sig, 0.65); "
        "print(json.dumps({"
        "'torch_imported': 'torch' in sys.modules, "
        "'scipy_imported': 'scipy' in sys.modules, "
        "'lat_idx': b['latent_index'], "
        "'door_patch_pruned': float(m['mask_hard_pruned_thw'][20, 6, 25]), "
        "'n_edit_steps': sl['n_edit_steps']"
        "}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    res = json.loads(out)
    assert res["torch_imported"] is False
    assert res["scipy_imported"] is False
    assert res["lat_idx"] == 17
    assert res["door_patch_pruned"] == 0.0
    assert res["n_edit_steps"] == 13


def test_surgical_retake_connected_component_satellite_pruner():
    """Verify tiny isolated background/right-door islands are strictly zeroed while main cluster(s) stay."""
    sal = np.zeros((42, 16, 28), dtype=np.float32)
    # Main subject+prop cluster (64 patches per frame)
    sal[:, 4:12, 8:16] = 1.0
    # Secondary prop cluster (12 patches = 18.75% >= 10% -> MUST be preserved!)
    sal[:, 10:13, 18:22] = 0.95
    # Two tiny isolated satellite speckles on right oak door & far-left wall (1-2 patches < 10% -> MUST be pruned!)
    sal[:, 5, 26] = 0.95
    sal[:, 11:13, 25] = 0.92
    sal[:, 7, 1] = 0.90

    # 1. Direct 2D CC pruner unit check
    raw_bin = sal[20] >= 0.5
    pruned_2d, cc_st = ktb.prune_connected_components_2d(raw_bin, min_component_ratio=0.10)
    assert cc_st["components_before"] == 5
    assert cc_st["components_after"] == 2
    assert cc_st["satellites_removed"] == 3
    assert cc_st["patches_removed"] == 4
    assert bool(pruned_2d[5, 26]) is False
    assert bool(pruned_2d[11, 25]) is False
    assert bool(pruned_2d[7, 1]) is False
    assert bool(pruned_2d[6, 12]) is True   # primary subject cluster preserved
    assert bool(pruned_2d[11, 20]) is True  # 18.75% secondary prop cluster preserved

    # 2. Full 3D mask pipeline: pruning BEFORE dilation stops speckles from blooming onto right door!
    m_pruned = ktb.build_surgical_retake_mask_np(
        sal, t_split=17, min_component_ratio=0.10, dilate_spatial=2, hard_binary=False
    )
    m_unpruned = ktb.build_surgical_retake_mask_np(
        sal, t_split=17, min_component_ratio=0.0, dilate_spatial=2, hard_binary=False
    )
    # Satellite locations are strictly 0.0 in pruned hard & soft masks, whereas unpruned bloated them!
    assert float(m_unpruned["mask_hard_pruned_thw"][25, 5, 26]) == 1.0
    assert float(m_pruned["mask_hard_pruned_thw"][25, 5, 26]) == 0.0
    assert float(m_pruned["mask_hard_pruned_thw"][25, 11:13, 25].max()) == 0.0
    assert float(m_pruned["mask_hard_pruned_thw"][25, 7, 1]) == 0.0
    assert float(m_pruned["mask_patch_thw"][25, 5, 26]) == 0.0
    assert float(m_pruned["mask_patch_thw"][25, 7, 1]) == 0.0
    assert m_pruned["stats"]["satellite_area_pruned_pct"] > 5.0
    assert m_pruned["stats"]["active_frac_strict_zero_room"] > m_unpruned["stats"]["active_frac_strict_zero_room"]
    # Strict causal-VAE opening lock and quantization ceiling
    assert float(m_pruned["mask_patch_thw"][:17].max()) == 0.0
    assert m_pruned["stats"]["unique_level_count"] <= 17


def test_surgical_retake_three_stiffness_presets_causal_lock_and_jacobian():
    """Verify all 3 creator stiffness presets, causal-VAE boundary snapping, shift=12.0 parity & Jacobian."""
    sig20 = ktb.compute_h3_flow_sigmas_np(steps=20, shift=12.0)
    assert sig20.shape == (21,)
    assert float(sig20[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(sig20[-1]) == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(sig20) < 0.0)
    # Exact shift=12.0 analytic check at step 10 (t=0.5): (12*0.5)/(1+11*0.5) = 6.0 / 6.5
    assert float(sig20[10]) == pytest.approx(6.0 / 6.5, abs=1e-5)

    # 3 Creator Stiffness Presets + custom
    p_micro = ktb.resolve_surgical_retake_preset("micro_tweak")
    p_surg = ktb.resolve_surgical_retake_preset("surgical_retake")
    p_bold = ktb.resolve_surgical_retake_preset("bold_reperformance")
    p_cust = ktb.resolve_surgical_retake_preset("custom", t_edit=0.72, min_component_ratio=0.15)

    assert p_micro["t_edit"] == pytest.approx(0.45)
    assert p_surg["t_edit"] == pytest.approx(0.65)
    assert p_bold["t_edit"] == pytest.approx(0.78)
    assert p_cust["t_edit"] == pytest.approx(0.72) and p_cust["min_component_ratio"] == pytest.approx(0.15)

    s_micro = ktb.slice_flow_sigmas_for_t_edit(sig20, p_micro["t_edit"])
    s_surg = ktb.slice_flow_sigmas_for_t_edit(sig20, p_surg["t_edit"])
    s_bold = ktb.slice_flow_sigmas_for_t_edit(sig20, p_bold["t_edit"])
    assert s_micro["n_edit_steps"] == 9 and s_micro["start_step"] == 11
    assert s_surg["n_edit_steps"] == 13 and s_surg["start_step"] == 7
    assert s_bold["n_edit_steps"] == 16 and s_bold["start_step"] == 4
    assert s_micro["sigma_start"] < s_surg["sigma_start"] < s_bold["sigma_start"] < 1.0

    with pytest.raises(ValueError, match="Unsupported surgical retake preset"):
        ktb.resolve_surgical_retake_preset("nonexistent")

    # Exact MiniMax-H3 causal-VAE chunk boundaries (141f / 42lat)
    b56 = ktb.snap_pixel_frame_to_h3_latent_boundary(56, n_frames=141, n_lat=42)
    assert b56["latent_index"] == 17 and b56["snapped_frame"] == 56 and b56["locked_frames_end"] == 55
    assert b56["is_exact_causal_chunk_boundary"] is True and b56["audio_split_index"] == 93

    b50 = ktb.snap_pixel_frame_to_h3_latent_boundary(50, n_frames=141, n_lat=42, snap_to_chunk_boundary=True)
    assert b50["latent_index"] == 17 and b50["snapped_frame"] == 56

    b0 = ktb.snap_pixel_frame_to_h3_latent_boundary(0, n_frames=141, n_lat=42)
    assert b0["latent_index"] == 0 and b0["snapped_frame"] == 0 and b0["audio_split_index"] == 0

    # Continuous variable-stiffness CONST flow-matching Jacobian identity (out * m)
    rng = np.random.default_rng(77)
    z_base = rng.standard_normal((1, 4, 6, 4, 4)).astype(np.float32)
    z_clean = rng.standard_normal((1, 4, 6, 4, 4)).astype(np.float32)
    eps = rng.standard_normal((1, 4, 6, 4, 4)).astype(np.float32)
    m = np.zeros((1, 1, 6, 4, 4), dtype=np.float32)
    m[:, :, 3:, 1:3, 1:3] = 1.0
    m[:, :, 3:, 0, 1:3] = 0.5
    jac = ktb.compute_masked_const_velocity_jacobian_step(z_clean, eps, m, sigma=s_surg["sigma_start"], z_base=z_base)
    assert float(np.max(np.abs(jac["x0_pred"] - z_clean))) < 1e-5
    assert float(np.max(np.abs(jac["out_inpaint"][:, :, :3] - z_base[:, :, :3]))) == 0.0
    assert float(jac["t_row"][:, :, :3].min()) == pytest.approx(0.999, abs=1e-6)


def test_surgical_retake_node_room_kv_blend_and_lowvram_kijai_handoff():
    """Verify MAINodes_H3SurgicalRetake node, in-place Room KV blend shape, and Kijai list-handoff safety."""
    gen = torch.Generator().manual_seed(8080)
    patcher = _make_stub_50block_h3_patcher(heads=4, head_dim=16, seed=8080)
    sigmas_20 = torch.from_numpy(ktb.compute_h3_flow_sigmas_np(steps=20, shift=12.0))

    # 1. Exact [1, H, S_len, d] Room KV in-place blend check (zero extra sequence tokens!)
    s_txt, s_vid, s_aud = 6, 16, 4
    s_tot = s_txt + s_vid + s_aud
    k_live = torch.randn((1, 4, s_tot, 16), generator=gen)
    v_live = torch.randn((1, 4, s_tot, 16), generator=gen)
    k_orig, v_orig = k_live.clone(), v_live.clone()
    k_clean = torch.randn((1, 4, s_vid, 16), generator=gen)
    v_clean = torch.randn((1, 4, s_vid, 16), generator=gen)
    mask_vid = torch.tensor([0.0] * 6 + [0.5, 0.5] + [1.0] * 6 + [0.0, 0.0])
    pin_w = (1.0 - mask_vid).view(1, 1, s_vid, 1)

    ktb.blend_pinned_video_kv_inplace(k_live, v_live, k_clean, v_clean, pin_w, s_txt, s_txt + s_vid)
    assert k_live.shape == (1, 4, s_tot, 16)
    assert torch.equal(k_live[:, :, :s_txt, :], k_orig[:, :, :s_txt, :])
    assert torch.equal(k_live[:, :, s_txt + s_vid :, :], k_orig[:, :, s_txt + s_vid :, :])
    assert float((k_live[:, :, s_txt : s_txt + 6, :] - k_clean[:, :, :6, :]).abs().max().item()) < 1e-6
    assert float((k_live[:, :, s_txt + 8 : s_txt + 14, :] - k_orig[:, :, s_txt + 8 : s_txt + 14, :]).abs().max().item()) < 1e-6
    expected_mid = 0.5 * k_orig[:, :, s_txt + 6, :] + 0.5 * k_clean[:, :, 6, :]
    assert float((k_live[:, :, s_txt + 6, :] - expected_mid).abs().max().item()) < 1e-6

    # 2. Full MAINodes_H3SurgicalRetake node test (42x8x8 video -> 42x4x4 patch = 672 tokens, + audio 235)
    lt, lh, lw = 42, 8, 8
    hp, wp = lh // 2, lw // 2
    s_vid_node = lt * hp * wp
    v_lat = torch.randn((1, 24, lt, lh, lw), generator=gen)
    a_lat = torch.randn((1, 128, 1, 235), generator=gen)
    base_latent = {"samples": (v_lat, a_lat)}

    sal_vol = torch.zeros((lt, hp, wp), dtype=torch.float32)
    sal_vol[:, 1:3, 1:3] = 1.0  # 2x2 center cluster
    sal_handle = ktb.H3SalienceHandle(salience_thw=sal_vol)

    # Pre-captured reusable Room KV bank on Top-8 blocks (stored on CPU -> --lowvram safe!)
    kv_dict = {
        bi: (
            torch.randn((1, 4, s_vid_node, 16), generator=gen, dtype=torch.bfloat16),
            torch.randn((1, 4, s_vid_node, 16), generator=gen, dtype=torch.bfloat16),
        )
        for bi in ktb.DIT_KEYSTONE_TOP8_STRIDED_BLOCKS
    }
    kv_bank = ktb.H3RoomKVBank(kv_dict, video_span=(10, 10 + s_vid_node), storage_device="cpu")

    node = ktb.MAINodes_H3SurgicalRetake()
    m_patched, masked_lat, sliced_sig, out_bank, preview_img, report = node.prepare_retake(
        model=patcher,
        base_latent=base_latent,
        preset="bold_reperformance",
        edit_start_frame=56,
        total_steps=20,
        min_component_ratio=0.10,
        use_room_kv=True,
        salience_handle=sal_handle,
        sigmas=sigmas_20,
        room_kv_bank=kv_bank,
    )
    assert out_bank is kv_bank
    assert sliced_sig.shape == (17,)  # bold_reperformance = 16/20 steps -> 17 sigma points!
    assert "preset=bold_reperformance" in report
    assert "lock=f0..55 (lat 0..16" in report
    assert "room_kv=on(reused 8blk" in report
    assert preview_img.shape[0] == 1 and preview_img.shape[-1] == 3

    nm = masked_lat["noise_mask"]
    v_mask, a_mask = nm.unbind() if (hasattr(nm, "unbind") and callable(nm.unbind)) else nm
    assert v_mask.shape == (1, 1, lt, lh, lw)
    assert a_mask.shape == (1, 1, 1, 235)
    assert float(v_mask[:, :, :17].max().item()) == 0.0
    assert float(a_mask[:, :, :, :93].max().item()) == 0.0
    assert float(v_mask[:, :, 20:].max().item()) > 0.8

    # 3. Verify Kijai list-handoff + zero persistent pin_cache on active step vs bit-exact passthrough at final step
    layout = types.SimpleNamespace(seq_len=10 + s_vid_node, segments=[(0, 10, "text"), (10, 10 + s_vid_node, "video")])
    x_seq = torch.randn((10 + s_vid_node, 64), generator=gen)
    y16_orig = patcher.diffusion_model.blocks[16].attn.forward(
        x_seq, rope_freqs=None, transformer_options={"minimax_h3_layout": layout}
    )

    seen_states: List[Dict[str, Any]] = []

    def _exec_active(_x, _ts, _ctx, topts):
        seen_states.append(topts[ktb.SURGICAL_RETAKE_WRAPPER_KEY])
        assert topts[ktb.SURGICAL_RETAKE_WRAPPER_KEY]["gate"] == 1.0
        kijai_in = [x_seq]
        y_act = m_patched.object_patches["diffusion_model.blocks.16.attn.forward"](
            kijai_in, rope_freqs=None, transformer_options=topts
        )
        assert len(kijai_in) == 0, "Kijai list handoff must pop() on active Room KV injection!"
        assert float((y_act - y16_orig).abs().max().item()) > 1e-4
        return y_act

    m_patched.wrappers[ktb.SURGICAL_RETAKE_WRAPPER_KEY](
        _exec_active,
        v_lat,
        torch.tensor([float(sliced_sig[0].item()) * 1000.0]),
        None,
        {"sample_sigmas": sliced_sig, "minimax_h3_layout": layout},
    )
    assert len(seen_states[0]["pin_cache"]) == 0, "pin_cache must clear after every step for --lowvram!"

    # Final step (index 15 of 16 -> frac=1.0 -> cosine taper gate=0.0): bit-exact passthrough!
    def _exec_final(_x, _ts, _ctx, topts):
        assert topts[ktb.SURGICAL_RETAKE_WRAPPER_KEY]["gate"] == pytest.approx(0.0, abs=1e-6)
        kijai_in = [x_seq]
        y_end = m_patched.object_patches["diffusion_model.blocks.16.attn.forward"](
            kijai_in, rope_freqs=None, transformer_options=topts
        )
        assert len(kijai_in) == 0
        assert torch.equal(y_end, y16_orig), "gate==0.0 must execute bit-exact passthrough!"
        return y_end

    m_patched.wrappers[ktb.SURGICAL_RETAKE_WRAPPER_KEY](
        _exec_final,
        v_lat,
        torch.tensor([float(sliced_sig[-2].item()) * 1000.0]),
        None,
        {"sample_sigmas": sliced_sig, "minimax_h3_layout": layout},
    )

