"""Pure-CPU verification suite for `kvdeck_text_bricks` (ComfyUI-MAINodes).

Runs cleanly with zero GPU, zero network, and zero ComfyUI core dependency:
    CUDA_VISIBLE_DEVICES="" pytest -p no:anyio -q -W error tests/test_kvdeck_text_bricks.py
"""
from __future__ import annotations

import dataclasses
import io
import json
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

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
    assert len(geiru_calls) == 1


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
# 7. Example Workflow Validity & Zero Host-Path / Internal-Codename Leaks
# =============================================================================

def test_example_workflow_and_hygiene_leak_audit():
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

    # Zero private host-path or unrelated codename leaks across all new files
    forbidden_tokens = [
        "ban" + "tam",
        "/mnt/" + "weights",
        "/home/" + "user",
        "/" + "mnt/" + "work",
    ]
    files_to_scan = [
        REPO_ROOT / "kvdeck_text_bricks.py",
        REPO_ROOT / "docs" / "KVDECK_TEXT_BRICKS.md",
        REPO_ROOT / "examples" / "h3_kvdeck_text_bricks_storyboard_api.json",
    ]
    for fpath in files_to_scan:
        low = fpath.read_text(encoding="utf-8").lower()
        for tok in forbidden_tokens:
            assert tok not in low, f"Forbidden token {tok!r} leaked into {fpath.name}"
        assert "/home/" not in low, f"Machine home path leaked into {fpath.name}"
        assert "/mnt/" not in low, f"Machine mount path leaked into {fpath.name}"
