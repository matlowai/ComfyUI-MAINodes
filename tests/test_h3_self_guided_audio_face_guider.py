# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-GPU real-contract CPU fixtures & workflow layout/schema gates for
`MAINodes_H3SelfGuidedAudioMaskedVelocityGuider` (< 2 s on CPU).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
for _p in (str(REPO_ROOT), str(FIXTURES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h3_self_guided_audio_face_guider as sg
import nodes_h3_crystal_lora as crystal_nodes
from h3_real_contract_fixtures import DuckNestedTensor, make_nested_av_latent

ALL_NODE_MAPPINGS: Dict[str, Any] = {
    **sg.NODE_CLASS_MAPPINGS,
    **crystal_nodes.NODE_CLASS_MAPPINGS,
}

CONNECTION_TYPES = {
    "MODEL", "CONDITIONING", "LATENT", "IMAGE", "VAE", "CLIP", "CONTROL_NET",
    "NOISE", "GUIDER", "SAMPLER", "SIGMAS", "MASK", "AUDIO", "VIDEO",
    "H3_LORA_STACK", "H3_ATTENTION_COUPLERS", "KVDECK_TEXT_BRICK",
}

FORBIDDEN_SUBSTRINGS = (
    "/mnt/" + "weights",
    "/mnt/" + "work",
    "/home/" + "dylan",
)
PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


# =============================================================================
# Lightweight Real-Contract CPU MiniMax-H3 Fixtures (Zero GPU, Zero Weights)
# =============================================================================

class _TinyAttn(nn.Module):
    def __init__(self, d_model: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        with torch.no_grad():
            eye = torch.eye(d_model, dtype=torch.float32)
            self.qkv_proj.weight.copy_(torch.cat([eye, eye, eye], dim=0))

    def forward(self, x: torch.Tensor, rope_freqs: Any = None, transformer_options: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        return x


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.attn = _TinyAttn(d_model=d_model, heads=heads)
        self.norm1 = nn.Identity()


class _TinyH3Model:
    """Real-contract CPU model driving genuine PyTorch pre-hooks on `dm.blocks[bi].attn`."""

    def __init__(
        self,
        *,
        num_blocks: int = 4,
        d_model: int = 32,
        heads: int = 4,
        grid_thw: Tuple[int, int, int] = (7, 4, 6),
        text_len: int = 8,
        fail_on_step: Optional[int] = None,
    ) -> None:
        self.d_model = d_model
        self.grid_thw = grid_thw
        self.text_len = text_len
        self.fail_on_step = fail_on_step
        self.call_count = 0
        self.stem_calls = 0
        self.base_calls = 0

        blocks = nn.ModuleList([_TinyBlock(d_model=d_model, heads=heads) for _ in range(num_blocks)])
        cond_proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            cond_proj.weight.copy_(torch.eye(d_model, dtype=torch.float32))
        self.diffusion_model = SimpleNamespace(blocks=blocks, condition_proj=cond_proj)
        self.model_sampling = SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=4.0)

        # Build deterministic concept-aligned video query tokens: center patch aligns with dim 0 ("face")
        t_lat, h_p, w_p = grid_thw
        n_vid = t_lat * h_p * w_p
        vid_tokens = torch.zeros((n_vid, d_model), dtype=torch.float32)
        vid_tokens[:, 1] = 3.0  # background aligns with dim 1
        for ti in range(t_lat):
            for hi in range(h_p):
                for wi in range(w_p):
                    if 1 <= hi <= 2 and 2 <= wi <= 3:
                        idx = ti * (h_p * w_p) + hi * w_p + wi
                        vid_tokens[idx, 0] = 8.0
                        vid_tokens[idx, 1] = 0.0
        txt_tokens = torch.zeros((text_len, d_model), dtype=torch.float32)
        txt_tokens[:, 1] = 3.0
        txt_tokens[text_len - 1, 0] = 8.0
        txt_tokens[text_len - 1, 1] = 0.0
        self._packed_seq = torch.cat([txt_tokens, vid_tokens], dim=0)
        self._layout = SimpleNamespace(
            seq_len=int(self._packed_seq.shape[0]),
            segments=[(0, text_len, "text"), (text_len, text_len + n_vid, "video")],
        )

    def predict_branch(
        self,
        x_in: Any,
        timestep: Any,
        *,
        cond_key: str,
        cond: Any,
        model_options: Dict[str, Any],
        seed: Optional[int],
    ) -> Any:
        if self.fail_on_step is not None and self.call_count >= self.fail_on_step:
            raise RuntimeError("injected_mid_sampling_failure")
        self.call_count += 1
        if cond_key == "stem":
            self.stem_calls += 1
        else:
            self.base_calls += 1

        # Fire real PyTorch pre-hooks on every block!
        topts = {"minimax_h3_layout": self._layout}
        for blk in self.diffusion_model.blocks:
            blk.attn(self._packed_seq, None, transformer_options=topts)

        # Predict distinct base vs stem denoised targets so masked velocity delta is cleanly observable
        if cond_key == "stem":
            return x_in * 0.5 + 1.25
        return x_in * 0.5 - 0.15


class _TinyModelPatcher:
    def __init__(self, inner: _TinyH3Model) -> None:
        self.model = inner
        self.model_options: Dict[str, Any] = {}

    def get_model_object(self, name: str) -> Any:
        return getattr(self.model, name)


class _TinyClip:
    def __init__(self, d_model: int = 32) -> None:
        self.d_model = d_model
        self._vocab = {10: "Close-up", 11: " portrait", 12: " of", 13: " face", 14: " background"}

        class _HFTok:
            def __init__(self, vocab: Dict[int, str]) -> None:
                self._vocab = vocab

            def decode(self, ids: Sequence[int]) -> str:
                return "".join(self._vocab.get(int(i), " tok") for i in ids)

        self.tokenizer = SimpleNamespace(qwen3vl_32b=SimpleNamespace(tokenizer=_HFTok(self._vocab)))

    def tokenize(self, text: str) -> Dict[str, List[List[Tuple[int, float]]]]:
        if "face" in text.lower():
            return {"qwen3vl_32b": [[(10, 1.0), (11, 1.0), (12, 1.0), (13, 1.0)]]}
        return {"qwen3vl_32b": [[(10, 1.0), (14, 1.0), (14, 1.0)]]}

    def encode_from_tokens_scheduled(self, tokens: Any) -> List[List[Any]]:
        ids = [t[0] for t in next(iter(tokens.values()))[0]]
        emb = torch.zeros((1, len(ids), self.d_model), dtype=torch.float32)
        for i, tid in enumerate(ids):
            if tid == 13:
                emb[0, i, 0] = 6.0  # "face" aligned with dim 0
            else:
                emb[0, i, 1] = 4.0  # background aligned with dim 1
        return [[emb, {}]]


class _TinyAudioVAE:
    """Deterministic stereo 32 kHz Audio VAE: quiet first 25% & last 20%, loud middle burst."""

    def __init__(self, sr: int = 32000, hop_length: int = 800) -> None:
        self.audio_sample_rate = sr
        self.first_stage_model = SimpleNamespace(hop_length=hop_length)
        self.decode_calls = 0

    def decode(self, lat_in: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        b = int(lat_in.shape[0])
        t_in = int(lat_in.shape[-1])
        hop = int(self.first_stage_model.hop_length)
        n_samp = t_in * hop
        t = torch.arange(n_samp, dtype=torch.float32) / float(self.audio_sample_rate)
        sig = torch.sin(2.0 * math.pi * 440.0 * t) * 0.9
        env = torch.zeros(n_samp, dtype=torch.float32)
        # Pad-aware: loud in middle [35% .. 70%], exact silence at start & end
        i0 = int(0.35 * n_samp)
        i1 = int(0.70 * n_samp)
        env[i0:i1] = 1.0
        wf = (sig * env).view(1, n_samp, 1).expand(b, n_samp, 2).contiguous()
        return wf


def _make_base_and_stem_conds(d_model: int = 32, text_len: int = 8) -> Tuple[List[List[Any]], List[List[Any]]]:
    base = torch.zeros((1, text_len, d_model), dtype=torch.float32)
    base[0, :, 1] = 3.0
    base[0, text_len - 1, 0] = 6.0
    base[0, text_len - 1, 1] = 0.0
    stem = base.clone()
    stem[0, text_len - 1, 2] = 5.0
    return [[base, {}]], [[stem, {}]]


# =============================================================================
# Tests
# =============================================================================

def test_node_registration_and_exact_202121df_defaults() -> None:
    cls_name = "MAINodes_H3SelfGuidedAudioMaskedVelocityGuider"
    assert cls_name in sg.NODE_CLASS_MAPPINGS
    assert cls_name in sg.NODE_DISPLAY_NAME_MAPPINGS
    it = sg.MAINodes_H3SelfGuidedAudioMaskedVelocityGuider.INPUT_TYPES()
    req = it["required"]
    opt = it["optional"]

    expected_defaults = {
        "concept_word": "face",
        "concept_carrier": "Close-up portrait of a person's face",
        "mask_blocks": "16,20,24,28,32,36,40,44",
        "mask_start_step": 4,
        "mask_end_step": 7,
        "fork_step": 8,
        "audio_probe_steps": "7,8,12",
        "bg_percentile": 75.0,
        "hi_percentile": 99.0,
        "soft_lo": 0.30,
        "soft_hi": 0.72,
        "audio_band": "full",
        "strength_start": 6.5,
        "strength_end": 2.0,
        "feather_floor": 0.08,
        "enabled": True,
    }
    for k in ("model", "positive_base", "positive_stem"):
        assert k in req
    for k, v in expected_defaults.items():
        assert k in req, f"Missing required input {k!r}"
        assert req[k][1]["default"] == v, f"Default mismatch on {k!r}: {req[k][1]['default']!r} != {v!r}"
    assert "audio_vae" in opt and opt["audio_vae"][0] == "VAE"
    assert "clip" in opt and opt["clip"][0] == "CLIP"


def test_standalone_concept_salience_and_smooth_normalize_bounds() -> None:
    t_lat, h_p, w_p = 7, 6, 8
    n_vid = t_lat * h_p * w_p
    heads, head_dim, l_p = 4, 16, 6

    q_video = torch.zeros((1, heads, n_vid, head_dim), dtype=torch.float32)
    q_video[:, :, :, 1] = 2.0  # background
    for ti in range(t_lat):
        for hi in range(2, 4):
            for wi in range(3, 5):
                idx = ti * (h_p * w_p) + hi * w_p + wi
                q_video[:, :, idx, 0] = 6.0
                q_video[:, :, idx, 1] = 0.0

    k_prompt = torch.zeros((1, heads, l_p, head_dim), dtype=torch.float32)
    k_prompt[:, :, :, 1] = 2.0
    k_concept = torch.zeros((1, heads, 1, head_dim), dtype=torch.float32)
    k_concept[:, :, 0, 0] = 6.0

    sal = sg.compute_standalone_concept_salience_from_qk(
        q_video, k_prompt, k_concept, (t_lat, h_p, w_p), query_chunk_size=64, head_chunk_size=2
    )
    assert tuple(sal.shape) == (t_lat, h_p, w_p)
    assert bool(torch.isfinite(sal).all())

    m_soft, sharpness = sg.smooth_and_normalize_salience_3d(
        sal.numpy(), bg_percentile=75.0, hi_percentile=99.0, soft_lo=0.30, soft_hi=0.72, feather_floor=0.08
    )
    assert m_soft.shape == (t_lat, h_p, w_p)
    assert float(m_soft.min()) >= 0.0 and float(m_soft.max()) <= 1.0
    assert sharpness > 0.0
    # Center concept region active; far corners suppressed to exact 0.0
    assert float(m_soft[:, 2:4, 3:5].mean()) > 0.5
    assert float(m_soft[:, 0, 0].max()) == 0.0
    assert float(m_soft[:, -1, -1].max()) == 0.0


def test_soft_knee_audio_envelope_and_causal_latent_projection() -> None:
    sr, fps, num_frames, latent_t = 32000, 24.0, 73, 22
    n_samples = int(round((num_frames / fps) * sr))
    t = torch.arange(n_samples, dtype=torch.float32) / float(sr)
    wf = torch.zeros((1, 2, n_samples), dtype=torch.float32)
    s_on = int(round((14.0 / fps) * sr))
    s_off = int(round((54.0 / fps) * sr))
    tone = 0.85 * torch.sin(2.0 * math.pi * 440.0 * t[s_on:s_off])
    wf[0, 0, s_on:s_off] = tone
    wf[0, 1, s_on:s_off] = tone

    env = sg.compute_soft_knee_audio_envelope(
        {"waveform": wf, "sample_rate": sr}, num_frames=num_frames, fps=fps, audio_band="full", noise_floor=0.08
    )
    assert env.shape == (num_frames,)
    assert float(env[:9].max()) == 0.0, "Quiet opening f=0..8 must be exact 0.0"
    assert float(env[65:].max()) == 0.0, "Quiet recovery f=65..72 must be exact 0.0"
    assert float(env[20:45].mean()) > 0.65, "Sustained roar frames must be strongly active"

    env_lat = sg.frame_envelope_to_video_latent_curve(env, latent_t=latent_t, noise_floor=0.08)
    assert env_lat.shape == (latent_t,)
    assert float(env_lat[0]) == 0.0 and float(env_lat[1]) == 0.0 and float(env_lat[-1]) == 0.0
    assert float(env_lat[6:14].mean()) > 0.65

    m_patch = np.ones((latent_t, 4, 6), dtype=np.float32) * env_lat[:, None, None]
    m_up = sg.upsample_m3d_to_video_latent(m_patch, env_lat, latent_h=8, latent_w=12)
    assert tuple(m_up.shape) == (1, 1, latent_t, 8, 12)
    assert float(m_up[:, :, 0].max().item()) == 0.0
    assert float(m_up[:, :, -1].max().item()) == 0.0


def test_reflect_pad_audio_vae_decode_contract() -> None:
    a_vae = _TinyAudioVAE(sr=32000, hop_length=800)
    z_a = torch.randn((1, 32, 2, 93), dtype=torch.float32)
    aud, ms = sg.decode_audio_latent_reflect(z_a, a_vae, target_samples=97333, pad_frames=4)
    assert a_vae.decode_calls == 1
    assert ms >= 0.0
    assert aud["sample_rate"] == 32000
    assert tuple(aud["waveform"].shape) == (1, 2, 97333)
    assert bool(torch.isfinite(aud["waveform"]).all())


@pytest.mark.parametrize("prefer_comfy", [False, True])
def test_end_to_end_nested_tensor_av_exact_bg_and_audio_lock(prefer_comfy: bool) -> None:
    # Real MiniMax-H3 56f NestedTensor contract: 5D video (1, 4, 17, 8, 12) + 4D stereo audio (1, 32, 2, 93)
    nt_latent = make_nested_av_latent(
        batch=1, vid_channels=4, lt=17, lh=8, lw=12, aud_channels=32, aud_stereo=2, aud_len=93, seed=101, prefer_comfy=prefer_comfy
    )
    nt_noise = make_nested_av_latent(
        batch=1, vid_channels=4, lt=17, lh=8, lw=12, aud_channels=32, aud_stereo=2, aud_len=93, seed=202, prefer_comfy=prefer_comfy
    )
    assert torch.is_tensor(nt_latent) is False
    assert not hasattr(nt_latent, "detach")

    pos_base, pos_stem = _make_base_and_stem_conds(d_model=32, text_len=8)
    clip = _TinyClip(d_model=32)
    a_vae = _TinyAudioVAE(sr=32000, hop_length=800)
    sigmas = torch.linspace(1.0, 0.0, steps=16, dtype=torch.float32)  # 15 steps: mask 4..7, fork 8, probes 7,8,12

    node = sg.MAINodes_H3SelfGuidedAudioMaskedVelocityGuider()

    # 1. Unguided baseline (enabled=False)
    m_base = _TinyModelPatcher(_TinyH3Model(num_blocks=4, d_model=32, heads=4, grid_thw=(17, 4, 6), text_len=8))
    (guider_base,) = node.build_guider(
        model=m_base,
        positive_base=pos_base,
        positive_stem=pos_stem,
        mask_blocks="0,1,2,3",
        mask_start_step=4,
        mask_end_step=7,
        fork_step=8,
        audio_probe_steps="7,8,12",
        enabled=False,
        audio_vae=a_vae,
        clip=clip,
    )
    out_base = guider_base.sample(nt_noise, nt_latent, sampler=None, sigmas=sigmas, seed=242731)
    assert m_base.model.stem_calls == 0

    # 2. Guided 1-pass run (enabled=True)
    m_dial = _TinyModelPatcher(_TinyH3Model(num_blocks=4, d_model=32, heads=4, grid_thw=(17, 4, 6), text_len=8))
    (guider_dial,) = node.build_guider(
        model=m_dial,
        positive_base=pos_base,
        positive_stem=pos_stem,
        concept_word="face",
        concept_carrier="Close-up portrait of a person's face",
        mask_blocks="0,1,2,3",
        mask_start_step=4,
        mask_end_step=7,
        fork_step=8,
        audio_probe_steps="7,8,12",
        bg_percentile=75.0,
        hi_percentile=99.0,
        soft_lo=0.30,
        soft_hi=0.72,
        audio_band="full",
        strength_start=6.5,
        strength_end=2.0,
        feather_floor=0.08,
        enabled=True,
        audio_vae=a_vae,
        clip=clip,
    )
    out_dial = guider_dial.sample(nt_noise, nt_latent, sampler=None, sigmas=sigmas, seed=242731)

    z_v_base, z_a_base = out_base.unbind()
    z_v_dial, z_a_dial = out_dial.unbind()
    assert tuple(z_a_dial.shape) == (1, 32, 2, 93)

    # Exact 0.0 4D stereo audio lock!
    audio_max_err = float((z_a_dial - z_a_base).abs().max().item())
    assert audio_max_err == 0.0, f"4D stereo audio must be exact 0.0 locked, got {audio_max_err}"

    # Exact 0.0 outside-mask background (corner pixels across all frames) & quiet opening/ending frames!
    corner_err = float((z_v_dial[:, :, :, 0, 0] - z_v_base[:, :, :, 0, 0]).abs().max().item())
    quiet_t0_err = float((z_v_dial[:, :, 0, :, :] - z_v_base[:, :, 0, :, :]).abs().max().item())
    quiet_end_err = float((z_v_dial[:, :, -1, :, :] - z_v_base[:, :, -1, :, :]).abs().max().item())
    assert corner_err == 0.0, f"Background corner must be exact 0.0 locked, got {corner_err}"
    assert quiet_t0_err == 0.0, f"Quiet opening frame t=0 must be exact 0.0 locked, got {quiet_t0_err}"
    assert quiet_end_err == 0.0, f"Quiet closing frame t=-1 must be exact 0.0 locked, got {quiet_end_err}"

    # Active center face ROI during loud middle frames (latents 7..11) MUST be strongly transformed!
    face_active_diff = float((z_v_dial[:, :, 7:12, 2:6, 4:8] - z_v_base[:, :, 7:12, 2:6, 4:8]).abs().mean().item())
    assert face_active_diff > 0.05, f"Expected active face ROI transformation > 0.05, got {face_active_diff}"

    # Telemetry & cleanup verification
    tel = guider_dial.last_telemetry
    assert tel["velocity_lock_steps"] == 7  # steps 8..14
    assert len(tel["audio_decodes"]) == 3  # steps 7, 8, 12
    assert tel["hooks_active_after_cleanup"] == 0
    assert tel["concept_cache_len_after_cleanup"] == 0
    for blk in m_dial.model.diffusion_model.blocks:
        assert len(blk.attn._forward_pre_hooks) == 0


def test_hook_and_cache_cleanup_on_mid_sampling_exception() -> None:
    nt_latent = make_nested_av_latent(lt=7, lh=8, lw=12, aud_len=93, seed=7, prefer_comfy=False)
    nt_noise = make_nested_av_latent(lt=7, lh=8, lw=12, aud_len=93, seed=8, prefer_comfy=False)
    pos_base, pos_stem = _make_base_and_stem_conds()
    clip = _TinyClip()
    a_vae = _TinyAudioVAE()
    sigmas = torch.linspace(1.0, 0.0, steps=16, dtype=torch.float32)

    m_fail = _TinyModelPatcher(_TinyH3Model(num_blocks=4, grid_thw=(7, 4, 6), fail_on_step=10))
    (guider,) = sg.MAINodes_H3SelfGuidedAudioMaskedVelocityGuider().build_guider(
        model=m_fail,
        positive_base=pos_base,
        positive_stem=pos_stem,
        mask_blocks="0,1,2,3",
        mask_start_step=4,
        mask_end_step=7,
        fork_step=8,
        audio_probe_steps="7,8,12",
        audio_vae=a_vae,
        clip=clip,
    )
    with pytest.raises(RuntimeError, match="injected_mid_sampling_failure"):
        guider.sample(nt_noise, nt_latent, sampler=None, sigmas=sigmas, seed=1)

    # Every hook & transient cache MUST be cleaned up in finally: even after crash!
    for blk in m_fail.model.diffusion_model.blocks:
        assert len(blk.attn._forward_pre_hooks) == 0
    assert guider._active_hooks == []
    assert guider._k_concept_by_block == {}
    assert guider.x_base is None
    assert guider._runtime_state is None


def test_no_clip_and_no_audio_vae_graceful_fallback() -> None:
    nt_latent = make_nested_av_latent(lt=7, lh=8, lw=12, aud_len=93, seed=11, prefer_comfy=False)
    nt_noise = make_nested_av_latent(lt=7, lh=8, lw=12, aud_len=93, seed=12, prefer_comfy=False)
    pos_base, pos_stem = _make_base_and_stem_conds()
    sigmas = torch.linspace(1.0, 0.0, steps=14, dtype=torch.float32)

    m_base = _TinyModelPatcher(_TinyH3Model(num_blocks=2, grid_thw=(7, 4, 6)))
    m_fb = _TinyModelPatcher(_TinyH3Model(num_blocks=2, grid_thw=(7, 4, 6)))
    node = sg.MAINodes_H3SelfGuidedAudioMaskedVelocityGuider()

    (g_base,) = node.build_guider(model=m_base, positive_base=pos_base, positive_stem=pos_stem, mask_blocks="0,1", enabled=False)
    (g_fb,) = node.build_guider(
        model=m_fb, positive_base=pos_base, positive_stem=pos_stem, mask_blocks="0,1",
        audio_vae=None, clip=None, enabled=True,
    )
    out_b = g_base.sample(nt_noise, nt_latent, sampler=None, sigmas=sigmas, seed=3)
    out_f = g_fb.sample(nt_noise, nt_latent, sampler=None, sigmas=sigmas, seed=3)

    zv_b, za_b = out_b.unbind()
    zv_f, za_f = out_f.unbind()
    assert float((za_f - za_b).abs().max().item()) == 0.0
    assert float((zv_f[:, :, :, 0, 0] - zv_b[:, :, :, 0, 0]).abs().max().item()) == 0.0
    assert float((zv_f[:, :, :, 2:6, 4:8] - zv_b[:, :, :, 2:6, 4:8]).abs().mean().item()) > 0.05


def test_strength_taper_schedule_matches_202121df() -> None:
    pos_base, pos_stem = _make_base_and_stem_conds()
    m = _TinyModelPatcher(_TinyH3Model(num_blocks=2))
    (g,) = sg.MAINodes_H3SelfGuidedAudioMaskedVelocityGuider().build_guider(
        model=m, positive_base=pos_base, positive_stem=pos_stem,
        fork_step=8, strength_start=6.5, strength_end=2.0,
    )
    assert math.isclose(g._compute_step_strength(8, 25), 6.5, abs_tol=1e-6)
    assert math.isclose(g._compute_step_strength(18, 25), 6.5, abs_tol=1e-6)
    mid_w = g._compute_step_strength(21, 25)
    assert 2.0 < mid_w < 6.5
    assert math.isclose(g._compute_step_strength(24, 25), 2.0, abs_tol=1e-6)


def test_workflows_schema_parity_and_pretty_zero_overlap_layout() -> None:
    gui_path = REPO_ROOT / "examples" / "h3_1pass_self_guided_audio_reactive_face.json"
    api_path = REPO_ROOT / "examples" / "h3_1pass_self_guided_audio_reactive_face_api.json"
    assert gui_path.is_file(), f"Missing Web UI workflow {gui_path}"
    assert api_path.is_file(), f"Missing API workflow {api_path}"

    # 1. Hygiene: zero private paths or IPs in code, test, or workflow JSONs
    for p in (gui_path, api_path, REPO_ROOT / "h3_self_guided_audio_face_guider.py"):
        txt = p.read_text(encoding="utf-8")
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in txt, f"Forbidden private path {bad!r} in {p.name}"
        assert PRIVATE_IP_RE.search(txt) is None, f"Private IP found in {p.name}"

    gui = json.loads(gui_path.read_text(encoding="utf-8"))
    api = json.loads(api_path.read_text(encoding="utf-8"))

    # 2. API workflow: every MAINodes_* registered, every input valid, zero dangling links
    valid_api_ids = set(api.keys())
    found_guider_api = False
    for nid, node in api.items():
        ct = node["class_type"]
        inps = node.get("inputs", {})
        if ct == "MAINodes_H3SelfGuidedAudioMaskedVelocityGuider":
            found_guider_api = True
            assert inps["concept_word"] == "face"
            assert inps["mask_blocks"] == "16,20,24,28,32,36,40,44"
            assert inps["audio_probe_steps"] == "7,8,12"
            assert inps["fork_step"] == 8
            assert inps["strength_start"] == 6.5
            assert inps["strength_end"] == 2.0
        if ct.startswith("MAINodes_"):
            assert ct in ALL_NODE_MAPPINGS, f"Unregistered node {ct} in {api_path.name}"
            it = ALL_NODE_MAPPINGS[ct].INPUT_TYPES()
            allowed_keys = set((it.get("required") or {}).keys()) | set((it.get("optional") or {}).keys())
            req_keys = set((it.get("required") or {}).keys())
            assert req_keys.issubset(set(inps.keys())), f"{ct} missing required API keys: {req_keys - set(inps.keys())}"
            extra_keys = set(inps.keys()) - allowed_keys
            assert not extra_keys, f"{ct} has unknown API keys: {extra_keys}"
        for k, v in inps.items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in valid_api_ids, f"Dangling API link {nid}.{k} -> {v[0]}"
    assert found_guider_api, "API workflow must contain MAINodes_H3SelfGuidedAudioMaskedVelocityGuider"

    # 3. Web UI workflow: zero dangling links, exact widget counts, 4 groups, >=2 Note cards
    gui_nodes = gui["nodes"]
    gui_by_id = {n["id"]: n for n in gui_nodes}
    assert len(gui["groups"]) == 4, "Expected 4 color-coded groups in Web UI workflow"
    note_count = sum(1 for n in gui_nodes if n["type"] == "Note")
    assert note_count >= 2, f"Expected >= 2 helpful Note cards, got {note_count}"

    for lid, sid, sslot, did, dslot, _lt in gui["links"]:
        assert sid in gui_by_id and did in gui_by_id, f"Dangling Web UI link {lid}"
        assert 0 <= sslot < len(gui_by_id[sid]["outputs"])
        assert 0 <= dslot < len(gui_by_id[did]["inputs"])
        assert lid in gui_by_id[sid]["outputs"][sslot]["links"]
        assert gui_by_id[did]["inputs"][dslot]["link"] == lid

    for n in gui_nodes:
        ct = n["type"]
        if ct.startswith("MAINodes_"):
            assert ct in ALL_NODE_MAPPINGS, f"Unregistered Web UI node {ct}"
            it = ALL_NODE_MAPPINGS[ct].INPUT_TYPES()
            expected_widgets = []
            for sec in ("required", "optional"):
                for k, spec in (it.get(sec) or {}).items():
                    cfg = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if cfg.get("forceInput"):
                        continue
                    if not (isinstance(spec[0], str) and spec[0] in CONNECTION_TYPES):
                        expected_widgets.append(k)
            assert len(n.get("widgets_values", [])) == len(expected_widgets), (
                f"{ct} widget count mismatch: {len(n.get('widgets_values', []))} != {len(expected_widgets)}"
            )

    # 4. Pretty-Layout Gate: ZERO node overlaps, >= 24px margin, ZERO group overlaps, all nodes inside a group!
    min_margin = 1e9
    for i in range(len(gui_nodes)):
        a = gui_nodes[i]
        ax1, ay1 = a["pos"]
        ax2, ay2 = ax1 + a["size"][0], ay1 + a["size"][1]
        for j in range(i + 1, len(gui_nodes)):
            b = gui_nodes[j]
            bx1, by1 = b["pos"]
            bx2, by2 = bx1 + b["size"][0], by1 + b["size"][1]
            overlaps = ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1
            assert not overlaps, f"UI node overlap: {a['id']} ({a['title']}) vs {b['id']} ({b['title']})"
            dx = max(0, max(bx1 - ax2, ax1 - bx2))
            dy = max(0, max(by1 - ay2, ay1 - by2))
            min_margin = min(min_margin, max(dx, dy))
    assert min_margin >= 24, f"Minimum spacing margin too tight: {min_margin}px < 24px"

    groups = gui["groups"]
    for i in range(len(groups)):
        gx1, gy1, gw1, gh1 = groups[i]["bounding"]
        for j in range(i + 1, len(groups)):
            gx2, gy2, gw2, gh2 = groups[j]["bounding"]
            assert not (gx1 < gx2 + gw2 and gx1 + gw1 > gx2 and gy1 < gy2 + gh2 and gy1 + gh1 > gy2), (
                f"Group overlap: {groups[i]['title']} vs {groups[j]['title']}"
            )

    for n in gui_nodes:
        nx1, ny1 = n["pos"]
        nx2, ny2 = nx1 + n["size"][0], ny1 + n["size"][1]
        contained = any(
            gx <= nx1 and gy + 45 <= ny1 and nx2 <= gx + gw and ny2 <= gy + gh
            for gx, gy, gw, gh in (g["bounding"] for g in groups)
        )
        assert contained, f"Node {n['id']} ({n['title']}) is not cleanly contained inside any group box"


# =============================================================================
# Aura Bloom Spatial Halo & Detached-Ghost Pruner Tests
# =============================================================================

def test_aura_bloom_noop_audio_reactive_static_and_ghost_pruner() -> None:
    # 3 frames, 16x20 patch grid: center face core [6:10, 8:12] + small detached ghost at [1:2, 1:2]
    m = torch.zeros((3, 16, 20), dtype=torch.float32)
    m[:, 6:10, 8:12] = 1.0  # area = 16
    m[:, 1:2, 1:2] = 0.85   # detached ghost, area = 1 (< 20% of 16)
    env = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)

    # 1. Strict bit-exact no-op when radius=0.0 and prune_detached_ghosts=False
    out_noop, meta_noop = sg.apply_aura_bloom_to_mask_3d(
        m, env, radius=0.0, audio_reactive=True, feather=1.5, strength=0.75, prune_detached_ghosts=False
    )
    assert torch.equal(out_noop, m)
    assert meta_noop["aura_bloom_ghost_cells_pruned"] == 0
    assert meta_noop["aura_bloom_core_active_frac"] == meta_noop["aura_bloom_halo_active_frac"]

    # 2. Ghost pruner removes detached corner blob while preserving center face
    out_pruned, meta_pruned = sg.apply_aura_bloom_to_mask_3d(
        m, env, radius=0.0, audio_reactive=True, feather=1.5, strength=0.75, prune_detached_ghosts=True
    )
    assert meta_pruned["aura_bloom_ghost_cells_pruned"] == 3  # 1 cell x 3 frames
    assert float(out_pruned[:, 1, 1].max().item()) == 0.0
    assert torch.equal(out_pruned[:, 6:10, 8:12], m[:, 6:10, 8:12])

    # 3. Audio-reactive bloom (radius=2.5, feather=1.0, strength=0.75) on clean center face
    m_clean = torch.zeros((3, 16, 20), dtype=torch.float32)
    m_clean[:, 6:10, 8:12] = 1.0
    out_ar, meta_ar = sg.apply_aura_bloom_to_mask_3d(
        m_clean, env, radius=2.5, audio_reactive=True, feather=1.0, strength=0.75, prune_detached_ghosts=False
    )
    assert bool((out_ar >= m_clean).all().item())
    # Frame 0 (e=0.0): exact zero bloom!
    assert torch.equal(out_ar[0], m_clean[0])
    # Frame 2 (e=1.0): expanded smooth halo around center, exact 0.0 at far outer corners (dist > r + 2*feather = 4.5)
    assert float(out_ar[2, 5, 10].item()) == pytest.approx(0.75, abs=1e-5)  # 1 cell outside core (<= r=2.5)
    assert 0.0 < float(out_ar[2, 2, 10].item()) < 0.75  # in feather band (dist=4.0 <= 4.5)
    assert float(out_ar[2, 0, 0].item()) == 0.0  # far outer corner strictly 0.0!
    assert float(out_ar[2, -1, -1].item()) == 0.0
    assert meta_ar["aura_bloom_halo_active_frac"] > meta_ar["aura_bloom_core_active_frac"]

    # 4. Static aura bloom (audio_reactive=False): expands even on frame 0 where e=0.0!
    out_static, _ = sg.apply_aura_bloom_to_mask_3d(
        m_clean, env, radius=2.0, audio_reactive=False, feather=1.0, strength=0.75, prune_detached_ghosts=False
    )
    assert float(out_static[0, 5, 10].item()) == pytest.approx(0.75, abs=1e-5)
    assert float(out_static[0, 0, 0].item()) == 0.0


def test_guider_node_with_aura_bloom_dials_and_optional_tail_order() -> None:
    it = sg.MAINodes_H3SelfGuidedAudioMaskedVelocityGuider.INPUT_TYPES()
    assert list(it["optional"].keys()) == [
        "audio_vae",
        "clip",
        "aura_bloom_radius",
        "aura_bloom_audio_reactive",
        "aura_bloom_feather",
        "aura_bloom_strength",
        "prune_detached_ghosts",
    ]

    nt_latent = make_nested_av_latent(lt=7, lh=8, lw=12, aud_len=93, seed=31, prefer_comfy=False)
    nt_noise = make_nested_av_latent(lt=7, lh=8, lw=12, aud_len=93, seed=32, prefer_comfy=False)
    pos_base, pos_stem = _make_base_and_stem_conds()
    sigmas = torch.linspace(1.0, 0.0, steps=12, dtype=torch.float32)

    m_base = _TinyModelPatcher(_TinyH3Model(num_blocks=2, grid_thw=(7, 4, 6)))
    m_bloom = _TinyModelPatcher(_TinyH3Model(num_blocks=2, grid_thw=(7, 4, 6)))
    node = sg.MAINodes_H3SelfGuidedAudioMaskedVelocityGuider()

    (g_base,) = node.build_guider(
        model=m_base, positive_base=pos_base, positive_stem=pos_stem,
        mask_blocks="0,1", mask_start_step=2, mask_end_step=4, fork_step=5, audio_probe_steps="4",
        enabled=False,
    )
    (g_bloom,) = node.build_guider(
        model=m_bloom, positive_base=pos_base, positive_stem=pos_stem,
        mask_blocks="0,1", mask_start_step=2, mask_end_step=4, fork_step=5, audio_probe_steps="4",
        audio_vae=_TinyAudioVAE(), clip=_TinyClip(), enabled=True,
        aura_bloom_radius=1.0, aura_bloom_audio_reactive=True, aura_bloom_feather=0.5,
        aura_bloom_strength=0.75, prune_detached_ghosts=True,
    )
    out_b = g_base.sample(nt_noise, nt_latent, sampler=None, sigmas=sigmas, seed=5)
    out_a = g_bloom.sample(nt_noise, nt_latent, sampler=None, sigmas=sigmas, seed=5)

    zv_b, za_b = out_b.unbind()
    zv_a, za_a = out_a.unbind()
    assert float((za_a - za_b).abs().max().item()) == 0.0
    assert float((zv_a[:, :, 0] - zv_b[:, :, 0]).abs().max().item()) == 0.0  # quiet opening frame locked 0.0!
    tel = g_bloom.last_telemetry
    assert tel["aura_bloom_radius"] == 1.0
    assert tel["aura_bloom_audio_reactive"] is True
    assert tel["aura_bloom_halo_active_frac"] >= tel["aura_bloom_core_active_frac"]
    assert "aura_bloom_ghost_cells_pruned" in tel
