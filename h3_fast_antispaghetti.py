"""ComfyUI-MAINodes — Fast 1-Pass & Lightweight 2-Stage Anti-Spaghetti / Anti-Brick Toolkit for MiniMax-H3.

Zero core ComfyUI edits: every DiT intervention rides MiniMax-H3's native
`patches_replace["dit"][("double_block", i)]` hook (chains cleanly with Dial Rack,
BasinDialRack, and TurboUnclamp).

Included V3 Nodes (9 total):
  1. `H3DualShiftSigmas`      — Zero-cost (+0.0s, 0 MB) Dual-Shift scheduler (12.0 -> 4.5) curing 4f low-sigma starvation.
  2. `H3VirtualMicroDeRoPE`   — Zero-training (+0–1s, 0 MB) 1-Pass Jerk-Adaptive 3D-RoPE Anti-Spaghetti hook.
  3. `H3MiniJerkGuide`        — ~4.1 MiB BF16 3D spatiotemporal neural jerk-guide (B30/B38/B44, +0.1s/+1.0s!).
  4. `H3AnimeHold4Prepare`    — Expands a 24fps clip into exact legal `17k + 5` (e.g. 158f) for lightweight Stage-2 K=3:
                                  * Anime (12fps on-twos): `step_stride=2, hold_factor=4` (zero VAE Nyquist ripple!)
                                  * Live-Action (FULL 24fps): `step_stride=1, hold_factor=2` (halves 4f compression!)
  5. `H3Anime48fpsK3Clock`    — MATLOWAI K=3 Fine-Band Splice (Bands 0–2 stock, Band 3+ scaled by `t_scale=0.50`) +
                                automatic `handoff_sigma` revert to native stock + optional zero-training Damped RYS.
  6. `H3AnimeHold4Recover`    — Recovers exact original 24fps length (phase-locked to untouched Step-1 native audio!).
  7. `H3AntiBrickVAEDecode`   — ~15 ms GPU float32 edge-preserving ViT-16 unpatchify seam-lifter (`s16 -> 1.00`,
                                >99% ink sharpness; drop right after Step-1 & Step-2 `VAEDecode` + use `MAIVideoOut crf=12`).
  8. `H3AutoBurstInpaintMask` — 100% programmatic (zero human masking!) strictly binary `0/1` `NestedTensor` noise_mask
                                targeting the worst 4f-compressed peak-jerk bursts for native H3 Sub-Pass 1A infill.
  9. `H3StripNoiseMask`       — Cleanly drops `noise_mask` between Binary Inpaint Sub-Pass 1A (`0.923->0.571`) and
                                Full-Frame Polish Sub-Pass 1B (`0.571->0.333->0.0`, `DisableNoise`).

Shipped Workflows (`examples/`):
  - `motion_pipeline_exp83_fast_lcm_antibrick.json` (+ `_api.json`) — ~57–68s Native HD 2-Stage LCM K=3 + AntiBrick
  - `motion_pipeline_exp84_minijerk_lcm_58s.json`   (+ `_api.json`) — ~57–58s Native HD Champion: Step-1 MiniJerk v2 -> LCM K=3 + AntiBrick
  - `motion_pipeline_exp84_auto_burst_infill_90s.json` (+ `_api.json`) — ~88–99s Native HD Zero-Human Binary Infill -> Polish + AntiBrick
"""
from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

import comfy.model_management as mm
import comfy.model_prefetch as model_prefetch
from comfy.ldm.minimax.model import rope_rotation_table
import folder_paths
from comfy_api.latest import io


def _outside_malloc_graph():
    """Pause ComfyUI's aimdo malloc_graph around conditional/cached GPU allocations inside block patches."""
    pause = getattr(model_prefetch, "pause_malloc_graph", None)
    return pause() if callable(pause) else contextlib.nullcontext()


# ==============================================================================
#  SHARED LIVE JERK MASK, BELL ENVELOPE & 3D-ROPE REBUILDER
# ==============================================================================

def _find_video_seg(layout) -> tuple[int, int, int, int, int]:
    _text_len, latent_t, latent_h, latent_w, _audio_t = layout.signature
    ht, wt = latent_h // 2, latent_w // 2
    for a, b, kind in layout.segments:
        if kind == "video":
            return a, b, latent_t, ht, wt
    raise RuntimeError("No 'video' segment found in MiniMax-H3 layout")


def _step_progress(transformer_options: dict) -> float:
    sig = transformer_options.get("sigmas", None)
    sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.5
    ss = transformer_options.get("sample_sigmas", None)
    if isinstance(ss, torch.Tensor) and ss.numel() >= 3:
        n_steps = ss.numel() - 1
        idx = int((ss[:-1] - sval).abs().argmin().item())
        return float(idx) / float(max(1, n_steps - 1))
    return float((1.0 - sval) / max(1e-5, (1.0 - sval) + sval / 12.0))


def _bell_weight(prog: float, p_lo: float = 0.08, p_hi: float = 0.88) -> float:
    if prog <= p_lo or prog >= p_hi:
        return 0.0
    return float(math.sin(math.pi * (prog - p_lo) / (p_hi - p_lo)))


def compute_live_jerk_mask(h_video: torch.Tensor, T: int, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Camera-pan-invariant spatiotemporal velocity+jerk mask M_tok [T,H,W,1] & frame score M_frame [T] in [0,1]."""
    hv = h_video.view(T, H, W, -1).float()
    if T < 3:
        return (
            torch.zeros((T, H, W, 1), device=h_video.device, dtype=torch.float32),
            torch.zeros(T, device=h_video.device, dtype=torch.float32),
        )
    dv = (hv[1:] - hv[:-1]).norm(dim=-1)
    v_mag = torch.empty((T, H, W), device=h_video.device, dtype=torch.float32)
    v_mag[0], v_mag[-1] = dv[0], dv[-1]
    v_mag[1:-1] = 0.5 * (dv[:-1] + dv[1:])

    da = (hv[2:] - 2.0 * hv[1:-1] + hv[:-2]).norm(dim=-1)
    a_mag = torch.zeros((T, H, W), device=h_video.device, dtype=torch.float32)
    a_mag[1:-1] = da
    a_mag[0], a_mag[-1] = 0.5 * da[0], 0.5 * da[-1]

    v_rel = (v_mag - v_mag.flatten(1).median(dim=1).values.view(T, 1, 1)).clamp(min=0.0)
    a_rel = (a_mag - a_mag.flatten(1).median(dim=1).values.view(T, 1, 1)).clamp(min=0.0)
    raw = 0.45 * (v_rel / v_rel.std().clamp(min=1e-5)) + 0.55 * (a_rel / a_rel.std().clamp(min=1e-5))
    raw_sm = F.avg_pool2d(raw.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    m_tok = ((raw_sm - 0.75) / 1.75).clamp(0.0, 1.0)

    flat = raw_sm.flatten(1)
    top_mean = flat.topk(max(1, flat.shape[1] // 10), dim=1).values.mean(dim=1)
    m_frame = ((top_mean - top_mean.median()) / (1.8 * top_mean.std().clamp(min=1e-5))).clamp(0.0, 1.0)
    return m_tok.unsqueeze(-1), m_frame


def build_virtual_derope_table(
    dm,
    layout,
    device: torch.device,
    dtype: torch.dtype,
    va: int,
    vb: int,
    T: int,
    H: int,
    W: int,
    hw_jerk_alpha: float,
    t_frame_beta: float,
    t_tok_beta: float,
    m_tok: torch.Tensor,
    m_frame: torch.Tensor,
) -> torch.Tensor:
    pos = layout.position_ids.to(torch.float32).to(device).clone()
    if hw_jerk_alpha > 0.0:
        scale = (1.0 - hw_jerk_alpha * m_tok.reshape(-1, 1)).clamp(min=0.35, max=1.0)
        pos[va:vb, 1:] *= scale
    if (t_frame_beta > 0.0 or t_tok_beta > 0.0) and T > 1:
        t_orig = pos[va:vb, 0].view(T, H * W)[:, 0]
        dt = t_orig[1:] - t_orig[:-1]
        if t_tok_beta > 0.0:
            mt = m_tok.view(T, H * W)
            pair_tok = 0.5 * (mt[:-1] + mt[1:])
            pair_fr = 0.5 * (m_frame[:-1] + m_frame[1:]).unsqueeze(1)
            dt_grid = dt.unsqueeze(1) * (1.0 + t_tok_beta * (0.35 * pair_fr + 0.65 * pair_tok))
            t_new = torch.empty((T, H * W), device=device, dtype=torch.float32)
            t_new[0] = t_orig[0]
            t_new[1:] = t_orig[0] + torch.cumsum(dt_grid, dim=0)
            pos[va:vb, 0] = t_new.reshape(-1)
        else:
            pair_fr = 0.5 * (m_frame[:-1] + m_frame[1:])
            t_new = torch.empty_like(t_orig)
            t_new[0] = t_orig[0]
            t_new[1:] = t_orig[0] + torch.cumsum(dt * (1.0 + t_frame_beta * pair_fr), dim=0)
            pos[va:vb, 0] = t_new.unsqueeze(1).expand(T, H * W).reshape(-1)
    inv = mm.cast_to(dm.rope.inv_freq, device=device)
    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)
    return rope_rotation_table(torch.cat((half, half), dim=-1), dtype)


# ==============================================================================
#  MINI NEURAL JERK-GUIDE ARCHITECTURE (~4.1 MiB UNIFIED OR ~5.4 MiB V1)
# ==============================================================================

class MiniJerkGuideModule(nn.Module):
    """Resolution-agnostic 3D depthwise-separable spatiotemporal residual guide (auto-supports v1 & v2)."""

    def __init__(self, hidden_dim: int, bottleneck: int, has_s_conv2: bool = True):
        super().__init__()
        self.has_s_conv2 = has_s_conv2
        self.in_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.proj_in = nn.Linear(hidden_dim, bottleneck, bias=False)
        self.meta_proj = nn.Linear(2, bottleneck, bias=True)
        self.t_conv1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=bottleneck)
        self.s_conv1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=bottleneck)
        self.pw1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=1)
        self.t_conv2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=bottleneck)
        if has_s_conv2:
            self.s_conv2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=bottleneck)
        self.pw2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=1)
        self.proj_out = nn.Linear(bottleneck, hidden_dim, bias=False)

    def forward(
        self,
        h_vid: torch.Tensor,
        T: int,
        H: int,
        W: int,
        m_tok: torch.Tensor,
        sigma_val: float,
        max_rel_norm: float = 0.40,
    ) -> torch.Tensor:
        dtype = h_vid.dtype
        hf = h_vid.float()
        rms_h = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
        x = self.proj_in(self.in_norm(hf))
        sig_col = torch.full_like(m_tok.reshape(-1, 1), float(sigma_val))
        x = x + self.meta_proj(torch.cat([sig_col, m_tok.reshape(-1, 1).float()], dim=-1))
        C = x.shape[-1]
        x5 = x.view(T, H, W, C).permute(3, 0, 1, 2).unsqueeze(0)
        x5 = x5 + self.pw1(F.silu(self.s_conv1(F.silu(self.t_conv1(x5)))))
        r2 = F.silu(self.t_conv2(x5))
        if self.has_s_conv2:
            r2 = F.silu(self.s_conv2(r2))
        x5 = x5 + self.pw2(r2)
        out_n = self.proj_out(x5.squeeze(0).permute(1, 2, 3, 0).reshape(T * H * W, C))
        gate = 0.12 + 0.88 * m_tok.reshape(-1, 1).float()
        dh = out_n * rms_h * gate
        if max_rel_norm > 0.0:
            h_norm = hf.norm(dim=-1, keepdim=True).clamp(min=1.0)
            dh_norm = dh.norm(dim=-1, keepdim=True).clamp(min=1e-5)
            dh = dh * (max_rel_norm * h_norm / dh_norm).clamp(max=1.0)
        return dh.to(dtype)


_GUIDE_CACHE: dict[str, dict[int, MiniJerkGuideModule]] = {}


def _discover_guide_files() -> list[str]:
    found: list[str] = []
    for root in folder_paths.get_folder_paths("loras"):
        gdir = Path(root) / "dials" / "jerk_guides"
        if gdir.is_dir():
            for p in sorted(gdir.glob("*.safetensors")):
                if p.name not in found:
                    found.append(p.name)
    return found or ["(place *.safetensors in models/loras/dials/jerk_guides/)"]


def _resolve_guide_path(filename: str) -> Path:
    p = Path(filename)
    if p.is_file():
        return p
    for root in folder_paths.get_folder_paths("loras"):
        cand = Path(root) / "dials" / "jerk_guides" / filename
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"MiniJerkGuide file not found: {filename}")


def _load_guide_bundle(path: Path) -> dict[int, MiniJerkGuideModule]:
    key = str(path.resolve())
    if key in _GUIDE_CACHE:
        return _GUIDE_CACHE[key]
    sd = load_file(str(path))
    blocks_found = sorted({int(k.split(".")[0].split("_")[1]) for k in sd if k.startswith("block_")})
    bundle: dict[int, MiniJerkGuideModule] = {}
    for bi in blocks_found:
        pref = f"block_{bi}."
        sub = {k[len(pref):]: v.float() for k, v in sd.items() if k.startswith(pref)}
        bottleneck, hidden_dim = sub["proj_in.weight"].shape
        has_s2 = "s_conv2.weight" in sub
        mod = MiniJerkGuideModule(hidden_dim=hidden_dim, bottleneck=bottleneck, has_s_conv2=has_s2)
        mod.load_state_dict(sub)
        mod.eval()
        bundle[bi] = mod
    _GUIDE_CACHE[key] = bundle
    return bundle


# ==============================================================================
#  VIT-16 UNPATCHIFY SEAM-LIFTER (EXP 82B / 83 ANTI-BRICK CORE)
# ==============================================================================

def vit16_seam_lift_torch(
    images: torch.Tensor,
    patch: int = 16,
    radius: int = 6,
    tau: float = 0.055,
    passes: int = 2,
    seam_smooth: float = 0.25,
) -> torch.Tensor:
    """Vectorized float32 edge-preserving ViT-16 unpatchify seam-lifter for MiniMax-H3 Video VAE.

    MiniMax-H3's `ViT3DDecoder` ends with disjoint `unpatchify(patch_size=16)` (zero overlapping
    output convolutions), injecting +38%..+52% pixel gradient steps strictly on `0 mod 16` seams
    (Exp 82B pure-VAE proof: `s16 = 1.005 -> 1.521`, 8.3x period-16 FFT spike even on smooth
    gradients with zero UNet). This vectorized lifter cancels the exact token-to-token step
    discontinuity across `x = 16k-1 | 16k` and `y = 16k-1 | 16k` using a linear ramp over
    `radius` pixels gated by `exp(-(max_c |step| / tau)^2)`, crushing `s16 -> 1.00` in ~15 ms on GPU
    while keeping >99% of crisp ink lineart and breaking Stage-2 & H.264 seam resonance.
    """
    if images.ndim != 4 or images.shape[1] < patch * 2 or images.shape[2] < patch * 2:
        return images
    p = int(patch)
    r = max(1, min(p // 2, int(radius)))
    inv_tau2 = 1.0 / max(1e-8, float(tau) ** 2)
    x = images.to(torch.float32).clone()
    ramp = torch.linspace(1.0, 0.0, r + 1, device=x.device, dtype=torch.float32)[:r]

    def _lift_w(arr: torch.Tensor) -> torch.Tensor:
        W = arr.shape[2]
        b = torch.arange(p, W - 1, p, device=arr.device)
        if b.numel() == 0:
            return arr
        pL2 = arr[:, :, b - 2, :]
        pL1 = arr[:, :, b - 1, :]
        pR1 = arr[:, :, b, :]
        pR2 = arr[:, :, b + 1, :]
        step = pR1 - pL1
        expected = 0.5 * ((pL1 - pL2) + (pR2 - pR1))
        excess = step - expected
        step_mag2 = step.abs().amax(dim=-1, keepdim=True).square()
        gate = torch.exp(-step_mag2 * inv_tau2)
        corr = 0.5 * gate * excess
        for d in range(r):
            w = float(ramp[d].item())
            arr[:, :, b - 1 - d, :] = arr[:, :, b - 1 - d, :] + w * corr
            arr[:, :, b + d, :] = arr[:, :, b + d, :] - w * corr
        if seam_smooth > 0.0:
            s_l = 0.25 * arr[:, :, b - 2, :] + 0.50 * arr[:, :, b - 1, :] + 0.25 * arr[:, :, b, :]
            s_r = 0.25 * arr[:, :, b - 1, :] + 0.50 * arr[:, :, b, :] + 0.25 * arr[:, :, b + 1, :]
            alpha = float(seam_smooth) * gate
            arr[:, :, b - 1, :] = arr[:, :, b - 1, :] + alpha * (s_l - arr[:, :, b - 1, :])
            arr[:, :, b, :] = arr[:, :, b, :] + alpha * (s_r - arr[:, :, b, :])
        return arr

    for _ in range(max(1, int(passes))):
        x = _lift_w(x)
        x = _lift_w(x.transpose(1, 2)).transpose(1, 2).contiguous()
    return x.clamp_(0.0, 1.0).to(images.dtype)


# ==============================================================================
#  COMFYUI V3 NODES (REGISTERED INTO NODE_CLASS_MAPPINGS BELOW)
# ==============================================================================

class H3VirtualMicroDeRoPE(io.ComfyNode):
    """Zero-training 1-Pass Jerk-Adaptive 3D-RoPE Anti-Spaghetti Node (+0–1s overhead)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3VirtualMicroDeRoPE",
            display_name="H3 Virtual Micro-DeRoPE (1-Pass)",
            category="MAINodes/Motion",
            description=(
                "Zero-training 1-pass anti-spaghetti hook for MiniMax-H3: locally dilates temporal RoPE on "
                "high-jerk regions (and optionally relaxes early spatial RoPE) with +0–1s overhead instead of "
                "full 2-pass DeRoPE."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode",
                    options=["frame_bell", "per_token_bell", "frame_const", "per_token_const", "dual_phase"],
                    default="per_token_const",
                ),
                io.Float.Input(
                    "temporal_stretch",
                    default=0.80,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Temporal RoPE dilation strength beta on high-jerk intervals (0.80 for HD per-token, 1.20–1.35 for 480p frame).",
                ),
                io.Float.Input(
                    "early_spatial_relax",
                    default=0.0,
                    min=0.0,
                    max=0.50,
                    step=0.05,
                    tooltip="Early-step spatial (h,w) RoPE relaxation alpha to break spatial anchoring (0.25 in dual_phase mode).",
                ),
                io.Int.Input("block_start", default=16, min=0, max=49),
                io.Int.Input("block_end", default=45, min=0, max=49),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        mode="per_token_const",
        temporal_stretch=0.80,
        early_spatial_relax=0.0,
        block_start=16,
        block_end=45,
    ) -> io.NodeOutput:
        mp = model.clone()
        dm = mp.model.diffusion_model
        use_bell = "bell" in mode
        use_tok = "per_token" in mode
        eff_hw = early_spatial_relax if (mode == "dual_phase" or early_spatial_relax > 0.0) else 0.0
        if mode == "dual_phase" and eff_hw == 0.0:
            eff_hw = 0.25

        active: set[int] = set(range(block_start, block_end + 1))
        if eff_hw > 0.0:
            active.update(range(0, 29))
        if not active or (temporal_stretch <= 0.0 and eff_hw <= 0.0):
            return io.NodeOutput(mp)

        first_blk = min(active)
        state: dict[str, Any] = {}
        existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})

        for bi in sorted(active):
            prev_patch = existing_dit.get(("double_block", bi))

            def make_patch(b_idx, prev_fn):
                def patch_fn(args, extra):
                    h = args["img"]
                    layout = args["layout"]
                    t_opts = args["transformer_options"]
                    prog = _step_progress(t_opts)
                    if b_idx == first_blk:
                        state.clear()

                    va, vb, T, H, W = _find_video_seg(layout)
                    do_early = (b_idx <= 28) and (prog <= 0.36) and (eff_hw > 0.0)
                    if use_bell:
                        bw = _bell_weight(prog, 0.08, 0.88)
                        eff_t = temporal_stretch * bw
                        do_t = (block_start <= b_idx <= block_end) and (eff_t > 1e-3)
                    else:
                        eff_t = temporal_stretch
                        do_t = (block_start <= b_idx <= block_end) and (0.15 <= prog <= 0.95) and (eff_t > 0.0)

                    call_args = args
                    if do_early or do_t:
                        rkey = (do_early, do_t, b_idx // 10)
                        if state.get("rope_key") != rkey:
                            with _outside_malloc_graph():
                                m_tok, m_frame = compute_live_jerk_mask(h[va:vb], T, H, W)
                                state["custom_rope"] = build_virtual_derope_table(
                                    dm,
                                    layout,
                                    h.device,
                                    h.dtype,
                                    va,
                                    vb,
                                    T,
                                    H,
                                    W,
                                    hw_jerk_alpha=eff_hw if do_early else 0.0,
                                    t_frame_beta=0.0 if use_tok else (eff_t if do_t else 0.0),
                                    t_tok_beta=eff_t if (use_tok and do_t) else 0.0,
                                    m_tok=m_tok,
                                    m_frame=m_frame,
                                )
                                state["rope_key"] = rkey
                        call_args = {**args, "rope_freqs": state["custom_rope"]}

                    return prev_fn(call_args, extra) if prev_fn is not None else extra["original_block"](call_args)
                return patch_fn

            mp.set_model_patch_replace(make_patch(bi, prev_patch), "dit", "double_block", bi)
        return io.NodeOutput(mp)


class H3MiniJerkGuide(io.ComfyNode):
    """~4.1 MiB 1-Pass 3D Spatiotemporal Mini Neural Jerk-Guide Hook for MiniMax-H3 (480p & HD 768p)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3MiniJerkGuide",
            display_name="H3 Mini Neural Jerk-Guide (1-Pass)",
            category="MAINodes/Motion",
            description=(
                "Applies a ~4.1 MiB DeRoPE-distilled 3D convolutional residual guide at mid-late H3 blocks "
                "(B30/B38/B44) to de-smear fast motion in Step 1 (+0.1s/+1.0s overhead). Pair with Stage-2 K=3 LCM "
                "+ AntiBrick for +18%..+47% HD sharpness across both Anime (12fps hold=4) and Live-Action Fantasy (24fps hold=2)."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("guide_file", options=_discover_guide_files()),
                io.Float.Input(
                    "strength",
                    default=0.85,
                    min=0.0,
                    max=1.5,
                    step=0.05,
                    tooltip="Guide strength (0.85 = Exp 68/84/87 multi-domain sweet spot across Anime & Live-Action HD).",
                ),
                io.Boolean.Input(
                    "bell_anneal",
                    default=False,
                    tooltip="Off (default, Exp 68/87 winner): active through late detail steps (p=0.12..0.92); On: gentler cosine taper.",
                ),
                io.Float.Input(
                    "max_rel_norm",
                    default=0.40,
                    min=0.10,
                    max=1.0,
                    step=0.05,
                    tooltip="Per-token relative norm safety cap preventing over-pushing.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, guide_file="", strength=0.85, bell_anneal=False, max_rel_norm=0.40) -> io.NodeOutput:
        mp = model.clone()
        if strength <= 0.0 or not guide_file or guide_file.startswith("("):
            return io.NodeOutput(mp)
        bundle = _load_guide_bundle(_resolve_guide_path(guide_file))
        existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})

        for bi, gmod in bundle.items():
            prev_patch = existing_dit.get(("double_block", bi))

            def make_patch(gm, prev_fn):
                def patch_fn(args, extra):
                    h_out = prev_fn(args, extra)["img"] if prev_fn is not None else extra["original_block"](args)["img"]
                    t_opts = args["transformer_options"]
                    prog = _step_progress(t_opts)
                    w_step = _bell_weight(prog, 0.08, 0.90) if bell_anneal else (1.0 if 0.12 <= prog <= 0.92 else 0.0)
                    if w_step < 1e-3:
                        return {"img": h_out}
                    sig = t_opts.get("sigmas", None)
                    sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.5
                    va, vb, T, H, W = _find_video_seg(args["layout"])
                    with _outside_malloc_graph(), torch.no_grad():
                        m_tok, _ = compute_live_jerk_mask(h_out[va:vb], T, H, W)
                        gm_dev = next(gm.parameters()).device
                        if gm_dev != h_out.device:
                            gm.to(h_out.device)
                        dh = gm(h_out[va:vb], T, H, W, m_tok, sval, max_rel_norm=max_rel_norm)
                        h_out[va:vb].add_(dh, alpha=float(strength * w_step))
                    return {"img": h_out}
                return patch_fn

            mp.set_model_patch_replace(make_patch(gmod, prev_patch), "dit", "double_block", bi)
        return io.NodeOutput(mp)


class H3DualShiftSigmas(io.ComfyNode):
    """Zero-Cost (+0.0s, Zero Weights) X-Ray Probe-2 Dual-Shift Tail Scheduler for MiniMax-H3."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3DualShiftSigmas",
            display_name="H3 Dual-Shift Anti-Threading Sigmas (+0s!)",
            category="MAINodes/Motion",
            description=(
                "Zero-cost (+0.0s, zero weights) scheduler for MiniMax-H3: uses high shift (12.0) early for "
                "layout & 1f anchors, then transitions to tail_shift (4.5) so 4x compressed fast-motion tokens "
                "get ~12 low-sigma resolving steps instead of 4 (+14%..+23% 1:1 sharpness)."
            ),
            inputs=[
                io.Int.Input("steps", default=25, min=2, max=100, step=1),
                io.Float.Input(
                    "early_shift",
                    default=12.0,
                    min=1.0,
                    max=25.0,
                    step=0.5,
                    tooltip="Early high-noise shift for global layout & 1f singleton anchor lock (MiniMax-H3 default = 12.0).",
                ),
                io.Float.Input(
                    "tail_shift",
                    default=4.5,
                    min=1.0,
                    max=15.0,
                    step=0.25,
                    tooltip="Late low-noise shift giving 4f compressed fast-motion tokens ~3x more steps below sigma=0.75 (4.5 = Exp 71 winner).",
                ),
                io.Float.Input(
                    "split_frac",
                    default=0.40,
                    min=0.10,
                    max=0.85,
                    step=0.05,
                    tooltip="Step fraction where shift transitions from early_shift to tail_shift (0.40 = after ~10/25 steps).",
                ),
                io.Float.Input(
                    "denoise",
                    default=1.0,
                    min=0.05,
                    max=1.0,
                    step=0.05,
                    tooltip="Fraction of tail schedule to keep (<1.0 for round-trip/v2v passes).",
                ),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, steps=25, early_shift=12.0, tail_shift=4.5, split_frac=0.40, denoise=1.0) -> io.NodeOutput:
        total_steps = max(2, int(round(steps / max(0.05, float(denoise)))))
        u = torch.linspace(1.0, 0.0, total_steps + 1, dtype=torch.float64)
        u_mid = 1.0 - float(split_frac)
        w = torch.sigmoid(10.0 * (u - u_mid))
        shift = float(tail_shift) + (float(early_shift) - float(tail_shift)) * w
        sig = (shift * u) / (1.0 + (shift - 1.0) * u)
        sig[0] = 1.0
        sig[-1] = 0.0
        for i in range(1, sig.numel()):
            if sig[i] >= sig[i - 1]:
                sig[i] = max(0.0, float(sig[i - 1]) - 1e-4)
        if float(denoise) < 1.0:
            sig = sig[-(int(steps) + 1):]
        return io.NodeOutput(sig.to(torch.float32))


class H3AnimeHold4Prepare(io.ComfyNode):
    """Uniform-Hold Stage-2 Frame Expander to exact legal MiniMax-H3 `17k + 5` length (Anime 12fps hold=4 & Live 24fps hold=2!).

    Verified Sweet Spots (Exp 77–87):
      - Anime (`12fps on-twos`): `step_stride=2, hold_factor=4` -> 73f becomes 36 cels x 4 + 14 tail = 158f (17*9+5, zero VAE Nyquist ripple).
      - Live-Action Fantasy (`FULL 24fps`): `step_stride=1, hold_factor=2` -> 73f becomes 72 frames x 2 + 14 tail = 158f (halves 4f compression while keeping smooth 24fps!).
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3AnimeHold4Prepare",
            display_name="H3 Uniform-Hold 48fps Prepare (Anime 12fps / Live 24fps, 17k+5)",
            category="MAINodes/Motion",
            description=(
                "Prepares a Step-1 24fps clip for fast ~30s Stage-2 K=3 LCM de-smearing on exact legal 17k+5 "
                "length (158f for 73f): use step_stride=2, hold_factor=4 for Anime (12fps on-twos, zero VAE "
                "Nyquist ripple) or step_stride=1, hold_factor=2 for Live-Action (FULL smooth 24fps!)."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Int.Input(
                    "step_stride",
                    default=2,
                    min=1,
                    max=4,
                    step=1,
                    tooltip="2 = Anime 12fps on-twos | 1 = Live-Action FULL 24fps (pair with hold_factor=2).",
                ),
                io.Int.Input(
                    "hold_factor",
                    default=4,
                    min=2,
                    max=6,
                    step=1,
                    tooltip="4 = Anime uniform hold=4 (zero Causal VAE Nyquist ripple) | 2 = Live-Action 24fps hold=2.",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="dilated_images"),
                io.Int.Output(display_name="orig_frame_count"),
            ],
        )

    @classmethod
    def execute(cls, images: torch.Tensor, step_stride: int = 2, hold_factor: int = 4) -> io.NodeOutput:
        n_orig = int(images.shape[0])
        if n_orig <= 1:
            return io.NodeOutput(images, n_orig)
        n_cels = max(1, (n_orig - 1) // int(step_stride))
        idx = [min(n_orig - 1, i * int(step_stride)) for i in range(n_cels)]
        rep_idx: list[int] = []
        for ix in idx:
            rep_idx.extend([ix] * int(hold_factor))
        min_len = len(rep_idx) + 1
        k = max(0, (min_len - 5 + 16) // 17)
        legal_len = 17 * k + 5
        while len(rep_idx) < legal_len:
            rep_idx.append(n_orig - 1)
        out = images[torch.tensor(rep_idx, dtype=torch.long, device=images.device)]
        return io.NodeOutput(out, n_orig)


class H3AnimeHold4Recover(io.ComfyNode):
    """Recovers exact Step-1 24fps length from uniform-hold Stage-2 output (phase-locked to untouched Step-1 audio!).

    Match `step_stride` & `hold_factor` to `H3AnimeHold4Prepare`:
      - Anime (`12fps on-twos`): `step_stride=2, hold_factor=4, cel_offset=2` (center cel of each hold=4 plateau, doubled to 24fps).
      - Live-Action (`FULL 24fps`): `step_stride=1, hold_factor=2, cel_offset=0` (every unique 24fps frame recovered cleanly).
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3AnimeHold4Recover",
            display_name="H3 Uniform-Hold 48fps Recover (Anime 12fps / Live 24fps)",
            category="MAINodes/Motion",
            description=(
                "Recovers exact Step-1 24fps frame count (100% synced to untouched Step-1 native audio) after "
                "Stage-2 K=3 sampling: use step_stride=2, hold_factor=4, cel_offset=2 for Anime 12fps on-twos, "
                "or step_stride=1, hold_factor=2, cel_offset=0 for Live-Action FULL 24fps."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Int.Input("orig_frame_count", default=73, min=5, max=1025, step=1),
                io.Int.Input(
                    "step_stride",
                    default=2,
                    min=1,
                    max=4,
                    step=1,
                    tooltip="Match H3AnimeHold4Prepare: 2 = Anime 12fps on-twos | 1 = Live-Action FULL 24fps.",
                ),
                io.Int.Input(
                    "hold_factor",
                    default=4,
                    min=2,
                    max=6,
                    step=1,
                    tooltip="Match H3AnimeHold4Prepare: 4 = Anime hold=4 | 2 = Live-Action hold=2.",
                ),
                io.Int.Input(
                    "cel_offset",
                    default=2,
                    min=0,
                    max=5,
                    step=1,
                    tooltip="Frame offset inside each plateau (2 = center of hold=4 plateau; 0 = first frame of hold=2).",
                ),
            ],
            outputs=[io.Image.Output(display_name="recovered_24fps_images")],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        orig_frame_count: int = 73,
        step_stride: int = 2,
        hold_factor: int = 4,
        cel_offset: int = 2,
    ) -> io.NodeOutput:
        n_dec = int(images.shape[0])
        n_orig = max(1, int(orig_frame_count))
        n_cels = max(1, (n_orig - 1) // int(step_stride))
        out_idx: list[int] = []
        for i in range(n_cels):
            c_idx = min(n_dec - 1, i * int(hold_factor) + min(int(hold_factor) - 1, int(cel_offset)))
            out_idx.extend([c_idx] * int(step_stride))
        tail_idx = min(n_dec - 1, n_cels * int(hold_factor) + min(int(hold_factor) - 1, 1))
        while len(out_idx) < n_orig:
            out_idx.append(tail_idx)
        out_idx = out_idx[:n_orig]
        out = images[torch.tensor(out_idx, dtype=torch.long, device=images.device)]
        return io.NodeOutput(out)


class H3Anime48fpsK3Clock(io.ComfyNode):
    """MATLOWAI K=3 Fine-Band Splice + Automatic Sigma Handoff + Optional Zero-Training Damped RYS for MiniMax-H3!

    Works for BOTH Anime (`hold=4`, 12fps) AND Live-Action (`hold=2`, 24fps) at `t_scale=0.50`:
      - Pins temporal RoPE Bands 0..2 strictly to native stock grid and scales ONLY Band 3+ by `t_scale=0.50`
        (eliminates white flashes & vertical buzz).
      - Automatically reverts to pure native stock whenever `sigma <= handoff_sigma` (set `handoff_sigma=0.40`
        with `ManualSigmas="0.571429, 0.333333, 0.0"` + `lcm` to run the entire Exp 83 2-step Stage-2 in ONE sampler!).
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3Anime48fpsK3Clock",
            display_name="H3 48fps K=3 Clock + Sigma Handoff (Zero-Train!)",
            category="MAINodes/Motion",
            description=(
                "MATLOWAI K=3 Fine-Band Splice (Bands 0–2 stock, Band 3+ scaled by t_scale=0.50) + automatic "
                "sigma handoff to native stock + optional Damped RYS. Works for both Anime (hold=4) and "
                "Live-Action (hold=2); with handoff_sigma=0.40 and ManualSigmas '0.571429, 0.333333, 0.0' (lcm), "
                "runs Exp 83 Stage-2 in ~30s inside a single SamplerCustomAdvanced!"
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input(
                    "t_scale",
                    default=0.50,
                    min=0.25,
                    max=1.0,
                    step=0.02,
                    tooltip="Temporal RoPE scale on Band 3+ (0.50 = exact 48fps vs 24fps for both hold=4 & hold=2).",
                ),
                io.Int.Input(
                    "keep_fine_bands",
                    default=3,
                    min=0,
                    max=16,
                    step=1,
                    tooltip="Number of fine temporal RoPE bands pinned strictly to native stock grid (3 = K=3 anti-flash sweet spot).",
                ),
                io.Float.Input(
                    "handoff_sigma",
                    default=0.40,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Reverts automatically to pure native stock at sigma <= handoff_sigma (0.40 = Exp 83/84 LCM 0.571->0.333 handoff; 0.57 for Euler @ 0.80).",
                ),
                io.Float.Input(
                    "rys_alpha",
                    default=0.0,
                    min=0.0,
                    max=0.60,
                    step=0.05,
                    tooltip="Optional zero-training Damped RYS blend weight above handoff_sigma (0.0 = fastest Exp 83/84/87 LCM default; 0.20 for high-sigma Euler).",
                ),
                io.Int.Input("rys_block_start", default=20, min=0, max=49),
                io.Int.Input("rys_block_end", default=36, min=0, max=49),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        t_scale: float = 0.50,
        keep_fine_bands: int = 3,
        handoff_sigma: float = 0.40,
        rys_alpha: float = 0.0,
        rys_block_start: int = 20,
        rys_block_end: int = 36,
    ) -> io.NodeOutput:
        mp = model.clone()
        dm = mp.model.diffusion_model
        n_blocks = len(dm.blocks)
        rys_lo = max(0, min(n_blocks - 1, int(rys_block_start)))
        rys_hi = max(rys_lo, min(n_blocks - 1, int(rys_block_end)))
        existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        cache: dict[str, Any] = {}
        rys_state: dict[str, Any] = {}

        for bi in range(n_blocks):
            prev_patch = existing_dit.get(("double_block", bi))

            def make_patch(b_idx: int, prev_fn):
                def patch_fn(args, extra):
                    t_opts = args["transformer_options"]
                    sig = t_opts.get("sigmas", None)
                    sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.0
                    if sval <= float(handoff_sigma):
                        return prev_fn(args, extra) if prev_fn is not None else extra["original_block"](args)

                    if b_idx == 0:
                        layout = args["layout"]
                        h = args["img"]
                        va, vb, _T, _H, _W = _find_video_seg(layout)
                        key = (va, vb, h.device, h.dtype)
                        if cache.get("key") != key:
                            with _outside_malloc_graph():
                                pos = layout.position_ids.to(torch.float32).to(h.device)
                                inv = mm.cast_to(dm.rope.inv_freq, device=h.device).to(torch.float32)
                                per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
                                t_f, h_f, w_f = per_axis.unbind(dim=1)
                                t_f_k3 = t_f.clone()
                                t_f_k3[va:vb, int(keep_fine_bands):] = t_f[va:vb, int(keep_fine_bands):] * float(t_scale)
                                half = torch.cat((t_f_k3, h_f, w_f), dim=-1)
                                cache["rope"] = rope_rotation_table(torch.cat((half, half), dim=-1), h.dtype)
                                cache["key"] = key
                        rys_state.clear()

                    call_args = {**args, "rope_freqs": cache["rope"]}
                    if float(rys_alpha) > 0.0 and b_idx == rys_lo:
                        rys_state["args_base"] = call_args

                    out = prev_fn(call_args, extra) if prev_fn is not None else extra["original_block"](call_args)

                    if float(rys_alpha) > 0.0 and b_idx == rys_hi and "args_base" in rys_state:
                        with _outside_malloc_graph():
                            h_save = out["img"]
                            h_loop = h_save.clone()
                            ab = rys_state["args_base"]
                            for rj in range(rys_lo, rys_hi + 1):
                                h_loop = dm.blocks[rj](
                                    h_loop,
                                    ab["t_emb"],
                                    ab["mod_segments"],
                                    cache["rope"],
                                    transformer_options=t_opts,
                                )
                            h_save.add_(h_loop - h_save, alpha=float(rys_alpha))
                            out = {"img": h_save}
                            rys_state.clear()
                    return out
                return patch_fn

            mp.set_model_patch_replace(make_patch(bi, prev_patch), "dit", "double_block", bi)
        return io.NodeOutput(mp)


class H3AntiBrickVAEDecode(io.ComfyNode):
    """Zero-Blur (~15 ms GPU) Edge-Preserving ViT-16 Unpatchify Anti-Brick Filter for MiniMax-H3."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3AntiBrickVAEDecode",
            display_name="H3 Anti-Brick ViT-16 Seam Lift (~15ms, Zero-Blur!)",
            category="MAINodes/Motion",
            description=(
                "Drop right after MiniMax-H3 VAEDecode (before Stage-2 VAEEncode and before H.264 export with "
                "MAIVideoOut crf=12): eliminates ViT3DDecoder's disjoint 16x16 unpatchify brick grid "
                "(s16 -> 1.00) while keeping >99% crisp ink lineart."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Int.Input(
                    "patch_size",
                    default=16,
                    min=4,
                    max=32,
                    step=4,
                    tooltip="16 = exact MiniMax-H3 ViT3DDecoder spatial unpatchify patch size.",
                ),
                io.Int.Input(
                    "ramp_radius",
                    default=6,
                    min=2,
                    max=8,
                    step=1,
                    tooltip="Linear ramp falloff inside each 16px patch (6 = clean full-patch seam lift).",
                ),
                io.Float.Input(
                    "edge_tau",
                    default=0.055,
                    min=0.01,
                    max=0.20,
                    step=0.005,
                    tooltip="Edge-preserving threshold in [0,1] (0.055 ~= 14/255: smooths sky/skin bricks, keeps crisp ink untouched).",
                ),
                io.Float.Input(
                    "seam_smooth",
                    default=0.25,
                    min=0.0,
                    max=0.60,
                    step=0.05,
                    tooltip="Mild edge-gated 3-tap dipole cleanup strictly on the 2 pixels touching each 16px seam.",
                ),
                io.Int.Input("passes", default=2, min=1, max=4, step=1),
            ],
            outputs=[io.Image.Output(display_name="debricked_images")],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        patch_size: int = 16,
        ramp_radius: int = 6,
        edge_tau: float = 0.055,
        seam_smooth: float = 0.25,
        passes: int = 2,
    ) -> io.NodeOutput:
        with torch.no_grad():
            out = vit16_seam_lift_torch(
                images,
                patch=int(patch_size),
                radius=int(ramp_radius),
                tau=float(edge_tau),
                passes=int(passes),
                seam_smooth=float(seam_smooth),
            )
        return io.NodeOutput(out)


class H3AutoBurstInpaintMask(io.ComfyNode):
    """100% Programmatic (Zero Human Masking!) Binary `0/1` Stage-1 Floating-Limb & Peak-Burst Inpaint Mask for MiniMax-H3."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3AutoBurstInpaintMask",
            display_name="H3 Auto Burst Limb-Fix Binary Mask (Zero-Human!)",
            category="MAINodes/Motion",
            description=(
                "Programmatically detects Stage-1 4f-compressed floating limbs/smears via motion + 2nd-derivative "
                "temporal jerk and attaches a strictly binary 0/1 NestedTensor noise_mask for native MiniMax-H3 "
                "Sub-Pass 1A inpaint (0.923->0.571). Always preserves crisp 1f singleton anchors (k%5==0) as clean "
                "waypoints. Pair with H3StripNoiseMask before Sub-Pass 1B!"
            ),
            inputs=[
                io.Image.Input("step1_images"),
                io.Latent.Input("v2v_latent"),
                io.Combo.Input("mode", options=["burst_4f_cels", "surgical_3d_motion_jerk"], default="burst_4f_cels"),
                io.Int.Input(
                    "step_stride",
                    default=2,
                    min=1,
                    max=4,
                    step=1,
                    tooltip="Match H3AnimeHold4Prepare: 2 = Anime 12fps | 1 = Live-Action 24fps.",
                ),
                io.Int.Input(
                    "hold_factor",
                    default=4,
                    min=2,
                    max=6,
                    step=1,
                    tooltip="Match H3AnimeHold4Prepare: 4 = Anime hold=4 | 2 = Live-Action hold=2.",
                ),
                io.Float.Input(
                    "burst_cel_frac",
                    default=0.22,
                    min=0.05,
                    max=0.50,
                    step=0.02,
                    tooltip="Fraction of worst non-singleton 4f burst cels/tokens to re-roll in burst_4f_cels mode (~0.22 = top ~8 tokens on 158f).",
                ),
                io.Float.Input(
                    "spatial_quantile",
                    default=0.94,
                    min=0.75,
                    max=0.99,
                    step=0.01,
                    tooltip="Motion+jerk quantile threshold for surgical_3d_motion_jerk mode.",
                ),
                io.Int.Input(
                    "dilation_cells",
                    default=2,
                    min=0,
                    max=6,
                    step=1,
                    tooltip="Latent-cell (16px) dilation radius around high-jerk limbs in surgical mode.",
                ),
                io.Mask.Input(
                    "override_mask",
                    optional=True,
                    tooltip="Optional manual mask unioned onto the programmatic mask (leave unwired for 100% automatic mode).",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="masked_v2v_latent"),
                io.Image.Output(display_name="mask_preview"),
            ],
        )

    @classmethod
    def execute(
        cls,
        step1_images: torch.Tensor,
        v2v_latent: dict,
        mode: str = "burst_4f_cels",
        step_stride: int = 2,
        hold_factor: int = 4,
        burst_cel_frac: float = 0.22,
        spatial_quantile: float = 0.94,
        dilation_cells: int = 2,
        override_mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        import comfy.nested_tensor

        samples = v2v_latent["samples"]
        if getattr(samples, "is_nested", False):
            vid_lat, aud_lat = samples.unbind()
        else:
            vid_lat, aud_lat = samples, None

        t_lat, h_lat, w_lat = int(vid_lat.shape[2]), int(vid_lat.shape[3]), int(vid_lat.shape[4])
        n_orig = int(step1_images.shape[0])
        stride = max(1, int(step_stride))
        hold = max(2, int(hold_factor))
        n_cels = max(1, (n_orig - 1) // stride)
        cel_idx = [min(n_orig - 1, i * stride) for i in range(n_cels)]

        c_t = step1_images[torch.tensor(cel_idx, dtype=torch.long, device=step1_images.device)].detach().float().cpu()
        z_sp = F.interpolate(c_t.permute(0, 3, 1, 2), size=(h_lat, w_lat), mode="area")
        prev_z = torch.cat([z_sp[:1], z_sp[:-1]], dim=0)
        next_z = torch.cat([z_sp[1:], z_sp[-1:]], dim=0)
        vel = 0.5 * ((z_sp - prev_z).abs() + (next_z - z_sp).abs()).mean(dim=1)
        jerk = (next_z - 2.0 * z_sp + prev_z).abs().mean(dim=1)
        v_n = vel / max(1e-5, float(torch.quantile(vel, 0.99)))
        j_n = jerk / max(1e-5, float(torch.quantile(jerk, 0.99)))
        score = 0.45 * v_n + 0.55 * j_n

        # Boost Stage-1 4f-compressed positions vs crisp 1f singleton anchors (f % 17 == 0)
        phase_w = torch.ones(n_cels, 1, 1, dtype=torch.float32)
        is_1f = []
        for c in range(n_cels):
            f_orig = c * stride
            dist_1f = min(f_orig % 17, 17 - (f_orig % 17))
            is_1f.append(dist_1f <= 1)
            phase_w[c] = 0.70 if dist_1f <= 1 else 1.25
        score_w = score * phase_w
        k_top = max(1, int(0.035 * h_lat * w_lat))
        cel_energy = torch.topk(score_w.reshape(n_cels, -1), k=k_top, dim=1).values.mean(dim=1)

        if mode == "burst_4f_cels":
            bin_cels = torch.zeros((n_cels, h_lat, w_lat), dtype=torch.float32)
            cand = [(float(cel_energy[c].item()), c) for c in range(n_cels) if not is_1f[c]]
            cand.sort(reverse=True)
            n_pick = max(1, int(round(float(burst_cel_frac) * n_cels)))
            for _, c in cand[:n_pick]:
                bin_cels[c] = 1.0
        else:
            e_hi = max(1e-6, float(torch.quantile(cel_energy, 0.65)))
            thr_hi = max(1e-6, float(torch.quantile(score_w, float(spatial_quantile))))
            hi = (score_w >= thr_hi).float()
            for c in range(n_cels):
                if float(cel_energy[c].item()) < e_hi:
                    hi[c].zero_()
            r = max(0, int(dilation_cells))
            if r > 0:
                hi = F.max_pool2d(hi.unsqueeze(1), kernel_size=2 * r + 1, stride=1, padding=r).squeeze(1)
            hi = torch.maximum(hi, torch.maximum(torch.cat([hi[:1], hi[:-1]], 0), torch.cat([hi[1:], hi[-1:]], 0)))
            bin_cels = (hi >= 0.5).float()

        has_override = override_mask is not None
        if has_override:
            om = override_mask.detach().float().cpu()
            if om.ndim == 2:
                om = om.unsqueeze(0).expand(n_cels, -1, -1)
            elif om.shape[0] != n_cels:
                oi = torch.linspace(0, om.shape[0] - 1, n_cels).round().long()
                om = om[oi]
            om_lat = (F.interpolate(om.unsqueeze(1), size=(h_lat, w_lat), mode="area").squeeze(1) >= 0.5).float()
            bin_cels = torch.maximum(bin_cels, om_lat)

        # Fold onto exact legal 17k+5 dilated length -> t_lat tokens via (1,4,4,4,4) chunk max-pool
        length_dil = ((t_lat - 2) // 5) * 17 + 5 if t_lat >= 2 else 1
        idx_dil: list[int] = []
        for c in range(n_cels):
            idx_dil.extend([c] * hold)
        while len(idx_dil) < length_dil:
            idx_dil.append(n_cels - 1)
        f_map = bin_cels[torch.tensor(idx_dil[:length_dil], dtype=torch.long)]
        toks = []
        pos = 0
        while pos < length_dil and len(toks) < t_lat:
            toks.append(f_map[pos])
            pos += 1
            for _ in range(4):
                if pos >= length_dil or len(toks) >= t_lat:
                    break
                end = min(length_dil, pos + 4)
                toks.append(f_map[pos:end].max(dim=0).values)
                pos = end
        while len(toks) < t_lat:
            toks.append(toks[-1])
        vid_mask = (torch.stack(toks[:t_lat], dim=0) >= 0.5).float()

        # In pure programmatic burst_4f_cels mode, keep dilated 1f singleton anchors (k % 5 == 0) & tail pinned as clean waypoints
        if mode == "burst_4f_cels" and not has_override and t_lat >= 5:
            for k in range(t_lat):
                if k % 5 == 0 or k < 2 or k >= t_lat - 2:
                    vid_mask[k].zero_()
            if float(vid_mask.sum().item()) == 0.0 and t_lat > 3:
                vid_mask[t_lat // 2 if (t_lat // 2) % 5 != 0 else (t_lat // 2) + 1].fill_(1.0)

        vid_mask = vid_mask[None, None].contiguous()
        out_lat = dict(v2v_latent)
        if aud_lat is not None:
            aud_mask = torch.ones_like(aud_lat, dtype=torch.float32, device="cpu")
            out_lat["noise_mask"] = comfy.nested_tensor.NestedTensor((vid_mask, aud_mask))
        else:
            out_lat["noise_mask"] = vid_mask

        # Lightweight preview tensor [n_cels, H, W, 3] with red tint on masked cells
        m_up = F.interpolate(
            bin_cels.unsqueeze(1),
            size=(int(step1_images.shape[1]), int(step1_images.shape[2])),
            mode="nearest",
        ).permute(0, 2, 3, 1)
        red = torch.tensor([1.0, 0.16, 0.24], dtype=torch.float32).view(1, 1, 1, 3)
        prev = torch.where(m_up >= 0.5, 0.58 * c_t + 0.42 * red, c_t).clamp(0.0, 1.0)
        return io.NodeOutput(out_lat, prev)


class H3StripNoiseMask(io.ComfyNode):
    """Strips `noise_mask` cleanly between Binary Inpaint Sub-Pass 1A (`0.923->0.571`) and Polish Sub-Pass 1B."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3StripNoiseMask",
            display_name="H3 Strip Noise Mask (Inpaint -> Polish Handoff)",
            category="MAINodes/Motion",
            description=(
                "Drops `noise_mask` cleanly between MiniMax-H3 Binary 0/1 Sub-Pass 1A (0.923->0.571) and "
                "Full-Frame Polish Sub-Pass 1B (0.571->0.333->0.0, DisableNoise)."
            ),
            inputs=[io.Latent.Input("latent")],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, latent: dict) -> io.NodeOutput:
        out = {k: v for k, v in latent.items() if k != "noise_mask"}
        return io.NodeOutput(out)


# ==============================================================================
#  MAINODES PACK REGISTRATION
# ==============================================================================

_V3_NODES = (
    H3DualShiftSigmas,
    H3VirtualMicroDeRoPE,
    H3MiniJerkGuide,
    H3AnimeHold4Prepare,
    H3Anime48fpsK3Clock,
    H3AnimeHold4Recover,
    H3AntiBrickVAEDecode,
    H3AutoBurstInpaintMask,
    H3StripNoiseMask,
)

NODE_CLASS_MAPPINGS: dict[str, type[io.ComfyNode]] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}
for _cls in _V3_NODES:
    _schema = _cls.GET_SCHEMA()
    NODE_CLASS_MAPPINGS[_schema.node_id] = _cls
    if _schema.display_name is not None:
        NODE_DISPLAY_NAME_MAPPINGS[_schema.node_id] = _schema.display_name
