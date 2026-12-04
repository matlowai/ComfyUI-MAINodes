#!/usr/bin/env python3
"""Builds the three Stage-2 K=3 + RYS two-pass API workflows in this folder (run from anywhere).

  stage2_derope_k3_rys_twopass_api.json          core + MAINodes only: K=3, RYS 20-36, plain euler
  stage2_derope_k3_rys_selfrefine_api.json       + ComfyUI-SelfRefiningSamplerPlus: RYS 16-32, Identity-Locked curve
  stage2_derope_k3_rys_selfrefine_lora_api.json  + a K=3 clock LoRA on Pass 1 only

One graph, three variants. Every node input here is checked against the installed nodes by
tools/check_api_workflow.py; the graph is: source clip -> fit to a legal length -> hold map -> time smear ->
encode -> V2V init -> Pass 1 (clock + RYS, sigma >= handoff) -> Pass 2 (stock model, euler, no added noise) ->
decode -> exact recover -> save with the source's audio.

Model file names follow the pack's other examples (`minimax_h3/...`); edit them for your install.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNET = "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
CLIP = "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VAE = "minimax_h3/minimax_h3_video_vae_fp16.safetensors"
PIKA = "pika_h3_flex_fl2va_v1_bf16.safetensors"
CLOCK_LORA = "minimax_h3_variable_clock/minimax_h3_variable_clock_k3_hisigma_flow_step1000_lateattn_r16.safetensors"
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
W, H, SEED = 864, 480, 20260923
PROMPT = "Describe the scene, subject, camera motion, and action here."
RYS_1632 = "16-32 (balanced, best w/ SelfRefine+)"
RYS_2036 = "20-36 (fluid stride, best w/o SelfRefine+)"
IDENTITY_LOCKED = "[[0.0, 0.0], [0.5, 1.0], [1.0, 0.5]]"   # no refine substeps at sigma 0.973, then 2, then 1


def build(self_refine=False, clock_lora=False):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "5": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": PIKA, "strength_model": 1.0}},
        # source clip, scaled, then trimmed to a length H3 accepts (17k + 5 frames)
        "10": {"class_type": "LoadVideo", "inputs": {"file": "source_clip.mp4"}},
        "11": {"class_type": "GetVideoComponents", "inputs": {"video": ["10", 0]}},
        "13": {"class_type": "ImageScale", "inputs": {"image": ["11", 0], "upscale_method": "lanczos", "width": W,
                                                      "height": H, "crop": "center"}},
        "12": {"class_type": "H3VideoFit", "inputs": {"images": ["13", 0], "mode": "trim tail (default)", "max_frames": 0,
                                                      "fps": 24.0, "audio": ["11", 1]}},
        # which world frames get extra latent time: frames 40-62 held 4x, ramped in and out
        "14": {"class_type": "H3ManualHoldMap", "inputs": {"length": ["12", 1], "fps": 24, "ranges": "40-62", "hold": 4,
                                                           "ramp": True, "bridge": 8}},
        "15": {"class_type": "H3TimeSmear", "inputs": {"images": ["12", 0], "dilation": 4, "hold_map": ["14", 0],
                                                       "expand_to_end": True, "fps": 24}},
        "16": {"class_type": "VAEEncode", "inputs": {"pixels": ["15", 0], "vae": ["3", 0]}},
        "17": {"class_type": "H3V2VInit", "inputs": {"samples": ["16", 0]}},
        "18": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": PROMPT,
                                                                 "width": W, "height": H, "length": ["15", 2]}},
        # Pika's 6 knots; SplitSigmas step picks the entry: 1 -> sigma 0.973, 2 -> 0.923, 3 -> 0.80
        "20": {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}},
        "21": {"class_type": "SplitSigmas", "inputs": {"sigmas": ["20", 0], "step": 1}},
        "22": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "23": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
        "24": {"class_type": "DisableNoise", "inputs": {}},
    }
    pass1_sampler = ["22", 0]
    if self_refine:
        g["25"] = {"class_type": "SamplerSelfRefinePlus", "inputs": dict(SELF_REFINE_INPUTS, sampler=["22", 0])}
        pass1_sampler = ["25", 0]
    g["26"] = {"class_type": "H3Stage2Clock", "inputs": {
        "sampler": pass1_sampler, "hold_map": ["15", 1], "keep_fine_bands": 3,
        "rys_window": RYS_1632 if self_refine else RYS_2036, "rys_alpha": 0.2,
        "sigmas": ["21", 1], "handoff_sigma": 0.65, "custom_loop_start": 16, "custom_loop_end": 32}}
    pass1_model = ["5", 0]
    if clock_lora:
        g["6"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["5", 0], "lora_name": CLOCK_LORA,
                                                                  "strength_model": 1.0}}
        pass1_model = ["6", 0]
    g.update({
        # Pass 1: clock + RYS (+ clock LoRA) while sigma >= handoff
        "27": {"class_type": "BasicGuider", "inputs": {"model": pass1_model, "conditioning": ["18", 0]}},
        "30": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["23", 0], "guider": ["27", 0], "sampler": ["26", 0],
                                                                 "sigmas": ["26", 1], "latent_image": ["17", 0]}},
        # Pass 2: the stock Pika model, plain euler, no clock, no loop, no clock LoRA, no added noise
        "28": {"class_type": "BasicGuider", "inputs": {"model": ["5", 0], "conditioning": ["18", 0]}},
        "31": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["24", 0], "guider": ["28", 0], "sampler": ["22", 0],
                                                                 "sigmas": ["26", 2], "latent_image": ["30", 0]}},
        "32": {"class_type": "VAEDecode", "inputs": {"samples": ["31", 0], "vae": ["3", 0]}},
        "33": {"class_type": "H3ExactRecover", "inputs": {"images": ["32", 0], "hold_map": ["15", 1]}},
        "34": {"class_type": "CreateVideo", "inputs": {"images": ["33", 0], "fps": 24.0, "audio": ["12", 2]}},
        "35": {"class_type": "SaveVideo", "inputs": {"video": ["34", 0], "format": "auto", "codec": "auto",
                                                     "filename_prefix": "video/h3_stage2_k3_rys"}},
    })
    return g


# SamplerSelfRefinePlus (github.com/Alex240z/ComfyUI-SelfRefiningSamplerPlus), the guide's settings:
# fixed-sigma predict-and-perturb (scale 1.0), l1_mean at 0.20, at most 2 substeps, none on the first step.
# `latent` is left unwired so the sampler reads each run's own latent shape.
SELF_REFINE_INPUTS = {
    "steps": 3, "max_substeps": 2, "substeps_curve": IDENTITY_LOCKED,
    "perturb_strength_scale": 1.0, "perturb_curve": "[[0.0, 1.0], [1.0, 1.0]]",
    "uncertainty_metric": "l1_mean", "uncertainty_threshold": 0.2, "certain_percentage": 0.999,
    "seed": SEED, "verbose": False,
    "variance_preservation": "off",   # added in SelfRefiningSamplerPlus 1.1.0 (2026-12-02); "off" is the earlier behaviour
}

if __name__ == "__main__":
    out = {"stage2_derope_k3_rys_twopass_api.json": build(),
           "stage2_derope_k3_rys_selfrefine_api.json": build(self_refine=True),
           "stage2_derope_k3_rys_selfrefine_lora_api.json": build(self_refine=True, clock_lora=True)}
    for name, g in out.items():
        (HERE / name).write_text(json.dumps(g, indent=1) + "\n")
    print("wrote", sorted(out))
