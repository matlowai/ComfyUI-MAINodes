#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone CLI Exporter for `mainodes_e8_e2m1_18b_v1` (`6.25 GB` MiniMax-H3) Checkpoints.

Packs either:
  1. A BF16/FP16 MiniMax-H3 `.safetensors` directly via:
       - `--mode svd_rht`   : Rank-32 SVD + RHT-256 + centered `E8 ∩ E2M1 18b` (`2.45 bpw`)
       - `--mode hsvd_ldlq` : Alternating `H`-SVD (Rank-32) + exact 8D Block-Cholesky `LDLQ`
                              + `RHT-256 + E8 ∩ E2M1 18b` (accepts optional `--hessians` `.safetensors`
                              mapping `{layer_base}.hessian` -> `[in_f, in_f]`; falls back to
                              isotropic identity Hessian for any layer without a supplied Hessian).
  2. Pre-quantized layer state (`--mode repack`), accepting a `.safetensors` containing either:
       - already-packed `{base}.weight` (`uint8`) + `{base}.weight_scale` (`float16`), OR
       - unpacked 18-bit integer indices `{base}.weight_codes` (`int32`) + `{base}.weight_scale`, OR
       - rotated quantized weights `{base}.weight_q_rot` (`float32`/`bf16`) + `{base}.weight_scale`,
       alongside optional `{base}.weight_lr_u` / `{base}.weight_lr_v` and verbatim BF16/FP16/F32 spine tensors.

Strictly safetensors-only (zero `torch.load` / pickle paths). CPU-safe by default.

Example:
    python3 scripts/export_h3_e8_e2m1_checkpoint.py \\
        --source minimax_h3_fl2va_pruned_bf16.safetensors \\
        --output minimax_h3_e8_e2m1_18b_v1.safetensors \\
        --mode hsvd_ldlq --rank 32 --verify
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from e8_e2m1_ops import (  # noqa: E402
    DEFAULT_GROUP_SIZE,
    DEFAULT_RANK,
    DEFAULT_RHT_SEED,
    FORMAT_VERSION,
    E8E2M1Codebook,
    e2m1_quantize_torch,
    get_e8_e2m1_18b_codebook,
    inspect_e8_e2m1_checkpoint,
    is_h3_bulk_quantizable_key,
    pack_18bit_codes,
    quantize_linear_e8_e2m1,
    save_e8_e2m1_safetensors,
    unpack_18bit_codes,
)


def _select_quantizable_keys(keys: List[str], *, quantize_all_2d: bool, shapes: Mapping[str, Tuple[int, ...]]) -> set[str]:
    selected: set[str] = set()
    for k in keys:
        if quantize_all_2d:
            if k.endswith(".weight") and len(shapes[k]) == 2:
                selected.add(k)
        elif is_h3_bulk_quantizable_key(k):
            selected.add(k)
    return selected


@torch.no_grad()
def _repack_prequantized_state(
    src_path: Path,
    *,
    codebook: E8E2M1Codebook,
    group_size: int,
    lr_dtype: torch.dtype,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Repack pre-quantized `(codes|q_rot|packed, scale, lr_u, lr_v)` + spine into `mainodes_e8_e2m1_18b_v1`."""
    out_sd: Dict[str, torch.Tensor] = {}
    layer_reports: Dict[str, Any] = {}
    max_e2m1_err = 0.0
    n_quant = 0
    n_spine = 0

    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        key_set = set(all_keys)
        handled: set[str] = set()

        # Identify quantized layer bases from `.weight_scale`
        scale_keys = [k for k in all_keys if k.endswith(".weight_scale")]
        for s_key in scale_keys:
            base = s_key[: -len(".weight_scale")]
            scale = f.get_tensor(s_key).to(torch.float16).contiguous()
            w_key = f"{base}.weight"
            codes_key = f"{base}.weight_codes"
            qrot_key = f"{base}.weight_q_rot"
            u_key = f"{base}.weight_lr_u"
            v_key = f"{base}.weight_lr_v"
            r_key = f"{base}.rht_signs"

            if codes_key in key_set:
                codes = f.get_tensor(codes_key).to(device=device, dtype=torch.int32)
                packed = pack_18bit_codes(codes).cpu()
                handled.add(codes_key)
                if w_key in key_set:
                    handled.add(w_key)
            elif w_key in key_set and f.get_tensor(w_key).dtype == torch.uint8:
                packed = f.get_tensor(w_key).contiguous()
                codes = unpack_18bit_codes(packed).to(device=device)
                handled.add(w_key)
            elif qrot_key in key_set:
                q_rot = f.get_tensor(qrot_key).to(device=device, dtype=torch.float32)
                out_f, eff_in = int(q_rot.shape[0]), int(q_rot.shape[1])
                n_groups = eff_in // group_size
                s_exp = torch.clamp(scale.to(device=device, dtype=torch.float32), min=1e-7).reshape(out_f, n_groups, 1)
                q_unscaled = (q_rot.reshape(out_f, n_groups, group_size) / s_exp).reshape(-1, 8)
                x2, _ = codebook.quantize_blocks_raw(q_unscaled)
                codes = codebook.encode_x2_to_codes(x2).reshape(out_f, eff_in // 8)
                packed = pack_18bit_codes(codes).cpu()
                handled.add(qrot_key)
                if w_key in key_set:
                    handled.add(w_key)
            else:
                raise ValueError(f"Repack layer {base!r} has .weight_scale but no packed weight/codes/q_rot tensor.")

            # Verify bit-exact E2M1 parity on decoded lattice points
            q_chk = codebook.decode_codes_to_float(codes, dtype=torch.float32)
            err = float((q_chk - e2m1_quantize_torch(q_chk)).abs().max().item())
            max_e2m1_err = max(max_e2m1_err, err)
            if err != 0.0:
                raise RuntimeError(f"Bit-exact E2M1 parity violation on {base!r}: max_err={err}")

            out_sd[w_key] = packed.contiguous()
            out_sd[s_key] = scale
            handled.add(s_key)

            if u_key in key_set and v_key in key_set:
                out_sd[u_key] = f.get_tensor(u_key).to(lr_dtype).contiguous()
                out_sd[v_key] = f.get_tensor(v_key).to(lr_dtype).contiguous()
                handled.add(u_key)
                handled.add(v_key)
            if r_key in key_set:
                out_sd[r_key] = f.get_tensor(r_key).to(torch.float32).contiguous()
                handled.add(r_key)

            n_quant += 1
            layer_reports[base] = {
                "packed_shape": list(packed.shape),
                "scale_shape": list(scale.shape),
                "max_abs_e2m1_cast_err": err,
            }

        # Copy all remaining protected spine tensors verbatim
        for k in all_keys:
            if k in handled:
                continue
            out_sd[k] = f.get_tensor(k).contiguous()
            n_spine += 1

    return out_sd, {
        "mode": "repack",
        "quantized_layers": n_quant,
        "spine_tensors": n_spine,
        "max_abs_e2m1_cast_err": max_e2m1_err,
        "layers": layer_reports,
    }


@torch.no_grad()
def export_h3_e8_e2m1_checkpoint(
    source_path: Path | str,
    output_path: Path | str,
    *,
    mode: str = "svd_rht",
    hessians_path: Optional[Path | str] = None,
    rank: int = DEFAULT_RANK,
    group_size: int = DEFAULT_GROUP_SIZE,
    rht_seed: int = DEFAULT_RHT_SEED,
    n_iters: int = 3,
    damp_frac: float = 0.02,
    lr_dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    quantize_all_2d: bool = False,
    exact_svd: bool = False,
    verify: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Export a single drop-in `mainodes_e8_e2m1_18b_v1` `.safetensors` checkpoint."""
    t0 = time.perf_counter()
    src = Path(source_path)
    dst = Path(output_path)
    dev = torch.device(device)
    codebook = get_e8_e2m1_18b_codebook()

    if mode not in ("svd_rht", "hsvd_ldlq", "repack"):
        raise ValueError(f"Unsupported mode={mode!r}; expected one of ('svd_rht', 'hsvd_ldlq', 'repack')")

    if mode == "repack":
        out_sd, report = _repack_prequantized_state(
            src,
            codebook=codebook,
            group_size=group_size,
            lr_dtype=lr_dtype,
            device=dev,
        )
        src_meta: Dict[str, str] = {}
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            src_meta = dict(sf.metadata() or {})
    else:
        hessian_file = safe_open(str(hessians_path), framework="pt", device="cpu") if hessians_path else None
        hessian_keys = set(hessian_file.keys()) if hessian_file is not None else set()
        out_sd = {}
        layer_reports: Dict[str, Any] = {}
        max_e2m1_err = 0.0
        sqnrs: List[float] = []
        h_sqnrs: List[float] = []
        n_quant = 0
        n_spine = 0

        try:
            with safe_open(str(src), framework="pt", device="cpu") as sf:
                src_meta = dict(sf.metadata() or {})
                all_keys = list(sf.keys())
                shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in all_keys}
                q_keys = _select_quantizable_keys(all_keys, quantize_all_2d=quantize_all_2d, shapes=shapes)

                for idx, k in enumerate(all_keys):
                    t = sf.get_tensor(k)
                    if k not in q_keys:
                        out_sd[k] = t.contiguous()
                        n_spine += 1
                        continue

                    base = k[: -len(".weight")]
                    h_tensor: Optional[torch.Tensor] = None
                    if hessian_file is not None:
                        for cand in (f"{base}.hessian", base, k):
                            if cand in hessian_keys:
                                h_tensor = hessian_file.get_tensor(cand).to(device=dev, dtype=torch.float32)
                                break

                    packed_dict, tel = quantize_linear_e8_e2m1(
                        t.to(device=dev),
                        rank=rank,
                        group_size=group_size,
                        rht_seed=rht_seed,
                        hessian=h_tensor,
                        use_ldlq=(mode == "hsvd_ldlq"),
                        n_iters=n_iters,
                        damp_frac=damp_frac,
                        lr_dtype=lr_dtype,
                        ls_scale_refit=True,
                        exact_svd=exact_svd,
                        codebook=codebook,
                    )
                    out_sd[f"{base}.weight"] = packed_dict["weight"].cpu()
                    out_sd[f"{base}.weight_scale"] = packed_dict["weight_scale"].cpu()
                    if "weight_lr_u" in packed_dict:
                        out_sd[f"{base}.weight_lr_u"] = packed_dict["weight_lr_u"].cpu()
                        out_sd[f"{base}.weight_lr_v"] = packed_dict["weight_lr_v"].cpu()

                    max_e2m1_err = max(max_e2m1_err, float(tel["max_abs_e2m1_cast_err"]))
                    sqnrs.append(float(tel["sqnr_db"]))
                    h_sqnrs.append(float(tel["h_sqnr_db"]))
                    layer_reports[base] = tel
                    n_quant += 1
                    if verbose and (n_quant == 1 or n_quant % 20 == 0 or idx == len(all_keys) - 1):
                        print(
                            f"[{n_quant}/{len(q_keys)}] {base}: sqnr={tel['sqnr_db']:.2f} dB "
                            f"h_sqnr={tel['h_sqnr_db']:.2f} dB e2m1_err={tel['max_abs_e2m1_cast_err']:.8f}",
                            flush=True,
                        )
        finally:
            if hessian_file is not None:
                hessian_file.__exit__(None, None, None)

        report = {
            "mode": mode,
            "quantized_layers": n_quant,
            "spine_tensors": n_spine,
            "mean_sqnr_db": round(sum(sqnrs) / max(1, len(sqnrs)), 4),
            "mean_h_sqnr_db": round(sum(h_sqnrs) / max(1, len(h_sqnrs)), 4),
            "max_abs_e2m1_cast_err": max_e2m1_err,
            "layers": layer_reports,
        }

    # Preserve upstream model config metadata (e.g. PDD transformer config) if present
    extra_meta: Dict[str, Any] = {
        "export_mode": mode,
        "source_filename": src.name,
        "quantized_layers": str(report["quantized_layers"]),
        "spine_tensors": str(report["spine_tensors"]),
        "max_abs_e2m1_cast_err": f"{report['max_abs_e2m1_cast_err']:.8f}",
    }
    if "config" in src_meta:
        extra_meta["config"] = src_meta["config"]

    save_e8_e2m1_safetensors(
        dst,
        out_sd,
        group_size=group_size,
        rht_seed=rht_seed,
        rank=rank,
        extra_metadata=extra_meta,
    )

    inspection = inspect_e8_e2m1_checkpoint(dst)
    if verify:
        if not inspection["is_valid_e8_e2m1_v1"]:
            raise RuntimeError(f"Post-write inspection failed: format={inspection['format']!r}")
        if inspection["quantized_layer_count"] != report["quantized_layers"]:
            raise RuntimeError(
                f"Quantized layer count mismatch: wrote {report['quantized_layers']}, "
                f"inspected {inspection['quantized_layer_count']}"
            )
        if report["max_abs_e2m1_cast_err"] != 0.0:
            raise RuntimeError(f"Non-zero E2M1 cast error: {report['max_abs_e2m1_cast_err']}")

    elapsed = time.perf_counter() - t0
    return {
        "format": FORMAT_VERSION,
        "source": src.name,
        "output": str(dst),
        "elapsed_sec": round(elapsed, 3),
        "inspection": inspection,
        **report,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Export a MiniMax-H3 safetensors checkpoint to mainodes_e8_e2m1_18b_v1 (6.25 GB)."
    )
    ap.add_argument("--source", required=True, help="Input .safetensors path (BF16 source or pre-quantized state)")
    ap.add_argument("--output", required=True, help="Output mainodes_e8_e2m1_18b_v1 .safetensors path")
    ap.add_argument(
        "--mode",
        default="svd_rht",
        choices=("svd_rht", "hsvd_ldlq", "repack"),
        help="Quantization/packing mode (default: svd_rht)",
    )
    ap.add_argument("--hessians", default=None, help="Optional .safetensors containing per-layer [in, in] Hessians")
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK, help="Low-rank BF16 residual rank (default: 32)")
    ap.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE, help="RHT/scale group size (default: 256)")
    ap.add_argument("--rht-seed", type=int, default=DEFAULT_RHT_SEED, help="RHT-256 Rademacher sign seed")
    ap.add_argument("--n-iters", type=int, default=3, help="Alternating H-SVD iterations (default: 3)")
    ap.add_argument("--damp-frac", type=float, default=0.02, help="Hessian diagonal damping fraction (default: 0.02)")
    ap.add_argument("--lr-dtype", default="bf16", choices=("bf16", "fp16"), help="Low-rank (U, V) storage dtype")
    ap.add_argument("--device", default="cpu", help="Compute device ('cpu' or 'cuda:0', default: cpu)")
    ap.add_argument(
        "--quantize-all-2d",
        action="store_true",
        help="Quantize all 2D .weight tensors instead of filtering specifically for MiniMax-H3 bulk linears",
    )
    ap.add_argument("--exact-svd", action="store_true", help="Use full torch.linalg.svd instead of randomized low-rank SVD")
    ap.add_argument("--audit-json", default=None, help="Optional path to write JSON export audit receipt")
    ap.add_argument("--verify", action="store_true", help="Verify header & bit-exact E2M1 invariant after writing")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress output")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    lr_dtype = torch.bfloat16 if args.lr_dtype == "bf16" else torch.float16
    receipt = export_h3_e8_e2m1_checkpoint(
        args.source,
        args.output,
        mode=args.mode,
        hessians_path=args.hessians,
        rank=args.rank,
        group_size=args.group_size,
        rht_seed=args.rht_seed,
        n_iters=args.n_iters,
        damp_frac=args.damp_frac,
        lr_dtype=lr_dtype,
        device=args.device,
        quantize_all_2d=args.quantize_all_2d,
        exact_svd=args.exact_svd,
        verify=args.verify,
        verbose=(not args.quiet),
    )
    if args.audit_json:
        audit_p = Path(args.audit_json)
        audit_p.parent.mkdir(parents=True, exist_ok=True)
        audit_p.write_text(json.dumps(receipt, indent=2) + "\n")
    if not args.quiet:
        insp = receipt["inspection"]
        print(
            f"Exported {args.output} ({insp['total_gb']:.3f} GB, "
            f"{receipt['quantized_layers']} quantized layers, {receipt['spine_tensors']} spine tensors, "
            f"max |E2M1 cast err| = {receipt['max_abs_e2m1_cast_err']:.8f}) in {receipt['elapsed_sec']:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
