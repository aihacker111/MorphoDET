#!/usr/bin/env python3
"""Benchmark MorphoDet configurations (Params, INT8 MB, GFLOPs, Real Latency/FPS)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.models.detector import MorphoDet
from morphodet.utils.config import load_config
from morphodet.utils.metrics import profile_model


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MorphoDet edge efficiency.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            str(ROOT / "configs" / "morphodet_nano.yaml"),
            str(ROOT / "configs" / "morphodet_tiny.yaml"),
        ],
        help="List of YAML model config files to profile.",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--img-size", type=int, default=0, help="Override config img_size if > 0")
    parser.add_argument("--runs", type=int, default=20, help="Number of timed inference runs")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup runs")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"MorphoDet Edge Benchmark | Device: {device}\n")
    header = (
        f"{'Model':<18} | {'Input':>9} | {'Params':>9} | {'INT8(MB)':>8} | "
        f"{'GFLOPs':>7} | {'Lat(ms)':>8} | {'FPS':>7}"
    )
    print(header)
    print("-" * len(header))

    for cfg_path in args.configs:
        cfg = load_config(cfg_path)
        model_cfg = cfg.get("model", cfg)
        name = model_cfg.get("name", Path(cfg_path).stem)
        img_size = args.img_size if args.img_size > 0 else int(model_cfg.get("img_size", 640))

        model = MorphoDet.from_config(model_cfg)
        prof = profile_model(
            model,
            img_size=img_size,
            device=device,
            warmup=args.warmup,
            runs=args.runs,
        )
        print(
            f"{name:<18} | {f'{img_size}x{img_size}':>9} | {prof.total_params:>9,d} | "
            f"{prof.int8_size_mb:>8.3f} | {prof.gflops:>7.3f} | "
            f"{prof.latency_ms:>8.2f} | {prof.fps:>7.1f}"
        )
        b = prof.breakdown
        print(
            f"   └─ Breakdown: Retina={b['stage0_retina']:,d} | "
            f"SharedCell={b['stage1_3_shared_morphocell']:,d} | "
            f"Apoptosis={b['stage2_apoptosis_mitosis']:,d} | "
            f"Agents={b['stage4_competitive_agents']:,d}"
        )


if __name__ == "__main__":
    main()
