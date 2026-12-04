#!/usr/bin/env python3
"""Benchmark MorphoPDEDetector tiers or evolved checkpoints (Params, INT8 MB, GFLOPs, Latency/FPS)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.pde import MorphoPDEConfig, MorphoPDEDetector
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
    parser = argparse.ArgumentParser(description="Benchmark MorphoPDE edge efficiency.")
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=["micro", "pico", "nano"],
        choices=["micro", "pico", "nano"],
        help="MorphoPDE preset tiers to profile (ignored if --checkpoint or --config-json is set).",
    )
    parser.add_argument("--config-json", type=str, default="", help="Optional MorphoPDEConfig JSON")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional evolved .pt checkpoint")
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--runs", type=int, default=20, help="Number of timed inference runs")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup runs")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"MorphoPDE Edge Benchmark | Device: {device}\n")
    header = (
        f"{'Model':<20} | {'Input':>9} | {'Params':>9} | {'INT8(MB)':>8} | "
        f"{'GFLOPs':>7} | {'Lat(ms)':>8} | {'FPS':>7}"
    )
    print(header)
    print("-" * len(header))

    targets: list[tuple[str, MorphoPDEConfig]] = []
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = MorphoPDEConfig.from_dict(ckpt["config"])
        targets.append((Path(args.checkpoint).stem, cfg))
    elif args.config_json:
        cfg = MorphoPDEConfig.from_json(args.config_json)
        targets.append((Path(args.config_json).stem, cfg))
    else:
        for tier in args.tiers:
            targets.append((f"MorphoPDE-{tier}", MorphoPDEConfig.preset(tier)))

    for name, cfg in targets:
        model = MorphoPDEDetector(config=cfg, num_classes=args.num_classes)
        model.eval()
        train_params = model.total_parameter_count()
        model.reparameterize()
        prof = profile_model(
            model,
            img_size=args.img_size,
            device=device,
            warmup=args.warmup,
            runs=args.runs,
        )
        print(
            f"{name:<20} | {f'{args.img_size}x{args.img_size}':>9} | {prof.total_params:>9,d} | "
            f"{prof.int8_size_mb:>8.3f} | {prof.gflops:>7.3f} | "
            f"{prof.latency_ms:>8.2f} | {prof.fps:>7.1f}"
        )
        b = prof.breakdown
        print(
            f"   └─ Breakdown (deployed from {train_params:,d} train): Stem+RG={b['stem_and_rg_bridges']:,d} | "
            f"4ScalePDE={b['rg_4scale_pde']:,d} | "
            f"FoveaNeck={b['multiscale_fovea_neck']:,d} | "
            f"Agents={b['particle_probe_agents']:,d}"
        )


if __name__ == "__main__":
    main()
