#!/usr/bin/env python3
"""Benchmark Active Living Cortex (ImageNet classifier or COCO detector): Params, INT8 MB, GFLOPs, Latency/FPS."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.brain import ActiveCortexDetector, ActiveCortexNet, LivingCortexConfig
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
    parser = argparse.ArgumentParser(description="Benchmark Active Living Cortex efficiency.")
    parser.add_argument("--mode", type=str, choices=["cls", "det"], default="cls", help="cls (ImageNet) or det (COCO)")
    parser.add_argument("--tiers", nargs="+", default=["pico", "nano", "small"], choices=["pico", "nano", "small"])
    parser.add_argument("--config-json", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--num-classes", type=int, default=-1, help="-1 = 1000 (cls) / 80 (det)")
    parser.add_argument("--img-size", type=int, default=-1, help="-1 = 224 (cls) / 640 (det)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    num_classes = args.num_classes if args.num_classes > 0 else (1000 if args.mode == "cls" else 80)
    img_size = args.img_size if args.img_size > 0 else (224 if args.mode == "cls" else 640)

    device = select_device(args.device)
    print(f"Active Living Cortex Benchmark ({args.mode.upper()}) | Device: {device}\n")
    header = (
        f"{'Model':<22} | {'Input':>9} | {'Params':>10} | {'INT8(MB)':>8} | "
        f"{'GFLOPs':>7} | {'Lat(ms)':>8} | {'FPS':>7}"
    )
    print(header)
    print("-" * len(header))

    targets: list[tuple[str, LivingCortexConfig]] = []
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg_d = ckpt.get("cortex_config") or ckpt.get("config")
        cfg = LivingCortexConfig.from_dict(cfg_d)
        targets.append((Path(args.checkpoint).stem, cfg))
    elif args.config_json:
        cfg = LivingCortexConfig.from_json(Path(args.config_json).read_text(encoding="utf-8"))
        targets.append((Path(args.config_json).stem, cfg))
    else:
        for tier in args.tiers:
            targets.append((f"LivingCortex-{tier}", LivingCortexConfig.preset(tier)))

    for name, cfg in targets:
        model = (
            ActiveCortexNet(config=cfg, num_classes=num_classes)
            if args.mode == "cls"
            else ActiveCortexDetector(config=cfg, num_classes=num_classes)
        )
        model.eval()
        prof = profile_model(model, img_size=img_size, device=device, warmup=args.warmup, runs=args.runs)
        print(
            f"{name:<22} | {f'{img_size}x{img_size}':>9} | {prof.total_params:>10,d} | "
            f"{prof.int8_size_mb:>8.3f} | {prof.gflops:>7.3f} | "
            f"{prof.latency_ms:>8.2f} | {prof.fps:>7.1f}"
        )
        b_str = " | ".join(f"{k}={v:,d}" for k, v in prof.breakdown.items() if k != "total")
        print(f"   └─ {b_str} | {cfg.summary()}")


if __name__ == "__main__":
    main()
