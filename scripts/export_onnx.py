#!/usr/bin/env python3
"""Export static-shape MorphoPDEDetector to ONNX for Edge / NPU / TensorRT / CoreML deployment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.pde import MorphoPDEConfig, MorphoPDEDetector


class MorphoPDEExportWrapper(nn.Module):
    """Thin tensor-only wrapper returning ``(pred_logits, pred_boxes, vitality_logits)``."""

    def __init__(self, model: MorphoPDEDetector) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(images, return_trajectory=False, use_cdn=False)
        return out["pred_logits"], out["pred_boxes"], out["vitality_logits"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MorphoPDEDetector to static-shape ONNX.")
    parser.add_argument("--tier", type=str, choices=["micro", "pico", "nano"], default="micro")
    parser.add_argument("--config-json", type=str, default="", help="Optional MorphoPDEConfig JSON")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional trained/evolved .pt checkpoint")
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs" / "morphopde_micro.onnx"))
    args = parser.parse_args()

    ckpt = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = MorphoPDEConfig.from_dict(ckpt["config"]) if "config" in ckpt else MorphoPDEConfig.preset(args.tier)
    elif args.config_json:
        cfg = MorphoPDEConfig.from_json(args.config_json)
    else:
        cfg = MorphoPDEConfig.preset(args.tier)

    model = MorphoPDEDetector(config=cfg, num_classes=args.num_classes)
    if ckpt is not None:
        sd = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        model.load_state_dict(sd, strict=True)
    model.eval()
    model.reparameterize()

    wrapper = MorphoPDEExportWrapper(model)
    dummy = torch.randn(1, 3, args.img_size, args.img_size)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["images"],
        output_names=["pred_logits", "pred_boxes", "vitality_logits"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported MorphoPDE ONNX model to {out_path} ({size_mb:.3f} MB FP32, opset={args.opset})")


if __name__ == "__main__":
    main()
