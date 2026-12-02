#!/usr/bin/env python3
"""Export static-shape MorphoDet to ONNX for Edge / NPU / TensorRT / CoreML deployment."""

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

from morphodet.models.detector import MorphoDet
from morphodet.utils.config import load_config


class MorphoDetExportWrapper(nn.Module):
    """Thin tensor-only wrapper returning ``(pred_logits, pred_boxes, vitality_logits)``."""

    def __init__(self, model: MorphoDet) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(images, return_trajectory=False)
        return out["pred_logits"], out["pred_boxes"], out["vitality_logits"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MorphoDet to static-shape ONNX.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "morphodet_tiny.yaml"))
    parser.add_argument("--checkpoint", type=str, default="", help="Optional trained .pt checkpoint")
    parser.add_argument("--img-size", type=int, default=0, help="Override config img_size if > 0")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs" / "morphodet_tiny.onnx"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", cfg)
    img_size = args.img_size if args.img_size > 0 else int(model_cfg.get("img_size", 640))

    model = MorphoDet.from_config(model_cfg)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = MorphoDetExportWrapper(model)
    dummy = torch.randn(1, 3, img_size, img_size)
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
    print(f"Exported ONNX model to {out_path} ({size_mb:.3f} MB FP32, opset={args.opset})")


if __name__ == "__main__":
    main()
