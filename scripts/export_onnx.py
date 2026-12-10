#!/usr/bin/env python3
"""Export static-shape LagNet or LagNetDetector to ONNX."""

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

from morphodet.lagrangian import LagNet, LagNetConfig, LagNetDetector


class _DetExportWrapper(nn.Module):
    def __init__(self, model: LagNetDetector) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(images, return_trajectory=False, use_cdn=False)
        return out["pred_logits"], out["pred_boxes"], out["vitality_logits"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LagNet to static-shape ONNX.")
    parser.add_argument("--mode", type=str, choices=["cls", "det"], default="cls")
    parser.add_argument("--tier", type=str, choices=["pico", "nano", "small"], default="pico")
    parser.add_argument("--config-json", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--num-classes", type=int, default=-1)
    parser.add_argument("--img-size", type=int, default=-1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs" / "lagnet_pico.onnx"))
    args = parser.parse_args()

    num_classes = args.num_classes if args.num_classes > 0 else (1000 if args.mode == "cls" else 80)
    img_size = args.img_size if args.img_size > 0 else (224 if args.mode == "cls" else 640)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False) if args.checkpoint else None
    if ckpt is not None and ("lagnet_config" in ckpt or "config" in ckpt):
        cfg = LagNetConfig.from_dict(ckpt.get("lagnet_config") or ckpt.get("config"))
    elif args.config_json:
        cfg = LagNetConfig.from_json(Path(args.config_json).read_text(encoding="utf-8"))
    else:
        cfg = LagNetConfig.preset(args.tier)

    if args.mode == "cls":
        model: nn.Module = LagNet(config=cfg, num_classes=num_classes)
        out_names = ["logits"]
    else:
        det = LagNetDetector(config=cfg, num_classes=num_classes)
        model = det
        out_names = ["pred_logits", "pred_boxes", "vitality_logits"]

    if ckpt is not None:
        sd = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
    model.eval()
    if hasattr(model, "reparameterize"):
        model.reparameterize()

    export_mod = model if args.mode == "cls" else _DetExportWrapper(model)  # type: ignore[arg-type]
    dummy = torch.randn(1, 3, img_size, img_size)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        export_mod,
        dummy,
        str(out_path),
        input_names=["images"],
        output_names=out_names,
        opset_version=args.opset,
        do_constant_folding=True,
    )
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported LagNet ({args.mode}) ONNX to {out_path} ({size_mb:.3f} MB, opset={args.opset})")


if __name__ == "__main__":
    main()
