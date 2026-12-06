#!/usr/bin/env python3
"""Train ActiveCortexDetector on COCO2017 from ImageNet-1K pretrained ActiveCortexNet backbone."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.brain import ActiveCortexDetector, LivingCortexConfig
from morphodet.data import COCOFormatDataset, SyntheticDetectionDataset, detection_collate_fn
from morphodet.losses import DenseO2MAuxHead, MorphoDetCriterion
from morphodet.utils.coco_eval import COCOEvaluator
from morphodet.utils.ema import ModelEMA
from morphodet.utils.metrics import count_parameters


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m:02d}m{s:02d}s"
    return f"{s:02d}s"


def build_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01):
    def _lr_scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_scale


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ActiveCortexDetector on COCO2017.")
    parser.add_argument("--tier", type=str, choices=["pico", "nano", "small"], default="pico")
    parser.add_argument("--config-json", type=str, default="", help="Optional LivingCortexConfig JSON")
    parser.add_argument("--pretrained-backbone", type=str, default="", help="Pretrained best_cortex.pt from ImageNet")
    parser.add_argument("--backbone-lr-mult", type=float, default=-1.0)

    parser.add_argument("--dataset", type=str, choices=["coco2017", "coco", "synthetic"], default="coco2017")
    parser.add_argument("--coco-root", type=str, default="data/coco2017")
    parser.add_argument("--train-images", type=str, default="")
    parser.add_argument("--train-ann", type=str, default="")
    parser.add_argument("--val-images", type=str, default="")
    parser.add_argument("--val-ann", type=str, default="")

    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--aug-preset", type=str, choices=["strong", "medium", "light", "none"], default="strong")
    parser.add_argument("--dn-groups", type=int, default=2)
    parser.add_argument("--no-cdn", action="store_true")
    parser.add_argument("--no-o2m", action="store_true")
    parser.add_argument("--o2m-weight", type=float, default=1.0)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="outputs/living_cortex_coco_pico")
    args = parser.parse_args()

    device = select_device(args.device)
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    grad_accum = max(1, args.grad_accum)

    val_ann_path: Optional[str] = None
    idx_to_cat_id = None
    if args.dataset == "synthetic":
        num_classes = 5
        train_ds = SyntheticDetectionDataset(num_samples=64, img_size=args.img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticDetectionDataset(num_samples=16, img_size=args.img_size, num_classes=num_classes, seed=77)
    else:
        if args.dataset == "coco2017":
            cr = Path(args.coco_root)
            tr_img, tr_ann = str(cr / "train2017"), str(cr / "annotations" / "instances_train2017.json")
            va_img, va_ann = str(cr / "val2017"), str(cr / "annotations" / "instances_val2017.json")
        else:
            tr_img, tr_ann, va_img, va_ann = args.train_images, args.train_ann, args.val_images, args.val_ann
        train_ds = COCOFormatDataset(tr_img, tr_ann, img_size=args.img_size, augment=(args.aug_preset != "none"), aug_preset=args.aug_preset)
        val_ds = COCOFormatDataset(va_img, va_ann, img_size=args.img_size, augment=False)
        num_classes = train_ds.num_classes
        val_ann_path = va_ann
        idx_to_cat_id = val_ds.idx_to_cat_id

    coco_evaluator = COCOEvaluator(annotation_json=val_ann_path, idx_to_cat_id=idx_to_cat_id, default_img_size=args.img_size)
    nw = args.num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=pin, collate_fn=detection_collate_fn, drop_last=(len(train_ds) > args.batch_size))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, collate_fn=detection_collate_fn)

    pre_meta = torch.load(args.pretrained_backbone, map_location="cpu", weights_only=False) if args.pretrained_backbone else None
    if args.config_json:
        cfg = LivingCortexConfig.from_json(Path(args.config_json).read_text(encoding="utf-8"))
    elif pre_meta is not None and "cortex_config" in pre_meta:
        cfg = LivingCortexConfig.from_dict(pre_meta["cortex_config"])
    else:
        cfg = LivingCortexConfig.preset(args.tier)

    model = ActiveCortexDetector(config=cfg, num_classes=num_classes).to(device)
    if args.pretrained_backbone:
        miss, unexp = model.load_pretrained_backbone(args.pretrained_backbone)
        print(f"Loaded pretrained Living Cortex backbone ({len(miss)} missing, {len(unexp)} unexpected)", flush=True)

    o2m_head = None if args.no_o2m else DenseO2MAuxHead(in_channels=cfg.det_channels, num_classes=num_classes).to(device)
    criterion = MorphoDetCriterion(num_classes=num_classes).to(device)
    ema = None if args.no_ema else ModelEMA(model, decay=args.ema_decay)

    bb_mult = args.backbone_lr_mult if args.backbone_lr_mult >= 0.0 else (0.2 if args.pretrained_backbone else 1.0)
    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("brain."):
            bb_params.append(p)
        else:
            head_params.append(p)
    if o2m_head is not None:
        head_params.extend([p for p in o2m_head.parameters() if p.requires_grad])

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr * bb_mult},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    opt_steps = max(1, len(train_loader) // grad_accum)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(args.warmup_epochs * opt_steps, args.epochs * opt_steps),
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tot_p, _ = count_parameters(model)
    print(f"Training ActiveCortexDetector ({cfg.tier.upper()}) | params={tot_p:,d} | img={args.img_size} | {cfg.summary()}", flush=True)

    best_map = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        if o2m_head is not None:
            o2m_head.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0

        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=pin)
            targets = [{k: v.to(device, non_blocking=pin) for k, v in t.items()} for t in targets]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(images, targets=targets, use_cdn=(not args.no_cdn), num_dn_groups=args.dn_groups)
                losses = criterion(outputs, targets)
                loss = losses["loss_total"]
                if o2m_head is not None:
                    loss = loss + args.o2m_weight * o2m_head(outputs["foveated_features"], targets)["loss_o2m"]
                loss_scaled = loss / float(grad_accum)

            loss_scaled.backward()
            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)
            loss_sum += float(loss.detach().item())

        dt = time.perf_counter() - t0
        avg_loss = loss_sum / max(len(train_loader), 1)
        map_str = ""
        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            ev_model = ema.ema if ema is not None else model
            ev_model.eval()
            coco_evaluator.reset()
            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.to(device, non_blocking=pin)
                    out = ev_model(images, use_cdn=False)
                    probs = out["pred_logits"].sigmoid()
                    scores, labels = probs.max(dim=-1)
                    preds = [{"boxes": out["pred_boxes"][i], "scores": scores[i], "labels": labels[i]} for i in range(images.shape[0])]
                    coco_evaluator.update(preds, targets)
            res = coco_evaluator.summarize()
            cur_map = float(res.get("mAP", res.get("mAP50", 0.0)))
            map_str = f" | mAP={cur_map:.4f}"
            if cur_map >= best_map:
                best_map = cur_map
                torch.save({"epoch": epoch, "config": cfg.to_dict(), "model_state_dict": ev_model.state_dict(), "mAP": cur_map}, save_dir / "best_detector.pt")
        print(f"Epoch {epoch:03d}/{args.epochs:03d} ({format_duration(dt)}) | loss={avg_loss:.4f}{map_str}", flush=True)


if __name__ == "__main__":
    main()
