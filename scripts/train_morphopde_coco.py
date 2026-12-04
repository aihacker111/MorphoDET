#!/usr/bin/env python3
"""Train MorphoPDEDetector on COCO2017 from ImageNet-1K pretrained MorphoPDENet backbone.

Features:
- Automatically restores the exact self-evolved ``MorphoPDEConfig`` (including per-step variable
  epigenetic ranks ``r_t``, depths ``T``, and AMR ``keep_ratio``) from ``--pretrained-backbone``
- Transfers 100% of MorphoPDE field weights (stem + pde + multigrid + amr) 1-to-1
- Differential LR (``--backbone-lr-mult 0.2``), DEIM 3-stage augmentation schedule, CDN, Dense O2M,
  optional Planarian PDE Regeneration (``--regen-weight 0.15``), Model EMA, AMP bf16/fp16, Grad Accum
- Full official 12-metric COCO Evaluator after every validation epoch + live ETA progress bar
"""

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

from morphodet.data import COCOFormatDataset, SyntheticDetectionDataset, detection_collate_fn
from morphodet.losses import DenseO2MAuxHead, MorphoDetCriterion
from morphodet.losses.box_ops import box_cxcywh_to_xyxy, box_iou
from morphodet.pde import MorphoPDEConfig, MorphoPDEDetector, PDERegenerationHead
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


def render_bar(current: int, total: int, width: int = 20) -> str:
    ratio = min(1.0, max(0.0, current / max(total, 1)))
    filled = int(round(ratio * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {current:02d}/{total:02d}"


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
    parser = argparse.ArgumentParser(description="Train MorphoPDEDetector on COCO2017.")
    parser.add_argument("--tier", type=str, choices=["micro", "pico", "nano"], default="micro")
    parser.add_argument("--config-json", type=str, default="", help="Optional MorphoPDEConfig JSON")
    parser.add_argument("--pretrained-backbone", type=str, default="", help="Pretrained best_morphopde.pt from ImageNet-1K")
    parser.add_argument("--backbone-lr-mult", type=float, default=-1.0, help="LR mult for backbone (-1 = auto 0.2 w/ pretrain)")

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
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--close-mosaic-epochs", type=int, default=12)
    parser.add_argument("--aug-preset", type=str, choices=["strong", "medium", "light", "none"], default="strong")
    parser.add_argument("--dn-groups", type=int, default=2)
    parser.add_argument("--no-cdn", action="store_true")
    parser.add_argument("--no-o2m", action="store_true")
    parser.add_argument("--o2m-weight", type=float, default=1.0)
    parser.add_argument("--regen-weight", type=float, default=0.15, help="Planarian PDE Regeneration weight (0 = OFF)")
    parser.add_argument("--regen-subsample", type=float, default=0.50)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="outputs/morphopde_coco_micro")
    args = parser.parse_args()

    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    grad_accum = max(1, args.grad_accum)
    eff_bs = args.batch_size * grad_accum

    # Dataset
    val_ann_path: Optional[str] = None
    idx_to_cat_id = None
    if args.dataset == "synthetic":
        num_classes = 5
        train_ds = SyntheticDetectionDataset(num_samples=128, img_size=args.img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticDetectionDataset(num_samples=32, img_size=args.img_size, num_classes=num_classes, seed=777)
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
    tr_kw = {"prefetch_factor": 4} if nw > 0 else {}
    va_kw = {"persistent_workers": True, "prefetch_factor": 4} if nw > 0 else {}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=pin, collate_fn=detection_collate_fn, drop_last=(len(train_ds) > args.batch_size), **tr_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, collate_fn=detection_collate_fn, **va_kw)

    # Resolve MorphoPDEConfig
    pre_meta = torch.load(args.pretrained_backbone, map_location="cpu", weights_only=False) if args.pretrained_backbone else None
    if args.config_json:
        cfg = MorphoPDEConfig.from_json(Path(args.config_json).read_text(encoding="utf-8"))
    elif pre_meta is not None and "pde_config" in pre_meta:
        cfg = MorphoPDEConfig.from_dict(pre_meta["pde_config"])
    else:
        cfg = MorphoPDEConfig.preset(args.tier)

    model = MorphoPDEDetector(config=cfg, num_classes=num_classes).to(device)
    if args.pretrained_backbone:
        loaded, skipped = model.load_pretrained_backbone(args.pretrained_backbone, map_location=device)
        in_top1 = pre_meta.get("val_top1", -1.0) if isinstance(pre_meta, dict) else -1.0
        t1_str = f", ImageNet Top1={in_top1*100:.2f}%" if in_top1 >= 0 else ""
        print(f"Pretrained MorphoPDE Field: LOADED {args.pretrained_backbone} ({len(loaded)} loaded, {len(skipped)} skipped{t1_str})", flush=True)

    criterion = MorphoDetCriterion(num_classes=num_classes)
    o2m_head: Optional[DenseO2MAuxHead] = None if args.no_o2m else DenseO2MAuxHead(cfg.channels, num_classes).to(device)
    regen_head: Optional[PDERegenerationHead] = (
        PDERegenerationHead(cfg.channels, subsample_ratio=args.regen_subsample).to(device)
        if args.regen_weight > 0.0
        else None
    )

    bb_params, head_params = model.backbone_and_head_parameters()
    extra_params = (list(o2m_head.parameters()) if o2m_head else []) + (list(regen_head.parameters()) if regen_head else [])
    bb_mult = args.backbone_lr_mult if args.backbone_lr_mult > 0.0 else (0.2 if args.pretrained_backbone else 1.0)
    all_opt_params = bb_params + head_params + extra_params
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params + extra_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": bb_params, "lr": args.lr * bb_mult, "weight_decay": args.weight_decay},
        ]
    )

    num_batches = max(len(train_loader), 1)
    opt_steps = max(1, math.ceil(num_batches / grad_accum))
    total_steps = args.epochs * opt_steps
    warmup_steps = min(args.warmup_epochs * opt_steps, max(0, total_steps // 4))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=build_lr_lambda(warmup_steps, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    ema = ModelEMA(model, decay=args.ema_decay, tau=max(50.0, opt_steps * 4.0)) if not args.no_ema else None

    total_p, _ = count_parameters(model)
    bs_str = f"{args.batch_size}x{grad_accum}={eff_bs}" if grad_accum > 1 else f"{args.batch_size}"
    print(
        f"Training MorphoPDEDetector | params={total_p:,d} | img={args.img_size} | bs={bs_str} "
        f"| Regen={'ON:' + str(args.regen_weight) if regen_head else 'OFF'} | AMP={'ON:' + args.amp_dtype if use_amp else 'OFF'} "
        f"| {cfg.summary()}",
        flush=True,
    )

    start_epoch = 1
    best_ap = -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ema is not None and "ema_state_dict" in ckpt:
            ema.ema.load_state_dict(ckpt["ema_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_ap = float(ckpt.get("val_ap", -1.0))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    is_tty = sys.stdout.isatty()
    t_train_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        if isinstance(train_ds, COCOFormatDataset) and args.aug_preset != "none":
            if args.warmup_epochs > 0 and epoch <= args.warmup_epochs and args.epochs > args.warmup_epochs + 2:
                stage = "warmup"
            elif args.close_mosaic_epochs > 0 and epoch > args.epochs - args.close_mosaic_epochs:
                stage = "finetune"
            else:
                stage = "dense"
            train_ds.set_aug_stage(stage)
        else:
            stage = "none"

        t0 = time.perf_counter()
        model.train()
        if o2m_head:
            o2m_head.train()
        if regen_head:
            regen_head.train()

        run_loss = torch.zeros((), device=device, dtype=torch.float32)
        run_vit = torch.zeros((), device=device, dtype=torch.float32)
        run_o2m = torch.zeros((), device=device, dtype=torch.float32)
        run_reg = torch.zeros((), device=device, dtype=torch.float32)
        log_interval = 10 if num_batches >= 50 else 1

        optimizer.zero_grad(set_to_none=True)
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=pin)
            targets = [{k: v.to(device, non_blocking=pin) for k, v in t.items()} for t in targets]
            win_start = ((step - 1) // grad_accum) * grad_accum
            win_size = min(grad_accum, num_batches - win_start)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(
                    images,
                    return_trajectory=(o2m_head is not None),
                    targets=targets if not args.no_cdn else None,
                    use_cdn=not args.no_cdn,
                    num_dn_groups=args.dn_groups,
                )
                losses = criterion(outputs, targets)
                loss = losses["loss_total"]
                if o2m_head is not None:
                    o2m_l = o2m_head(outputs["foveated_features"], targets)["loss_o2m"]
                    loss = loss + args.o2m_weight * o2m_l
                    run_o2m = run_o2m + o2m_l.detach().float()
                if regen_head is not None:
                    reg_l = regen_head(
                        images,
                        student=model,
                        target=(ema.ema if ema is not None else model),
                        u0_16=outputs.get("u0_16"),
                    )
                    loss = loss + args.regen_weight * reg_l
                    run_reg = run_reg + reg_l.detach().float()
                loss_bw = loss / float(win_size)

            scaler.scale(loss_bw).backward()
            if (step % grad_accum == 0) or (step == num_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_opt_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)

            run_loss = run_loss + loss.detach().float()
            run_vit = run_vit + losses["loss_vitality"].detach().float()

            if is_tty and (step == 1 or step % log_interval == 0 or step == num_batches):
                el = time.perf_counter() - t0
                rate = step / max(el, 1e-6)
                eta = (num_batches - step) / max(rate, 1e-6)
                bar = render_bar(step, num_batches, width=20)
                cur_lr = optimizer.param_groups[0]["lr"]
                reg_s = f" reg={float(run_reg.item()) / step:.3f}" if regen_head else ""
                print(
                    f"\rEpoch {epoch:03d}/{args.epochs:03d} [{stage:8s}] {bar} {rate:.1f}it/s "
                    f"eta={format_duration(eta)} lr={cur_lr:.2e} loss={float(run_loss.item())/step:.3f} "
                    f"vit={float(run_vit.item())/step:.3f} o2m={float(run_o2m.item())/step:.3f}{reg_s}\033[K",
                    end="",
                    flush=True,
                )

        train_loss = float(run_loss.item()) / num_batches
        should_eval = (epoch % max(1, args.eval_interval) == 0) or (epoch == args.epochs)
        eval_model = ema.ema if ema is not None else model
        coco_stats, coco_table, ap, ap50, rec50, val_loss = {}, "", -1.0, -1.0, 0.0, 0.0

        if should_eval:
            eval_model.eval()
            coco_evaluator.reset()
            vloss_sum, m50, tot_gt = 0.0, 0, 0
            n_val = max(len(val_loader), 1)
            t_val = time.perf_counter()
            with torch.no_grad():
                for vstep, (images, targets) in enumerate(val_loader, start=1):
                    images = images.to(device, non_blocking=pin)
                    t_dev = [{k: v.to(device, non_blocking=pin) for k, v in t.items()} for t in targets]
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        out = eval_model(images, return_trajectory=False)
                        vloss_sum += float(criterion(out, t_dev)["loss_total"].item())
                    preds = eval_model.decode_predictions(out, score_threshold=0.001, top_k=100)
                    coco_evaluator.update(preds, targets)
                    for bi, tgt in enumerate(t_dev):
                        if tgt["boxes"].numel() > 0:
                            ious, _ = box_iou(box_cxcywh_to_xyxy(tgt["boxes"]), box_cxcywh_to_xyxy(out["pred_boxes"][bi]))
                            m50 += int((ious.max(dim=1)[0] >= 0.5).sum().item())
                            tot_gt += int(tgt["boxes"].shape[0])
                    if is_tty:
                        vrate = vstep / max(time.perf_counter() - t_val, 1e-6)
                        veta = (n_val - vstep) / max(vrate, 1e-6)
                        print(f"\rEpoch {epoch:03d}/{args.epochs:03d} [val     ] {render_bar(vstep, n_val)} {vrate:.1f}it/s eta={format_duration(veta)}\033[K", end="", flush=True)
            val_loss = vloss_sum / n_val
            coco_stats, coco_table = coco_evaluator.summarize()
            ap = max(0.0, float(coco_stats.get("AP", 0.0)))
            ap50 = max(0.0, float(coco_stats.get("AP50", 0.0)))
            rec50 = m50 / max(tot_gt, 1)

        dt = time.perf_counter() - t0
        done_ep = max(1, epoch - start_epoch + 1)
        rem_eta = ((time.perf_counter() - t_train_start) / done_ep) * max(0, args.epochs - epoch)
        prefix = "\r" if is_tty else ""
        eol = "\033[K" if is_tty else ""
        if should_eval:
            print(
                f"{prefix}Epoch {epoch:03d}/{args.epochs:03d} [{stage:8s}] ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
                f"loss={train_loss:.3f} | val_loss={val_loss:.3f} | AP={ap:.4f} | AP50={ap50:.4f} | R@50={rec50:.3f}{eol}",
                flush=True,
            )
            print(coco_table, flush=True)
        else:
            print(f"{prefix}Epoch {epoch:03d}/{args.epochs:03d} [{stage:8s}] ({format_duration(dt)}, rem={format_duration(rem_eta)}) | loss={train_loss:.3f}{eol}", flush=True)

        torch.save(
            {
                "epoch": epoch,
                "pde_config": cfg.to_dict(),
                "num_classes": num_classes,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": eval_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_ap": ap,
                "coco_stats": coco_stats,
            },
            save_dir / "last_morphopde_det.pt",
        )
        if should_eval and ap >= best_ap:
            best_ap = ap
            torch.save(
                {
                    "epoch": epoch,
                    "pde_config": cfg.to_dict(),
                    "num_classes": num_classes,
                    "model_state_dict": eval_model.state_dict(),
                    "val_ap": ap,
                    "val_ap50": ap50,
                    "coco_stats": coco_stats,
                },
                save_dir / "best_morphopde_det.pt",
            )

    print(f"\nMorphoPDEDetector training complete! Best COCO AP = {best_ap:.4f} | Saved: {save_dir / 'best_morphopde_det.pt'}", flush=True)


if __name__ == "__main__":
    main()
