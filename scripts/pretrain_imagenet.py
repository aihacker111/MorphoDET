#!/usr/bin/env python3
"""Pretrain MorphoClassifier (MorphoNet v2 Bio-DNA) on ImageNet-1K.

Features:
- Accepts ``--tier micro|pico|nano`` (0.5M / 1.0M / 2.0M) OR ``--genome-json`` from evolution
- GPU-native Mixup + CutMix + Label Smoothing + Cosine LR + Warmup + Model EMA + Grad Accum
- Optional TinyViT-style **Fast Offline Top-K Logit Distillation** (``--offline-logits-dir``)
  for +3% to +5% Top-1 with 0% extra GPU compute
- Live Top-1 / Top-5 evaluation + ETA progress bar
- Saves ``best_imagenet.pt`` with ``backbone_state_dict`` ready for direct 1:1 transfer
  into ``scripts/train.py --pretrained-backbone ...`` on COCO2017!
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.data.imagenet import (
    ImageFolderDataset,
    SyntheticImageNetDataset,
    mixup_cutmix_batch,
    offline_topk_kl_loss,
    soft_target_cross_entropy,
)
from morphodet.genome import MorphoGenome
from morphodet.losses.jepa import MorphoJEPARegenerator
from morphodet.models.classifier import MorphoClassifier
from morphodet.models.detector import MorphoDet
from morphodet.models.growth import grow_from_checkpoint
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


def render_progress_bar(current: int, total: int, width: int = 20) -> str:
    ratio = min(1.0, max(0.0, current / max(total, 1)))
    filled = int(round(ratio * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {current:02d}/{total:02d}"


def build_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.005):
    def _lr_scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_scale


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain MorphoClassifier (Bio-DNA v2) on ImageNet-1K.")
    parser.add_argument("--dataset", type=str, choices=["imagenet", "synthetic"], default="imagenet")
    parser.add_argument("--imagenet-root", type=str, default="", help="Path containing train/ and val/")
    parser.add_argument("--subset-classes", type=int, default=0, help="Optional class subset (0 = all 1000)")
    parser.add_argument("--tier", type=str, choices=["micro", "pico", "nano"], default="pico")
    parser.add_argument("--genome-json", type=str, default="", help="Optional evolved genome JSON file")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--neck-dim", type=int, default=768, help="ImageNet-only pre-FC neck dim (discarded on COCO)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--cutmix", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--drop-rate", type=float, default=0.15)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--offline-logits-dir", type=str, default="", help="Optional TinyViT offline Top-K logits dir")
    parser.add_argument("--distill-alpha", type=float, default=0.5, help="Blend weight for offline Top-K KL loss")
    parser.add_argument("--distill-temp", type=float, default=2.0)
    # World Model Pillar #2 (Mitosis Growth) & Pillar #3 (Morpho-JEPA Regeneration)
    parser.add_argument(
        "--grow-from",
        type=str,
        default="",
        help="Optional smaller checkpoint (.pt) for Weight-Preserving Mitosis Growth (e.g. Micro -> Pico -> Nano)",
    )
    parser.add_argument(
        "--jepa-weight",
        type=float,
        default=0.0,
        help="Morpho-JEPA Latent Visual World Model weight (0 = OFF; 0.15-0.25 recommended, 0 inference cost)",
    )
    parser.add_argument("--jepa-mask-ratio", type=float, default=0.40, help="Fraction of 2x2 macro-tiles masked for JEPA regeneration")
    parser.add_argument("--jepa-subsample", type=float, default=0.50, help="Fraction of batch used for JEPA pass (0.5 keeps overhead ~10%%)")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="outputs/imagenet_pretrain")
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

    if args.dataset == "synthetic":
        num_classes = 10
        train_ds = SyntheticImageNetDataset(num_samples=256, img_size=args.img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticImageNetDataset(num_samples=64, img_size=args.img_size, num_classes=num_classes, seed=777)
    else:
        if not args.imagenet_root:
            raise ValueError("--imagenet-root is required when --dataset imagenet")
        root = Path(args.imagenet_root)
        train_ds = ImageFolderDataset(
            root / "train",
            img_size=args.img_size,
            is_train=True,
            subset_classes=args.subset_classes,
            offline_logits_dir=args.offline_logits_dir or None,
        )
        val_ds = ImageFolderDataset(
            root / "val",
            img_size=args.img_size,
            is_train=False,
            subset_classes=args.subset_classes,
        )
        num_classes = train_ds.num_classes

    nw = args.num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    loader_kw = {"persistent_workers": True, "prefetch_factor": 4} if nw > 0 else {}
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=True, **loader_kw
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, **loader_kw
    )

    if args.genome_json:
        genome = MorphoGenome.from_json(Path(args.genome_json).read_text(encoding="utf-8"))
    else:
        genome = MorphoGenome.preset(args.tier)

    model = MorphoClassifier(
        genome=genome,
        num_classes=num_classes,
        neck_dim=args.neck_dim,
        drop_rate=args.drop_rate,
    ).to(device)

    if args.grow_from:
        exact_n, grown_n, fresh_n, parent_g = grow_from_checkpoint(args.grow_from, model, map_location=device)
        p_info = f" from ({parent_g.summary()})" if parent_g is not None else ""
        print(
            f"Online Mitosis Growth: EXPANDED {args.grow_from}{p_info} -> "
            f"{exact_n} exact, {grown_n} grown, {fresh_n} fresh tensors",
            flush=True,
        )

    jepa_head: MorphoJEPARegenerator | None = None
    if args.jepa_weight > 0.0:
        jepa_head = MorphoJEPARegenerator(
            channels=genome.channels,
            mask_ratio=args.jepa_mask_ratio,
            subsample_ratio=args.jepa_subsample,
        ).to(device)

    bb_params = model.backbone_parameter_count()
    det_params, _ = count_parameters(MorphoDet(genome=genome, num_classes=80))
    total_clf_params, _ = count_parameters(model)
    has_offline_kd = isinstance(train_ds, ImageFolderDataset) and train_ds.has_offline_logits

    bs_str = f"{args.batch_size}x{grad_accum}={eff_bs}" if grad_accum > 1 else f"{args.batch_size}"
    print(
        f"Pretraining MorphoClassifier v2 (id={genome.genome_id()}) | backbone={bb_params:,d} "
        f"| det_equiv={det_params:,d} | clf_total={total_clf_params:,d} | img={args.img_size} | bs={bs_str} "
        f"| classes={num_classes} | offline_KD={'ON' if has_offline_kd else 'OFF'} "
        f"| JEPA={'ON:' + str(args.jepa_weight) if jepa_head is not None else 'OFF'} "
        f"| AMP={'ON:' + args.amp_dtype if use_amp else 'OFF'} | {genome.summary()}",
        flush=True,
    )

    # Separate weight decay: no decay on norms / biases / 1D params
    all_named = list(model.named_parameters()) + (
        [(f"jepa.{n}", p) for n, p in jepa_head.named_parameters()] if jepa_head is not None else []
    )
    decay_params = [p for _, p in all_named if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for _, p in all_named if p.requires_grad and p.ndim < 2]
    all_opt_params = decay_params + no_decay_params
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )

    num_batches = max(len(train_loader), 1)
    opt_steps_per_epoch = max(1, math.ceil(num_batches / grad_accum))
    total_steps = args.epochs * opt_steps_per_epoch
    warmup_steps = min(args.warmup_epochs * opt_steps_per_epoch, max(0, total_steps // 4))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(warmup_steps, total_steps, min_lr_ratio=0.005)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    ema = (
        ModelEMA(model, decay=args.ema_decay, tau=max(50.0, opt_steps_per_epoch * 3.0))
        if not args.no_ema
        else None
    )

    start_epoch = 1
    best_top1 = -1.0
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
        best_top1 = float(ckpt.get("val_top1", -1.0))
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_top1={best_top1*100:.2f}%)", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    is_tty = sys.stdout.isatty()
    t_train_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        if jepa_head is not None:
            jepa_head.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_jepa_t = torch.zeros((), device=device, dtype=torch.float32)
        log_interval = 20 if num_batches >= 100 else 1

        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            images = batch[0].to(device, non_blocking=pin)
            targets = batch[1].to(device, non_blocking=pin)
            t_idx = batch[2].to(device, non_blocking=pin) if len(batch) == 4 else None
            t_val = batch[3].to(device, non_blocking=pin) if len(batch) == 4 else None

            # Disable mixup/cutmix when offline single-image logits are used to keep logits aligned,
            # OR apply mixup/cutmix normally when training without offline logits
            if t_idx is not None:
                images_in = images
                used_mix = False
                off_val = args.label_smoothing / max(num_classes, 1)
                soft_targets = torch.full((images.shape[0], num_classes), off_val, device=device, dtype=torch.float32)
                soft_targets.scatter_(1, targets.unsqueeze(1), 1.0 - args.label_smoothing + off_val)
            else:
                images_in, soft_targets, used_mix = mixup_cutmix_batch(
                    images,
                    targets,
                    num_classes=num_classes,
                    mixup_alpha=args.mixup,
                    cutmix_alpha=args.cutmix,
                    label_smoothing=args.label_smoothing,
                )

            window_start = ((step - 1) // grad_accum) * grad_accum
            window_size = min(grad_accum, num_batches - window_start)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images_in)
                loss_ce = soft_target_cross_entropy(logits, soft_targets)
                if t_idx is not None and t_val is not None and not used_mix:
                    loss_kd = offline_topk_kl_loss(logits, t_idx, t_val, temperature=args.distill_temp)
                    loss = (1.0 - args.distill_alpha) * loss_ce + args.distill_alpha * loss_kd
                else:
                    loss = loss_ce

                if jepa_head is not None:
                    jepa_out = jepa_head(
                        images, student_model=model, target_model=(ema.ema if ema is not None else model)
                    )
                    loss = loss + args.jepa_weight * jepa_out["loss_jepa"]
                    running_jepa_t = running_jepa_t + jepa_out["loss_jepa"].detach().float()

                loss_to_backward = loss / float(window_size)

            scaler.scale(loss_to_backward).backward()
            if (step % grad_accum == 0) or (step == num_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_opt_params, max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)

            running_loss_t = running_loss_t + loss.detach().float()

            if is_tty and (step == 1 or step % log_interval == 0 or step == num_batches):
                elapsed = time.perf_counter() - t0
                rate = step / max(elapsed, 1e-6)
                eta = (num_batches - step) / max(rate, 1e-6)
                bar = render_progress_bar(step, num_batches, width=20)
                cur_lr = optimizer.param_groups[0]["lr"]
                avg_loss = float(running_loss_t.item()) / step
                jepa_str = f" jepa={float(running_jepa_t.item()) / step:.3f}" if jepa_head is not None else ""
                print(
                    f"\rEpoch {epoch:03d}/{args.epochs:03d} {bar} {rate:.1f}it/s "
                    f"eta={format_duration(eta)} lr={cur_lr:.2e} loss={avg_loss:.4f}{jepa_str}\033[K",
                    end="",
                    flush=True,
                )

        train_loss = float(running_loss_t.item()) / num_batches

        # Validation Top-1 & Top-5
        eval_model = ema.ema if ema is not None else model
        eval_model.eval()
        top1_correct = 0
        top5_correct = 0
        total_val = 0
        val_loss_sum = 0.0
        k5 = min(5, num_classes)

        with torch.no_grad():
            for batch in val_loader:
                images = batch[0].to(device, non_blocking=pin)
                targets = batch[1].to(device, non_blocking=pin)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = eval_model(images)
                    vloss = F.cross_entropy(logits.float(), targets)
                val_loss_sum += float(vloss.item()) * images.shape[0]
                _, topk_pred = logits.topk(k5, dim=1, largest=True, sorted=True)
                correct_k = topk_pred.eq(targets.unsqueeze(1))
                top1_correct += int(correct_k[:, 0].sum().item())
                top5_correct += int(correct_k.any(dim=1).sum().item())
                total_val += int(targets.numel())

        val_top1 = top1_correct / max(total_val, 1)
        val_top5 = top5_correct / max(total_val, 1)
        val_loss = val_loss_sum / max(total_val, 1)

        dt = time.perf_counter() - t0
        done_ep = max(1, epoch - start_epoch + 1)
        rem_eta = ((time.perf_counter() - t_train_start) / done_ep) * max(0, args.epochs - epoch)
        prefix = "\r" if is_tty else ""
        eol = "\033[K" if is_tty else ""
        print(
            f"{prefix}Epoch {epoch:03d}/{args.epochs:03d} ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
            f"loss={train_loss:.4f} | val_loss={val_loss:.4f} | Top1={val_top1*100:.2f}% | Top5={val_top5*100:.2f}%{eol}",
            flush=True,
        )

        # Save resumable last checkpoint + transferable backbone_state_dict
        last_ckpt = {
            "epoch": epoch,
            "genome": genome.to_dict(),
            "num_classes": num_classes,
            "val_top1": val_top1,
            "val_top5": val_top5,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": eval_model.state_dict(),
            "backbone_state_dict": eval_model.backbone_state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        torch.save(last_ckpt, save_dir / "last_imagenet.pt")

        if val_top1 >= best_top1:
            best_top1 = val_top1
            best_ckpt = {
                "epoch": epoch,
                "genome": genome.to_dict(),
                "num_classes": num_classes,
                "val_top1": val_top1,
                "val_top5": val_top5,
                "model_state_dict": eval_model.state_dict(),
                "backbone_state_dict": eval_model.backbone_state_dict(),
            }
            torch.save(best_ckpt, save_dir / "best_imagenet.pt")

    print(
        f"\nImageNet pretraining complete! Best Val Top-1 = {best_top1*100:.2f}% | "
        f"Transferable checkpoint: {save_dir / 'best_imagenet.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
