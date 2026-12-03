#!/usr/bin/env python3
"""Train MorphoDet v1.0 on COCO2017, custom COCO datasets, or Synthetic PoC.

Features:
- Full DEIM 3-stage augmentation schedule (Warmup -> Dense Mosaic/MixUp/ZoomOut/IoUCrop -> Clean Finetune)
- Linear LR warmup + Cosine Annealing
- Automatic Mixed Precision (AMP fp16/bf16) on CUDA
- Contrastive Denoising (CDN), Dense O2M Aux Head, D-FINE GO-LSD, DEQ Equilibrium, Model EMA
- Resume from checkpoint + periodic last/best checkpoint saving
- Optional official pycocotools COCO mAP@[0.5:0.95] evaluation with built-in fallback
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
from morphodet.genome import MorphoGenome
from morphodet.losses import (
    DenseO2MAuxHead,
    FrozenTeacherDistiller,
    MorphoDetCriterion,
    MorphoJEPARegenerator,
    build_teacher,
)
from morphodet.losses.box_ops import box_cxcywh_to_xyxy, box_iou
from morphodet.models.detector import MorphoDet
from morphodet.models.growth import grow_from_checkpoint
from morphodet.utils.coco_eval import COCOEvaluator
from morphodet.utils.config import load_config
from morphodet.utils.ema import ModelEMA
from morphodet.utils.metrics import count_parameters
from morphodet.utils.visualization import save_morphology_debug_plot


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def render_progress_bar(current: int, total: int, width: int = 22) -> str:
    ratio = min(1.0, max(0.0, current / max(total, 1)))
    filled = int(round(ratio * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {current:02d}/{total:02d}"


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
    parser = argparse.ArgumentParser(description="Train a MorphoDet v1.0 organism.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "morphodet_tiny.yaml"))
    parser.add_argument("--tier", type=str, default="", choices=["", "micro", "pico", "nano"], help="Optional Bio-DNA v2 preset tier")
    parser.add_argument("--genome-json", type=str, default="", help="Optional evolved genome JSON file")
    parser.add_argument(
        "--pretrained-backbone",
        type=str,
        default="",
        help="Optional ImageNet-1K pretrained checkpoint (.pt) from scripts/pretrain_imagenet.py",
    )
    parser.add_argument(
        "--grow-from",
        type=str,
        default="",
        help="Optional smaller MorphoDet checkpoint (.pt) for Weight-Preserving Mitosis Growth",
    )
    parser.add_argument(
        "--backbone-lr-mult",
        type=float,
        default=-1.0,
        help="LR multiplier for pretrained backbone (-1 = auto: 0.2 with --pretrained-backbone, 1.0 otherwise)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["coco2017", "coco", "synthetic"],
        default="synthetic",
        help="Dataset mode: coco2017 (auto-paths) | coco (explicit paths) | synthetic (PoC)",
    )
    parser.add_argument(
        "--coco-root",
        type=str,
        default=str(ROOT / "data" / "coco2017"),
        help="Root folder for --dataset coco2017",
    )
    parser.add_argument("--train-images", type=str, default="", help="COCO train images directory")
    parser.add_argument("--train-ann", type=str, default="", help="COCO train annotation JSON")
    parser.add_argument("--val-images", type=str, default="", help="COCO val images directory")
    parser.add_argument("--val-ann", type=str, default="", help="COCO val annotation JSON")

    # Training hyperparameters (<= 0 falls back to YAML config)
    parser.add_argument("--epochs", type=int, default=0, help="Total training epochs (0 = use config)")
    parser.add_argument("--batch-size", type=int, default=0, help="Micro-batch size per GPU step (0 = use config)")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=0,
        help="Gradient accumulation steps (0 = use config or 1; effective batch = batch_size * grad_accum)",
    )
    parser.add_argument("--lr", type=float, default=0.0, help="Peak learning rate (0 = use config)")
    parser.add_argument("--img-size", type=int, default=0, help="Input resolution divisible by 32 (0 = use config)")
    parser.add_argument("--warmup-epochs", type=int, default=-1, help="Warmup epochs (-1 = use config)")
    parser.add_argument(
        "--close-mosaic-epochs",
        type=int,
        default=-1,
        help="Disable heavy augmentations in final N epochs (-1 = use config)",
    )
    parser.add_argument(
        "--aug-preset",
        type=str,
        default="",
        choices=["", "strong", "medium", "light", "none"],
        help="Augmentation preset override (empty = use config)",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--amp", action="store_true", help="Enable Automatic Mixed Precision on CUDA")
    parser.add_argument("--amp-dtype", type=str, choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--resume", type=str, default="", help="Resume training from checkpoint .pt")

    # MorphoDet v1.0 training-only boosters
    parser.add_argument("--no-cdn", action="store_true", help="Disable Contrastive Denoising training")
    parser.add_argument("--dn-groups", type=int, default=2, help="Number of CDN positive+negative groups")
    parser.add_argument("--no-o2m", action="store_true", help="Disable training-only Dense O2M Aux Head")
    parser.add_argument("--o2m-weight", type=float, default=0.0, help="Dense O2M loss weight (0 = use config)")
    parser.add_argument("--no-ema", action="store_true", help="Disable Model EMA")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Target EMA decay (0 = use config)")
    parser.add_argument(
        "--jepa-weight",
        type=float,
        default=0.0,
        help="Morpho-JEPA Latent Visual World Model weight during COCO training (0 = OFF; 0.1-0.2 recommended)",
    )
    parser.add_argument("--jepa-mask-ratio", type=float, default=0.40)
    parser.add_argument("--jepa-subsample", type=float, default=0.50)
    parser.add_argument(
        "--teacher",
        type=str,
        default="",
        help=(
            "Pretrained frozen teacher for distillation: "
            "dinov3_vits16 | dinov3_vitb16 | dinov3_convnext_small | dinov2_vits14 | "
            "hf:facebook/dinov3-vits16-pretrain-lvd1689m | timm:vit_small_patch16_dinov3.lvd1689m | synthetic"
        ),
    )
    parser.add_argument("--teacher-weights", type=str, default="", help="Optional local checkpoint path for DINOv3")
    parser.add_argument("--teacher-repo", type=str, default="", help="Optional local cloned DINOv3/DINOv2 hub repo")
    parser.add_argument("--distill", action="store_true", help="Shorthand to enable synthetic teacher when --teacher is empty")
    parser.add_argument("--eval-interval", type=int, default=1, help="Run validation every N epochs")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default=str(ROOT / "outputs" / "train"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    lw = train_cfg.get("loss_weights", {})

    epochs = args.epochs if args.epochs > 0 else int(train_cfg.get("epochs", 120))
    batch_size = args.batch_size if args.batch_size > 0 else int(train_cfg.get("batch_size", 16))
    grad_accum = max(1, args.grad_accum if args.grad_accum > 0 else int(train_cfg.get("grad_accum", 1)))
    eff_batch_size = batch_size * grad_accum
    lr = args.lr if args.lr > 0.0 else float(train_cfg.get("lr", 2e-3))
    min_lr = float(train_cfg.get("min_lr", lr * 0.01))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    img_size = args.img_size if args.img_size > 0 else int(model_cfg.get("img_size", 640))
    warmup_epochs = args.warmup_epochs if args.warmup_epochs >= 0 else int(train_cfg.get("warmup_epochs", 4))
    close_mosaic_epochs = (
        args.close_mosaic_epochs
        if args.close_mosaic_epochs >= 0
        else int(train_cfg.get("close_mosaic_epochs", 12))
    )
    aug_preset = args.aug_preset if args.aug_preset else str(train_cfg.get("aug_preset", "strong"))
    o2m_weight = args.o2m_weight if args.o2m_weight > 0.0 else float(lw.get("o2m", 1.0))
    ema_decay = args.ema_decay if args.ema_decay > 0.0 else float(train_cfg.get("ema_decay", 0.998))

    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    use_cdn = not args.no_cdn
    use_o2m = not args.no_o2m
    use_ema = not args.no_ema
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    # Dataset construction
    val_ann_path: Optional[str] = None
    idx_to_cat_id = None
    if args.dataset == "synthetic":
        num_classes = 5
        train_ds = SyntheticDetectionDataset(num_samples=128, img_size=img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticDetectionDataset(num_samples=32, img_size=img_size, num_classes=num_classes, seed=777)
    else:
        if args.dataset == "coco2017":
            coco_root = Path(args.coco_root)
            train_images = str(coco_root / "train2017")
            train_ann = str(coco_root / "annotations" / "instances_train2017.json")
            val_images = str(coco_root / "val2017")
            val_ann = str(coco_root / "annotations" / "instances_val2017.json")
        else:
            train_images, train_ann = args.train_images, args.train_ann
            val_images, val_ann = args.val_images, args.val_ann
            if not (train_images and train_ann and val_images and val_ann):
                raise ValueError("--train-images, --train-ann, --val-images, and --val-ann are required for coco")

        train_ds = COCOFormatDataset(
            train_images,
            train_ann,
            img_size=img_size,
            augment=(aug_preset != "none"),
            aug_preset=aug_preset,
        )
        val_ds = COCOFormatDataset(val_images, val_ann, img_size=img_size, augment=False)
        num_classes = train_ds.num_classes
        val_ann_path = val_ann
        idx_to_cat_id = val_ds.idx_to_cat_id

    coco_evaluator = COCOEvaluator(
        annotation_json=val_ann_path,
        idx_to_cat_id=idx_to_cat_id,
        default_img_size=img_size,
    )

    num_workers = args.num_workers if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"
    # Note: train_loader keeps persistent_workers=False so DEIM 3-stage aug switching
    # (warmup -> dense -> finetune) propagates cleanly to worker processes every epoch.
    train_extra = {"prefetch_factor": 4} if num_workers > 0 else {}
    val_extra = {"persistent_workers": True, "prefetch_factor": 4} if num_workers > 0 else {}
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
        drop_last=(len(train_ds) > batch_size),
        **train_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
        **val_extra,
    )

    # Resolve MorphoGenome: explicit --genome-json > --tier > --pretrained-backbone genome > YAML config
    pretrained_ckpt_meta = None
    if args.pretrained_backbone:
        pretrained_ckpt_meta = torch.load(args.pretrained_backbone, map_location="cpu", weights_only=False)

    if args.genome_json:
        genome = MorphoGenome.from_json(Path(args.genome_json).read_text(encoding="utf-8"))
    elif args.tier:
        genome = MorphoGenome.preset(args.tier)
    elif pretrained_ckpt_meta is not None and "genome" in pretrained_ckpt_meta:
        genome = MorphoGenome.from_dict(pretrained_ckpt_meta["genome"])
    else:
        genome = MorphoGenome.from_dict(model_cfg.get("genome", {}))

    model = MorphoDet(genome=genome, num_classes=num_classes).to(device)
    if args.grow_from:
        exact_n, grown_n, fresh_n, parent_g = grow_from_checkpoint(args.grow_from, model, map_location=device)
        print(
            f"Online Mitosis Growth: EXPANDED {args.grow_from} -> {exact_n} exact, {grown_n} grown, {fresh_n} fresh tensors",
            flush=True,
        )
    elif args.pretrained_backbone:
        loaded_keys, skipped_keys = model.load_pretrained_backbone(args.pretrained_backbone, map_location=device)
        in_top1 = pretrained_ckpt_meta.get("val_top1", -1.0) if isinstance(pretrained_ckpt_meta, dict) else -1.0
        top1_str = f", ImageNet Top1={in_top1*100:.2f}%" if in_top1 >= 0.0 else ""
        print(
            f"Pretrained Bio-DNA Backbone: LOADED {args.pretrained_backbone} "
            f"({len(loaded_keys)} tensors loaded, {len(skipped_keys)} skipped{top1_str})",
            flush=True,
        )

    jepa_head: Optional[MorphoJEPARegenerator] = None
    if args.jepa_weight > 0.0:
        jepa_head = MorphoJEPARegenerator(
            channels=genome.channels,
            mask_ratio=args.jepa_mask_ratio,
            subsample_ratio=args.jepa_subsample,
        ).to(device)

    total_params, _ = count_parameters(model)
    bs_str = f"{batch_size}x{grad_accum}={eff_batch_size}" if grad_accum > 1 else f"{batch_size}"
    print(
        f"Training MorphoDet v2 (id={genome.genome_id()}) | params={total_params:,d} "
        f"| img={img_size} | bs={bs_str} | classes={num_classes} | aug={aug_preset} (warmup={warmup_epochs}, close={close_mosaic_epochs}) "
        f"| CDN={'ON' if use_cdn else 'OFF'} | O2M={'ON' if use_o2m else 'OFF'} | JEPA={'ON:' + str(args.jepa_weight) if jepa_head is not None else 'OFF'} "
        f"| EMA={'ON' if use_ema else 'OFF'} | AMP={'ON:' + args.amp_dtype if use_amp else 'OFF'} | device={device} | {genome.summary()}",
        flush=True,
    )

    criterion = MorphoDetCriterion(
        num_classes=num_classes,
        weight_cls=float(lw.get("cls", 2.0)),
        weight_l1=float(lw.get("l1", 5.0)),
        weight_giou=float(lw.get("giou", 2.0)),
        weight_vitality=float(lw.get("vitality", 2.0)),
        weight_aux=float(lw.get("aux", 0.5)),
        weight_dn=float(lw.get("dn", 1.0)),
        weight_lsd=float(lw.get("lsd", 0.25)),
        weight_eq=float(lw.get("eq", 0.05)),
    )

    bb_params, head_params = model.backbone_and_head_parameters()
    extra_head_params: list[torch.nn.Parameter] = []

    o2m_head: Optional[DenseO2MAuxHead] = None
    if use_o2m:
        o2m_head = DenseO2MAuxHead(in_channels=genome.channels, num_classes=num_classes).to(device)
        extra_head_params += list(o2m_head.parameters())

    if jepa_head is not None:
        extra_head_params += list(jepa_head.parameters())

    distiller: Optional[FrozenTeacherDistiller] = None
    teacher_spec = args.teacher.strip() or ("synthetic" if args.distill else "")
    if teacher_spec:
        teacher = build_teacher(
            teacher_spec,
            weights=args.teacher_weights or None,
            repo_dir=args.teacher_repo or None,
        ).to(device)
        distiller = FrozenTeacherDistiller(
            teacher=teacher,
            student_channels=genome.channels,
            weight_feature=float(lw.get("distill_feature", 1.0)),
            weight_vitality=float(lw.get("distill_vitality", 0.5)),
        ).to(device)
        extra_head_params += [p for p in distiller.parameters() if p.requires_grad]
        print(
            f"Frozen Teacher Distillation: ENABLED ({teacher_spec}, teacher_dim={teacher.out_channels})",
            flush=True,
        )

    bb_lr_mult = args.backbone_lr_mult if args.backbone_lr_mult > 0.0 else (0.2 if args.pretrained_backbone else 1.0)
    params_to_opt = bb_params + head_params + extra_head_params
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params + extra_head_params, "lr": lr, "weight_decay": weight_decay},
            {"params": bb_params, "lr": lr * bb_lr_mult, "weight_decay": weight_decay},
        ]
    )
    num_batches = max(len(train_loader), 1)
    opt_steps_per_epoch = max(1, math.ceil(num_batches / grad_accum))
    total_steps = epochs * opt_steps_per_epoch
    warmup_steps = min(warmup_epochs * opt_steps_per_epoch, max(0, total_steps // 4))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(warmup_steps, total_steps, min_lr_ratio=min_lr / max(lr, 1e-8)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    ema = ModelEMA(model, decay=ema_decay, tau=max(50.0, opt_steps_per_epoch * 4.0)) if use_ema else None

    start_epoch = 1
    best_map = -1.0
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
        best_map = float(ckpt.get("val_map50", -1.0))
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_map={best_map:.4f})", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    is_tty = sys.stdout.isatty()
    need_traj = (o2m_head is not None) or (distiller is not None)
    t_train_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        # DEIM 3-Stage Augmentation Schedule: Warmup -> Dense O2O -> Clean Fine-Tune
        if isinstance(train_ds, COCOFormatDataset) and aug_preset != "none":
            if warmup_epochs > 0 and epoch <= warmup_epochs and epochs > warmup_epochs + 2:
                stage = "warmup"
            elif close_mosaic_epochs > 0 and epoch > epochs - close_mosaic_epochs:
                stage = "finetune"
            else:
                stage = "dense"
            train_ds.set_aug_stage(stage)
        else:
            stage = "none"

        t0 = time.perf_counter()
        model.train()
        if o2m_head is not None:
            o2m_head.train()
        if jepa_head is not None:
            jepa_head.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_vit_t = torch.zeros((), device=device, dtype=torch.float32)
        running_o2m_t = torch.zeros((), device=device, dtype=torch.float32)
        running_jepa_t = torch.zeros((), device=device, dtype=torch.float32)
        log_interval = 10 if num_batches >= 50 else 1

        optimizer.zero_grad(set_to_none=True)
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=pin_memory)
            targets = [{k: v.to(device, non_blocking=pin_memory) for k, v in t.items()} for t in targets]

            # Exact micro-batch count in current accumulation window (handles partial final window)
            window_start = ((step - 1) // grad_accum) * grad_accum
            window_size = min(grad_accum, num_batches - window_start)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(
                    images,
                    return_trajectory=need_traj,
                    targets=targets if use_cdn else None,
                    use_cdn=use_cdn,
                    num_dn_groups=args.dn_groups,
                )
                losses = criterion(outputs, targets)
                loss = losses["loss_total"]

                if o2m_head is not None:
                    o2m_losses = o2m_head(outputs["foveated_features"], targets)
                    loss = loss + o2m_weight * o2m_losses["loss_o2m"]
                    running_o2m_t = running_o2m_t + o2m_losses["loss_o2m"].detach().float()

                if distiller is not None:
                    loss = loss + distiller(images, outputs)["loss_distill"]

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
                torch.nn.utils.clip_grad_norm_(params_to_opt, max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)

            running_loss_t = running_loss_t + loss.detach().float()
            running_vit_t = running_vit_t + losses["loss_vitality"].detach().float()

            if is_tty and (step == 1 or step % log_interval == 0 or step == num_batches):
                elapsed = time.perf_counter() - t0
                steps_per_sec = step / max(elapsed, 1e-6)
                eta_sec = (num_batches - step) / max(steps_per_sec, 1e-6)
                bar = render_progress_bar(step, num_batches, width=20)
                cur_lr = optimizer.param_groups[0]["lr"]
                avg_loss = float(running_loss_t.item()) / step
                avg_vit = float(running_vit_t.item()) / step
                avg_o2m = float(running_o2m_t.item()) / step
                jepa_str = f" jepa={float(running_jepa_t.item()) / step:.3f}" if jepa_head is not None else ""
                print(
                    f"\rEpoch {epoch:03d}/{epochs:03d} [{stage:8s}] {bar} "
                    f"{steps_per_sec:.1f}it/s eta={format_duration(eta_sec)} "
                    f"lr={cur_lr:.2e} loss={avg_loss:.3f} vit={avg_vit:.3f} o2m={avg_o2m:.3f}{jepa_str}\033[K",
                    end="",
                    flush=True,
                )

        train_loss = float(running_loss_t.item()) / num_batches
        train_vit = float(running_vit_t.item()) / num_batches
        train_o2m = float(running_o2m_t.item()) / num_batches

        # Periodic validation with full 12-metric COCO Evaluator
        should_eval = (epoch % max(1, args.eval_interval) == 0) or (epoch == epochs)
        eval_model = ema.ema if ema is not None else model
        coco_stats = {}
        coco_table = ""
        ap_5095 = -1.0
        map50 = -1.0
        recall50 = 0.0
        val_loss = 0.0

        if should_eval:
            eval_model.eval()
            coco_evaluator.reset()
            val_loss_sum = 0.0
            matched_50 = 0
            total_gt = 0
            t_val = time.perf_counter()
            num_val_batches = max(len(val_loader), 1)
            with torch.no_grad():
                for vstep, (images, targets) in enumerate(val_loader, start=1):
                    images = images.to(device, non_blocking=pin_memory)
                    targets_dev = [{k: v.to(device, non_blocking=pin_memory) for k, v in t.items()} for t in targets]
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        out = eval_model(images, return_trajectory=False)
                        val_loss_sum += float(criterion(out, targets_dev)["loss_total"].item())
                    preds = eval_model.decode_predictions(out, score_threshold=0.001, top_k=100)
                    coco_evaluator.update(preds, targets)

                    for bi, tgt in enumerate(targets_dev):
                        if tgt["boxes"].numel() > 0:
                            ious, _ = box_iou(
                                box_cxcywh_to_xyxy(tgt["boxes"]),
                                box_cxcywh_to_xyxy(out["pred_boxes"][bi]),
                            )
                            matched_50 += int((ious.max(dim=1)[0] >= 0.5).sum().item())
                            total_gt += int(tgt["boxes"].shape[0])

                    if is_tty:
                        v_elapsed = time.perf_counter() - t_val
                        v_rate = vstep / max(v_elapsed, 1e-6)
                        v_eta = (num_val_batches - vstep) / max(v_rate, 1e-6)
                        vbar = render_progress_bar(vstep, num_val_batches, width=20)
                        print(
                            f"\rEpoch {epoch:03d}/{epochs:03d} [val     ] {vbar} "
                            f"{v_rate:.1f}it/s eta={format_duration(v_eta)}\033[K",
                            end="",
                            flush=True,
                        )

            val_loss = val_loss_sum / num_val_batches
            coco_stats, coco_table = coco_evaluator.summarize()
            ap_5095 = max(0.0, float(coco_stats.get("AP", 0.0)))
            map50 = max(0.0, float(coco_stats.get("AP50", 0.0)))
            recall50 = matched_50 / max(total_gt, 1)

        dt = time.perf_counter() - t0
        done_epochs = max(1, epoch - start_epoch + 1)
        rem_eta = ((time.perf_counter() - t_train_start) / done_epochs) * max(0, epochs - epoch)
        ep_bar = render_progress_bar(epoch, epochs, width=20)
        prefix = "\r" if is_tty else ""
        eol = "\033[K" if is_tty else ""
        if should_eval:
            print(
                f"{prefix}Epoch {epoch:03d}/{epochs:03d} [{stage:8s}] {ep_bar} ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
                f"loss={train_loss:.3f} (vit={train_vit:.3f}, o2m={train_o2m:.3f}) | "
                f"val_loss={val_loss:.3f} | AP={ap_5095:.4f} | AP50={map50:.4f} | R@50={recall50:.3f}{eol}",
                flush=True,
            )
            print(coco_table, flush=True)
        else:
            print(
                f"{prefix}Epoch {epoch:03d}/{epochs:03d} [{stage:8s}] {ep_bar} ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
                f"loss={train_loss:.3f} (vit={train_vit:.3f}, o2m={train_o2m:.3f}){eol}",
                flush=True,
            )

        # Track best checkpoint by primary COCO AP@[0.50:0.95] (fallback to AP50 if AP ties at 0)
        primary_score = ap_5095 if ap_5095 > 0.0 else map50 * 0.01

        # Save last checkpoint (resumable)
        last_ckpt = {
            "epoch": epoch,
            "genome": genome.to_dict(),
            "num_classes": num_classes,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": eval_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_ap": ap_5095,
            "val_map50": max(best_map, primary_score),
            "coco_stats": coco_stats,
        }
        torch.save(last_ckpt, save_dir / "last_morphodet.pt")

        if should_eval and primary_score >= best_map:
            best_map = primary_score
            best_ckpt = {
                "epoch": epoch,
                "genome": genome.to_dict(),
                "num_classes": num_classes,
                "model_state_dict": eval_model.state_dict(),
                "val_ap": ap_5095,
                "val_map50": map50,
                "val_recall50": recall50,
                "coco_stats": coco_stats,
            }
            torch.save(best_ckpt, save_dir / "best_morphodet.pt")

    # Save morphology debug plot on validation sample using best checkpoint
    try:
        best_path = save_dir / "best_morphodet.pt"
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
            eval_model = ema.ema if ema is not None else model
            eval_model.load_state_dict(best_ckpt["model_state_dict"])
            eval_model.eval()
            sample_img, sample_tgt = val_ds[0]
            with torch.no_grad():
                sample_out = eval_model(sample_img.unsqueeze(0).to(device), return_trajectory=False)
            plot_path = save_dir / "morphology_debug.png"
            save_morphology_debug_plot(
                sample_img,
                sample_out,
                save_path=plot_path,
                score_threshold=0.20,
                gt_boxes=sample_tgt["boxes"],
            )
            print(f"Saved morphology visualization to {plot_path}", flush=True)
    except Exception as exc:
        print(f"Skipped visualization: {exc}", flush=True)

    print(
        f"\nTraining complete. Best val mAP@50 = {best_map:.4f}. Saved to {save_dir / 'best_morphodet.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
