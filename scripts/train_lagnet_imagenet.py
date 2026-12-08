#!/usr/bin/env python3
"""Train LagNet v7.0 (16-Column Synchronized Sensorimotor Organism) on ImageNet-1K.

Supports all three biological timescales:
  - ``--stage pretrain`` : Stage 1 Developmental Self-Learning (0 Labels!)
                           Masked Active Saccade-JEPA + Sync Consistency + VICReg Homeostasis.
                           Saves ``best_ssl.pt`` & ``last_ssl.pt`` with ``backbone_state_dict``.
  - ``--stage train``    : Stage 2 Maturation (Certainty-Driven Self-Paced CE + Optional Top-K KD).
                           Optionally loads ``--pretrained-ssl <best_ssl.pt>``.
  - ``--baldwin-interval``: Generational Population-Based Baldwin Connectome Evolution (P=16, <2s/gen)
                            evolving discrete non-differentiable wiring (pair_left, pair_right),
                            decay spectrum, Norepinephrine sensitivity, and certainty threshold!

Battle-tested single-GPU bs=512 BF16 throughput:
  - NHWC ``channels_last`` Tensor Core memory layout + Flash SDPA + ``torch.compile``
  - Synchronized ``ModelEMA`` (rational warmup applied identically to weights & BN stats)
  - RepNeXt sqrt-scaled AdamW (lr=2e-3, wd=0.025) with 0.80x LR scaling on weight-shared ``core.*``
  - Full ``metrics.csv``, ``logs.txt``, and 300-DPI plots compatible with ``watch_train.py``
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.data.imagenet import (
    GPUImageNetAugmenter,
    ImageFolderDataset,
    ShardedImageNetDataset,
    SyntheticImageNetDataset,
    mixup_cutmix_batch,
)
from morphodet.lagrangian import (
    BaldwinConnectomeEvolver,
    LagNet,
    LagNetConfig,
    LagNetLoss,
    SelfSupervisedSaccadeLoss,
)
from morphodet.utils.ema import ModelEMA
from morphodet.utils.metrics import estimate_gflops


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
    return "[" + "█" * filled + "░" * (width - filled) + f"] {current}/{total}"


def build_lr_lambda(
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    warmup_lr: float = 1e-6,
    min_lr: float = 1e-5,
    cooldown_steps: int = 0,
):
    """Linear warmup -> cosine decay -> min_lr cooldown."""
    lr_safe = max(base_lr, 1e-12)
    w_ratio = max(0.0, min(1.0, warmup_lr / lr_safe))
    min_ratio = max(0.0, min(1.0, min_lr / lr_safe))
    decay_end = max(warmup_steps + 1, total_steps - max(0, cooldown_steps))

    def _lr_scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            frac = float(step + 1) / float(warmup_steps)
            return w_ratio + (1.0 - w_ratio) * frac
        if step >= decay_end:
            return min_ratio
        progress = float(step - warmup_steps) / float(max(1, decay_end - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return _lr_scale


def build_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    core_lr_scale: float = 0.80,
) -> list[dict[str, Any]]:
    """Apply LR scaling to weight-shared recurrent ``core.*`` parameters & exclude norms/biases/priors from decay."""
    fast_decay, fast_no_decay = [], []
    core_decay, core_no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim <= 1
            or name.endswith(".bias")
            or name.endswith(".b1")
            or name.endswith(".b2")
            or "norm" in name
            or "gamma" in name
            or "raw_" in name
            or "init_" in name
            or "err_gate" in name
            or "sync_mix" in name
        )
        is_core = name.startswith("core.")
        if is_core:
            (core_no_decay if is_no_decay else core_decay).append(p)
        else:
            (fast_no_decay if is_no_decay else fast_decay).append(p)
    core_lr = base_lr * core_lr_scale
    return [
        {"params": fast_decay, "lr": base_lr, "weight_decay": weight_decay},
        {"params": fast_no_decay, "lr": base_lr, "weight_decay": 0.0},
        {"params": core_decay, "lr": core_lr, "weight_decay": weight_decay},
        {"params": core_no_decay, "lr": core_lr, "weight_decay": 0.0},
    ]


class _SSLStepWrapper(nn.Module):
    """Thin torch.compile-friendly wrapper for Stage-1 SSL without mutating ``model`` submodules."""

    def __init__(self, student: LagNet, teacher: LagNet, mask_ratio: float, num_ticks: int) -> None:
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.mask_ratio = float(mask_ratio)
        self.num_ticks = int(num_ticks)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.student.forward_ssl(
            images,
            ema_model=self.teacher,
            mask_ratio=self.mask_ratio,
            num_ticks=self.num_ticks,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LagNet v7.0 (16-Column Synchronized Organism) on ImageNet-1K.")
    parser.add_argument("--stage", type=str, choices=["pretrain", "train"], default="train", help="pretrain (Stage-1 SSL) or train (Stage-2 CE/KD)")
    parser.add_argument("--tier", type=str, choices=["pico", "nano", "small"], default="pico")
    parser.add_argument("--config-json", type=str, default="", help="Optional LagNetConfig JSON")
    parser.add_argument("--num-ticks", type=int, default=0, help="Override biological ticks T (0 = preset)")
    parser.add_argument("--dataset", type=str, choices=["imagenet", "synthetic"], default="imagenet")
    parser.add_argument("--data-dir", type=str, default="data/imagenet")
    parser.add_argument("--shards-dir", type=str, default="", help="Sequential ImageNet .msh shards directory")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=1000)

    # Stage-1 Self-Learning (Active Saccade-JEPA) & Stage-1 -> Stage-2 Transfer
    parser.add_argument("--pretrained-ssl", type=str, default="", help="Load Stage-1 SSL backbone checkpoint before Stage-2")
    parser.add_argument("--mask-ratio", type=float, default=0.55, help="Stage-1 masked coarse patch ratio")
    parser.add_argument("--ssl-sync-weight", type=float, default=0.50, help="Stage-1 global sync consistency weight")
    parser.add_argument("--ssl-reg-weight", type=float, default=0.05, help="Stage-1 VICReg anti-collapse weight")
    parser.add_argument("--ssl-ts-weight", type=float, default=0.05, help="Stage-1 Superior Colliculus weight")

    # Optimization & Schedule (RepNeXt sqrt-scaled AdamW for bs=512: 4e-3 * sqrt(512/2048) = 2e-3)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--cooldown-epochs", type=int, default=15, help="Final clean-aug consolidation epochs (Stage-2)")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--core-lr-scale", type=float, default=0.80, help="Weight-shared core.* LR mult (-1 = 1/sqrt(T))")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--warmup-lr", type=float, default=1e-6)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--lr-cooldown-epochs", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.025)
    parser.add_argument("--drop-rate", type=float, default=-1.0, help="Classifier dropout (-1 = preset)")
    parser.add_argument("--grad-clip", type=float, default=3.0)
    parser.add_argument("--label-smoothing", type=float, default=-1.0, help="Label smoothing (-1 = 0.0 w/ KD else 0.1)")

    # Stage-2 Certainty-Driven Objective, Halting & Population-Based Baldwin Evolution
    parser.add_argument("--ts-weight", type=float, default=0.02, help="Superior Colliculus trans-saccadic expectation weight")
    parser.add_argument("--val-cert-thresh", type=float, default=0.0, help="Certainty early-halt threshold at val (0 = full T)")
    parser.add_argument("--baldwin-interval", type=int, default=15, help="Baldwin Connectome Evolution interval in epochs (0 = off)")
    parser.add_argument("--baldwin-pop", type=int, default=16, help="Baldwin Connectome population size P")
    parser.add_argument("--baldwin-until-epoch", type=int, default=180, help="Stop Baldwin evolution after this epoch")
    parser.add_argument("--baldwin-batch-size", type=int, default=256, help="Max validation images used per Baldwin generation")

    # Augmentation & Offline Top-K KD
    parser.add_argument("--no-channels-last", action="store_true", help="Disable NHWC channels_last layout")
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--mixup-prob", type=float, default=-1.0, help="MixUp/CutMix prob (-1 = 0.0 w/ OfflineKD else 0.5)")
    parser.add_argument("--crop-min-scale", type=float, default=0.25)
    parser.add_argument("--color-jitter", type=float, default=0.0)
    parser.add_argument("--three-aug-prob", type=float, default=0.0)
    parser.add_argument("--random-erase", type=float, default=0.0)
    parser.add_argument("--rand-augment", action="store_true", help="Enable GPU-vectorized RandAugment")
    parser.add_argument("--ra-num-ops", type=int, default=2)
    parser.add_argument("--ra-magnitude", type=float, default=6.0)
    parser.add_argument("--ra-mstd", type=float, default=0.5)
    parser.add_argument("--ra-no-geo", action="store_true", help="Disable geometric Rotate/Shear/Translate inside RandAugment")
    parser.add_argument("--distill-alpha", type=float, default=0.0, help="Offline Top-K KD weight (0 = pure labels)")
    parser.add_argument("--distill-temp", type=float, default=1.0)

    # Systems & Resume
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--plot-interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="outputs/lagnet_v7_pico")
    args = parser.parse_args()

    is_pretrain = args.stage == "pretrain"
    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    grad_accum = max(1, args.grad_accum)
    eff_bs = args.batch_size * grad_accum

    # Dataset loading
    use_shards = bool(args.shards_dir) and args.dataset == "imagenet"
    if args.dataset == "synthetic":
        num_classes = min(args.num_classes, 50)
        train_ds = SyntheticImageNetDataset(num_samples=256, img_size=args.img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticImageNetDataset(num_samples=64, img_size=args.img_size, num_classes=num_classes, seed=99)
    elif use_shards:
        train_ds = ShardedImageNetDataset(
            args.shards_dir,
            split="train",
            img_size=args.img_size,
            is_train=True,
            crop_min_scale=args.crop_min_scale,
            return_uint8=True,
        )
        val_ds = ShardedImageNetDataset(
            args.shards_dir,
            split="val",
            img_size=args.img_size,
            is_train=False,
            return_uint8=True,
        )
        num_classes = train_ds.num_classes
        print(
            f"Loaded sequential shards from {args.shards_dir}: {len(train_ds):,d} train "
            f"({len(train_ds.shards)} shards) + {len(val_ds):,d} val ({len(val_ds.shards)} shards) "
            f"| classes={num_classes} | top_k={train_ds.top_k}",
            flush=True,
        )
    else:
        data_root = Path(args.data_dir)
        train_ds = ImageFolderDataset(
            data_root / "train",
            img_size=args.img_size,
            is_train=True,
            crop_min_scale=args.crop_min_scale,
            color_jitter=0.0,
            random_erase_prob=0.0,
            return_uint8=True,
        )
        val_ds = ImageFolderDataset(data_root / "val", img_size=args.img_size, is_train=False, return_uint8=True)
        num_classes = train_ds.num_classes

    nw = args.num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    loader_kw = {"persistent_workers": True, "prefetch_factor": 4} if nw > 0 else {}
    if use_shards:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=nw, pin_memory=pin, drop_last=True, **loader_kw)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=min(nw, 4), pin_memory=pin, drop_last=False, **loader_kw)
        num_batches = max(1, len(train_ds) // args.batch_size)
        num_val_batches = max(1, math.ceil(len(val_ds) / args.batch_size))
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=nw,
            pin_memory=pin,
            drop_last=(len(train_ds) > args.batch_size),
            **loader_kw,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, **loader_kw)
        num_batches = max(1, len(train_loader))
        num_val_batches = max(1, len(val_loader))

    use_gpu_aug = args.dataset == "imagenet"
    ra_ops_active = args.ra_num_ops if args.rand_augment else 0
    gpu_aug = GPUImageNetAugmenter(
        color_jitter=args.color_jitter,
        three_aug_prob=args.three_aug_prob,
        random_erase_prob=args.random_erase,
        ra_num_ops=ra_ops_active,
        ra_magnitude=args.ra_magnitude,
        ra_mstd=args.ra_mstd,
        ra_geo=(not args.ra_no_geo),
    ).to(device)

    # Config & Resume
    resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume_ckpt is not None and ("lagnet_config" in resume_ckpt or "config" in resume_ckpt):
        cfg = LagNetConfig.from_dict(resume_ckpt.get("lagnet_config") or resume_ckpt.get("config"))
    elif args.config_json:
        cfg = LagNetConfig.from_json(Path(args.config_json).read_text(encoding="utf-8"))
    else:
        cfg = LagNetConfig.preset(args.tier)

    if args.num_ticks > 0:
        cfg.num_ticks = args.num_ticks
    if args.drop_rate >= 0.0:
        cfg.drop_rate = args.drop_rate

    use_channels_last = (not args.no_channels_last) and device.type == "cuda"
    model = LagNet(config=cfg, num_classes=num_classes).to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    # Optional Stage-1 SSL -> Stage-2 Maturation Transfer (before EMA creation so EMA starts aligned!)
    ssl_loaded_msg = ""
    if (not is_pretrain) and args.pretrained_ssl and resume_ckpt is None:
        ssl_ckpt = torch.load(args.pretrained_ssl, map_location="cpu", weights_only=False)
        sd_ssl = ssl_ckpt.get("backbone_state_dict") or ssl_ckpt.get("ema_state_dict") or ssl_ckpt.get("model_state_dict") or ssl_ckpt
        missing, unexpected = model.load_backbone_state_dict(sd_ssl, strict=False)
        ssl_loaded_msg = (
            f"Loaded Stage-1 SSL backbone from {args.pretrained_ssl} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    # Stage-1 Active Saccade-JEPA ALWAYS needs an EMA target organism
    ema = ModelEMA(model, decay=args.ema_decay) if (is_pretrain or not args.no_ema) else None

    has_offline_kd = (not is_pretrain) and bool(getattr(train_ds, "has_offline_logits", False)) and args.distill_alpha > 0.0
    eff_label_smoothing = (0.0 if has_offline_kd else 0.1) if args.label_smoothing < 0.0 else args.label_smoothing

    if is_pretrain:
        ssl_criterion = SelfSupervisedSaccadeLoss(
            sync_weight=args.ssl_sync_weight,
            reg_weight=args.ssl_reg_weight,
            ts_weight=args.ssl_ts_weight,
        ).to(device)
        sup_criterion = None
    else:
        ssl_criterion = None
        sup_criterion = LagNetLoss(
            ts_weight=args.ts_weight,
            label_smoothing=eff_label_smoothing,
            distill_alpha=args.distill_alpha if has_offline_kd else 0.0,
            distill_temp=args.distill_temp,
        ).to(device)

    baldwin_evolver: Optional[BaldwinConnectomeEvolver] = (
        BaldwinConnectomeEvolver(pop_size=args.baldwin_pop)
        if ((not is_pretrain) and args.baldwin_interval > 0)
        else None
    )

    use_fused = device.type == "cuda"
    core_lr_scale = args.core_lr_scale if args.core_lr_scale > 0.0 else (1.0 / math.sqrt(max(1, cfg.num_ticks)))
    optimizer = torch.optim.AdamW(
        build_param_groups(model, base_lr=args.lr, weight_decay=args.weight_decay, core_lr_scale=core_lr_scale),
        lr=args.lr,
        betas=(0.9, 0.999),
        fused=use_fused,
    )

    opt_steps_per_epoch = max(1, num_batches // grad_accum)
    total_opt_steps = max(1, args.epochs * opt_steps_per_epoch)
    warmup_steps = args.warmup_epochs * opt_steps_per_epoch
    lr_cooldown_steps = (0 if is_pretrain else args.lr_cooldown_epochs) * opt_steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(
            warmup_steps=warmup_steps,
            total_steps=total_opt_steps,
            base_lr=args.lr,
            warmup_lr=args.warmup_lr,
            min_lr=args.min_lr,
            cooldown_steps=lr_cooldown_steps,
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_file = save_dir / "logs.txt"
    csv_file = save_dir / "metrics.csv"

    def _append_log(line: str) -> None:
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    def _append_metrics_csv(row: Dict[str, Any]) -> None:
        write_hdr = (not csv_file.exists()) or (csv_file.stat().st_size == 0)
        cols = [
            "epoch",
            "phase",
            "ticks",
            "lr",
            "train_loss",
            "ts_loss",
            "val_loss",
            "val_top1",
            "val_top1_t1",
            "think_gain",
            "val_top5",
            "best_top1",
            "certainty",
            "surprise",
            "params",
            "gflops",
            "epoch_time_s",
            "dna",
        ]
        with csv_file.open("a", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=cols)
            if write_hdr:
                writer.writeheader()
            writer.writerow(row)

    def _try_export_plots() -> None:
        if is_pretrain:
            return
        try:
            from scripts.plot_training_report import generate_paper_plots

            generate_paper_plots(save_dir=save_dir, total_epochs=args.epochs, cooldown_epochs=args.cooldown_epochs)
        except Exception as exc:
            _append_log(f"[Plot Warning] Could not generate paper plots: {exc}")

    start_epoch = 1
    global_step = 0
    best_top1 = -1.0
    best_ssl_val = float("inf")

    if ssl_loaded_msg:
        print(ssl_loaded_msg, flush=True)
        _append_log(ssl_loaded_msg)

    if resume_ckpt is not None:
        sd_raw = {k.replace("_orig_mod.", ""): v for k, v in resume_ckpt["model_state_dict"].items()}
        model.load_state_dict(sd_raw)
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if use_fused:
                for g in optimizer.param_groups:
                    g["fused"] = True
        if "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        global_step = int(resume_ckpt.get("global_step", (start_epoch - 1) * opt_steps_per_epoch))
        if ema is not None and "ema_state_dict" in resume_ckpt:
            ema_sd = {k.replace("_orig_mod.", ""): v for k, v in resume_ckpt["ema_state_dict"].items()}
            ema.ema.load_state_dict(ema_sd)
            ema.updates = int(resume_ckpt.get("ema_updates", global_step))
        best_top1 = max(float(resume_ckpt.get("best_top1", -1.0)), float(resume_ckpt.get("val_top1", -1.0)))
        best_ssl_val = float(resume_ckpt.get("best_ssl_val", float("inf")))
        msg = (
            f"Resumed LagNet v7.0 ({args.stage}) from {args.resume} at epoch {start_epoch} "
            f"(step={global_step:,d}, best_top1={best_top1*100:.2f}%)"
        )
        print(msg, flush=True)
        _append_log(msg)

    use_compile = args.compile and device.type == "cuda"
    ssl_runner: Optional[nn.Module] = None
    if is_pretrain:
        assert ema is not None
        ssl_base: nn.Module = _SSLStepWrapper(
            student=model,
            teacher=ema.ema,
            mask_ratio=args.mask_ratio,
            num_ticks=cfg.num_ticks,
        )
        if use_compile:
            try:
                import torch._inductor.config as inductor_cfg

                if hasattr(inductor_cfg, "triton") and hasattr(inductor_cfg.triton, "mix_order_reduction"):
                    inductor_cfg.triton.mix_order_reduction = False
            except Exception:
                pass
            ssl_runner = torch.compile(ssl_base, mode="default")
        else:
            ssl_runner = ssl_base
        train_model: nn.Module = model
    elif use_compile:
        try:
            import torch._inductor.config as inductor_cfg

            if hasattr(inductor_cfg, "triton") and hasattr(inductor_cfg.triton, "mix_order_reduction"):
                inductor_cfg.triton.mix_order_reduction = False
        except Exception:
            pass
        train_model = torch.compile(model, mode="default")
    else:
        train_model = model

    init_gflops = estimate_gflops(model, img_size=args.img_size, device=device)

    ra_tag = f"ON:N={ra_ops_active},M={args.ra_magnitude:.1f}" if ra_ops_active > 0 else "OFF"
    ev_tag = (
        f"ON:P={args.baldwin_pop},every={args.baldwin_interval}<=Ep{args.baldwin_until_epoch}"
        if baldwin_evolver is not None
        else "OFF"
    )
    hdr_msg = (
        f"Training LagNet v7.0 [{args.stage.upper()}] ({cfg.tier.upper()}) | bb={model.backbone_parameter_count():,d} "
        f"| total={model.total_parameter_count():,d} | GFLOPs={init_gflops:.3f} "
        f"| img={args.img_size} | bs={eff_bs} | classes={num_classes} "
        f"| CoreLR={core_lr_scale:.2f}x | NHWC={'ON' if use_channels_last else 'OFF'} "
        f"| OfflineKD={'ON:' + str(args.distill_alpha) if has_offline_kd else 'OFF'} "
        f"| RandAug={ra_tag} | Baldwin={ev_tag} "
        f"| Compile={'ON' if use_compile else 'OFF'} | AMP={'ON:' + args.amp_dtype if use_amp else 'OFF'} "
        f"| {cfg.summary()}"
    )
    print(hdr_msg, flush=True)
    _append_log("=" * 96)
    _append_log(hdr_msg)

    is_tty = sys.stdout.isatty()
    t_train_start = time.perf_counter()
    cooldown_start = max(1, args.epochs - max(0, args.cooldown_epochs) + 1)
    cooldown_announced = False

    for epoch in range(start_epoch, args.epochs + 1):
        if isinstance(train_ds, ShardedImageNetDataset):
            train_ds.set_epoch(epoch)

        in_cooldown = (not is_pretrain) and args.cooldown_epochs > 0 and epoch >= cooldown_start
        phase_name = "SSL_JEPA" if is_pretrain else ("CONSOLIDATION" if in_cooldown else "CERTAINTY_MATURATION")

        if in_cooldown:
            if hasattr(train_ds, "set_augment"):
                train_ds.set_augment(color_jitter=0.0, random_erase_prob=0.0, crop_min_scale=0.50)
            gpu_aug.set_augment(color_jitter=0.0, three_aug_prob=0.0, random_erase_prob=0.0, ra_num_ops=0)
            if not cooldown_announced:
                cooldown_announced = True
                p_msg = f"  [CONSOLIDATION @ Ep {epoch:03d}] Clean augmentation enabled, T={cfg.num_ticks}"
                print(p_msg, flush=True)
                _append_log(p_msg)

        t0 = time.perf_counter()
        model.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_aux_t = torch.zeros((), device=device, dtype=torch.float32)
        running_std_t = torch.zeros((), device=device, dtype=torch.float32)
        log_interval = 20 if num_batches >= 100 else 1

        optimizer.zero_grad(set_to_none=True)
        t_iter = time.perf_counter()
        data_ms_sum, gpu_ms_sum = 0.0, 0.0
        actual_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            actual_steps = step
            t_got = time.perf_counter()
            data_ms_sum += (t_got - t_iter) * 1000.0

            images = batch[0].to(device, non_blocking=pin)
            if use_gpu_aug:
                images = gpu_aug(images, is_train=True)
            if use_channels_last:
                images = images.to(memory_format=torch.channels_last)

            if is_pretrain:
                assert ema is not None and ssl_criterion is not None and ssl_runner is not None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    ssl_out = ssl_runner(images)
                    loss_total, loss_parts = ssl_criterion(ssl_out)
                    loss_scaled = loss_total / float(grad_accum)
                aux_metric = loss_parts["loss_pred"]
                std_metric = loss_parts["sync_std"]
            else:
                assert sup_criterion is not None
                targets = batch[1].to(device, non_blocking=pin)
                t_idx = batch[2].to(device, non_blocking=pin) if len(batch) == 4 else None
                t_val = batch[3].to(device, non_blocking=pin) if len(batch) == 4 else None

                default_mix = 0.0 if has_offline_kd else 0.5
                base_mix_prob = default_mix if args.mixup_prob < 0.0 else args.mixup_prob
                mix_prob = 0.0 if in_cooldown else base_mix_prob
                images_in, targets_in, used_mix = mixup_cutmix_batch(
                    images,
                    targets,
                    num_classes=num_classes,
                    mixup_alpha=args.mixup_alpha,
                    cutmix_alpha=args.cutmix_alpha,
                    prob=mix_prob,
                    label_smoothing=eff_label_smoothing,
                )
                if use_channels_last:
                    images_in = images_in.to(memory_format=torch.channels_last)

                use_kd_step = has_offline_kd and (not used_mix)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lag_out = train_model(images_in, num_ticks=cfg.num_ticks, return_all=True)
                    loss_total, loss_parts = sup_criterion(
                        lag_out,
                        targets_in,
                        teacher_idx=t_idx if use_kd_step else None,
                        teacher_val=t_val if use_kd_step else None,
                    )
                    loss_scaled = loss_total / float(grad_accum)
                aux_metric = loss_parts["loss_ts"]
                std_metric = loss_parts["certainty_last"]

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            if step % grad_accum == 0 or step == num_batches:
                if use_scaler:
                    scaler.unscale_(optimizer)
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                if ema is not None:
                    ema.update(model)

            running_loss_t += loss_parts["loss_total"]
            running_aux_t += aux_metric
            running_std_t += std_metric

            t_done = time.perf_counter()
            gpu_ms_sum += (t_done - t_got) * 1000.0
            t_iter = t_done

            is_log_point = (step == 1) or (step % log_interval == 0) or (step == num_batches)
            if is_log_point:
                avg_l = float(running_loss_t.item()) / step
                avg_a = float(running_aux_t.item()) / step
                avg_s = float(running_std_t.item()) / step
                if not math.isfinite(avg_l):
                    raise RuntimeError(f"Non-finite loss at Ep {epoch} step {step}: loss={avg_l}")
                elapsed = t_done - t0
                rate = step / max(elapsed, 1e-6)
                eta = max(0, num_batches - step) / max(rate, 1e-6)
                d_ms = data_ms_sum / step
                g_ms = gpu_ms_sum / step
                cur_lr = optimizer.param_groups[0]["lr"]
                tag_a = f"pred={avg_a:.3f} std={avg_s:.2f}" if is_pretrain else f"ts={avg_a:.3f} cert={avg_s:.2f}"
                if is_tty:
                    bar = render_bar(step, num_batches, width=20)
                    print(
                        f"\rEpoch {epoch:03d}/{args.epochs:03d} {bar} {rate:.1f}it/s "
                        f"(d={d_ms:.0f}ms g={g_ms:.0f}ms) eta={format_duration(eta)} "
                        f"lr={cur_lr:.2e} loss={avg_l:.4f} {tag_a}\033[K",
                        end="",
                        flush=True,
                    )
                elif step == 1 or step % max(100, log_interval * 5) == 0 or step == num_batches:
                    print(
                        f"Epoch {epoch:03d}/{args.epochs:03d} [{step}/{num_batches}] {rate:.1f}it/s "
                        f"(d={d_ms:.0f}ms g={g_ms:.0f}ms) eta={format_duration(eta)} loss={avg_l:.4f} {tag_a}",
                        flush=True,
                    )

        train_loss = float(running_loss_t.item()) / max(actual_steps, 1)
        train_aux = float(running_aux_t.item()) / max(actual_steps, 1)
        train_std = float(running_std_t.item()) / max(actual_steps, 1)

        # ---- Stage-1 SSL Validation & Checkpoint ----
        if is_pretrain:
            assert ema is not None and ssl_criterion is not None
            model.eval()
            val_ssl_sum, val_pred_sum, val_std_sum, val_surp_sum, tot_v = 0.0, 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    images = batch[0].to(device, non_blocking=pin)
                    if use_gpu_aug:
                        images = gpu_aug(images, is_train=False)
                    if use_channels_last:
                        images = images.to(memory_format=torch.channels_last)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        v_ssl = model.forward_ssl(
                            images,
                            ema_model=ema.ema,
                            mask_ratio=args.mask_ratio,
                            num_ticks=cfg.num_ticks,
                        )
                        v_loss, v_parts = ssl_criterion(v_ssl)
                    bs_cur = int(images.shape[0])
                    val_ssl_sum += float(v_loss.item()) * bs_cur
                    val_pred_sum += float(v_parts["loss_pred"].item()) * bs_cur
                    val_std_sum += float(v_parts["sync_std"].item()) * bs_cur
                    val_surp_sum += float(v_parts["surprise_last"].item()) * bs_cur
                    tot_v += bs_cur

            val_ssl = val_ssl_sum / max(tot_v, 1)
            val_pred = val_pred_sum / max(tot_v, 1)
            val_std = val_std_sum / max(tot_v, 1)
            val_surp = val_surp_sum / max(tot_v, 1)
            # Avoid trapping best_ssl.pt in early warmup epochs where moving EMA target is still trivial
            eligible_best = (epoch > args.warmup_epochs and val_std >= 0.85) or (epoch == args.epochs)
            is_new_best = (eligible_best and val_ssl <= best_ssl_val) or (not (save_dir / "best_ssl.pt").exists())
            if is_new_best and eligible_best:
                best_ssl_val = val_ssl

            dt = time.perf_counter() - t0
            done_ep = max(1, epoch - start_epoch + 1)
            rem_eta = ((time.perf_counter() - t_train_start) / done_ep) * max(0, args.epochs - epoch)
            ep_lr = float(optimizer.param_groups[0]["lr"])
            ep_params = model.total_parameter_count()

            prefix = "\r" if is_tty else ""
            eol = "\033[K" if is_tty else ""
            best_str = f"{best_ssl_val:.4f}" if math.isfinite(best_ssl_val) else "warmup"
            ep_line = (
                f"SSL Ep {epoch:03d}/{args.epochs:03d} ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
                f"lr={ep_lr:.2e} | train_ssl={train_loss:.4f} (pred={train_aux:.4f}, std={train_std:.2f}) | "
                f"val_ssl={val_ssl:.4f} (pred={val_pred:.4f}, std={val_std:.2f}, best={best_str}) | "
                f"surp={val_surp:.3f} | params={ep_params:,d} ({init_gflops:.3f}G)"
            )
            print(f"{prefix}{ep_line}{eol}", flush=True)
            _append_log(f"{ep_line} | {phase_name} T={cfg.num_ticks}")
            _append_metrics_csv(
                {
                    "epoch": epoch,
                    "phase": phase_name,
                    "ticks": cfg.num_ticks,
                    "lr": f"{ep_lr:.6e}",
                    "train_loss": f"{train_loss:.6f}",
                    "ts_loss": f"{train_aux:.6f}",
                    "val_loss": f"{val_ssl:.6f}",
                    "val_top1": "0.000000",
                    "val_top1_t1": "0.000000",
                    "think_gain": "0.000000",
                    "val_top5": "0.000000",
                    "best_top1": "0.000000",
                    "certainty": f"{train_std:.4f}",
                    "surprise": f"{val_surp:.4f}",
                    "params": ep_params,
                    "gflops": f"{init_gflops:.4f}",
                    "epoch_time_s": f"{dt:.2f}",
                    "dna": cfg.summary(),
                }
            )

            ckpt_payload = {
                "stage": "pretrain",
                "epoch": epoch,
                "global_step": global_step,
                "lagnet_config": cfg.to_dict(),
                "num_classes": num_classes,
                "val_ssl": val_ssl,
                "best_ssl_val": best_ssl_val,
                "ema_updates": ema.updates,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.ema.state_dict(),
                "backbone_state_dict": ema.ema.backbone_state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }
            torch.save(ckpt_payload, save_dir / "last_ssl.pt")
            if is_new_best:
                torch.save(ckpt_payload, save_dir / "best_ssl.pt")
                (save_dir / "lagnet_config.json").write_text(cfg.to_json(), encoding="utf-8")
            continue

        # ---- Stage-2 Validation + Population-Based Baldwin Connectome Evolution ----
        eval_model = ema.ema if ema is not None else model
        eval_model.eval()
        top1_c, top1_t1_c, top5_c, tot_v = 0, 0, 0, 0
        vloss_sum, cert_sum, surp_sum, ticks_sum = 0.0, 0.0, 0.0, 0.0
        k5 = min(5, num_classes)
        val_log_interval = 10 if num_val_batches >= 50 else 1

        need_baldwin = (
            baldwin_evolver is not None
            and args.baldwin_interval > 0
            and epoch % args.baldwin_interval == 0
            and epoch <= args.baldwin_until_epoch
            and not in_cooldown
        )
        evo_batch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        with torch.no_grad():
            for vstep, batch in enumerate(val_loader, start=1):
                images = batch[0].to(device, non_blocking=pin)
                if use_gpu_aug:
                    images = gpu_aug(images, is_train=False)
                if use_channels_last:
                    images = images.to(memory_format=torch.channels_last)
                targets = batch[1].to(device, non_blocking=pin)

                if need_baldwin and evo_batch is None:
                    cap = min(int(images.shape[0]), max(8, int(args.baldwin_batch_size)))
                    evo_batch = (images[:cap].clone(), targets[:cap].clone())

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    v_out = eval_model.forward_lagrangian(
                        images,
                        num_ticks=cfg.num_ticks,
                        cert_halt_thresh=args.val_cert_thresh,
                    )
                    logits = v_out["logits"]
                    logits_t1 = v_out["logits_seq"][:, 0, :]
                    vloss = F.cross_entropy(logits.float(), targets)

                bs_cur = int(targets.numel())
                vloss_sum += float(vloss.item()) * bs_cur
                cert_sum += float(v_out["certainty_seq"][:, -1].float().mean().item()) * bs_cur
                surp_sum += float(v_out["surprise_seq"][:, -1].float().mean().item()) * bs_cur
                ticks_sum += float(v_out["sample_ticks"].float().mean().item()) * bs_cur

                _, topk_pred = logits.topk(k5, dim=1, largest=True, sorted=True)
                ck = topk_pred.eq(targets.unsqueeze(1))
                top1_c += int(ck[:, 0].sum().item())
                top5_c += int(ck.any(dim=1).sum().item())
                top1_t1_c += int(logits_t1.argmax(dim=1).eq(targets).sum().item())
                tot_v += bs_cur

                if is_tty and (vstep == 1 or vstep % val_log_interval == 0 or vstep == num_val_batches):
                    vbar = render_bar(vstep, num_val_batches, width=16)
                    print(
                        f"\rEpoch {epoch:03d}/{args.epochs:03d} Val {vbar} Top1={100.0 * top1_c / max(tot_v, 1):.2f}%\033[K",
                        end="",
                        flush=True,
                    )

        # True Population-Based Baldwin Connectome Evolution on cached val batch (<2s on GPU!)
        evo_tag = ""
        if need_baldwin and evo_batch is not None and baldwin_evolver is not None:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                evo_stats = baldwin_evolver.evolve_generation(
                    model,
                    val_images=evo_batch[0],
                    val_targets=evo_batch[1],
                    num_ticks=cfg.num_ticks,
                )
            # Keep EMA connectome buffers immediately aligned with evolved champion
            if ema is not None:
                ema.ema.core.pair_left.copy_(model.core.pair_left)
                ema.ema.core.pair_right.copy_(model.core.pair_right)
                ema.ema.config.cert_halt_thresh = float(model.config.cert_halt_thresh)
            evo_tag = (
                f" | Baldwin(g={evo_stats['generation']},fit={evo_stats['best_fitness']:.3f},"
                f"occ={evo_stats['best_acc_occ']*100:.1f}%,E[T]={evo_stats['best_mean_ticks']:.2f})"
            )

        val_top1 = top1_c / max(tot_v, 1)
        val_top1_t1 = top1_t1_c / max(tot_v, 1)
        think_gain = val_top1 - val_top1_t1
        val_top5 = top5_c / max(tot_v, 1)
        val_loss = vloss_sum / max(tot_v, 1)
        val_cert = cert_sum / max(tot_v, 1)
        val_surp = surp_sum / max(tot_v, 1)
        val_ticks = ticks_sum / max(tot_v, 1)

        dt = time.perf_counter() - t0
        done_ep = max(1, epoch - start_epoch + 1)
        rem_eta = ((time.perf_counter() - t_train_start) / done_ep) * max(0, args.epochs - epoch)
        ep_lr = float(optimizer.param_groups[0]["lr"])
        ep_params = model.total_parameter_count()
        is_new_best = val_top1 >= best_top1
        if is_new_best:
            best_top1 = val_top1

        prefix = "\r" if is_tty else ""
        eol = "\033[K" if is_tty else ""
        ep_line = (
            f"Epoch {epoch:03d}/{args.epochs:03d} ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
            f"lr={ep_lr:.2e} | loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"Top1={val_top1*100:.2f}% (t1={val_top1_t1*100:.1f}%, {think_gain*100:+.1f}%) | "
            f"Top5={val_top5*100:.2f}% | Best={best_top1*100:.2f}% | "
            f"cert={val_cert:.3f} | surp={val_surp:.3f} | E[T]={val_ticks:.2f} | "
            f"params={ep_params:,d} ({init_gflops:.3f}G){evo_tag}"
        )
        print(f"{prefix}{ep_line}{eol}", flush=True)
        _append_log(f"{ep_line} | {phase_name} T={cfg.num_ticks}")

        _append_metrics_csv(
            {
                "epoch": epoch,
                "phase": phase_name,
                "ticks": cfg.num_ticks,
                "lr": f"{ep_lr:.6e}",
                "train_loss": f"{train_loss:.6f}",
                "ts_loss": f"{train_aux:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_top1": f"{val_top1:.6f}",
                "val_top1_t1": f"{val_top1_t1:.6f}",
                "think_gain": f"{think_gain:.6f}",
                "val_top5": f"{val_top5:.6f}",
                "best_top1": f"{best_top1:.6f}",
                "certainty": f"{val_cert:.4f}",
                "surprise": f"{val_surp:.4f}",
                "params": ep_params,
                "gflops": f"{init_gflops:.4f}",
                "epoch_time_s": f"{dt:.2f}",
                "dna": cfg.summary(),
            }
        )

        # Save checkpoints
        ckpt_payload = {
            "stage": "train",
            "epoch": epoch,
            "global_step": global_step,
            "lagnet_config": cfg.to_dict(),
            "num_classes": num_classes,
            "val_top1": val_top1,
            "val_top1_t1": val_top1_t1,
            "val_top5": val_top5,
            "best_top1": best_top1,
            "ema_updates": ema.updates if ema is not None else 0,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": eval_model.state_dict(),
            "backbone_state_dict": eval_model.backbone_state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        torch.save(ckpt_payload, save_dir / "last_lagnet.pt")
        if is_new_best:
            torch.save(ckpt_payload, save_dir / "best_lagnet.pt")
            (save_dir / "lagnet_config.json").write_text(cfg.to_json(), encoding="utf-8")

        if args.plot_interval > 0 and (epoch % args.plot_interval == 0 or epoch == args.epochs):
            _try_export_plots()


if __name__ == "__main__":
    main()
