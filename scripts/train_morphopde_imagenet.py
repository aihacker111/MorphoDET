#!/usr/bin/env python3
"""Train MorphoPDENet on ImageNet-1K with Online Ontogenetic Self-Evolution & PDE Regeneration.

Implements the unified ALife × Physics × Mathematics framework in a single training lifetime:
1. Master Equation: Non-Autonomous Damped-Wave Morphogenetic PDE (Perona-Malik Diffusion +
   Mass-Action Low-Rank Reaction + Symplectic 2nd-Order Integrator + Multigrid + Top-K AMR)
2. Online Ontogenetic Plasticity: Self-optimizes per-step epigenetic ranks r_t, developmental
   depth (T_c, T_m), and AMR keep_ratio K within strict 0.5M / 1.0M / 2.0M budgets while
   preserving function, AdamW state, and ModelEMA lockstep (crystallizes for final 40% epochs)
3. Planarian PDE Regeneration: Training-only masked latent field completion (0 inference cost)
4. Optional Fast Offline Top-K Logit Distillation (TinyViT recipe, 0% extra GPU compute)
"""

from __future__ import annotations

import argparse
import csv
import datetime
import math
import sys
import time
from pathlib import Path
from typing import Optional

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
    offline_topk_kl_loss,
    soft_target_cross_entropy,
)
from morphodet.pde import (
    MorphoPDEConfig,
    MorphoPDENet,
    OntogeneticPlasticityController,
    PDERegenerationHead,
)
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


def build_lr_lambda(
    warmup_steps: int,
    total_steps: int,
    base_lr: float = 3e-3,
    warmup_lr: float = 1e-6,
    min_lr: float = 1e-5,
    lr_cooldown_steps: int = 0,
):
    """Exact RepNeXt / timm CosineLRScheduler: linear warmup -> cosine decay -> flat min_lr tail."""
    peak = max(float(base_lr), 1e-8)
    warm_ratio = min(1.0, max(0.0, float(warmup_lr) / peak))
    min_ratio = min(1.0, max(0.0, float(min_lr) / peak))
    decay_end = max(warmup_steps + 1, total_steps - max(0, int(lr_cooldown_steps)))

    def _lr_scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            frac = float(step) / float(warmup_steps)
            return warm_ratio + (1.0 - warm_ratio) * frac
        if step >= decay_end:
            return min_ratio
        progress = float(step - warmup_steps) / float(max(1, decay_end - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return _lr_scale


def compute_epoch_regen_weight(base_weight: float, epoch: int, total_epochs: int, cooldown_start: int) -> float:
    """Hold Planarian Regen during Plastic phase, cosine-decay in Crystallized, 0 in Cool-Down."""
    if base_weight <= 0.0:
        return 0.0
    if epoch >= cooldown_start:
        return 0.0
    cryst_ep = max(1, int(round(total_epochs * 0.60)))
    if epoch <= cryst_ep or cooldown_start <= cryst_ep:
        return float(base_weight)
    prog = float(epoch - cryst_ep) / float(max(1, cooldown_start - cryst_ep))
    prog = min(1.0, max(0.0, prog))
    cos_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(base_weight) * cos_scale


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MorphoPDENet (ALife × Physics × Math) on ImageNet-1K.")
    parser.add_argument("--dataset", type=str, choices=["imagenet", "synthetic"], default="imagenet")
    parser.add_argument("--imagenet-root", type=str, default="", help="Path containing train/ and val/")
    parser.add_argument(
        "--shards-dir",
        type=str,
        default="",
        help="Fast sequential .msh shards dir from scripts/pack_imagenet_shards.py (30x-50x faster on HDD!)",
    )
    parser.add_argument("--shuffle-buffer", type=int, default=2048, help="Reservoir shuffle buffer for --shards-dir")
    parser.add_argument("--subset-classes", type=int, default=0, help="Optional class subset (0 = all 1000)")
    parser.add_argument("--tier", type=str, choices=["micro", "pico", "nano"], default="pico")
    parser.add_argument("--config-json", type=str, default="", help="Optional custom MorphoPDEConfig JSON")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--neck-dim", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-3, help="Peak LR (RepNeXt uses 4e-3@bs2048, 2.5e-3..3e-3@bs512)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Tuned for ~1.2M backbones to prevent underfit")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="RepNeXt/timm linear warmup epochs")
    parser.add_argument("--warmup-lr", type=float, default=1e-6, help="RepNeXt/timm initial warmup LR")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="RepNeXt/timm cosine floor LR")
    parser.add_argument("--lr-cooldown-epochs", type=int, default=10, help="RepNeXt/timm flat min-lr tail epochs")
    parser.add_argument("--cooldown-epochs", type=int, default=15, help="Final epochs with clean aug cool-down (+1% Top-1)")
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--cutmix", type=float, default=1.0)
    parser.add_argument("--color-jitter", type=float, default=0.20)
    parser.add_argument("--three-aug-prob", type=float, default=0.15, help="DeiT-III 3-Augment prob on GPU (tuned for ~1.2M KD)")
    parser.add_argument("--random-erase", type=float, default=0.05)
    parser.add_argument("--crop-min-scale", type=float, default=0.20, help="Min crop scale (0.20 matches CenterCrop teacher KD cleanly)")
    parser.add_argument(
        "--prog-res",
        action="store_true",
        help="EfficientNetV2/FixRes Progressive Resolution (128->160->img_size; ~2.5x faster 300-ep training!)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable safe torch.compile Triton fusion (auto-resets cleanly on structural evolution)",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--drop-rate", type=float, default=0.02)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--no-ema", action="store_true")

    # First-principles ALife controls (all independently toggleable for ICCV ablations)
    parser.add_argument("--no-plasticity", action="store_true", help="Disable Online Ontogenetic Self-Evolution (ablation)")
    parser.add_argument(
        "--fixed-milestones",
        action="store_true",
        help="Use legacy fixed-epoch milestones instead of Continuous Intra-Epoch Self-Evolution (ablation)",
    )
    parser.add_argument(
        "--kleiber-lambda",
        type=float,
        default=-1.0,
        help="Kleiber Free-Energy metabolic tax lambda (<0 uses tier preset; 0 disables tax)",
    )
    parser.add_argument("--regen-weight", type=float, default=0.15, help="Planarian PDE Regeneration loss weight (0 = OFF)")
    parser.add_argument("--regen-mask-ratio", type=float, default=0.40)
    parser.add_argument("--regen-subsample", type=float, default=0.25)

    # Optional Fast Offline Top-K Teacher Logits (TinyViT recipe tuned for ultra-tiny students)
    parser.add_argument("--offline-logits-dir", type=str, default="")
    parser.add_argument("--distill-alpha", type=float, default=0.75)
    parser.add_argument("--distill-temp", type=float, default=1.5)

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="outputs/morphopde_imagenet_micro")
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

    # Dataset (uint8 fast path: CPU only crops/flips, GPU runs DeiT-III 3-Augment + ColorJitter + Normalize!)
    use_shards = False
    use_gpu_aug = args.dataset != "synthetic"
    if args.dataset == "synthetic":
        num_classes = 10
        train_ds = SyntheticImageNetDataset(num_samples=256, img_size=args.img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticImageNetDataset(num_samples=64, img_size=args.img_size, num_classes=num_classes, seed=777)
    elif args.shards_dir:
        use_shards = True
        sdir = Path(args.shards_dir)
        train_ds = ShardedImageNetDataset(
            sdir,
            split="train",
            img_size=args.img_size,
            is_train=True,
            color_jitter=0.0,
            random_erase_prob=0.0,
            crop_min_scale=args.crop_min_scale,
            return_uint8=True,
            shuffle_buffer=args.shuffle_buffer,
        )
        val_ds = ShardedImageNetDataset(
            sdir,
            split="val",
            img_size=args.img_size,
            is_train=False,
            return_uint8=True,
        )
        num_classes = train_ds.num_classes
        print(
            f"Loaded sequential shards from {sdir}: {len(train_ds):,d} train ({len(train_ds.shards)} shards) + "
            f"{len(val_ds):,d} val ({len(val_ds.shards)} shards) | classes={num_classes} | top_k={train_ds.top_k}",
            flush=True,
        )
    else:
        if not args.imagenet_root:
            raise ValueError("--imagenet-root or --shards-dir is required when --dataset imagenet")
        root = Path(args.imagenet_root)
        t_idx = time.perf_counter()
        print(f"Indexing ImageNet dataset at {root}...", flush=True)
        train_ds = ImageFolderDataset(
            root / "train",
            img_size=args.img_size,
            is_train=True,
            color_jitter=0.0,
            random_erase_prob=0.0,
            crop_min_scale=args.crop_min_scale,
            return_uint8=True,
            subset_classes=args.subset_classes,
            offline_logits_dir=args.offline_logits_dir or None,
        )
        val_ds = ImageFolderDataset(
            root / "val",
            img_size=args.img_size,
            is_train=False,
            return_uint8=True,
            subset_classes=args.subset_classes,
        )
        num_classes = train_ds.num_classes
        print(
            f"Loaded {len(train_ds):,d} train + {len(val_ds):,d} val ({num_classes} classes) "
            f"in {time.perf_counter() - t_idx:.1f}s.",
            flush=True,
        )

    gpu_aug = GPUImageNetAugmenter(
        color_jitter=args.color_jitter,
        three_aug_prob=args.three_aug_prob,
        random_erase_prob=args.random_erase,
    ).to(device)

    nw = args.num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    use_compile = bool(args.compile and device.type == "cuda" and hasattr(torch, "compile"))
    # Avoid Linux fork() inheriting Triton CUDA CompiledKernel handles into DataLoader workers
    mp_kw = {"multiprocessing_context": "spawn"} if (use_compile and nw > 0) else {}
    if use_shards:
        # IterableDataset: shuffle handled inside shards; persistent_workers=False ensures set_epoch() propagates
        shard_kw = {"prefetch_factor": 2, **mp_kw} if nw > 0 else {}
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, drop_last=True, **shard_kw
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, **shard_kw
        )
    else:
        loader_kw = {"persistent_workers": True, "prefetch_factor": 2, **mp_kw} if nw > 0 else {}
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=True, **loader_kw
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, **loader_kw
        )

    # Resolve MorphoPDEConfig (resume checkpoint overrides tier/config if present)
    resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume_ckpt is not None and "pde_config" in resume_ckpt:
        cfg = MorphoPDEConfig.from_dict(resume_ckpt["pde_config"])
    elif args.config_json:
        cfg = MorphoPDEConfig.from_json(Path(args.config_json).read_text(encoding="utf-8"))
    else:
        cfg = MorphoPDEConfig.preset(args.tier)

    use_channels_last = device.type == "cuda"
    model = MorphoPDENet(config=cfg, num_classes=num_classes, neck_dim=args.neck_dim, drop_rate=args.drop_rate).to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    regen_head: Optional[PDERegenerationHead] = (
        PDERegenerationHead(
            channels=cfg.channels, mask_ratio=args.regen_mask_ratio, subsample_ratio=args.regen_subsample
        ).to(device)
        if args.regen_weight > 0.0
        else None
    )
    if regen_head is not None and use_channels_last:
        regen_head = regen_head.to(memory_format=torch.channels_last)

    # Optimizer with clean decay / no-decay separation (+ fused CUDA AdamW kernel)
    all_named = list(model.named_parameters()) + (
        [(f"regen.{n}", p) for n, p in regen_head.named_parameters()] if regen_head is not None else []
    )
    decay_params = [p for _, p in all_named if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for _, p in all_named if p.requires_grad and p.ndim < 2]
    use_fused = device.type == "cuda"
    try:
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=args.lr,
            fused=use_fused,
        )
    except (TypeError, RuntimeError):
        use_fused = False
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=args.lr,
        )

    num_batches = max(1, len(train_ds) // args.batch_size) if use_shards else max(len(train_loader), 1)
    opt_steps_per_epoch = max(1, math.ceil(num_batches / grad_accum))
    total_steps = args.epochs * opt_steps_per_epoch
    warmup_steps = min(args.warmup_epochs * opt_steps_per_epoch, max(0, total_steps // 4))
    lr_cool_steps = min(args.lr_cooldown_epochs * opt_steps_per_epoch, max(0, total_steps // 5))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            base_lr=args.lr,
            warmup_lr=args.warmup_lr,
            min_lr=args.min_lr,
            lr_cooldown_steps=lr_cool_steps,
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    ema = (
        ModelEMA(model, decay=args.ema_decay, tau=max(50.0, opt_steps_per_epoch * 1.0))
        if not args.no_ema
        else None
    )

    eff_kleiber_lambda = cfg.kleiber_lambda if args.kleiber_lambda < 0.0 else float(args.kleiber_lambda)
    plasticity: Optional[OntogeneticPlasticityController] = (
        OntogeneticPlasticityController(
            total_epochs=args.epochs,
            max_total_params=cfg.max_total_params,
            max_gflops=cfg.max_gflops,
            kleiber_lambda=eff_kleiber_lambda,
            kleiber_gamma=cfg.kleiber_gamma,
            kleiber_flops_weight=cfg.kleiber_flops_weight,
            total_steps=(0 if args.fixed_milestones else total_steps),
            warmup_steps=warmup_steps,
        )
        if not args.no_plasticity
        else None
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_txt_path = save_dir / "logs.txt"
    metrics_csv_path = save_dir / "metrics.csv"

    def _append_log(msg: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with log_txt_path.open("a", encoding="utf-8") as lf:
            lf.write(f"[{ts}] {msg}\n")

    def _append_metrics_csv(
        ep: int,
        lr_val: float,
        tr_loss: float,
        reg_l: float,
        v_loss: float,
        v_t1: float,
        v_t5: float,
        b_t1: float,
        n_params: int,
        gf: float,
        ep_sec: float,
        dna_str: str,
    ) -> None:
        write_hdr = (not metrics_csv_path.exists()) or (metrics_csv_path.stat().st_size == 0)
        with metrics_csv_path.open("a", encoding="utf-8", newline="") as cf:
            writer = csv.writer(cf)
            if write_hdr:
                writer.writerow(
                    [
                        "epoch",
                        "lr",
                        "train_loss",
                        "regen_loss",
                        "val_loss",
                        "val_top1",
                        "val_top5",
                        "best_top1",
                        "params",
                        "gflops",
                        "epoch_time_s",
                        "dna",
                    ]
                )
            writer.writerow(
                [
                    ep,
                    f"{lr_val:.6e}",
                    f"{tr_loss:.6f}",
                    f"{reg_l:.6f}",
                    f"{v_loss:.6f}",
                    f"{v_t1:.6f}",
                    f"{v_t5:.6f}",
                    f"{b_t1:.6f}",
                    n_params,
                    f"{gf:.4f}",
                    f"{ep_sec:.2f}",
                    dna_str,
                ]
            )

    def _try_export_plots() -> None:
        try:
            from scripts.plot_training_report import generate_paper_plots

            generate_paper_plots(
                save_dir=save_dir,
                total_epochs=args.epochs,
                cooldown_epochs=args.cooldown_epochs,
                max_total_params=cfg.max_total_params,
            )
        except Exception as exc:
            _append_log(f"[Plot Warning] Could not generate paper plots: {exc}")

    start_epoch = 1
    global_step = 0
    best_top1 = -1.0
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if regen_head is not None and "regen_head_state_dict" in resume_ckpt and resume_ckpt["regen_head_state_dict"] is not None:
            regen_head.load_state_dict(resume_ckpt["regen_head_state_dict"])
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
            ema.ema.load_state_dict(resume_ckpt["ema_state_dict"])
            # CRITICAL: restore ema.updates so decay does NOT reset to 0 (preventing EMA wipeout!)
            ema.updates = int(resume_ckpt.get("ema_updates", global_step))
        if plasticity is not None and "plasticity_state" in resume_ckpt and resume_ckpt["plasticity_state"] is not None:
            plasticity.load_state_dict(resume_ckpt["plasticity_state"])
        best_top1 = max(
            float(resume_ckpt.get("best_top1", -1.0)),
            float(resume_ckpt.get("val_top1", -1.0)),
        )
        best_ckpt_path = save_dir / "best_morphopde.pt"
        if best_ckpt_path.exists():
            try:
                b_ck = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                best_top1 = max(best_top1, float(b_ck.get("val_top1", -1.0)))
            except Exception:
                pass
        resume_msg = (
            f"Resumed MorphoPDENet from {args.resume} at epoch {start_epoch} "
            f"(step={global_step:,d}, ema_updates={ema.updates if ema else 0:,d}, best_top1={best_top1*100:.2f}%)"
        )
        print(resume_msg, flush=True)
        _append_log(resume_msg)

    class _RegenFastStep(nn.Module):
        def __init__(self, head: PDERegenerationHead, student: MorphoPDENet, target: MorphoPDENet) -> None:
            super().__init__()
            self.head = head
            self.student = student
            self.target = target

        def forward(self, u0_16: torch.Tensor) -> torch.Tensor:
            return self.head(None, student=self.student, target=self.target, u0_16=u0_16)

    regen_fast_mod: Optional[nn.Module] = (
        _RegenFastStep(regen_head, model, ema.ema if ema is not None else model)
        if regen_head is not None
        else None
    )

    def _rebuild_compiled() -> Tuple[nn.Module, Optional[nn.Module]]:
        if not use_compile:
            return model, regen_fast_mod
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        # Work around PyTorch Inductor MixOrderReduction bug (AssertionError: 128 v.s. 256)
        # when fusing multi-scale GAP (128+256) & GRN reductions on channels_last tensors.
        try:
            import torch._inductor.config as inductor_cfg

            if hasattr(inductor_cfg, "triton") and hasattr(inductor_cfg.triton, "mix_order_reduction"):
                inductor_cfg.triton.mix_order_reduction = False
        except Exception:
            pass
        c_model = torch.compile(model, mode="default")
        c_regen = torch.compile(regen_fast_mod, mode="default") if regen_fast_mod is not None else None
        return c_model, c_regen

    train_model, compiled_regen = _rebuild_compiled()

    def _target_train_res(ep: int) -> int:
        if not args.prog_res or args.img_size < 192 or args.dataset == "synthetic":
            return args.img_size
        frac = float(ep) / float(max(1, args.epochs))
        if frac <= 0.40:
            return 128
        if frac <= 0.80:
            return 160
        return args.img_size

    has_offline_kd = bool(getattr(train_ds, "has_offline_logits", False))
    bs_str = f"{args.batch_size}x{grad_accum}={eff_bs}" if grad_accum > 1 else f"{args.batch_size}"
    plast_mode = "OFF" if plasticity is None else ("FIXED" if args.fixed_milestones else "CONTINUOUS")
    res_str = f"128->160->{args.img_size}" if (args.prog_res and args.img_size >= 192) else f"{args.img_size}"
    init_gflops = model.estimate_gflops(args.img_size)
    hdr_msg = (
        f"Training RG-MorphoPDENet ({args.tier.upper()}) | bb={model.backbone_parameter_count():,d} "
        f"| total={model.total_parameter_count():,d}/{cfg.max_total_params:,d} "
        f"| GFLOPs={init_gflops:.3f}/{cfg.max_gflops:.2f} "
        f"| img={res_str} | bs={bs_str} | classes={num_classes} "
        f"| Plasticity={plast_mode} | Regen={'ON:' + str(args.regen_weight) if regen_head else 'OFF'} "
        f"| OfflineKD={'ON' if has_offline_kd else 'OFF'} | 3Aug={'ON:' + str(args.three_aug_prob) if use_gpu_aug else 'OFF'} "
        f"| Compile={'ON' if use_compile else 'OFF'} | AMP={'ON:' + args.amp_dtype if use_amp else 'OFF'} "
        f"| {cfg.summary()}"
    )
    print(hdr_msg, flush=True)
    _append_log("=" * 90)
    _append_log(hdr_msg)

    is_tty = sys.stdout.isatty()
    t_train_start = time.perf_counter()

    cooldown_start = max(1, args.epochs - max(0, args.cooldown_epochs) + 1)
    cooldown_announced = False
    active_train_res = args.img_size

    for epoch in range(start_epoch, args.epochs + 1):
        if isinstance(train_ds, ShardedImageNetDataset):
            train_ds.set_epoch(epoch)

        # Progressive Resolution (EfficientNetV2 / FixRes): train 128->160->224, always val at full img_size!
        want_res = _target_train_res(epoch)
        if want_res != active_train_res and hasattr(train_ds, "set_img_size"):
            train_ds.set_img_size(want_res)
            active_train_res = want_res
            if not use_shards and nw > 0:
                train_loader = DataLoader(
                    train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=True, **loader_kw
                )
            train_model, compiled_regen = _rebuild_compiled()
            print(f"  [Progressive Resolution @ Ep {epoch:03d}] Train resolution -> {want_res}x{want_res} (Val={args.img_size}x{args.img_size})", flush=True)

        if args.cooldown_epochs > 0 and epoch >= cooldown_start and hasattr(train_ds, "set_augment"):
            train_ds.set_augment(color_jitter=0.0, random_erase_prob=0.0, crop_min_scale=0.50)
            gpu_aug.set_augment(color_jitter=0.0, three_aug_prob=0.0, random_erase_prob=0.0)
            if not cooldown_announced:
                cooldown_announced = True
                print(
                    f"  [Cool-Down Phase @ Ep {epoch:03d}] Clean aug enabled "
                    f"(3-Augment=0, color_jitter=0, random_erase=0, crop_min_scale=0.50)",
                    flush=True,
                )
        cur_regen_w = compute_epoch_regen_weight(args.regen_weight, epoch, args.epochs, cooldown_start)
        t0 = time.perf_counter()
        model.train()
        if regen_head is not None:
            regen_head.train()
        if plasticity is not None:
            plasticity.reset_epoch_telemetry()

        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_regen_t = torch.zeros((), device=device, dtype=torch.float32)
        prev_running_loss = 0.0
        prev_loss_step = 0
        log_interval = 20 if num_batches >= 100 else 1
        # Fixed-milestone telemetry flag (continuous mode uses plasticity.should_collect_telemetry)
        want_epoch_telemetry = (
            plasticity is not None and (not plasticity.continuous_mode) and (epoch in plasticity.milestones)
        )
        tel_start_step = max(1, num_batches - 20)

        optimizer.zero_grad(set_to_none=True)
        if is_tty:
            print(
                f"\rEpoch {epoch:03d}/{args.epochs:03d} | loading first batch"
                f"{' & warming up cuDNN' if epoch == start_epoch else ''}...\033[K",
                end="",
                flush=True,
            )
        t_iter = time.perf_counter()
        data_ms_sum = 0.0
        gpu_ms_sum = 0.0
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
            targets = batch[1].to(device, non_blocking=pin)
            t_idx = batch[2].to(device, non_blocking=pin) if len(batch) == 4 else None
            t_val = batch[3].to(device, non_blocking=pin) if len(batch) == 4 else None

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
            do_tel = (
                (want_epoch_telemetry and step >= tel_start_step)
                or (plasticity is not None and plasticity.should_collect_telemetry(global_step + 1))
            )

            want_u0_16 = (regen_head is not None) and (cur_regen_w > 0.0) and (not used_mix)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                u0_16_reuse: Optional[torch.Tensor] = None
                if do_tel:
                    # Run uncompiled raw model on the rare telemetry steps (<0.5%) -> zero Dynamo graph breaks!
                    if want_u0_16:
                        logits, tel, u0_16_reuse = model(images_in, collect_telemetry=True, return_u0_16=True)
                    else:
                        logits, tel = model(images_in, collect_telemetry=True)
                    if plasticity is not None:
                        plasticity.record_telemetry(tel)
                else:
                    if want_u0_16:
                        logits, u0_16_reuse = train_model(images_in, collect_telemetry=False, return_u0_16=True)
                    else:
                        logits = train_model(images_in, collect_telemetry=False)

                loss_ce = soft_target_cross_entropy(logits, soft_targets)
                if t_idx is not None and t_val is not None and not used_mix:
                    loss_kd = offline_topk_kl_loss(logits, t_idx, t_val, temperature=args.distill_temp)
                    loss = (1.0 - args.distill_alpha) * loss_ce + args.distill_alpha * loss_kd
                else:
                    loss = loss_ce

                if regen_head is not None and cur_regen_w > 0.0:
                    if u0_16_reuse is not None and compiled_regen is not None:
                        loss_reg = compiled_regen(u0_16_reuse)
                    else:
                        loss_reg = regen_head(images, student=model, target=(ema.ema if ema is not None else model))
                    loss = loss + cur_regen_w * loss_reg
                    running_regen_t = running_regen_t + loss_reg.detach().float()

                loss_to_backward = loss / float(window_size)

            scaler.scale(loss_to_backward).backward()
            did_opt_step = False
            if (step % grad_accum == 0) or (step == num_batches):
                scaler.unscale_(optimizer)
                live_params = [p for g in optimizer.param_groups for p in g["params"]]
                # Early-step exact NaN/Inf gradient pinpointer (BEFORE clip_grad_norm_ smears NaN!)
                if epoch == start_epoch and step <= 25:
                    bad_grads = []
                    for pname, pp in list(model.named_parameters()) + (
                        [(f"regen.{n}", p) for n, p in regen_head.named_parameters()] if regen_head is not None else []
                    ):
                        if pp.grad is not None and not torch.isfinite(pp.grad).all():
                            bad_grads.append(
                                f"{pname}(max={pp.grad.float().abs().max().item():.2e})"
                            )
                    if bad_grads:
                        raise RuntimeError(
                            f"Non-finite gradient BEFORE clip at Ep {epoch} step {step} | "
                            f"loss={float(loss.detach().item()):.4f} ce={float(loss_ce.detach().item()):.4f} "
                            f"reg={float(loss_reg.detach().item()) if (regen_head is not None and cur_regen_w > 0.0) else 0.0:.4f} | "
                            f"culprits({len(bad_grads)})={bad_grads[:8]}"
                        )
                grad_norm = torch.nn.utils.clip_grad_norm_(live_params, max_norm=2.0)
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        f"\n  [NaN Guard @ Ep {epoch:03d} step={step}] Skipping non-finite grad_norm={grad_norm.item()} "
                        f"(loss={float(loss.detach().item()):.4f})",
                        flush=True,
                    )
                else:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1
                    did_opt_step = True
                    if ema is not None:
                        ema.update(model)

            running_loss_t = running_loss_t + loss.detach().float()
            t_done = time.perf_counter()
            gpu_ms_sum += (t_done - t_got) * 1000.0
            t_iter = t_done

            is_log_point = (step == 1) or (step % log_interval == 0) or (step == num_batches)
            if is_log_point:
                cum_loss_val = float(running_loss_t.item())
                if not math.isfinite(cum_loss_val):
                    with torch.no_grad():
                        dbg = model.solve_field(images_in[:4])
                        st_info = " ".join(
                            f"s{i}:max={f.float().abs().max().item():.2e}/fin={bool(torch.isfinite(f).all())}"
                            for i, f in enumerate(dbg["fields"])
                        )
                    raise RuntimeError(
                        f"Non-finite loss at Ep {epoch} step {step} | "
                        f"ce={float(loss_ce.detach().item()):.4f} | "
                        f"reg={float(loss_reg.detach().item()) if (regen_head is not None and cur_regen_w > 0.0) else 0.0:.4f} | "
                        f"{st_info}"
                    )
                avg_l = cum_loss_val / step

                # Continuous Intra-Epoch Autopoietic Self-Evolution (reuses this sync -> 0 extra CUDA sync!)
                if plasticity is not None and plasticity.continuous_mode and did_opt_step:
                    delta_steps = max(1, step - prev_loss_step)
                    win_avg_loss = (cum_loss_val - prev_running_loss) / float(delta_steps)
                    prev_running_loss = cum_loss_val
                    prev_loss_step = step
                    plasticity.record_step_loss(win_avg_loss, num_steps=max(1, delta_steps // grad_accum))
                    ev_step = plasticity.maybe_evolve_step(
                        global_step=global_step,
                        epoch=epoch,
                        model=model,
                        optimizer=optimizer,
                        ema=ema,
                    )
                    if ev_step is not None:
                        # Safely re-wrap torch.compile ONLY when architecture shapes actually mutated
                        if use_compile and any(
                            not a.startswith(("homeostasis_stable", "baldwin_assimilate")) for a in ev_step.actions
                        ):
                            train_model, compiled_regen = _rebuild_compiled()
                        plasticity.save_history(save_dir / "plasticity_history.json")
                        pre = "\r" if is_tty else ""
                        eol = "\033[K" if is_tty else ""
                        ev_msg = (
                            f"[Autopoietic Evolution @ Ep {epoch:03d} step={global_step:,d} | "
                            f"{ev_step.phase.upper()} | {ev_step.trigger}] "
                            f"actions={', '.join(ev_step.actions)} | "
                            f"total={ev_step.total_params:,d}/{ev_step.envelope_budget:,d} "
                            f"(cap {cfg.max_total_params:,d}, {ev_step.gflops:.3f}G) | {model.config.summary()}"
                        )
                        print(f"{pre}  {ev_msg}{eol}", flush=True)
                        _append_log(f"  {ev_msg}")

                if is_tty:
                    elapsed = t_done - t0
                    rate = step / max(elapsed, 1e-6)
                    eta = max(0, num_batches - step) / max(rate, 1e-6)
                    bar = render_bar(step, num_batches, width=20)
                    cur_lr = optimizer.param_groups[0]["lr"]
                    d_ms = data_ms_sum / step
                    g_ms = gpu_ms_sum / step
                    reg_str = f" reg={float(running_regen_t.item()) / step:.3f}" if regen_head else ""
                    print(
                        f"\rEpoch {epoch:03d}/{args.epochs:03d} {bar} {rate:.1f}it/s "
                        f"(d={d_ms:.0f}ms g={g_ms:.0f}ms) eta={format_duration(eta)} "
                        f"lr={cur_lr:.2e} loss={avg_l:.4f}{reg_str}\033[K",
                        end="",
                        flush=True,
                    )
                elif step == 1 or step % max(100, log_interval * 5) == 0 or step == num_batches:
                    elapsed = t_done - t0
                    rate = step / max(elapsed, 1e-6)
                    eta = max(0, num_batches - step) / max(rate, 1e-6)
                    d_ms = data_ms_sum / step
                    g_ms = gpu_ms_sum / step
                    print(
                        f"Epoch {epoch:03d}/{args.epochs:03d} [{step}/{num_batches}] {rate:.1f}it/s "
                        f"(d={d_ms:.0f}ms g={g_ms:.0f}ms) eta={format_duration(eta)} loss={avg_l:.4f}",
                        flush=True,
                    )

        train_loss = float(running_loss_t.item()) / max(actual_steps, 1)
        regen_loss_ep = float(running_regen_t.item()) / max(actual_steps, 1) if regen_head is not None else 0.0

        # Validation Top-1 & Top-5
        eval_model = ema.ema if ema is not None else model
        eval_model.eval()
        top1_c, top5_c, tot_v, vloss_sum = 0, 0, 0, 0.0
        k5 = min(5, num_classes)
        num_val_batches = max(1, math.ceil(len(val_ds) / args.batch_size)) if use_shards else max(1, len(val_loader))
        val_log_interval = 10 if num_val_batches >= 50 else 1
        with torch.no_grad():
            for vstep, batch in enumerate(val_loader, start=1):
                images = batch[0].to(device, non_blocking=pin)
                if use_gpu_aug:
                    images = gpu_aug(images, is_train=False)
                if use_channels_last:
                    images = images.to(memory_format=torch.channels_last)
                targets = batch[1].to(device, non_blocking=pin)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = eval_model(images)
                    vloss = F.cross_entropy(logits.float(), targets)
                vloss_sum += float(vloss.item()) * images.shape[0]
                _, topk_pred = logits.topk(k5, dim=1, largest=True, sorted=True)
                ck = topk_pred.eq(targets.unsqueeze(1))
                top1_c += int(ck[:, 0].sum().item())
                top5_c += int(ck.any(dim=1).sum().item())
                tot_v += int(targets.numel())
                if is_tty and (vstep == 1 or vstep % val_log_interval == 0 or vstep == num_val_batches):
                    vbar = render_bar(vstep, num_val_batches, width=16)
                    print(
                        f"\rEpoch {epoch:03d}/{args.epochs:03d} Val {vbar} Top1={100.0 * top1_c / max(tot_v, 1):.2f}%\033[K",
                        end="",
                        flush=True,
                    )

        val_top1 = top1_c / max(tot_v, 1)
        val_top5 = top5_c / max(tot_v, 1)
        val_loss = vloss_sum / max(tot_v, 1)

        dt = time.perf_counter() - t0
        done_ep = max(1, epoch - start_epoch + 1)
        rem_eta = ((time.perf_counter() - t_train_start) / done_ep) * max(0, args.epochs - epoch)
        ep_lr = float(optimizer.param_groups[0]["lr"])
        ep_params = int(model.total_parameter_count())
        ep_gflops = float(model.estimate_gflops(args.img_size))
        ep_dna = model.config.summary()
        is_new_best = val_top1 >= best_top1
        if is_new_best:
            best_top1 = val_top1

        prefix = "\r" if is_tty else ""
        eol = "\033[K" if is_tty else ""
        ep_line = (
            f"Epoch {epoch:03d}/{args.epochs:03d} ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
            f"lr={ep_lr:.2e} | loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"Top1={val_top1*100:.2f}% | Top5={val_top5*100:.2f}% | Best={best_top1*100:.2f}% | "
            f"params={ep_params:,d} ({ep_gflops:.3f}G)"
        )
        print(f"{prefix}{ep_line}{eol}", flush=True)
        _append_log(f"{ep_line} | {ep_dna}")
        _append_metrics_csv(
            ep=epoch,
            lr_val=ep_lr,
            tr_loss=train_loss,
            reg_l=regen_loss_ep,
            v_loss=val_loss,
            v_t1=val_top1,
            v_t5=val_top5,
            b_t1=best_top1,
            n_params=ep_params,
            gf=ep_gflops,
            ep_sec=dt,
            dna_str=ep_dna,
        )

        # Save checkpoints BEFORE ontogenetic mutation so best_morphopde.pt matches evaluated weights!
        last_ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "pde_config": model.config.to_dict(),
            "num_classes": num_classes,
            "val_top1": val_top1,
            "val_top5": val_top5,
            "best_top1": best_top1,
            "ema_updates": ema.updates if ema is not None else 0,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": eval_model.state_dict(),
            "backbone_state_dict": eval_model.backbone_state_dict(),
            "regen_head_state_dict": regen_head.state_dict() if regen_head is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "plasticity_state": plasticity.state_dict() if plasticity is not None else None,
        }
        torch.save(last_ckpt, save_dir / "last_morphopde.pt")

        if is_new_best:
            torch.save(
                {
                    "epoch": epoch,
                    "pde_config": model.config.to_dict(),
                    "num_classes": num_classes,
                    "val_top1": val_top1,
                    "val_top5": val_top5,
                    "model_state_dict": eval_model.state_dict(),
                    "backbone_state_dict": eval_model.backbone_state_dict(),
                },
                save_dir / "best_morphopde.pt",
            )

        # Refresh publication-grade training & evolution plots every 10 epochs and at final epoch
        if epoch % 10 == 0 or epoch == args.epochs:
            _try_export_plots()

        # Fixed-epoch milestone fallback (only active when --fixed-milestones is requested)
        if plasticity is not None and not plasticity.continuous_mode:
            event = plasticity.maybe_evolve(epoch, model=model, optimizer=optimizer, ema=ema)
            if event is not None:
                if use_compile and any(
                    not a.startswith(("homeostasis_stable", "baldwin_assimilate")) for a in event.actions
                ):
                    train_model, compiled_regen = _rebuild_compiled()
                plasticity.save_history(save_dir / "plasticity_history.json")
                ev_msg = (
                    f"[Ontogenetic Plasticity @ Ep {epoch:03d} | {event.phase.upper()}] "
                    f"actions={', '.join(event.actions)} | total={event.total_params:,d}/{cfg.max_total_params:,d} "
                    f"({event.gflops:.3f}G) | {model.config.summary()}"
                )
                print(f"  {ev_msg}", flush=True)
                _append_log(f"  {ev_msg}")

    (save_dir / "final_pde_config.json").write_text(model.config.to_json(), encoding="utf-8")
    _try_export_plots()
    done_msg = (
        f"MorphoPDENet training complete! Best Val Top-1 = {best_top1*100:.2f}% | "
        f"Final Params = {model.total_parameter_count():,d} ({model.estimate_gflops(args.img_size):.3f}G) | "
        f"Final DNA: {model.config.summary()} | Saved: {save_dir / 'best_morphopde.pt'} | "
        f"Logs: {log_txt_path} | Plots: {save_dir / 'plots'}"
    )
    print(f"\n{done_msg}", flush=True)
    _append_log(done_msg)


if __name__ == "__main__":
    main()
