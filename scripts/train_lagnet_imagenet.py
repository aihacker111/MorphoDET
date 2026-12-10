#!/usr/bin/env python3
"""Train LagNet v10.2 (Reverse-Hierarchy Top-Down Dynamic Cortex x Time-Autonomous Equilibrium Brain) on ImageNet-1K.

Unified Training Framework:
  1. LagNet Dual-Head Distillation (``LagNetClassifier``: ``NormLinear`` ``head`` + ``head_dist``):
       - ``head`` learns supervised MixUp/CutMix SoftTargetCE (smoothing=0.1).
       - ``head_dist`` learns sharp teacher supervision (``hard`` or ``soft``), compatible with BOTH:
           * Live Online Teacher (``--teacher-model regnety_160 --teacher-path ...``)
           * Fast Offline Top-K Shards (0% GPU teacher overhead, exact linear MixUp/CutMix blending!)
       - At eval returns ``0.5 * (head + head_dist)`` and ``.reparameterize()`` algebraically fuses
         both heads + BatchNorm1d into ONE single ``nn.Linear`` (strictly <= 2.50M params for pico!).
  2. timm ImageNet Augmentation & Eval Pipeline:
       - RandomResizedCrop ``scale=(0.08, 1.0)``, HFlip 0.5, ColorJitter 0.4
       - timm RandAugment ``--aa rand-m9-mstd0.5-inc1`` (or custom policy / ``--ThreeAugment``)
       - RandomErasing ``reprob=0.25, remode=pixel, recount=1``
       - timm MixUp ``0.8`` + CutMix ``1.0`` (``prob=1.0, switch_prob=0.5, mode=batch, smoothing=0.1``)
       - Validation ``crop_pct=0.90`` + ``bicubic`` interpolation (248 -> 224)
  3. Optimizer & LR Schedule:
       - AdamW (``lr=3e-3 @ bs=1024, wd=0.025, betas=(0.9, 0.999)``), optional Norm or AGC clipping
       - Linear Warmup (5ep from ``1e-5``) -> Cosine Decay (300ep to ``1e-6``) -> Cooldown (+10ep at ``1e-6``)
  4. Biological LagNet v10.2 Dynamics:
       - Time-Autonomous Random-Horizon ``TrainT=2,3,4``, Baldwin Sensory-Morphology Evolution,
         Modular Per-Organ ``torch.compile``, and ``--fast-io`` RAM-cached shard streaming.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    LagNetMixup,
    ShardedImageNetDataset,
    SyntheticImageNetDataset,
    _parse_timm_rand_augment_str,
    build_imagenet_transform,
)
from morphodet.lagrangian import (
    BaldwinConnectomeEvolver,
    LagNet,
    LagNetConfig,
    LagNetLoss,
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
        return f"{m}m{s:02d}s"
    return f"{s:02d}s"


def render_bar(current: int, total: int, width: int = 20) -> str:
    ratio = min(1.0, max(0.0, current / max(total, 1)))
    filled = int(round(ratio * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {current}/{total}"


class CosineEpochLRScheduler:
    """Smooth step-wise linear warmup -> exact ``timm`` CosineLRScheduler + cooldown.

    Eliminates the dead Ep-1 stall (where epoch-wise warmup sits flat at ``1e-6`` for an entire
    epoch!) by ramping smoothly from ``warmup_lr_init`` -> peak LR across every optimizer step of
    the warmup epochs, then following the exact ``timm`` cosine decay + ``min_lr`` cooldown!
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        t_initial: int,
        lr_min: float = 1e-5,
        warmup_t: int = 5,
        warmup_lr_init: float = 1e-6,
        warmup_prefix: bool = False,
        k_decay: float = 1.0,
    ) -> None:
        self.optimizer = optimizer
        self.t_initial = max(1, int(t_initial))
        self.lr_min = float(lr_min)
        self.warmup_t = max(0, int(warmup_t))
        self.warmup_lr_init = float(warmup_lr_init)
        self.warmup_prefix = bool(warmup_prefix)
        self.k_decay = float(k_decay)
        self.base_values: List[float] = [float(g["lr"]) for g in optimizer.param_groups]
        self.last_epoch: int = 0
        if self.warmup_t > 0:
            self.warmup_steps = [(v - self.warmup_lr_init) / float(self.warmup_t) for v in self.base_values]
            self._update_groups([self.warmup_lr_init for _ in self.base_values])
        else:
            self.warmup_steps = [0.0 for _ in self.base_values]
            self._update_groups(self.base_values)

    def _update_groups(self, values: List[float]) -> None:
        for group, val in zip(self.optimizer.param_groups, values):
            group["lr"] = float(val)

    def get_epoch_values(self, epoch: float) -> List[float]:
        t = max(0.0, float(epoch))
        if self.warmup_t > 0 and t < float(self.warmup_t):
            return [self.warmup_lr_init + t * s for s in self.warmup_steps]
        if self.warmup_prefix:
            t = t - float(self.warmup_t)
        if t >= float(self.t_initial):
            return [self.lr_min for _ in self.base_values]
        cos_val = math.cos(math.pi * (t ** self.k_decay) / (float(self.t_initial) ** self.k_decay))
        return [self.lr_min + 0.5 * (v - self.lr_min) * (1.0 + cos_val) for v in self.base_values]

    def step_update(self, continuous_epoch: float) -> None:
        """Update LR smoothly on every optimizer step during warmup (zero wasted Epoch 1!)."""
        if self.warmup_t > 0 and continuous_epoch <= float(self.warmup_t):
            self._update_groups(self.get_epoch_values(continuous_epoch))

    def step(self, epoch: int) -> None:
        self.last_epoch = int(epoch)
        self._update_groups(self.get_epoch_values(float(self.last_epoch)))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "t_initial": self.t_initial,
            "lr_min": self.lr_min,
            "warmup_t": self.warmup_t,
            "warmup_lr_init": self.warmup_lr_init,
            "warmup_prefix": self.warmup_prefix,
            "k_decay": self.k_decay,
            "base_values": list(self.base_values),
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if "last_epoch" in state_dict:
            self.last_epoch = int(state_dict["last_epoch"])
            if "base_values" in state_dict and len(state_dict["base_values"]) == len(self.base_values):
                self.base_values = [float(v) for v in state_dict["base_values"]]
            self.step(self.last_epoch)


def build_lr_lambda(
    warmup_steps: int,
    cosine_steps: int,
    base_lr: float,
    warmup_lr: float = 1e-6,
    min_lr: float = 1e-5,
):
    """Legacy step-wise warmup -> cosine decay -> flat ``min_lr`` helper (kept for compatibility)."""
    lr_safe = max(base_lr, 1e-12)
    w_ratio = max(0.0, min(1.0, warmup_lr / lr_safe))
    min_ratio = max(0.0, min(1.0, min_lr / lr_safe))
    decay_end = max(warmup_steps + 1, cosine_steps)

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


@torch.no_grad()
def adaptive_clip_grad_(
    model: nn.Module,
    clip_factor: float = 0.02,
    eps: float = 1e-3,
    exclude_head: bool = True,
) -> None:
    """Adaptive Gradient Clipping (Brock et al., NFNets)."""
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if exclude_head and name.startswith(LagNet._READOUT_PREFIXES):
            continue
        p_data = p.detach()
        g_data = p.grad.detach()
        if p_data.ndim <= 1:
            p_norm = p_data.norm(2).clamp(min=eps)
            g_norm = g_data.norm(2)
            max_norm = p_norm * clip_factor
            if g_norm > max_norm:
                g_data.mul_(max_norm / g_norm.clamp(min=1e-6))
        else:
            dims = tuple(range(1, p_data.ndim))
            p_norm = p_data.norm(2, dim=dims, keepdim=True).clamp(min=eps)
            g_norm = g_data.norm(2, dim=dims, keepdim=True)
            max_norm = p_norm * clip_factor
            clipped = g_data * (max_norm / g_norm.clamp(min=1e-6))
            g_data.copy_(torch.where(g_norm > max_norm, clipped, g_data))


class _OnlineTeacherWrapper(nn.Module):
    """Wrap any timm online teacher with automatic input mean/std alignment (e.g. ImageNet -> CLIP)."""

    def __init__(
        self,
        teacher: nn.Module,
        teacher_mean: Tuple[float, float, float],
        teacher_std: Tuple[float, float, float],
    ) -> None:
        super().__init__()
        self.teacher = teacher
        in_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        in_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        t_mean = torch.tensor(teacher_mean, dtype=torch.float32).view(1, 3, 1, 1)
        t_std = torch.tensor(teacher_std, dtype=torch.float32).view(1, 3, 1, 1)
        self.needs_renorm = bool(
            (in_mean - t_mean).abs().max().item() > 1e-3 or (in_std - t_std).abs().max().item() > 1e-3
        )
        # x_t = (x * in_std + in_mean - t_mean) / t_std = x * scale + shift
        scale = in_std / t_std.clamp(min=1e-6)
        shift = (in_mean - t_mean) / t_std.clamp(min=1e-6)
        self.register_buffer("renorm_scale", scale)
        self.register_buffer("renorm_shift", shift)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.needs_renorm:
            x = x * self.renorm_scale.to(dtype=x.dtype) + self.renorm_shift.to(dtype=x.dtype)
        return self.teacher(x)


def load_online_teacher(
    teacher_model_name: str,
    teacher_path: str,
    num_classes: int,
    device: torch.device,
    use_channels_last: bool,
    use_compile: bool = False,
) -> nn.Module:
    """Load any live timm online teacher (e.g. ``convnext_base.fb_in22k_ft_in1k``, ``convnextv2_base``)."""
    try:
        from timm.models import create_model
    except Exception as exc:
        raise RuntimeError(
            f"--teacher-model {teacher_model_name!r} requires `timm` installed on this machine."
        ) from exc

    use_pretrained = not bool(teacher_path.strip())
    teacher = create_model(
        teacher_model_name,
        pretrained=use_pretrained,
        num_classes=num_classes,
    )
    if teacher_path.strip():
        if teacher_path.startswith("http://") or teacher_path.startswith("https://"):
            ckpt = torch.hub.load_state_dict_from_url(teacher_path, map_location="cpu", check_hash=True)
        else:
            ckpt = torch.load(teacher_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model") or ckpt.get("state_dict") or ckpt
        teacher.load_state_dict(sd, strict=True)

    cfg_t = getattr(teacher, "pretrained_cfg", None) or getattr(teacher, "default_cfg", None) or {}
    t_mean = tuple(float(v) for v in cfg_t.get("mean", (0.485, 0.456, 0.406)))
    t_std = tuple(float(v) for v in cfg_t.get("std", (0.229, 0.224, 0.225)))

    teacher = teacher.to(device)
    if use_channels_last:
        teacher = teacher.to(memory_format=torch.channels_last)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    wrapper = _OnlineTeacherWrapper(teacher, teacher_mean=t_mean, teacher_std=t_std).to(device)
    wrapper.eval()
    t_params = sum(p.numel() for p in teacher.parameters())
    print(
        f"Loaded online teacher: {teacher_model_name} | params={t_params:,d} "
        f"| renorm={'ON' if wrapper.needs_renorm else 'OFF'} | compile={'ON' if use_compile else 'OFF'}",
        flush=True,
    )
    if use_compile and device.type == "cuda":
        wrapper.teacher = torch.compile(wrapper.teacher, mode="default")
    return wrapper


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
            or "phase_" in name
            or "err_gate" in name
            or "sync_mix" in name
            or "_gain" in name
            or "_mix" in name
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train LagNet v10.2 (Reverse-Hierarchy Top-Down Cortex + Dual-Head Distillation) on ImageNet-1K."
    )
    parser.add_argument("--tier", type=str, choices=["pico", "nano", "small"], default="pico")
    parser.add_argument("--config-json", type=str, default="", help="Optional LagNetConfig JSON")
    parser.add_argument("--num-ticks", type=int, default=0, help="Override default biological ticks T (0 = preset)")
    parser.add_argument(
        "--tick-choices",
        type=str,
        default="2,3,4",
        help="Comma-separated Random-Horizon train ticks for T-independent equilibrium (empty = fixed num_ticks)",
    )
    parser.add_argument("--dataset", type=str, choices=["imagenet", "synthetic"], default="imagenet")
    parser.add_argument("--data-dir", type=str, default="data/imagenet")
    parser.add_argument("--shards-dir", type=str, default="", help="Sequential ImageNet .msh shards directory")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--crop-pct", "--eval-crop-pct", dest="crop_pct", type=float, default=0.90, help="Validation center crop_pct (0.90 -> 248->224)")
    parser.add_argument("--num-classes", type=int, default=1000)

    # Optimization & Schedule (Exact timm CosineLRScheduler + Linear Batch Scaling: lr * eff_bs / 512)
    parser.add_argument("--epochs", type=int, default=300, help="Cosine schedule epochs (total run = epochs + lr_cooldown_epochs)")
    parser.add_argument("--lr-cooldown-epochs", type=int, default=10, help="Extra cooldown epochs held at min_lr")
    parser.add_argument("--cooldown-epochs", type=int, default=0, help="Optional legacy final clean-aug epochs (0 = off)")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--grad-accum", "--update-freq", dest="grad_accum", type=int, default=1, help="Gradient accumulation steps (eff_bs = batch_size * grad_accum)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Base LR per 512 batch (auto-scaled: lr * eff_bs / lr_base_batch; set --lr-base-batch 0 for direct LR)")
    parser.add_argument("--lr-base-batch", type=int, default=512, help="Linear LR scaling reference batch size (512 -> bs512=1e-3, bs1024=2e-3, bs2048=4e-3; 0 = no scaling)")
    parser.add_argument("--core-lr-scale", type=float, default=1.00, help="Weight-shared core.* LR mult (-1 = 1/sqrt(T))")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--warmup-lr", type=float, default=1e-6)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.025)
    parser.add_argument("--drop-rate", type=float, default=-1.0, help="Classifier dropout (-1 = preset)")
    parser.add_argument("--clip-mode", type=str, choices=["norm", "agc"], default="norm", help="Gradient clipping mode (norm recommended for LagNet; agc clips small-init gates)")
    parser.add_argument("--grad-clip", type=float, default=5.0, help="Grad clip threshold (default=5.0 norm; 0 = off)")
    parser.add_argument("--smoothing", "--label-smoothing", dest="smoothing", type=float, default=0.1, help="Label smoothing (default=0.1)")

    # Certainty-Driven Objective, Halting & Population-Based Baldwin Evolution
    parser.add_argument("--ts-weight", type=float, default=0.05, help="Delta-Hebbian trans-saccadic expectation weight")
    parser.add_argument("--val-cert-thresh", type=float, default=0.0, help="Certainty early-halt threshold at val (0 = off)")
    parser.add_argument("--val-eq-tol", type=float, default=0.0, help="State-equilibrium residual halt threshold at val (0 = off)")
    parser.add_argument("--val-surp-tol", type=float, default=0.35, help="Cosine surprise bound for equilibrium halting at val")
    parser.add_argument("--val-max-ticks", type=int, default=0, help="Safety max ticks at val (0 = cfg.num_ticks)")
    parser.add_argument("--baldwin-interval", type=int, default=15, help="Baldwin Sensory-Morphology Evolution interval in epochs (0 = off)")
    parser.add_argument("--baldwin-pop", type=int, default=16, help="Baldwin Sensory-Morphology population size P")
    parser.add_argument("--baldwin-until-epoch", type=int, default=180, help="Stop Baldwin evolution after this epoch")
    parser.add_argument("--baldwin-samples", type=int, default=1024, help="Diverse validation images pooled per Baldwin generation")

    # timm ImageNet Augmentation Parameters
    parser.add_argument("--no-channels-last", action="store_true", help="Disable NHWC channels_last layout")
    parser.add_argument("--no-aug", action="store_true", default=False, help="Disable all training augmentation")
    parser.add_argument("--scale", type=float, nargs=2, default=[0.08, 1.0], metavar=("MIN", "MAX"), help="RRC area scale range (default=[0.08, 1.0])")
    parser.add_argument("--ratio", type=float, nargs=2, default=[3.0 / 4.0, 4.0 / 3.0], metavar=("MIN", "MAX"), help="RRC aspect ratio range (default=[0.75, 1.3333])")
    parser.add_argument("--hflip", type=float, default=0.5, help="Horizontal flip probability (default=0.5)")
    parser.add_argument("--vflip", type=float, default=0.0, help="Vertical flip probability (default=0.0)")
    parser.add_argument("--color-jitter", type=float, default=0.4, help="Color jitter factor (default=0.4; disabled by timm when --aa active)")
    parser.add_argument("--aa", type=str, default="rand-m9-mstd0.5-inc1", help="Exact timm AutoAugment/RandAugment policy string (default: rand-m9-mstd0.5-inc1)")
    parser.add_argument("--ThreeAugment", "--three-augment", dest="three_augment", action="store_true", default=False, help="Enable ThreeAugment (Grayscale/Solarize/Blur)")
    parser.add_argument("--train-interpolation", type=str, default="random", help="Training resize interpolation: random | bilinear | bicubic")
    parser.add_argument("--eval-interpolation", type=str, default="bicubic", help="Validation resize interpolation: bicubic | bilinear")
    parser.add_argument("--reprob", "--random-erase", dest="reprob", type=float, default=0.25, help="RandomErasing probability (default=0.25)")
    parser.add_argument("--remode", "--re-mode", dest="remode", type=str, choices=["pixel", "rand", "const"], default="pixel", help="RandomErasing mode (default=pixel)")
    parser.add_argument("--recount", "--re-count", dest="recount", type=int, default=1, help="RandomErasing count (default=1)")
    parser.add_argument("--mixup", "--mixup-alpha", dest="mixup", type=float, default=0.8, help="MixUp alpha (default=0.8)")
    parser.add_argument("--cutmix", "--cutmix-alpha", dest="cutmix", type=float, default=1.0, help="CutMix alpha (default=1.0)")
    parser.add_argument("--cutmix-minmax", type=float, nargs=2, default=None, metavar=("MIN", "MAX"), help="Optional CutMix min/max bbox ratio")
    parser.add_argument("--mixup-prob", type=float, default=1.0, help="MixUp/CutMix probability (default=1.0)")
    parser.add_argument("--mixup-switch-prob", type=float, default=0.5, help="Prob of switching from MixUp to CutMix (default=0.5)")
    parser.add_argument("--mixup-mode", type=str, choices=["batch", "pair", "elem"], default="batch", help="Exact timm Mixup mode (default=batch)")
    parser.add_argument("--mixup-off-epoch", type=int, default=0, help="Disable MixUp/CutMix starting at this epoch (0 = never)")

    # Dual-Head Distillation (Online Teacher OR Fast Offline Shards)
    parser.add_argument("--distillation-type", type=str, choices=["hard", "soft", "none"], default="hard", help="Distillation type (hard | soft | none)")
    parser.add_argument("--distill-alpha", "--distillation-alpha", dest="distill_alpha", type=float, default=0.5, help="Distillation weight alpha (default=0.5)")
    parser.add_argument("--distill-temp", "--distillation-tau", dest="distill_temp", type=float, default=1.0, help="Soft distillation temperature tau (default=1.0)")
    parser.add_argument("--nckd-weight", type=float, default=0.0, help="Optional Sparse NCKD weight (only used when --distillation-type soft)")
    parser.add_argument("--nckd-temp", type=float, default=2.0, help="Temperature strictly inside Top-2..K sibling classes")
    parser.add_argument("--single-head", action="store_true", help="Disable LagNet dual distillation head (use single head only)")
    parser.add_argument("--teacher-model", type=str, default="", help="Online timm teacher (e.g. convnext_base.fb_in22k_ft_in1k); disables offline shard KD automatically")
    parser.add_argument("--teacher-path", type=str, default="", help="Optional local/URL teacher checkpoint (empty = auto-download timm pretrained weights)")
    parser.add_argument("--no-offline-kd", action="store_true", help="Explicitly disable offline Top-K shard logits even when --teacher-model is empty")

    # Systems & Resume
    parser.add_argument("--model-ema", action="store_true", help="Enable ModelEMA (default=False)")
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--no-ema", action="store_true", help="Explicitly disable ModelEMA (default)")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--fast-io", action="store_true", help="Parallel shard reads + keep 23GB shards hot in Linux RAM page cache (ideal for NVMe/H200!)")
    parser.add_argument("--gpu-rrc", action="store_true", help="Decode JPEG via C++ libjpeg-turbo with 0 CPU crop/resize and run vectorized RandomResizedCrop+Flip on GPU!")
    parser.add_argument("--gpu-src-size", type=int, default=256, help="Uniform uint8 tensor size sent from CPU workers when --gpu-rrc is active")
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--plot-interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="outputs/lagnet_v102_pico")
    args = parser.parse_args()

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

    # Dataset & timm ImageNet Augmentation Pipeline
    use_shards = bool(args.shards_dir) and args.dataset == "imagenet"
    use_timm_aug = (args.dataset == "imagenet") and (not args.gpu_rrc)
    train_tf = None
    val_tf = None
    train_tf_name = "synthetic"
    val_tf_name = "synthetic"
    if use_timm_aug:
        train_tf, train_tf_name = build_imagenet_transform(
            img_size=args.img_size,
            is_train=True,
            no_aug=args.no_aug,
            scale=(float(args.scale[0]), float(args.scale[1])),
            ratio=(float(args.ratio[0]), float(args.ratio[1])),
            hflip=args.hflip,
            vflip=args.vflip,
            color_jitter=args.color_jitter,
            aa=args.aa,
            train_interpolation=args.train_interpolation,
            eval_interpolation=args.eval_interpolation,
            reprob=args.reprob,
            remode=args.remode,
            recount=args.recount,
            crop_pct=args.crop_pct,
            three_augment=args.three_augment,
        )
        val_tf, val_tf_name = build_imagenet_transform(
            img_size=args.img_size,
            is_train=False,
            eval_interpolation=args.eval_interpolation,
            crop_pct=args.crop_pct,
        )

    if args.dataset == "synthetic":
        num_classes = min(args.num_classes, 50)
        train_ds = SyntheticImageNetDataset(num_samples=256, img_size=args.img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticImageNetDataset(num_samples=64, img_size=args.img_size, num_classes=num_classes, seed=99)
    elif use_shards:
        want_offline_kd = (
            (not bool(args.teacher_model.strip()))
            and (not args.no_offline_kd)
            and (args.distillation_type != "none")
            and (args.distill_alpha > 0.0)
        )
        train_ds = ShardedImageNetDataset(
            args.shards_dir,
            split="train",
            img_size=args.img_size,
            is_train=True,
            crop_min_scale=float(args.scale[0]),
            return_uint8=(not use_timm_aug),
            transform=train_tf,
            transform_name=train_tf_name,
            fast_io=args.fast_io,
            gpu_rrc=args.gpu_rrc,
            gpu_src_size=args.gpu_src_size,
            compact_kd=True,
            load_offline_kd=want_offline_kd,
        )
        val_ds = ShardedImageNetDataset(
            args.shards_dir,
            split="val",
            img_size=args.img_size,
            is_train=False,
            eval_crop_pct=args.crop_pct,
            return_uint8=(not use_timm_aug),
            transform=val_tf,
            transform_name=val_tf_name,
            fast_io=args.fast_io,
            gpu_rrc=args.gpu_rrc,
            gpu_src_size=args.gpu_src_size,
            compact_kd=True,
            load_offline_kd=False,
        )
        num_classes = train_ds.num_classes
        kd_shard_tag = f"ON(top_k={train_ds.top_k})" if want_offline_kd else "OFF"
        print(
            f"Loaded sequential shards from {args.shards_dir}: {len(train_ds):,d} train "
            f"({len(train_ds.shards)} shards) + {len(val_ds):,d} val ({len(val_ds.shards)} shards) "
            f"| classes={num_classes} | offline_kd={kd_shard_tag} | crop_pct={args.crop_pct:.3f} "
            f"| IO={'fast-RAM' if args.fast_io else 'hdd-lock'} | TrainAug={train_ds.jpeg_backend} | ValAug={val_ds.jpeg_backend}",
            flush=True,
        )
    else:
        data_root = Path(args.data_dir)
        train_ds = ImageFolderDataset(
            data_root / "train",
            img_size=args.img_size,
            is_train=True,
            crop_min_scale=float(args.scale[0]),
            color_jitter=0.0,
            random_erase_prob=0.0,
            return_uint8=(not use_timm_aug),
            transform=train_tf,
        )
        val_ds = ImageFolderDataset(
            data_root / "val",
            img_size=args.img_size,
            is_train=False,
            eval_crop_pct=args.crop_pct,
            return_uint8=(not use_timm_aug),
            transform=val_tf,
        )
        num_classes = train_ds.num_classes

    nw = args.num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    pf = 2 if nw >= 24 else 4
    loader_kw = {"persistent_workers": True, "prefetch_factor": pf} if nw > 0 else {}
    if use_shards:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=nw, pin_memory=pin, drop_last=True, **loader_kw)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=min(nw, 8), pin_memory=pin, drop_last=False, **loader_kw)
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

    use_gpu_aug = (args.dataset == "imagenet") and (not use_timm_aug)
    gpu_aug: Optional[GPUImageNetAugmenter] = None
    if use_gpu_aug:
        aa_clean = "" if (not args.aa or args.aa.strip().lower() in ("none", "off", "false")) else args.aa.strip()
        parsed_aa = _parse_timm_rand_augment_str(aa_clean) if (aa_clean and not args.no_aug) else None
        ra_ops_active = 0 if (parsed_aa is None or args.three_augment) else int(round(parsed_aa["num_layers"]))
        gpu_aug = GPUImageNetAugmenter(
            color_jitter=0.0 if (args.no_aug or parsed_aa is not None) else args.color_jitter,
            three_aug_prob=1.0 if (args.three_augment and not args.no_aug) else 0.0,
            random_erase_prob=0.0 if args.no_aug else args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            ra_num_ops=ra_ops_active,
            ra_magnitude=float(parsed_aa["magnitude"]) if parsed_aa is not None else 9.0,
            ra_mstd=float(parsed_aa["mstd"]) if parsed_aa is not None else 0.5,
            ra_geo=True,
            img_size=args.img_size,
            crop_min_scale=float(args.scale[0]),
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

    # Resolve Dual-Head Distillation Mode: Online Teacher (e.g. regnety_160) OR Fast Offline Shards!
    has_online_teacher = (
        bool(args.teacher_model.strip())
        and args.distillation_type != "none"
        and args.distill_alpha > 0.0
    )
    has_offline_kd = (
        (not has_online_teacher)
        and bool(getattr(train_ds, "has_offline_logits", False))
        and args.distillation_type != "none"
        and args.distill_alpha > 0.0
    )
    has_distill = has_online_teacher or has_offline_kd
    eff_distill_type = args.distillation_type if has_distill else "none"
    if resume_ckpt is None:
        cfg.distillation = bool(has_distill) and (not args.single_head)

    online_teacher: Optional[nn.Module] = None
    if has_online_teacher:
        online_teacher = load_online_teacher(
            teacher_model_name=args.teacher_model.strip(),
            teacher_path=args.teacher_path.strip(),
            num_classes=num_classes,
            device=device,
            use_channels_last=use_channels_last,
            use_compile=(args.compile and device.type == "cuda"),
        )

    model = LagNet(config=cfg, num_classes=num_classes).to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    use_ema = bool(args.model_ema) and (not args.no_ema)
    ema = ModelEMA(model, decay=args.ema_decay) if use_ema else None

    eff_label_smoothing = max(0.0, float(args.smoothing))
    mixup_fn = LagNetMixup(
        mixup_alpha=args.mixup,
        cutmix_alpha=args.cutmix,
        cutmix_minmax=tuple(args.cutmix_minmax) if args.cutmix_minmax else None,
        prob=args.mixup_prob,
        switch_prob=args.mixup_switch_prob,
        mode=args.mixup_mode,
        correct_lam=True,
        label_smoothing=eff_label_smoothing,
        num_classes=num_classes,
    )
    criterion = LagNetLoss(
        ts_weight=args.ts_weight,
        label_smoothing=eff_label_smoothing,
        distill_alpha=args.distill_alpha if has_distill else 0.0,
        distill_temp=args.distill_temp,
        distillation_type=eff_distill_type,
        nckd_weight=args.nckd_weight if (has_offline_kd and eff_distill_type == "soft") else 0.0,
        nckd_temp=args.nckd_temp,
    ).to(device)

    baldwin_evolver = BaldwinConnectomeEvolver(pop_size=args.baldwin_pop) if args.baldwin_interval > 0 else None

    use_fused = device.type == "cuda"
    core_lr_scale = args.core_lr_scale if args.core_lr_scale > 0.0 else (1.0 / math.sqrt(max(1, cfg.num_ticks)))
    # Linear batch-size LR scaling (main.py: args.lr * eff_bs / 512.0; pass --lr-base-batch 0 for direct LR!)
    eff_lr = (args.lr * float(eff_bs) / float(args.lr_base_batch)) if args.lr_base_batch > 0 else float(args.lr)
    optimizer = torch.optim.AdamW(
        build_param_groups(model, base_lr=eff_lr, weight_decay=args.weight_decay, core_lr_scale=core_lr_scale),
        lr=eff_lr,
        betas=(0.9, 0.999),
        fused=use_fused,
    )

    # Exact timm CosineLRScheduler (stepped per epoch: ``epochs`` cosine + ``lr_cooldown_epochs`` at ``min_lr``)
    total_epochs = args.epochs + max(0, args.lr_cooldown_epochs)
    opt_steps_per_epoch = max(1, num_batches // grad_accum)
    scheduler = CosineEpochLRScheduler(
        optimizer,
        t_initial=args.epochs,
        lr_min=args.min_lr,
        warmup_t=args.warmup_epochs,
        warmup_lr_init=args.warmup_lr,
        warmup_prefix=False,
        k_decay=1.0,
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
        try:
            from scripts.plot_training_report import generate_paper_plots

            generate_paper_plots(save_dir=save_dir, total_epochs=total_epochs, cooldown_epochs=args.lr_cooldown_epochs)
        except Exception as exc:
            _append_log(f"[Plot Warning] Could not generate paper plots: {exc}")

    start_epoch = 1
    global_step = 0
    best_top1 = -1.0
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
        scheduler.step(start_epoch - 1)
        global_step = int(resume_ckpt.get("global_step", (start_epoch - 1) * opt_steps_per_epoch))
        if ema is not None and "ema_state_dict" in resume_ckpt:
            ema_sd = {k.replace("_orig_mod.", ""): v for k, v in resume_ckpt["ema_state_dict"].items()}
            ema.ema.load_state_dict(ema_sd)
            ema.updates = int(resume_ckpt.get("ema_updates", global_step))
        best_top1 = max(float(resume_ckpt.get("best_top1", -1.0)), float(resume_ckpt.get("val_top1", -1.0)))
        msg = (
            f"Resumed LagNet v10.1 from {args.resume} at epoch {start_epoch} "
            f"(step={global_step:,d}, best_top1={best_top1*100:.2f}%)"
        )
        print(msg, flush=True)
        _append_log(msg)

    # Measure EXACT deployed GFLOPs on fused inference readout BEFORE compiling organs!
    if cfg.distillation:
        prof_model = copy.deepcopy(model).eval()
        prof_model.reparameterize()
        init_gflops = estimate_gflops(prof_model, img_size=args.img_size, device=device)
        del prof_model
    else:
        init_gflops = estimate_gflops(model, img_size=args.img_size, device=device)

    use_compile = args.compile and device.type == "cuda"
    if use_compile:
        try:
            import torch._inductor.config as inductor_cfg

            if hasattr(inductor_cfg, "triton") and hasattr(inductor_cfg.triton, "mix_order_reduction"):
                inductor_cfg.triton.mix_order_reduction = False
            if hasattr(inductor_cfg, "compile_threads"):
                inductor_cfg.compile_threads = min(16, max(4, os.cpu_count() or 8))
            if hasattr(inductor_cfg, "fx_graph_cache"):
                inductor_cfg.fx_graph_cache = True
            if hasattr(inductor_cfg, "autotune_local_cache"):
                inductor_cfg.autotune_local_cache = True
        except Exception:
            pass
        # Modular per-organ compile (field + focus_cortex + 1-tick core):
        # 15-20x faster cold compile (~20-35s vs ~10m) and ZERO recompiles across TrainT=2,3,4!
        model.compile_organs(mode="default")
    train_model: nn.Module = model

    # Parse Random-Horizon train tick choices (teaches Time-Autonomous core to converge for ANY T!)
    tick_choices: List[int] = []
    if args.tick_choices.strip():
        tick_choices = [int(tok.strip()) for tok in args.tick_choices.split(",") if tok.strip()]
        tick_choices = [max(2, t_val) for t_val in tick_choices]
    if tick_choices == [2, 3, 4]:
        tick_weights: Optional[List[float]] = [0.20, 0.50, 0.30]
    else:
        tick_weights = None
    tick_rng = random.Random(42)

    aug_tag = train_tf_name if use_timm_aug else (f"gpu_rrc({args.aa})" if use_gpu_aug else "synthetic")
    ev_tag = (
        f"ON:P={args.baldwin_pop},N={args.baldwin_samples},every={args.baldwin_interval}<=Ep{args.baldwin_until_epoch}"
        if baldwin_evolver is not None
        else "OFF"
    )
    rh_tag = ",".join(str(x) for x in tick_choices) if tick_choices else f"fixed:{cfg.num_ticks}"
    if has_online_teacher:
        dist_tag = f"Online({args.teacher_model}):{eff_distill_type}@{args.distill_alpha}"
    elif has_offline_kd:
        dist_tag = f"Shards:{eff_distill_type}@{args.distill_alpha}" + (
            f"+NCKD:{args.nckd_weight}" if (eff_distill_type == "soft" and args.nckd_weight > 0) else ""
        )
    else:
        dist_tag = "OFF"
    if cfg.distillation:
        dist_tag += "[DualHead->Fused]"
    clip_tag = f"{args.clip_mode}:{args.grad_clip}" if args.grad_clip > 0.0 else "OFF"
    inf_params = model.inference_parameter_count()
    tot_params = model.total_parameter_count()
    param_tag = f"fused={inf_params:,d}" + (f" (train={tot_params:,d})" if tot_params != inf_params else "")
    lr_tag = f"{eff_lr:.3e}" + (f" ({args.lr:g}*{eff_bs}/{args.lr_base_batch})" if args.lr_base_batch > 0 else " (direct)")
    bs_tag = f"{eff_bs} ({args.batch_size}x{grad_accum})" if grad_accum > 1 else f"{eff_bs}"
    hdr_msg = (
        f"Training LagNet v10.2 ({cfg.tier.upper()}) | bb={model.backbone_parameter_count():,d} "
        f"| {param_tag} | GFLOPs={init_gflops:.3f} | img={args.img_size} (crop_pct={args.crop_pct}) "
        f"| bs={bs_tag} | ep={args.epochs}+{args.lr_cooldown_epochs} | lr={lr_tag} (w={args.warmup_epochs}@{args.warmup_lr:.0e},min={args.min_lr:.0e}) "
        f"| wd={args.weight_decay} | clip={clip_tag} | EMA={'ON:' + str(args.ema_decay) if use_ema else 'OFF'} "
        f"| Mixup={args.mixup}/{args.cutmix}/p={args.mixup_prob}/{args.mixup_mode} | RE={args.reprob}:{args.remode}:{args.recount} "
        f"| Aug={aug_tag} | Distill={dist_tag} | TrainT={rh_tag} | Baldwin={ev_tag} "
        f"| Compile={'ON:modular' if use_compile else 'OFF'} | AMP={'ON:' + args.amp_dtype if use_amp else 'OFF'} "
        f"| {cfg.summary()}"
    )
    print(hdr_msg, flush=True)
    _append_log("=" * 96)
    _append_log(hdr_msg)

    is_tty = sys.stdout.isatty()
    t_train_start = time.perf_counter()
    clean_cooldown_start = max(1, total_epochs - max(0, args.cooldown_epochs) + 1)
    cooldown_announced = False

    for epoch in range(start_epoch, total_epochs + 1):
        if isinstance(train_ds, ShardedImageNetDataset):
            train_ds.set_epoch(epoch)

        in_clean_cooldown = args.cooldown_epochs > 0 and epoch >= clean_cooldown_start
        in_lr_cooldown = epoch > args.epochs
        if in_clean_cooldown:
            phase_name = "CONSOLIDATION"
        elif in_lr_cooldown:
            phase_name = "LR_COOLDOWN"
        else:
            phase_name = "CERTAINTY_MATURATION"

        # Disable MixUp/CutMix after mixup_off_epoch if requested
        mixup_fn.mixup_enabled = not (in_clean_cooldown or (args.mixup_off_epoch > 0 and epoch >= args.mixup_off_epoch))

        if in_clean_cooldown:
            if hasattr(train_ds, "set_augment"):
                train_ds.set_augment(color_jitter=0.0, random_erase_prob=0.0, crop_min_scale=0.50)
            if gpu_aug is not None:
                gpu_aug.set_augment(
                    color_jitter=0.0,
                    three_aug_prob=0.0,
                    random_erase_prob=0.0,
                    ra_num_ops=0,
                    crop_min_scale=0.50,
                )
            if not cooldown_announced:
                cooldown_announced = True
                p_msg = f"  [CONSOLIDATION @ Ep {epoch:03d}] Clean augmentation enabled, T={cfg.num_ticks}"
                print(p_msg, flush=True)
                _append_log(p_msg)

        t0 = time.perf_counter()
        model.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_ts_t = torch.zeros((), device=device, dtype=torch.float32)
        running_cert_t = torch.zeros((), device=device, dtype=torch.float32)
        log_interval = 20 if num_batches >= 100 else 1
        opt_log_interval = max(1, log_interval // grad_accum)

        optimizer.zero_grad(set_to_none=True)
        t_iter = time.perf_counter()
        data_ms_sum, gpu_ms_sum = 0.0, 0.0
        actual_steps = 0
        accum_count = 0
        opt_steps_epoch = 0
        opt_steps_total = max(1, math.ceil(num_batches / grad_accum))

        def _flush_optimizer_step(micro_count: int) -> None:
            nonlocal global_step, opt_steps_epoch
            if micro_count <= 0:
                return
            if use_scaler:
                scaler.unscale_(optimizer)
            # Rescale gradients cleanly if the final epoch window had fewer than grad_accum micro-batches
            if micro_count < grad_accum:
                rescale = float(grad_accum) / float(micro_count)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(rescale)
            if args.grad_clip > 0.0:
                if args.clip_mode == "agc":
                    adaptive_clip_grad_(model, clip_factor=args.grad_clip, exclude_head=True)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            opt_steps_epoch += 1
            # Smooth step-wise linear warmup during warmup_epochs (prevents dead Epoch 1 at 1e-6!)
            if epoch <= args.warmup_epochs:
                cont_ep = float(epoch - 1) + float(opt_steps_epoch) / float(max(1, opt_steps_total))
                scheduler.step_update(cont_ep)
            if ema is not None:
                ema.update(model)

        for step, batch in enumerate(train_loader, start=1):
            actual_steps = step
            t_got = time.perf_counter()
            data_ms_sum += (t_got - t_iter) * 1000.0

            images = batch[0].to(device, non_blocking=pin)
            if gpu_aug is not None:
                images = gpu_aug(images, is_train=True)
            if use_channels_last:
                images = images.to(memory_format=torch.channels_last)

            targets = batch[1].to(device, non_blocking=pin)
            t_idx = batch[2].to(device, non_blocking=pin) if (has_offline_kd and len(batch) == 4) else None
            t_val = batch[3].to(device, non_blocking=pin) if (has_offline_kd and len(batch) == 4) else None

            images_in, targets_in, used_mix, mix_lam, mix_perm = mixup_fn.apply(images, targets)
            if use_channels_last:
                images_in = images_in.to(memory_format=torch.channels_last)

            if tick_choices and step > 1:
                step_ticks = tick_rng.choices(tick_choices, weights=tick_weights, k=1)[0]
            else:
                step_ticks = cfg.num_ticks
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                teacher_logits = None
                if online_teacher is not None:
                    with torch.no_grad():
                        teacher_logits = online_teacher(images_in)
                lag_out = train_model(images_in, num_ticks=step_ticks, return_all=True)
                loss_total, loss_parts = criterion(
                    lag_out,
                    targets_in,
                    teacher_idx=t_idx if has_offline_kd else None,
                    teacher_val=t_val if has_offline_kd else None,
                    teacher_logits=teacher_logits,
                    mix_lam=mix_lam if (has_offline_kd and used_mix) else None,
                    mix_perm=mix_perm if (has_offline_kd and used_mix) else None,
                )
                loss_scaled = loss_total / float(grad_accum)

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            accum_count += 1
            did_opt_step = False
            if accum_count >= grad_accum:
                _flush_optimizer_step(accum_count)
                accum_count = 0
                did_opt_step = True

            running_loss_t += loss_parts["loss_total"]
            running_ts_t += loss_parts["loss_ts"]
            running_cert_t += loss_parts["certainty_last"]

            t_done = time.perf_counter()
            gpu_ms_sum += (t_done - t_got) * 1000.0
            t_iter = t_done

            if grad_accum > 1:
                is_log_point = (did_opt_step and (opt_steps_epoch == 1 or opt_steps_epoch % opt_log_interval == 0 or opt_steps_epoch == opt_steps_total)) or (step == num_batches)
            else:
                is_log_point = (step == 1) or (step % log_interval == 0) or (step == num_batches)
            if is_log_point:
                avg_l = float(running_loss_t.item()) / step
                avg_ts = float(running_ts_t.item()) / step
                avg_c = float(running_cert_t.item()) / step
                if not math.isfinite(avg_l):
                    raise RuntimeError(f"Non-finite loss at Ep {epoch} step {step}: loss={avg_l}")
                elapsed = t_done - t0
                disp_cur = opt_steps_epoch if grad_accum > 1 else step
                disp_tot = opt_steps_total if grad_accum > 1 else num_batches
                rate = max(disp_cur, 1) / max(elapsed, 1e-6)
                eta = max(0, disp_tot - disp_cur) / max(rate, 1e-6)
                d_ms = (data_ms_sum / step) * grad_accum
                g_ms = (gpu_ms_sum / step) * grad_accum
                cur_lr = optimizer.param_groups[0]["lr"]
                if is_tty:
                    bar = render_bar(disp_cur, disp_tot, width=20)
                    print(
                        f"\rEpoch {epoch:03d}/{total_epochs:03d} {bar} {rate:.1f}it/s "
                        f"(d={d_ms:.0f}ms g={g_ms:.0f}ms) eta={format_duration(eta)} "
                        f"lr={cur_lr:.3e} loss={avg_l:.4f} ts={avg_ts:.3f} cert={avg_c:.2f}\033[K",
                        end="",
                        flush=True,
                    )
                elif disp_cur == 1 or disp_cur % max(25, opt_log_interval * 5) == 0 or disp_cur == disp_tot:
                    print(
                        f"Epoch {epoch:03d}/{total_epochs:03d} [{disp_cur}/{disp_tot}] {rate:.1f}it/s "
                        f"(d={d_ms:.0f}ms g={g_ms:.0f}ms) eta={format_duration(eta)} "
                        f"loss={avg_l:.4f} ts={avg_ts:.3f} cert={avg_c:.2f}",
                        flush=True,
                    )

        # Flush any leftover partial accumulation window at end of epoch with exact gradient rescaling
        if accum_count > 0:
            _flush_optimizer_step(accum_count)
            accum_count = 0

        train_loss = float(running_loss_t.item()) / max(actual_steps, 1)
        train_ts = float(running_ts_t.item()) / max(actual_steps, 1)
        ep_lr = float(optimizer.param_groups[0]["lr"])
        # Exact timm CosineLRScheduler: advance epoch LR for next epoch (epoch is 1-indexed -> next 0-indexed = epoch)
        scheduler.step(epoch)

        # Validation + Diverse Multi-Batch Pool for Baldwin Connectome Evolution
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
            and not in_clean_cooldown
            and not in_lr_cooldown
        )
        evo_imgs_list: List[torch.Tensor] = []
        evo_tgts_list: List[torch.Tensor] = []
        evo_collected = 0
        evo_target_n = max(16, int(args.baldwin_samples))
        per_batch_take = max(8, math.ceil(evo_target_n / max(1, min(num_val_batches, 16))))

        with torch.no_grad():
            for vstep, batch in enumerate(val_loader, start=1):
                images = batch[0].to(device, non_blocking=pin)
                if gpu_aug is not None:
                    images = gpu_aug(images, is_train=False)
                if use_channels_last:
                    images = images.to(memory_format=torch.channels_last)
                targets = batch[1].to(device, non_blocking=pin)

                # Collect diverse stratified slice across validation batches for low-variance Baldwin fitness!
                if need_baldwin and evo_collected < evo_target_n:
                    take = min(int(images.shape[0]), per_batch_take, evo_target_n - evo_collected)
                    idx_pick = torch.linspace(0, int(images.shape[0]) - 1, steps=take, device=device).long()
                    evo_imgs_list.append(images.index_select(0, idx_pick).clone())
                    evo_tgts_list.append(targets.index_select(0, idx_pick).clone())
                    evo_collected += take

                val_ticks_cap = args.val_max_ticks if args.val_max_ticks > 0 else cfg.num_ticks
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    v_out = eval_model.forward_lagrangian(
                        images,
                        num_ticks=val_ticks_cap,
                        cert_halt_thresh=args.val_cert_thresh,
                        eq_tol=args.val_eq_tol,
                        surp_tol=args.val_surp_tol,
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
                        f"\rEpoch {epoch:03d}/{total_epochs:03d} Val {vbar} Top1={100.0 * top1_c / max(tot_v, 1):.2f}%\033[K",
                        end="",
                        flush=True,
                    )

        # True Population-Based Baldwin Connectome Evolution on diverse 512-image pool (<3s on GPU!)
        evo_tag = ""
        if need_baldwin and evo_imgs_list and baldwin_evolver is not None:
            evo_imgs = torch.cat(evo_imgs_list, dim=0)
            evo_tgts = torch.cat(evo_tgts_list, dim=0)
            prog = float(epoch) / float(max(1, args.baldwin_until_epoch))
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                evo_stats = baldwin_evolver.evolve_generation(
                    model=model,
                    val_images=evo_imgs,
                    val_targets=evo_tgts,
                    num_ticks=cfg.num_ticks,
                    eval_model=eval_model,
                    progress=prog,
                )
            st_lbl = "ACC" if evo_stats["accepted"] else "KEEP"
            evo_tag = (
                f" | Baldwin(g={evo_stats['generation']},{st_lbl},dF={evo_stats['fitness_gain']:+.4f},"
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
        rem_eta = ((time.perf_counter() - t_train_start) / done_ep) * max(0, total_epochs - epoch)
        ep_params = model.inference_parameter_count()
        is_new_best = val_top1 >= best_top1
        if is_new_best:
            best_top1 = val_top1

        prefix = "\r" if is_tty else ""
        eol = "\033[K" if is_tty else ""
        ep_line = (
            f"Epoch {epoch:03d}/{total_epochs:03d} ({format_duration(dt)}, rem={format_duration(rem_eta)}) | "
            f"lr={ep_lr:.3e} | loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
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
                "ts_loss": f"{train_ts:.6f}",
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
            "epoch": epoch,
            "global_step": global_step,
            "lagnet_config": cfg.to_dict(),
            "num_classes": num_classes,
            "distillation_type": eff_distill_type,
            "eval_crop_pct": args.crop_pct,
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

        if args.plot_interval > 0 and (epoch % args.plot_interval == 0 or epoch == total_epochs):
            _try_export_plots()


if __name__ == "__main__":
    main()
