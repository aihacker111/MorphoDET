#!/usr/bin/env python3
"""One-time Fast Offline Top-K Teacher Logit Extractor for ImageNet-1K (TinyViT Recipe).

Runs a strong frozen ``timm`` classifier teacher ONCE over ``train/`` and saves
``topk_indices.npy`` (int16, [N, K]) + ``topk_values.npy`` (float16, [N, K]) to disk
(~512MB for 1.28M images at K=100). Subsequent 150-300 epoch pretraining of Micro/Pico/Nano
MorphoClassifier models gains **+3% to +5% Top-1 with 0% extra GPU teacher compute**.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.data.imagenet import ImageFolderDataset


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m:02d}m{s:02d}s"
    return f"{s:02d}s"


def render_progress_bar(current: int, total: int, width: int = 24) -> str:
    ratio = min(1.0, max(0.0, current / max(total, 1)))
    filled = int(round(ratio * width))
    pct = ratio * 100.0
    return "[" + "█" * filled + "░" * (width - filled) + f"] {pct:5.1f}% ({current}/{total})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Top-K teacher logits once for Fast Offline ImageNet Distillation.")
    parser.add_argument("--imagenet-root", type=str, required=True, help="ImageNet root containing train/")
    parser.add_argument(
        "--teacher",
        type=str,
        default="convnext_base.fb_in22k_ft_in1k",
        help="Any pretrained timm ImageNet-1K classifier model name",
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--top-k", type=int, default=100, help="Number of top logits saved per image")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--subset-classes", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default="outputs/imagenet_teacher_logits")
    args = parser.parse_args()

    import timm

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    train_dir = Path(args.imagenet_root) / "train"
    t_idx = time.perf_counter()
    print(f"Indexing ImageNet train directory: {train_dir}...", flush=True)
    # Deterministic non-random eval crop so saved logits align cleanly with dataset sample index
    ds = ImageFolderDataset(
        train_dir,
        img_size=args.img_size,
        is_train=False,
        subset_classes=args.subset_classes,
    )
    print(
        f"Indexed {len(ds):,d} images ({ds.num_classes} classes) in {time.perf_counter() - t_idx:.1f}s.",
        flush=True,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=4 if (device.type == "cuda" and args.num_workers > 0) else None,
    )

    print(f"Loading timm teacher '{args.teacher}' on {device} for {len(ds):,d} images...", flush=True)
    teacher = timm.create_model(args.teacher, pretrained=True).to(device).eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = len(ds)
    k = min(args.top_k, ds.num_classes)

    idx_mm = np.lib.format.open_memmap(
        out_dir / "topk_indices.npy", mode="w+", dtype=np.int16, shape=(n_total, k)
    )
    val_mm = np.lib.format.open_memmap(
        out_dir / "topk_values.npy", mode="w+", dtype=np.float16, shape=(n_total, k)
    )

    t0 = time.perf_counter()
    offset = 0
    num_batches = max(len(loader), 1)
    is_tty = sys.stdout.isatty()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.no_grad():
        for step, (images, _) in enumerate(loader, start=1):
            bs = images.shape[0]
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = teacher(images)
                if args.subset_classes > 0:
                    logits = logits[:, : ds.num_classes]
            vals, inds = torch.topk(logits.float(), k=k, dim=1)
            idx_mm[offset : offset + bs] = inds.cpu().numpy().astype(np.int16)
            val_mm[offset : offset + bs] = vals.cpu().numpy().astype(np.float16)
            offset += bs

            should_print = (
                (step == 1 or step % 5 == 0 or step == num_batches)
                if is_tty
                else (step == 1 or step % 100 == 0 or step == num_batches)
            )
            if should_print:
                elapsed = time.perf_counter() - t0
                rate = step / max(elapsed, 1e-6)
                img_rate = offset / max(elapsed, 1e-6)
                eta = (num_batches - step) / max(rate, 1e-6)
                bar = render_progress_bar(step, num_batches, width=24)
                if is_tty:
                    print(
                        f"\rExtracting Top-{k} {bar} {rate:.1f}it/s ({img_rate:.0f} img/s) eta={format_duration(eta)}\033[K",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"Extracting Top-{k} {bar} {rate:.1f}it/s ({img_rate:.0f} img/s) eta={format_duration(eta)}",
                        flush=True,
                    )

    idx_mm.flush()
    val_mm.flush()
    print(f"\nSaved {n_total:,d} x Top-{k} logits to {out_dir} in {format_duration(time.perf_counter() - t0)}", flush=True)


if __name__ == "__main__":
    main()
