#!/usr/bin/env python3
"""Train MorphoDet on Synthetic PoC or COCO-format datasets with optional Teacher Distillation."""

from __future__ import annotations

import argparse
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
from morphodet.losses import FrozenTeacherDistiller, MorphoDetCriterion, SyntheticTeacher
from morphodet.models.detector import MorphoDet
from morphodet.utils.config import load_config
from morphodet.utils.metrics import compute_simple_map50, count_parameters
from morphodet.utils.visualization import save_morphology_debug_plot


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MorphoDet organism.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "morphodet_nano.yaml"))
    parser.add_argument("--genome-json", type=str, default="", help="Optional evolved genome JSON file")
    parser.add_argument("--dataset", type=str, choices=["synthetic", "coco"], default="synthetic")
    parser.add_argument("--train-images", type=str, default="", help="COCO train images directory")
    parser.add_argument("--train-ann", type=str, default="", help="COCO train annotation JSON")
    parser.add_argument("--val-images", type=str, default="", help="COCO val images directory")
    parser.add_argument("--val-ann", type=str, default="", help="COCO val annotation JSON")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--img-size", type=int, default=0, help="Override config img_size if > 0")
    parser.add_argument("--distill", action="store_true", help="Enable Frozen Teacher Distillation")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default=str(ROOT / "outputs" / "train"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    lw = train_cfg.get("loss_weights", {})

    img_size = args.img_size if args.img_size > 0 else int(model_cfg.get("img_size", 320))
    device = select_device(args.device)

    if args.dataset == "synthetic":
        num_classes = 5
        train_ds = SyntheticDetectionDataset(num_samples=128, img_size=img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticDetectionDataset(num_samples=32, img_size=img_size, num_classes=num_classes, seed=777)
    else:
        if not (args.train_images and args.train_ann and args.val_images and args.val_ann):
            raise ValueError("--train-images, --train-ann, --val-images, and --val-ann are required for coco")
        train_ds = COCOFormatDataset(args.train_images, args.train_ann, img_size=img_size, augment=True)
        val_ds = COCOFormatDataset(args.val_images, args.val_ann, img_size=img_size, augment=False)
        num_classes = train_ds.num_classes

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=detection_collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=detection_collate_fn
    )

    if args.genome_json:
        genome = MorphoGenome.from_json(Path(args.genome_json).read_text(encoding="utf-8"))
    else:
        genome = MorphoGenome.from_dict(model_cfg.get("genome", {}))

    model = MorphoDet(genome=genome, num_classes=num_classes).to(device)
    total_params, _ = count_parameters(model)
    print(
        f"Training MorphoDet (id={genome.genome_id()}) | params={total_params:,d} "
        f"| img={img_size} | classes={num_classes} | device={device}"
    )

    criterion = MorphoDetCriterion(
        num_classes=num_classes,
        weight_cls=float(lw.get("cls", 2.0)),
        weight_l1=float(lw.get("l1", 5.0)),
        weight_giou=float(lw.get("giou", 2.0)),
        weight_vitality=float(lw.get("vitality", 2.0)),
        weight_aux=float(lw.get("aux", 0.5)),
    )

    distiller: Optional[FrozenTeacherDistiller] = None
    params_to_opt = list(model.parameters())
    if args.distill:
        teacher = SyntheticTeacher(out_channels=128).to(device)
        distiller = FrozenTeacherDistiller(
            teacher=teacher,
            student_channels=genome.channels,
            weight_feature=float(lw.get("distill_feature", 1.0)),
            weight_vitality=float(lw.get("distill_vitality", 0.5)),
        ).to(device)
        params_to_opt += list(distiller.adapter.parameters())
        print("Frozen Teacher Distillation: ENABLED")

    optimizer = torch.optim.AdamW(params_to_opt, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_map = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_vit = 0.0

        for images, targets in train_loader:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images, return_trajectory=(distiller is not None))
            losses = criterion(outputs, targets)
            loss = losses["loss_total"]
            if distiller is not None:
                loss = loss + distiller(images, outputs)["loss_distill"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_to_opt, max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item())
            running_vit += float(losses["loss_vitality"].item())

        scheduler.step()
        train_loss = running_loss / max(len(train_loader), 1)
        train_vit = running_vit / max(len(train_loader), 1)

        # Validation
        model.eval()
        val_preds = []
        val_targets = []
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]
                out = model(images, return_trajectory=False)
                val_loss_sum += float(criterion(out, targets_dev)["loss_total"].item())
                preds = model.predict(images, score_threshold=0.05)
                val_preds.extend(preds)
                val_targets.extend(targets)

        val_loss = val_loss_sum / max(len(val_loader), 1)
        map50 = compute_simple_map50(val_preds, val_targets)
        dt = time.perf_counter() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s) | "
            f"train_loss={train_loss:.4f} (vit={train_vit:.4f}) | "
            f"val_loss={val_loss:.4f} | val_mAP50={map50:.4f}",
            flush=True,
        )

        if map50 >= best_map:
            best_map = map50
            ckpt = {
                "epoch": epoch,
                "genome": genome.to_dict(),
                "num_classes": num_classes,
                "model_state_dict": model.state_dict(),
                "val_map50": map50,
            }
            torch.save(ckpt, save_dir / "best_morphodet.pt")

    # Save morphology debug plot on a validation sample
    try:
        model.eval()
        sample_img, sample_tgt = val_ds[0]
        with torch.no_grad():
            sample_out = model(sample_img.unsqueeze(0).to(device), return_trajectory=False)
        plot_path = save_dir / "morphology_debug.png"
        save_morphology_debug_plot(
            sample_img,
            sample_out,
            save_path=plot_path,
            score_threshold=0.15,
            gt_boxes=sample_tgt["boxes"],
        )
        print(f"Saved morphology visualization to {plot_path}")
    except Exception as exc:
        print(f"Skipped visualization: {exc}")

    print(f"\nTraining complete. Best val mAP@50 = {best_map:.4f}. Saved to {save_dir / 'best_morphodet.pt'}")


if __name__ == "__main__":
    main()
