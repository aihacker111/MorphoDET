"""Visualization helpers for MorphoDet vitality maps, surviving tiles, and detections."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from morphodet.losses.box_ops import box_cxcywh_to_xyxy


def save_morphology_debug_plot(
    image: torch.Tensor,
    outputs: Dict[str, torch.Tensor],
    save_path: str | Path,
    score_threshold: float = 0.25,
    gt_boxes: Optional[torch.Tensor] = None,
) -> None:
    """Save a 3-panel visualization: (1) Image + Boxes, (2) Vitality Map, (3) Surviving Top-K Tiles.

    Requires ``matplotlib`` (optional dependency).
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    img_np = image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()
    h, w, _ = img_np.shape

    vitality = torch.sigmoid(outputs["vitality_logits"][0, 0]).detach().cpu().numpy()
    ht, wt = outputs["tile_grid_hw"]
    mask_flat = torch.zeros(ht * wt)
    mask_flat[outputs["top_indices"][0].detach().cpu()] = 1.0
    tile_mask = mask_flat.view(1, 1, ht, wt)
    tile_mask_up = F.interpolate(tile_mask, size=(h, w), mode="nearest")[0, 0].numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: Image + predicted & GT boxes
    axes[0].imshow(img_np)
    axes[0].set_title("Competitive Hunter Detections")
    probs = torch.sigmoid(outputs["pred_logits"][0])
    scores, labels = probs.max(dim=-1)
    boxes_xyxy = box_cxcywh_to_xyxy(outputs["pred_boxes"][0]).detach().cpu()

    for b_idx in range(boxes_xyxy.shape[0]):
        if float(scores[b_idx]) < score_threshold:
            continue
        x1, y1, x2, y2 = boxes_xyxy[b_idx].tolist()
        rect = patches.Rectangle(
            (x1 * w, y1 * h),
            (x2 - x1) * w,
            (y2 - y1) * h,
            linewidth=1.5,
            edgecolor="lime",
            facecolor="none",
        )
        axes[0].add_patch(rect)
        axes[0].text(
            x1 * w,
            max(0, y1 * h - 3),
            f"c{int(labels[b_idx])}:{float(scores[b_idx]):.2f}",
            color="lime",
            fontsize=7,
            bbox={"facecolor": "black", "alpha": 0.5, "pad": 1},
        )
    if gt_boxes is not None:
        gt_xyxy = box_cxcywh_to_xyxy(gt_boxes.detach().cpu())
        for b_idx in range(gt_xyxy.shape[0]):
            x1, y1, x2, y2 = gt_xyxy[b_idx].tolist()
            rect = patches.Rectangle(
                (x1 * w, y1 * h),
                (x2 - x1) * w,
                (y2 - y1) * h,
                linewidth=1.2,
                linestyle="--",
                edgecolor="cyan",
                facecolor="none",
            )
            axes[0].add_patch(rect)
    axes[0].axis("off")

    # Panel 2: Vitality Heatmap
    axes[1].imshow(vitality, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title("Coarse Vitality Map (Objectness)")
    axes[1].axis("off")

    # Panel 3: Apoptosis Surviving Top-K Fovea Overlay
    axes[2].imshow(img_np)
    axes[2].imshow(tile_mask_up, cmap="Greens", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[2].set_title("Apoptosis Survivors (Top-K Foveated Tiles)")
    axes[2].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
