"""End-to-end SetCriterion for MorphoDet.

Combines:
1. Sigmoid Focal Loss (classification, 1-to-1 matched NMS-free agents)
2. L1 + Generalized IoU Loss (bounding box localization)
3. Vitality / Apoptosis Map Loss (supervises the Top-K Apoptosis Gate on stride-16 grid)
4. Auxiliary step supervision across intermediate Hunter Agent iterations
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.losses.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from morphodet.losses.matcher import HungarianMatcher


def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_boxes: float,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Standard RetinaNet / DETR Sigmoid Focal Loss normalized by ``num_boxes``."""
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce_loss * ((1.0 - p_t) ** gamma)
    if alpha >= 0.0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.sum() / max(num_boxes, 1.0)


def build_vitality_target(
    targets: List[Dict[str, torch.Tensor]],
    grid_h: int,
    grid_w: int,
    device: torch.device,
) -> torch.Tensor:
    """Render ground-truth object occupancy heatmap ``[B, 1, grid_h, grid_w]`` for Apoptosis Gate."""
    batch_size = len(targets)
    heatmap = torch.zeros((batch_size, 1, grid_h, grid_w), device=device, dtype=torch.float32)

    ys = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) / float(grid_h)
    xs = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) / float(grid_w)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

    for b, tgt in enumerate(targets):
        boxes = tgt["boxes"]  # [M, 4] cxcywh
        if boxes.numel() == 0:
            continue
        xyxy = box_cxcywh_to_xyxy(boxes)  # [M, 4]
        for m in range(xyxy.shape[0]):
            x1, y1, x2, y2 = xyxy[m]
            cx, cy, bw, bh = boxes[m]
            # Mark cells inside the GT box + smooth center Gaussian so tiny objects are never missed
            inside = (grid_x >= x1) & (grid_x <= x2) & (grid_y >= y1) & (grid_y <= y2)
            sigma_x = torch.clamp(bw * 0.5, min=1.0 / grid_w)
            sigma_y = torch.clamp(bh * 0.5, min=1.0 / grid_h)
            gauss = torch.exp(
                -0.5 * (((grid_x - cx) / sigma_x) ** 2 + ((grid_y - cy) / sigma_y) ** 2)
            )
            obj_mask = torch.where(inside, torch.ones_like(gauss), gauss)
            heatmap[b, 0] = torch.maximum(heatmap[b, 0], obj_mask)

    return heatmap


class MorphoDetCriterion(nn.Module):
    """Multi-task training criterion for MorphoDet."""

    def __init__(
        self,
        num_classes: int = 80,
        weight_cls: float = 2.0,
        weight_l1: float = 5.0,
        weight_giou: float = 2.0,
        weight_vitality: float = 2.0,
        weight_aux: float = 0.5,
        matcher: Optional[HungarianMatcher] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.weight_cls = weight_cls
        self.weight_l1 = weight_l1
        self.weight_giou = weight_giou
        self.weight_vitality = weight_vitality
        self.weight_aux = weight_aux
        self.matcher = matcher if matcher is not None else HungarianMatcher()

    def _compute_detection_losses(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        num_boxes: float,
    ) -> Dict[str, torch.Tensor]:
        indices = self.matcher(pred_logits, pred_boxes, targets)
        device = pred_logits.device
        b, n, c = pred_logits.shape

        # Classification target one-hot matrix [B, N, C]
        target_classes_onehot = torch.zeros((b, n, c), dtype=pred_logits.dtype, device=device)
        src_boxes_list = []
        tgt_boxes_list = []

        for bi, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            src_idx = src_idx.to(device)
            tgt_idx = tgt_idx.to(device)
            tgt_labels = targets[bi]["labels"][tgt_idx]
            target_classes_onehot[bi, src_idx, tgt_labels] = 1.0
            src_boxes_list.append(pred_boxes[bi, src_idx])
            tgt_boxes_list.append(targets[bi]["boxes"][tgt_idx])

        loss_cls = sigmoid_focal_loss(pred_logits, target_classes_onehot, num_boxes=num_boxes)

        if src_boxes_list:
            src_boxes = torch.cat(src_boxes_list, dim=0)
            tgt_boxes = torch.cat(tgt_boxes_list, dim=0)
            loss_l1 = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / max(num_boxes, 1.0)
            giou = torch.diag(
                generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes))
            )
            loss_giou = (1.0 - giou).sum() / max(num_boxes, 1.0)
        else:
            zero = pred_boxes.sum() * 0.0
            loss_l1 = zero
            loss_giou = zero

        return {"loss_cls": loss_cls, "loss_l1": loss_l1, "loss_giou": loss_giou}

    def forward(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Compute total loss and per-component breakdown."""
        num_boxes = float(sum(len(t["labels"]) for t in targets))
        num_boxes = max(num_boxes, 1.0)

        # Primary Hunter Agent step losses
        main_losses = self._compute_detection_losses(
            outputs["pred_logits"], outputs["pred_boxes"], targets, num_boxes
        )

        # Vitality / Apoptosis supervision loss (BCE + soft focal modulation)
        vitality_logits = outputs["vitality_logits"]  # [B, 1, H_c, W_c]
        _, _, gh, gw = vitality_logits.shape
        vitality_target = build_vitality_target(targets, gh, gw, device=vitality_logits.device)
        loss_vitality = F.binary_cross_entropy_with_logits(vitality_logits, vitality_target)

        total = (
            self.weight_cls * main_losses["loss_cls"]
            + self.weight_l1 * main_losses["loss_l1"]
            + self.weight_giou * main_losses["loss_giou"]
            + self.weight_vitality * loss_vitality
        )

        losses: Dict[str, torch.Tensor] = {
            **main_losses,
            "loss_vitality": loss_vitality,
        }

        # Auxiliary losses on intermediate agent steps
        aux_outputs = outputs.get("aux_outputs", [])
        if aux_outputs and self.weight_aux > 0.0:
            aux_total = torch.tensor(0.0, device=vitality_logits.device)
            for aux_out in aux_outputs:
                aux_l = self._compute_detection_losses(
                    aux_out["pred_logits"], aux_out["pred_boxes"], targets, num_boxes
                )
                aux_step = (
                    self.weight_cls * aux_l["loss_cls"]
                    + self.weight_l1 * aux_l["loss_l1"]
                    + self.weight_giou * aux_l["loss_giou"]
                )
                aux_total = aux_total + aux_step
            aux_total = aux_total / len(aux_outputs)
            losses["loss_aux"] = aux_total
            total = total + self.weight_aux * aux_total

        losses["loss_total"] = total
        return losses
