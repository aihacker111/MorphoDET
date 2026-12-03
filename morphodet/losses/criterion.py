"""End-to-end SetCriterion for MorphoDet v1.0.

Implements five paper-backed supervision mechanisms:
1. Matchability-Aware Loss (MAL, DEIM CVPR 2025, arXiv:2412.04234) for clean
   classification gradient across low, medium, and high-IoU matches
2. L1 + Generalized IoU Loss (bounding box localization)
3. Global Optimal Localization Self-Distillation (GO-LSD, D-FINE ICLR 2025,
   arXiv:2410.13842) distilling final FDR box distributions down to earlier steps
4. Vitality / Apoptosis Map Loss supervising Top-K survival on stride-16
5. DEQDet Equilibrium Contraction Regularizer (arXiv:2308.09564) stabilizing
   iterative cellular fixed points for adaptive test-time compute
6. Contrastive Denoising (CDN) positive + hard-negative supervision
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.losses.box_ops import (
    box_cxcywh_to_xyxy,
    elementwise_box_iou,
    elementwise_generalized_box_iou,
)
from morphodet.losses.matcher import HungarianMatcher


def matchability_aware_loss(
    inputs: torch.Tensor,
    target_score: torch.Tensor,
    pos_mask: torch.Tensor,
    num_boxes: float | torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Matchability-Aware Loss (DEIM, arXiv:2412.04234) normalized by ``num_boxes``.

    Unlike Varifocal Loss (which down-weights positives by ``y``, starving medium-IoU matches),
    MAL sets the continuous target probability to ``y^gamma`` with unit positive weight while
    retaining focal negative suppression ``alpha * p^gamma``.
    """
    inputs = inputs.float()
    target_score = target_score.float()
    prob = inputs.sigmoid()
    pos_f = pos_mask.to(torch.float32)
    scaled_target = torch.where(pos_mask, target_score.clamp(0.0, 1.0).pow(gamma), torch.zeros_like(target_score))
    weight = pos_f + alpha * (prob**gamma) * (1.0 - pos_f)
    bce = F.binary_cross_entropy_with_logits(inputs, scaled_target, reduction="none")
    denom = num_boxes.clamp(min=1.0) if isinstance(num_boxes, torch.Tensor) else max(float(num_boxes), 1.0)
    return (bce * weight).sum() / denom


# Backward-compatible alias used by DenseO2MAuxHead
varifocal_loss = matchability_aware_loss


def go_lsd_loss(
    early_dist_logits: torch.Tensor,
    final_dist_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Global Optimal Localization Self-Distillation (D-FINE, arXiv:2410.13842).

    Distills the final agent step's sharpened FDR box distribution back into earlier
    steps via KL divergence (0 extra inference parameters).
    """
    t = max(temperature, 1e-3)
    log_p_early = F.log_softmax(early_dist_logits.float() / t, dim=-1)
    p_final = F.softmax(final_dist_logits.detach().float() / t, dim=-1)
    return F.kl_div(log_p_early, p_final, reduction="batchmean") * (t * t)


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
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    gx = grid_x.unsqueeze(0)  # [1, gh, gw]
    gy = grid_y.unsqueeze(0)
    for b, tgt in enumerate(targets):
        boxes = tgt["boxes"].to(device=device, dtype=torch.float32)
        if boxes.numel() == 0:
            continue
        xyxy = box_cxcywh_to_xyxy(boxes)  # [M, 4]
        x1 = xyxy[:, 0:1, None]
        y1 = xyxy[:, 1:2, None]
        x2 = xyxy[:, 2:3, None]
        y2 = xyxy[:, 3:4, None]
        cx = boxes[:, 0:1, None]
        cy = boxes[:, 1:2, None]
        sigma_x = torch.clamp(boxes[:, 2:3, None] * 0.5, min=1.0 / grid_w)
        sigma_y = torch.clamp(boxes[:, 3:4, None] * 0.5, min=1.0 / grid_h)

        inside = (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)
        gauss = torch.exp(-0.5 * (((gx - cx) / sigma_x) ** 2 + ((gy - cy) / sigma_y) ** 2))
        obj_mask = torch.where(inside, torch.ones_like(gauss), gauss)  # [M, gh, gw]
        heatmap[b, 0] = obj_mask.amax(dim=0)

    return heatmap


class MorphoDetCriterion(nn.Module):
    """Multi-task v1.0 criterion (MAL + L1 + GIoU + GO-LSD + Vitality + Equilibrium + CDN)."""

    def __init__(
        self,
        num_classes: int = 80,
        weight_cls: float = 2.0,
        weight_l1: float = 5.0,
        weight_giou: float = 2.0,
        weight_vitality: float = 2.0,
        weight_aux: float = 0.5,
        weight_dn: float = 1.0,
        weight_lsd: float = 0.25,
        weight_eq: float = 0.05,
        matcher: Optional[HungarianMatcher] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.weight_cls = weight_cls
        self.weight_l1 = weight_l1
        self.weight_giou = weight_giou
        self.weight_vitality = weight_vitality
        self.weight_aux = weight_aux
        self.weight_dn = weight_dn
        self.weight_lsd = weight_lsd
        self.weight_eq = weight_eq
        self.matcher = matcher if matcher is not None else HungarianMatcher()

    def _compute_detection_losses(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        num_boxes: float,
    ) -> Tuple[Dict[str, torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        pred_logits = pred_logits.float()
        pred_boxes = pred_boxes.float()
        indices = self.matcher(pred_logits, pred_boxes, targets)
        device = pred_logits.device
        b, n, c = pred_logits.shape

        target_scores = torch.zeros((b, n, c), dtype=torch.float32, device=device)
        pos_mask = torch.zeros((b, n, c), dtype=torch.bool, device=device)
        src_boxes_list = []
        tgt_boxes_list = []

        for bi, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            src_idx = src_idx.to(device)
            tgt_idx = tgt_idx.to(device)
            s_boxes = pred_boxes[bi, src_idx]
            t_boxes = targets[bi]["boxes"][tgt_idx].to(device=device, dtype=torch.float32)
            t_labels = targets[bi]["labels"][tgt_idx].to(device=device, dtype=torch.int64)

            with torch.no_grad():
                ious, _ = elementwise_box_iou(box_cxcywh_to_xyxy(s_boxes), box_cxcywh_to_xyxy(t_boxes))
                quality = (0.25 + 0.75 * ious.clamp(0.0, 1.0)).to(torch.float32)

            target_scores[bi, src_idx, t_labels] = quality
            pos_mask[bi, src_idx, t_labels] = True
            src_boxes_list.append(s_boxes)
            tgt_boxes_list.append(t_boxes)

        loss_cls = matchability_aware_loss(pred_logits, target_scores, pos_mask, num_boxes=num_boxes)

        if src_boxes_list:
            src_boxes = torch.cat(src_boxes_list, dim=0)
            tgt_boxes = torch.cat(tgt_boxes_list, dim=0)
            loss_l1 = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / max(num_boxes, 1.0)
            giou = elementwise_generalized_box_iou(
                box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes)
            )
            loss_giou = (1.0 - giou).sum() / max(num_boxes, 1.0)
        else:
            zero = pred_boxes.sum() * 0.0
            loss_l1 = zero
            loss_giou = zero

        return {"loss_cls": loss_cls, "loss_l1": loss_l1, "loss_giou": loss_giou}, indices

    def _compute_dn_step_loss(
        self,
        dn_logits: torch.Tensor,
        dn_boxes: torch.Tensor,
        dn_target_boxes: torch.Tensor,
        dn_target_labels: torch.Tensor,
        dn_pos_mask: torch.Tensor,
        dn_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        dn_logits = dn_logits.float()
        dn_boxes = dn_boxes.float()
        dn_target_boxes = dn_target_boxes.float()
        valid_logits = dn_logits[dn_valid_mask]
        if valid_logits.numel() == 0:
            return dn_logits.sum() * 0.0

        pos_in_valid = dn_pos_mask[dn_valid_mask]
        num_pos = pos_in_valid.sum().to(torch.float32).clamp(min=1.0)

        target_scores = torch.zeros_like(valid_logits, dtype=torch.float32)
        pos_mask_cls = torch.zeros_like(valid_logits, dtype=torch.bool)

        pos_pred_boxes = dn_boxes[dn_pos_mask]
        pos_tgt_boxes = dn_target_boxes[dn_pos_mask]
        pos_labels = dn_target_labels[dn_pos_mask]

        if pos_pred_boxes.numel() > 0:
            with torch.no_grad():
                ious, _ = elementwise_box_iou(
                    box_cxcywh_to_xyxy(pos_pred_boxes), box_cxcywh_to_xyxy(pos_tgt_boxes)
                )
                quality = (0.25 + 0.75 * ious.clamp(0.0, 1.0)).to(torch.float32)
            pos_rows = torch.where(pos_in_valid)[0]
            target_scores[pos_rows, pos_labels] = quality
            pos_mask_cls[pos_rows, pos_labels] = True

            loss_l1 = F.l1_loss(pos_pred_boxes, pos_tgt_boxes, reduction="sum") / num_pos
            giou = elementwise_generalized_box_iou(
                box_cxcywh_to_xyxy(pos_pred_boxes), box_cxcywh_to_xyxy(pos_tgt_boxes)
            )
            loss_giou = (1.0 - giou).sum() / num_pos
        else:
            loss_l1 = valid_logits.sum() * 0.0
            loss_giou = valid_logits.sum() * 0.0

        loss_cls = matchability_aware_loss(valid_logits, target_scores, pos_mask_cls, num_boxes=num_pos)
        return self.weight_cls * loss_cls + self.weight_l1 * loss_l1 + self.weight_giou * loss_giou

    def forward(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Compute total loss and per-component breakdown."""
        num_boxes = max(float(sum(len(t["labels"]) for t in targets)), 1.0)
        device = outputs["pred_logits"].device

        # Primary Hunter Agent step losses
        main_losses, main_indices = self._compute_detection_losses(
            outputs["pred_logits"], outputs["pred_boxes"], targets, num_boxes
        )

        # Vitality / Apoptosis supervision loss (FP32 AMP-safe)
        vitality_logits = outputs["vitality_logits"].float()
        _, _, gh, gw = vitality_logits.shape
        vitality_target = build_vitality_target(targets, gh, gw, device=device)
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

        # DEQDet Fixed-Point Equilibrium Contraction Regularizer (0 inference cost)
        eq_res = outputs.get("equilibrium_residual")
        if eq_res is not None and self.weight_eq > 0.0:
            eq_res = eq_res.float()
            losses["loss_eq"] = eq_res
            total = total + self.weight_eq * eq_res

        # Auxiliary losses + D-FINE GO-LSD self-distillation on intermediate agent steps
        aux_outputs = outputs.get("aux_outputs", [])
        final_dist = outputs.get("pred_dist_logits")
        if aux_outputs and self.weight_aux > 0.0:
            aux_total = torch.tensor(0.0, device=device)
            lsd_total = torch.tensor(0.0, device=device)
            lsd_count = 0

            for aux_out in aux_outputs:
                aux_l, _ = self._compute_detection_losses(
                    aux_out["pred_logits"], aux_out["pred_boxes"], targets, num_boxes
                )
                aux_total = aux_total + (
                    self.weight_cls * aux_l["loss_cls"]
                    + self.weight_l1 * aux_l["loss_l1"]
                    + self.weight_giou * aux_l["loss_giou"]
                )

                # GO-LSD: distill final step's FDR box distribution to earlier matched positives
                early_dist = aux_out.get("pred_dist_logits")
                if early_dist is not None and final_dist is not None and self.weight_lsd > 0.0:
                    early_pos = []
                    final_pos = []
                    for bi, (src_idx, _) in enumerate(main_indices):
                        if src_idx.numel() > 0:
                            si = src_idx.to(device)
                            early_pos.append(early_dist[bi, si].reshape(-1, early_dist.shape[-1]))
                            final_pos.append(final_dist[bi, si].reshape(-1, final_dist.shape[-1]))
                    if early_pos:
                        lsd_total = lsd_total + go_lsd_loss(
                            torch.cat(early_pos, dim=0), torch.cat(final_pos, dim=0)
                        )
                        lsd_count += 1

            aux_total = aux_total / len(aux_outputs)
            losses["loss_aux"] = aux_total
            total = total + self.weight_aux * aux_total

            if lsd_count > 0:
                loss_lsd = lsd_total / lsd_count
                losses["loss_lsd"] = loss_lsd
                total = total + self.weight_lsd * loss_lsd

        # Contrastive Denoising (CDN) loss (training-only)
        dn_outputs = outputs.get("dn_outputs")
        if dn_outputs is not None and self.weight_dn > 0.0:
            dn_loss = self._compute_dn_step_loss(
                dn_outputs["pred_logits"],
                dn_outputs["pred_boxes"],
                dn_outputs["dn_target_boxes"],
                dn_outputs["dn_target_labels"],
                dn_outputs["dn_pos_mask"],
                dn_outputs["dn_valid_mask"],
            )
            dn_aux = dn_outputs.get("aux_outputs", [])
            if dn_aux and self.weight_aux > 0.0:
                dn_aux_sum = torch.tensor(0.0, device=device)
                for aux_step in dn_aux:
                    dn_aux_sum = dn_aux_sum + self._compute_dn_step_loss(
                        aux_step["pred_logits"],
                        aux_step["pred_boxes"],
                        dn_outputs["dn_target_boxes"],
                        dn_outputs["dn_target_labels"],
                        dn_outputs["dn_pos_mask"],
                        dn_outputs["dn_valid_mask"],
                    )
                dn_loss = dn_loss + self.weight_aux * (dn_aux_sum / len(dn_aux))
            losses["loss_dn"] = dn_loss
            total = total + self.weight_dn * dn_loss

        losses["loss_total"] = total
        return losses
