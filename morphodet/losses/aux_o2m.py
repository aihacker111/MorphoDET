"""Training-Only Dense One-to-Many (O2M) Auxiliary Head (DEIM / Co-DETR style).

Attached ONLY during training to ``outputs['foveated_features']`` (stride-8) and
completely discarded at inference/ONNX export (**0 extra inference params, 0 extra FLOPs**).

Forces every living cell on the foveated canvas to learn dense, sharp object-boundary
and semantic features via FCOS-style center-sampled One-to-Many positive assignment,
accelerating MorphoCell representation learning dramatically on small and large datasets.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.losses.box_ops import (
    box_cxcywh_to_xyxy,
    elementwise_box_iou,
    elementwise_generalized_box_iou,
)
from morphodet.losses.criterion import varifocal_loss


class DenseO2MAuxHead(nn.Module):
    """Lightweight anchor-free One-to-Many auxiliary supervision head (discarded at inference)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 80,
        weight_cls: float = 1.0,
        weight_box: float = 2.0,
        center_radius_ratio: float = 0.65,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.weight_cls = weight_cls
        self.weight_box = weight_box
        self.center_radius_ratio = center_radius_ratio

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        self.cls_head = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.ltrb_head = nn.Conv2d(in_channels, 4, kernel_size=1)

        prior_prob = 0.01
        nn.init.constant_(self.cls_head.bias, -math.log((1.0 - prior_prob) / prior_prob))
        nn.init.constant_(self.ltrb_head.bias, -1.5)

    def forward(
        self,
        foveated_features: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Compute dense One-to-Many VFL + GIoU + L1 auxiliary loss (FP32 AMP-safe)."""
        b, _, hf, wf = foveated_features.shape
        device = foveated_features.device
        dtype = torch.float32

        feat = self.stem(foveated_features)
        pred_cls = (
            self.cls_head(feat).permute(0, 2, 3, 1).reshape(b, hf * wf, self.num_classes).float()
        )
        pred_ltrb = (
            torch.sigmoid(self.ltrb_head(feat).float()).permute(0, 2, 3, 1).reshape(b, hf * wf, 4)
        )

        # Normalized cell centers [H*W, 2]
        ys = (torch.arange(hf, device=device, dtype=dtype) + 0.5) / float(hf)
        xs = (torch.arange(wf, device=device, dtype=dtype) + 0.5) / float(wf)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        cell_x = gx.reshape(-1)  # [HW]
        cell_y = gy.reshape(-1)  # [HW]

        # Decode predicted xyxy boxes from LTRB offsets around each cell center
        px1 = (cell_x.unsqueeze(0) - pred_ltrb[..., 0]).clamp(0.0, 1.0)
        py1 = (cell_y.unsqueeze(0) - pred_ltrb[..., 1]).clamp(0.0, 1.0)
        px2 = (cell_x.unsqueeze(0) + pred_ltrb[..., 2]).clamp(0.0, 1.0)
        py2 = (cell_y.unsqueeze(0) + pred_ltrb[..., 3]).clamp(0.0, 1.0)
        pred_xyxy = torch.stack([px1, py1, px2, py2], dim=-1)  # [B, HW, 4]

        target_scores = torch.zeros_like(pred_cls)
        pos_mask = torch.zeros_like(pred_cls, dtype=torch.bool)
        pos_pred_boxes = []
        pos_tgt_boxes = []

        for bi, tgt in enumerate(targets):
            gt_boxes = tgt["boxes"].to(device=device, dtype=dtype)  # [M, 4] cxcywh
            gt_labels = tgt["labels"].to(device=device, dtype=torch.int64)
            m = gt_boxes.shape[0]
            if m == 0:
                continue

            gt_xyxy = box_cxcywh_to_xyxy(gt_boxes)  # [M, 4]
            areas = (gt_boxes[:, 2] * gt_boxes[:, 3]).clamp(min=1e-6)  # [M]

            # Center-sampled positive cells: inside inner (center_radius_ratio * box) OR nearest cell
            half_w = torch.clamp(0.5 * self.center_radius_ratio * gt_boxes[:, 2], min=0.75 / wf)
            half_h = torch.clamp(0.5 * self.center_radius_ratio * gt_boxes[:, 3], min=0.75 / hf)

            in_x = (cell_x[:, None] >= gt_boxes[None, :, 0] - half_w[None, :]) & (
                cell_x[:, None] <= gt_boxes[None, :, 0] + half_w[None, :]
            )
            in_y = (cell_y[:, None] >= gt_boxes[None, :, 1] - half_h[None, :]) & (
                cell_y[:, None] <= gt_boxes[None, :, 1] + half_h[None, :]
            )
            in_box = in_x & in_y  # [HW, M]

            # Assign smallest-area GT object when a cell falls inside multiple objects
            area_mat = torch.where(
                in_box, areas[None, :].expand(hf * wf, m), torch.full((hf * wf, m), 1e9, device=device, dtype=dtype)
            )
            min_area, matched_gt = area_mat.min(dim=1)  # [HW]
            cell_pos = min_area < 1e8  # [HW]

            if not cell_pos.any():
                continue

            pos_cell_idx = torch.where(cell_pos)[0]
            assigned_gt_idx = matched_gt[pos_cell_idx]
            p_boxes = pred_xyxy[bi, pos_cell_idx]
            t_boxes = gt_xyxy[assigned_gt_idx]
            t_labels = gt_labels[assigned_gt_idx]

            with torch.no_grad():
                ious, _ = elementwise_box_iou(p_boxes, t_boxes)
                quality = (0.25 + 0.75 * ious.clamp(0.0, 1.0)).to(dtype)

            target_scores[bi, pos_cell_idx, t_labels] = quality
            pos_mask[bi, pos_cell_idx, t_labels] = True
            pos_pred_boxes.append(p_boxes)
            pos_tgt_boxes.append(t_boxes)

        num_pos = max(float(pos_mask.sum().item()), 1.0)
        loss_cls = varifocal_loss(pred_cls, target_scores, pos_mask, num_boxes=num_pos)

        if pos_pred_boxes:
            pb = torch.cat(pos_pred_boxes, dim=0)
            tb = torch.cat(pos_tgt_boxes, dim=0)
            loss_l1 = F.l1_loss(pb, tb, reduction="sum") / num_pos
            giou = elementwise_generalized_box_iou(pb, tb)
            loss_giou = (1.0 - giou).sum() / num_pos
            loss_box = loss_l1 + loss_giou
        else:
            loss_box = pred_cls.sum() * 0.0

        loss_o2m = self.weight_cls * loss_cls + self.weight_box * loss_box
        return {
            "loss_o2m": loss_o2m,
            "loss_o2m_cls": loss_cls,
            "loss_o2m_box": loss_box,
        }
