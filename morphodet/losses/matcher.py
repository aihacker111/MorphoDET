"""1-to-1 Hungarian Bipartite Matcher for NMS-free Competitive Hunter Agents."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from morphodet.losses.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """Computes optimal 1-to-1 assignment between N predicted agents and M ground-truth objects."""

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @torch.no_grad()
    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Perform optimal bipartite matching per image in the batch.

        Args:
            pred_logits: ``[B, N, C]`` raw class logits.
            pred_boxes: ``[B, N, 4]`` normalized ``(cx, cy, w, h)`` predictions.
            targets: List of length ``B``, each dict having:
                - ``labels``: ``[M_i]`` int64 class indices in ``[0, C-1]``
                - ``boxes``: ``[M_i, 4]`` normalized ``(cx, cy, w, h)`` GT boxes

        Returns:
            List of ``(pred_indices, target_indices)`` int64 tensor pairs per batch item.
        """
        batch_size = pred_logits.shape[0]
        eps = 1e-6

        # Compute all per-image cost matrices on GPU first, then perform ONE single GPU->CPU sync
        cost_mats: List[torch.Tensor] = []
        sizes: List[int] = []

        for b in range(batch_size):
            tgt_ids = targets[b]["labels"]
            tgt_boxes = targets[b]["boxes"].float()
            m = int(tgt_ids.numel())
            sizes.append(m)
            if m == 0:
                continue

            out_prob = pred_logits[b].float().sigmoid()  # [N, C]
            out_bbox = pred_boxes[b].float()             # [N, 4]

            # Focal classification cost
            neg_cost = (1.0 - self.focal_alpha) * (out_prob**self.focal_gamma) * (
                -(1.0 - out_prob + eps).log()
            )
            pos_cost = self.focal_alpha * ((1.0 - out_prob) ** self.focal_gamma) * (
                -(out_prob + eps).log()
            )
            cost_cls = pos_cost[:, tgt_ids] - neg_cost[:, tgt_ids]  # [N, M]

            # L1 + GIoU geometric cost
            cost_bbox = torch.cdist(out_bbox, tgt_boxes, p=1)
            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_bbox),
                box_cxcywh_to_xyxy(tgt_boxes),
            )

            cost_mats.append(
                self.cost_class * cost_cls
                + self.cost_bbox * cost_bbox
                + self.cost_giou * cost_giou
            )

        if not cost_mats:
            empty = torch.empty(0, dtype=torch.int64)
            return [(empty, empty) for _ in range(batch_size)]

        # Single bulk GPU -> CPU transfer for the entire batch
        all_costs_np = torch.cat(cost_mats, dim=1).detach().cpu().numpy()

        indices: List[Tuple[torch.Tensor, torch.Tensor]] = []
        offset = 0
        for m in sizes:
            if m == 0:
                empty = torch.empty(0, dtype=torch.int64)
                indices.append((empty, empty))
                continue
            cost_np = all_costs_np[:, offset : offset + m]
            offset += m
            row_ind, col_ind = linear_sum_assignment(cost_np)
            indices.append(
                (
                    torch.as_tensor(row_ind, dtype=torch.int64),
                    torch.as_tensor(col_ind, dtype=torch.int64),
                )
            )

        return indices
