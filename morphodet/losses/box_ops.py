"""Bounding box geometric operations (cxcywh <-> xyxy, IoU, GIoU)."""

from __future__ import annotations

from typing import Tuple

import torch


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert ``(cx, cy, w, h)`` boxes to ``(x1, y1, x2, y2)``."""
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert ``(x1, y1, x2, y2)`` boxes to ``(cx, cy, w, h)``."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = (x2 - x1).clamp(min=0.0)
    h = (y2 - y1).clamp(min=0.0)
    return torch.stack([cx, cy, w, h], dim=-1)


def box_area(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    """Compute area of ``[N, 4]`` boxes in ``(x1, y1, x2, y2)`` format."""
    return (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]).clamp(min=0.0) * (
        boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    ).clamp(min=0.0)


def box_iou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute pairwise IoU and Union between ``[N, 4]`` and ``[M, 4]`` xyxy boxes."""
    area1 = box_area(boxes1_xyxy)
    area2 = box_area(boxes2_xyxy)

    lt = torch.max(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])  # [N, M, 2]
    rb = torch.min(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])  # [N, M, 2]

    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=eps)
    return iou, union


def generalized_box_iou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute pairwise Generalized IoU (GIoU) in ``[-1, 1]`` for ``[N, 4]`` and ``[M, 4]`` boxes."""
    iou, union = box_iou(boxes1_xyxy, boxes2_xyxy, eps=eps)

    lt = torch.min(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    rb = torch.max(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])

    wh = (rb - lt).clamp(min=0.0)
    enc_area = wh[:, :, 0] * wh[:, :, 1]
    return iou - (enc_area - union) / enc_area.clamp(min=eps)


def elementwise_box_iou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 1-to-1 elementwise IoU and Union for aligned ``[N, 4]`` pairs in ``O(N)`` memory."""
    area1 = box_area(boxes1_xyxy)
    area2 = box_area(boxes2_xyxy)

    lt = torch.max(boxes1_xyxy[:, :2], boxes2_xyxy[:, :2])
    rb = torch.min(boxes1_xyxy[:, 2:], boxes2_xyxy[:, 2:])

    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, 0] * wh[:, 1]
    union = area1 + area2 - inter
    iou = inter / union.clamp(min=eps)
    return iou, union


def elementwise_generalized_box_iou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute 1-to-1 elementwise GIoU in ``[-1, 1]`` for aligned ``[N, 4]`` pairs in ``O(N)`` memory."""
    iou, union = elementwise_box_iou(boxes1_xyxy, boxes2_xyxy, eps=eps)

    lt = torch.min(boxes1_xyxy[:, :2], boxes2_xyxy[:, :2])
    rb = torch.max(boxes1_xyxy[:, 2:], boxes2_xyxy[:, 2:])

    wh = (rb - lt).clamp(min=0.0)
    enc_area = wh[:, 0] * wh[:, 1]
    return iou - (enc_area - union) / enc_area.clamp(min=eps)


def batched_box_iou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute batched pairwise IoU ``[B, N, M]`` for ``[B, N, 4]`` and ``[B, M, 4]`` xyxy boxes."""
    area1 = (boxes1_xyxy[..., 2] - boxes1_xyxy[..., 0]).clamp(min=0.0) * (
        boxes1_xyxy[..., 3] - boxes1_xyxy[..., 1]
    ).clamp(min=0.0)  # [B, N]
    area2 = (boxes2_xyxy[..., 2] - boxes2_xyxy[..., 0]).clamp(min=0.0) * (
        boxes2_xyxy[..., 3] - boxes2_xyxy[..., 1]
    ).clamp(min=0.0)  # [B, M]

    lt = torch.max(boxes1_xyxy[:, :, None, :2], boxes2_xyxy[:, None, :, :2])  # [B, N, M, 2]
    rb = torch.min(boxes1_xyxy[:, :, None, 2:], boxes2_xyxy[:, None, :, 2:])  # [B, N, M, 2]

    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]  # [B, N, M]
    union = area1[:, :, None] + area2[:, None, :] - inter
    return inter / union.clamp(min=eps)
