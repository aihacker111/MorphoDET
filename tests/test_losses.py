"""Unit tests for box operations, HungarianMatcher, MorphoDetCriterion, and Distillation."""

import torch

from morphodet.genome import MorphoGenome
from morphodet.losses import (
    DenseO2MAuxHead,
    FrozenTeacherDistiller,
    HungarianMatcher,
    MorphoDetCriterion,
    SyntheticTeacher,
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    generalized_box_iou,
)
from morphodet.models.detector import MorphoDet


def test_box_roundtrip_and_giou():
    boxes = torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.2, 0.3, 0.1, 0.2]])
    xyxy = box_cxcywh_to_xyxy(boxes)
    back = box_xyxy_to_cxcywh(xyxy)
    assert torch.allclose(boxes, back, atol=1e-6)

    giou = generalized_box_iou(xyxy, xyxy)
    assert torch.allclose(torch.diag(giou), torch.ones(2), atol=1e-5)
    assert giou.min().item() >= -1.0 - 1e-5


def test_matcher_and_criterion_with_empty_and_nonempty_targets():
    genome = MorphoGenome(channels=48, fine_stem_channels=16, num_agents=32, agent_steps=2)
    model = MorphoDet(genome=genome, num_classes=5)
    criterion = MorphoDetCriterion(num_classes=5)

    images = torch.randn(2, 3, 128, 128)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.8, 0.15, 0.15]]),
            "labels": torch.tensor([1, 3], dtype=torch.int64),
        },
        {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.int64),
        },
    ]

    outputs = model(images, return_trajectory=True, targets=targets, use_cdn=True, num_dn_groups=2)
    assert outputs["dn_outputs"] is not None
    assert outputs["pred_dist_logits"].shape == (2, 32, 4, 8)
    assert "equilibrium_residual" in outputs
    losses = criterion(outputs, targets)
    assert "loss_dn" in losses
    assert "loss_eq" in losses
    assert "loss_lsd" in losses
    assert torch.isfinite(losses["loss_total"])
    assert torch.isfinite(losses["loss_dn"])
    assert torch.isfinite(losses["loss_eq"])
    assert torch.isfinite(losses["loss_lsd"])
    assert losses["loss_total"].item() > 0.0

    # Dense O2M training-only aux head + Distillation loss
    o2m_head = DenseO2MAuxHead(in_channels=genome.channels, num_classes=5)
    o2m_losses = o2m_head(outputs["foveated_features"], targets)
    assert torch.isfinite(o2m_losses["loss_o2m"])

    teacher = SyntheticTeacher(out_channels=64)
    distiller = FrozenTeacherDistiller(teacher=teacher, student_channels=genome.channels)
    d_losses = distiller(images, outputs)
    assert torch.isfinite(d_losses["loss_distill"])

    total = losses["loss_total"] + o2m_losses["loss_o2m"] + d_losses["loss_distill"]
    total.backward()
    assert distiller.adapter.weight.grad is not None
    assert o2m_head.cls_head.weight.grad is not None


def test_hungarian_matcher_exact_assignment():
    matcher = HungarianMatcher()
    pred_logits = torch.full((1, 4, 3), -5.0)
    pred_logits[0, 2, 1] = 5.0
    pred_boxes = torch.tensor([[[0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2], [0.2, 0.8, 0.1, 0.1]]])
    targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "labels": torch.tensor([1])}]
    indices = matcher(pred_logits, pred_boxes, targets)
    src_idx, tgt_idx = indices[0]
    assert src_idx.tolist() == [2]
    assert tgt_idx.tolist() == [0]
