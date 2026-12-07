"""Unit tests for box operations, HungarianMatcher, MorphoDetCriterion, and DenseO2MAuxHead."""

import torch

from morphodet.losses import (
    DenseO2MAuxHead,
    HungarianMatcher,
    MorphoDetCriterion,
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    generalized_box_iou,
)
from morphodet.brain import ActiveCortexDetector, LivingCortexConfig


def test_box_roundtrip_and_giou():
    boxes = torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.2, 0.3, 0.1, 0.2]])
    xyxy = box_cxcywh_to_xyxy(boxes)
    back = box_xyxy_to_cxcywh(xyxy)
    assert torch.allclose(boxes, back, atol=1e-6)

    giou = generalized_box_iou(xyxy, xyxy)
    assert torch.allclose(torch.diag(giou), torch.ones(2), atol=1e-5)
    assert giou.min().item() >= -1.0 - 1e-5


def test_matcher_and_criterion_with_empty_and_nonempty_targets():
    cfg = LivingCortexConfig(
        v1_dim=24,
        v2_dim=48,
        cortical_dim=64,
        it_dim=96,
        cortical_grid=8,
        fovea_grid=4,
        num_osc_groups=4,
        osc_dim=4,
        mem_heads=2,
        mem_key_dim=16,
        mem_val_dim=16,
        num_ticks=3,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )
    model = ActiveCortexDetector(config=cfg, num_classes=5)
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

    # Dense O2M training-only aux head
    o2m_head = DenseO2MAuxHead(in_channels=cfg.det_channels, num_classes=5)
    o2m_losses = o2m_head(outputs["foveated_features"], targets)
    assert torch.isfinite(o2m_losses["loss_o2m"])

    total = losses["loss_total"] + o2m_losses["loss_o2m"]
    total.backward()
    assert o2m_head.cls_head.weight.grad is not None


def test_hungarian_matcher_exact_assignment():
    matcher = HungarianMatcher()
    pred_logits = torch.full((1, 4, 3), -5.0)
    pred_logits[0, 2, 1] = 5.0
    pred_boxes = torch.tensor(
        [[[0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2], [0.2, 0.8, 0.1, 0.1]]]
    )
    targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "labels": torch.tensor([1])}]
    indices = matcher(pred_logits, pred_boxes, targets)
    src_idx, tgt_idx = indices[0]
    assert src_idx.tolist() == [2]
    assert tgt_idx.tolist() == [0]


def test_elementwise_giou_and_crowd_memory_safety():
    """Verify O(N) elementwise IoU/GIoU match diag(O(N^2)) and handle huge N_pos / 150-object crowds."""
    from morphodet.losses.box_ops import (
        box_iou,
        elementwise_box_iou,
        elementwise_generalized_box_iou,
    )

    torch.manual_seed(123)
    b1 = box_cxcywh_to_xyxy(torch.rand(32, 4).clamp(0.1, 0.9))
    b2 = box_cxcywh_to_xyxy(torch.rand(32, 4).clamp(0.1, 0.9))

    ew_iou, _ = elementwise_box_iou(b1, b2)
    ew_giou = elementwise_generalized_box_iou(b1, b2)
    assert torch.allclose(ew_iou, torch.diag(box_iou(b1, b2)[0]), atol=1e-6)
    assert torch.allclose(ew_giou, torch.diag(generalized_box_iou(b1, b2)), atol=1e-6)

    # Large N_pos=12000 (would be >6GB if O(N^2)!) must run effortlessly in O(N)
    big1 = box_cxcywh_to_xyxy(torch.rand(12000, 4).clamp(0.1, 0.9))
    big2 = box_cxcywh_to_xyxy(torch.rand(12000, 4).clamp(0.1, 0.9))
    big_giou = elementwise_generalized_box_iou(big1, big2)
    assert big_giou.shape == (12000,)
    assert torch.isfinite(big_giou).all()

    # DenseO2MAuxHead on full-frame object at 80x80 (stride-8 of 640x640)
    o2m = DenseO2MAuxHead(in_channels=32, num_classes=80)
    feat = torch.randn(2, 32, 80, 80, requires_grad=True)
    full_frame_targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.95, 0.95]]), "labels": torch.tensor([0])},
        {"boxes": torch.tensor([[0.5, 0.5, 0.95, 0.95]]), "labels": torch.tensor([1])},
    ]
    o2m_out = o2m(feat, full_frame_targets)
    assert torch.isfinite(o2m_out["loss_o2m"])
    o2m_out["loss_o2m"].backward()
    assert feat.grad is not None

    # 150-object crowd target must bound CDN queries <= 200
    cfg = LivingCortexConfig(
        v1_dim=24,
        v2_dim=48,
        cortical_dim=64,
        it_dim=96,
        cortical_grid=8,
        fovea_grid=4,
        num_osc_groups=4,
        osc_dim=4,
        mem_heads=2,
        mem_key_dim=16,
        mem_val_dim=16,
        num_ticks=3,
        det_channels=48,
        num_agents=32,
        agent_steps=2,
    )
    model = ActiveCortexDetector(config=cfg, num_classes=80)
    crowd_targets = [
        {
            "boxes": torch.rand(150, 4).clamp(0.05, 0.95),
            "labels": torch.randint(0, 80, (150,), dtype=torch.int64),
        }
    ]
    out = model(torch.randn(1, 3, 128, 128), targets=crowd_targets, use_cdn=True, num_dn_groups=3)
    assert out["dn_outputs"] is not None
    assert out["dn_outputs"]["total_dn"] <= 200
