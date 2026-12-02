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
    assert distiller.coarse_adapter.weight.grad is not None
    assert o2m_head.cls_head.weight.grad is not None


def test_dinov3_and_dinov2_style_teacher_adapters():
    """Verify DINOv3 (patch16 + 4 register tokens / x_norm_patchtokens) and DINOv2 (patch14) wrappers."""
    import pytest
    import torch.nn as nn
    from morphodet.losses import PretrainedBackboneTeacher, build_teacher

    # Mock DINOv3 Hub backbone returning dict['x_norm_patchtokens'] at patch16
    class MockDINOv3Hub(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, 64, kernel_size=16, stride=16)

        def forward_features(self, x):
            feat = self.proj(x)  # [B, 64, H/16, W/16]
            return {"x_norm_patchtokens": feat.flatten(2).transpose(1, 2)}

    # Mock DINOv3 HuggingFace backbone returning [B, 1(CLS) + 4(reg) + H/16*W/16, 64]
    class MockDINOv3HF(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, 64, kernel_size=16, stride=16)

        def forward(self, x):
            feat = self.proj(x).flatten(2).transpose(1, 2)
            prefix = torch.zeros(x.shape[0], 5, 64, device=x.device)  # 1 CLS + 4 registers
            return {"last_hidden_state": torch.cat([prefix, feat], dim=1)}

    # Mock DINOv2 patch-14 backbone (requires auto-resizing 128 -> 126 = 9*14)
    class MockDINOv2Patch14(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, 48, kernel_size=14, stride=14)

        def forward_features(self, x):
            assert x.shape[-2] % 14 == 0 and x.shape[-1] % 14 == 0
            feat = self.proj(x)
            return {"x_norm_patchtokens": feat.flatten(2).transpose(1, 2)}

    x = torch.rand(2, 3, 128, 128)
    t_v3_hub = PretrainedBackboneTeacher(MockDINOv3Hub(), out_channels=64, patch_size=16, num_prefix_tokens=5)
    f1, s1 = t_v3_hub(x)
    assert f1.shape == (2, 64, 8, 8)
    assert s1.shape == (2, 1, 8, 8)
    assert all(not p.requires_grad for p in t_v3_hub.parameters())

    t_v3_hf = PretrainedBackboneTeacher(MockDINOv3HF(), out_channels=64, patch_size=16, num_prefix_tokens=5)
    f2, s2 = t_v3_hf(x)
    assert f2.shape == (2, 64, 8, 8)
    assert s2.shape == (2, 1, 8, 8)

    t_v2 = PretrainedBackboneTeacher(MockDINOv2Patch14(), out_channels=48, patch_size=14, num_prefix_tokens=1)
    f3, s3 = t_v2(x)
    assert f3.shape == (2, 48, 9, 9)  # 128 -> 126 = 9 * 14
    assert s3.shape == (2, 1, 9, 9)

    assert build_teacher("synthetic").out_channels == 128
    with pytest.raises(ValueError):
        build_teacher("unknown_teacher_xyz")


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
