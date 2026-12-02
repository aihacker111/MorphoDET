"""Frozen Pretrained Teacher Distillation for Fast Evo-Devo Life Training.

Bridges existing pretrained CNN / ViT foundation models (e.g., DINOv2, ConvNeXt,
ResNet, D-FINE) into MorphoDet's evolutionary inner loop WITHOUT introducing any
CNN/ViT dependency at inference time:
- Feature Trajectory Distillation: aligns MorphoDet's foveated cellular state
  with the teacher's dense semantic feature map via cosine + L2 alignment.
- Vitality Saliency Distillation: transfers the teacher's spatial activation energy
  directly into MorphoDet's Apoptosis Gate so Top-K survival converges rapidly.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseFrozenTeacher(nn.Module):
    """Interface for any frozen CNN/ViT teacher returning ``(feature_map, saliency_map)``."""

    out_channels: int

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class SyntheticTeacher(BaseFrozenTeacher):
    """Lightweight offline deterministic teacher for PoC / unit tests / no-download runs."""

    def __init__(self, out_channels: int = 128) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=4, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1),
        )
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.net(images)  # [B, C_t, H/16, W/16]
        saliency = feat.norm(dim=1, keepdim=True)
        # Min-max normalize saliency per image to [0, 1]
        b = saliency.shape[0]
        flat = saliency.view(b, -1)
        s_min = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        s_max = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        saliency_norm = (saliency - s_min) / (s_max - s_min + 1e-6)
        return feat, saliency_norm


class PretrainedBackboneTeacher(BaseFrozenTeacher):
    """Wraps any pretrained CNN/ViT backbone (torchvision / timm / torch.hub DINOv2).

    Example:
        >>> import torchvision.models as models
        >>> backbone = models.resnet50(weights="DEFAULT")
        >>> # Strip avgpool/fc and wrap with PretrainedBackboneTeacher
    """

    def __init__(self, backbone: nn.Module, out_channels: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.out_channels = out_channels
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(images)
        if isinstance(feat, (tuple, list)):
            feat = feat[-1]
        elif isinstance(feat, dict):
            feat = list(feat.values())[-1]

        saliency = feat.norm(dim=1, keepdim=True)
        b = saliency.shape[0]
        flat = saliency.view(b, -1)
        s_min = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        s_max = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        saliency_norm = (saliency - s_min) / (s_max - s_min + 1e-6)
        return feat, saliency_norm


class FrozenTeacherDistiller(nn.Module):
    """Projects student morphogenetic features to teacher space and computes distillation loss.

    Note: The projection adapter is ONLY instantiated during training and discarded
    at deployment, adding zero parameters and zero FLOPs to edge inference.
    """

    def __init__(
        self,
        teacher: BaseFrozenTeacher,
        student_channels: int,
        weight_feature: float = 1.0,
        weight_vitality: float = 0.5,
    ) -> None:
        super().__init__()
        self.teacher = teacher
        self.weight_feature = weight_feature
        self.weight_vitality = weight_vitality
        self.adapter = nn.Conv2d(student_channels, teacher.out_channels, kernel_size=1, bias=False)

    def forward(
        self,
        images: torch.Tensor,
        student_outputs: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Compute Feature Trajectory + Vitality Saliency distillation losses."""
        with torch.no_grad():
            teacher_feat, teacher_saliency = self.teacher(images)

        # Prefer foveated features if available, else coarse features
        student_feat = student_outputs.get(
            "foveated_features", student_outputs.get("coarse_features")
        )
        if student_feat is None:
            raise ValueError(
                "student_outputs must include 'foveated_features' or 'coarse_features'. "
                "Call model(images, return_trajectory=True)."
            )

        proj_student = self.adapter(student_feat)
        if proj_student.shape[-2:] != teacher_feat.shape[-2:]:
            proj_student = F.interpolate(
                proj_student,
                size=teacher_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # Cosine + L2 normalized feature alignment
        s_norm = F.normalize(proj_student, dim=1)
        t_norm = F.normalize(teacher_feat, dim=1)
        loss_feature = (1.0 - (s_norm * t_norm).sum(dim=1)).mean() + 0.25 * F.mse_loss(
            s_norm, t_norm
        )

        # Align Apoptosis Gate vitality map with teacher spatial energy
        vitality_logits = student_outputs["vitality_logits"]
        if teacher_saliency.shape[-2:] != vitality_logits.shape[-2:]:
            teacher_saliency = F.interpolate(
                teacher_saliency,
                size=vitality_logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        loss_vitality_distill = F.binary_cross_entropy_with_logits(
            vitality_logits, teacher_saliency.clamp(0.0, 1.0)
        )

        loss_distill = (
            self.weight_feature * loss_feature
            + self.weight_vitality * loss_vitality_distill
        )
        return {
            "loss_distill": loss_distill,
            "loss_distill_feature": loss_feature,
            "loss_distill_vitality": loss_vitality_distill,
        }
