"""Frozen Pretrained Teacher Distillation (DINOv3, DINOv2, HuggingFace, timm, Local Checkpoints).

Bridges existing pretrained foundation models (DINOv3 ViT/ConvNeXt, DINOv2, ConvNeXt,
ResNet, Swin, etc.) into MorphoDet's training & MAP-Elites inner loop WITHOUT adding
any CNN/ViT dependency at inference time (**0 extra inference params, 0 extra FLOPs**):

- **Multi-Scale Feature Trajectory Distillation:** Aligns BOTH ``coarse_features``
  (stride-16, exact 1:1 grid alignment with DINOv3 patch-16!) and ``foveated_features``
  (stride-8) with the frozen teacher's dense semantic feature map via cosine + MSE loss.
- **Vitality Saliency Distillation:** Transfers the teacher's normalized spatial
  activation energy directly into MorphoDet's Apoptosis Gate so Top-K survival
  converges rapidly on complex 80-class COCO2017 scenes.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalize_saliency(feat: torch.Tensor) -> torch.Tensor:
    """Compute per-image min-max normalized L2 spatial energy map ``[B, 1, H, W]`` in ``[0, 1]``."""
    saliency = feat.float().norm(dim=1, keepdim=True)
    b = saliency.shape[0]
    flat = saliency.view(b, -1)
    s_min = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    s_max = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    return (saliency - s_min) / (s_max - s_min + 1e-6)


def _tokens_to_spatial_map(
    tokens: torch.Tensor,
    grid_h: int,
    grid_w: int,
    num_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Convert ViT sequence ``[B, P + H*W, C]`` into 2D spatial map ``[B, C, H, W]``."""
    b, seq_len, c = tokens.shape
    expected = grid_h * grid_w
    if seq_len == expected + num_prefix_tokens:
        patch_tokens = tokens[:, num_prefix_tokens:, :]
    elif seq_len == expected:
        patch_tokens = tokens
    elif seq_len > expected:
        # Fallback: strip leading prefix tokens (CLS + register tokens)
        patch_tokens = tokens[:, seq_len - expected :, :]
    else:
        side = int(round(math.sqrt(seq_len)))
        if side * side != seq_len:
            raise ValueError(
                f"Cannot reshape token sequence of length {seq_len} into ({grid_h}, {grid_w})."
            )
        grid_h = grid_w = side
        patch_tokens = tokens

    return patch_tokens.transpose(1, 2).contiguous().view(b, c, grid_h, grid_w)


class BaseFrozenTeacher(nn.Module):
    """Interface for any frozen CNN/ViT teacher returning ``(feature_map [B,C,H,W], saliency [B,1,H,W])``."""

    out_channels: int

    def __init__(self, normalize_imagenet: bool = True) -> None:
        super().__init__()
        self.normalize_imagenet = normalize_imagenet
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _preprocess(self, images: torch.Tensor, patch_multiple: int = 1) -> torch.Tensor:
        x = images
        if self.normalize_imagenet:
            x = (x - self.img_mean.to(device=x.device, dtype=x.dtype)) / self.img_std.to(
                device=x.device, dtype=x.dtype
            )
        if patch_multiple > 1:
            _, _, h, w = x.shape
            nh = max(patch_multiple, int(round(h / patch_multiple)) * patch_multiple)
            nw = max(patch_multiple, int(round(w / patch_multiple)) * patch_multiple)
            if nh != h or nw != w:
                x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        return x

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class SyntheticTeacher(BaseFrozenTeacher):
    """Lightweight offline deterministic teacher for PoC / unit tests / no-download runs."""

    def __init__(self, out_channels: int = 128) -> None:
        super().__init__(normalize_imagenet=False)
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
        feat = self.net(images)
        return feat, _normalize_saliency(feat)


class PretrainedBackboneTeacher(BaseFrozenTeacher):
    """Generic wrapper for any frozen CNN/ViT module returning 4D maps or ViT token dicts/tensors."""

    def __init__(
        self,
        backbone: nn.Module,
        out_channels: int,
        patch_size: int = 16,
        num_prefix_tokens: int = 1,
        normalize_imagenet: bool = True,
    ) -> None:
        super().__init__(normalize_imagenet=normalize_imagenet)
        self.backbone = backbone
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.num_prefix_tokens = num_prefix_tokens
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def _extract_raw(self, x: torch.Tensor) -> Any:
        if hasattr(self.backbone, "forward_features"):
            return self.backbone.forward_features(x)
        return self.backbone(x)

    def _to_4d(self, raw: Any, h: int, w: int) -> torch.Tensor:
        if isinstance(raw, dict):
            if "x_norm_patchtokens" in raw:
                tokens = raw["x_norm_patchtokens"]
                return _tokens_to_spatial_map(tokens, h // self.patch_size, w // self.patch_size, num_prefix_tokens=0)
            if "last_hidden_state" in raw:
                tokens = raw["last_hidden_state"]
                return _tokens_to_spatial_map(
                    tokens, h // self.patch_size, w // self.patch_size, num_prefix_tokens=self.num_prefix_tokens
                )
            raw = list(raw.values())[-1]
        elif hasattr(raw, "last_hidden_state"):
            tokens = raw.last_hidden_state
            return _tokens_to_spatial_map(
                tokens, h // self.patch_size, w // self.patch_size, num_prefix_tokens=self.num_prefix_tokens
            )
        elif isinstance(raw, (tuple, list)):
            raw = raw[-1]

        if raw.ndim == 4:
            return raw
        if raw.ndim == 3:
            return _tokens_to_spatial_map(
                raw, h // self.patch_size, w // self.patch_size, num_prefix_tokens=self.num_prefix_tokens
            )
        raise ValueError(f"Unsupported teacher feature tensor shape: {tuple(raw.shape)}")

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._preprocess(images, patch_multiple=self.patch_size)
        raw = self._extract_raw(x)
        feat = self._to_4d(raw, x.shape[-2], x.shape[-1])
        return feat, _normalize_saliency(feat)


class DINOv3Teacher(PretrainedBackboneTeacher):
    """Frozen Meta DINOv3 teacher (ViT-S/16, ViT-B/16, ViT-L/16, ConvNeXt-T/S/B).

    Supports loading via:
    - Official PyTorch Hub repo ``facebookresearch/dinov3`` (with optional local weights path)
    - Local cloned DINOv3 repository via ``repo_dir`` (``source='local'``)
    """

    def __init__(
        self,
        model_name: str = "dinov3_vits16",
        weights: Optional[str] = None,
        repo_dir: Optional[str] = None,
    ) -> None:
        hub_kwargs: Dict[str, Any] = {}
        if weights:
            hub_kwargs["weights"] = weights
        if repo_dir:
            backbone = torch.hub.load(repo_dir, model_name, source="local", **hub_kwargs)
        else:
            backbone = torch.hub.load("facebookresearch/dinov3", model_name, **hub_kwargs)

        is_convnext = "convnext" in model_name.lower()
        patch_size = 32 if is_convnext else 16
        num_regs = int(getattr(backbone, "n_storage_tokens", getattr(backbone, "num_register_tokens", 4)))
        out_ch = int(getattr(backbone, "embed_dim", getattr(backbone, "num_features", 384)))
        if out_ch <= 0:
            # Probe output channels cleanly
            with torch.no_grad():
                probe = torch.zeros(1, 3, 256, 256)
                out = backbone.forward_features(probe) if hasattr(backbone, "forward_features") else backbone(probe)
                if isinstance(out, dict) and "x_norm_patchtokens" in out:
                    out_ch = int(out["x_norm_patchtokens"].shape[-1])
                elif isinstance(out, torch.Tensor):
                    out_ch = int(out.shape[1] if out.ndim == 4 else out.shape[-1])

        super().__init__(
            backbone=backbone,
            out_channels=out_ch,
            patch_size=patch_size,
            num_prefix_tokens=0 if is_convnext else (1 + num_regs),
            normalize_imagenet=True,
        )


class DINOv2Teacher(PretrainedBackboneTeacher):
    """Frozen Meta DINOv2 teacher (``dinov2_vits14``, ``dinov2_vitb14``, ``dinov2_vitb14_reg``, ...)."""

    def __init__(self, model_name: str = "dinov2_vits14", repo_dir: Optional[str] = None) -> None:
        if repo_dir:
            backbone = torch.hub.load(repo_dir, model_name, source="local")
        else:
            backbone = torch.hub.load("facebookresearch/dinov2", model_name)

        num_regs = int(getattr(backbone, "num_register_tokens", 4 if "_reg" in model_name else 0))
        out_ch = int(getattr(backbone, "embed_dim", getattr(backbone, "num_features", 384)))
        super().__init__(
            backbone=backbone,
            out_channels=out_ch,
            patch_size=14,
            num_prefix_tokens=1 + num_regs,
            normalize_imagenet=True,
        )


class HuggingFaceTeacher(PretrainedBackboneTeacher):
    """Frozen HuggingFace Transformers teacher (supports DINOv3, DINOv2, SigLIP, ViT, etc.).

    Example ``model_id``:
        - ``facebook/dinov3-vits16-pretrain-lvd1689m``
        - ``facebook/dinov3-vitb16-pretrain-lvd1689m``
        - ``facebook/dinov2-small``
    """

    def __init__(self, model_id: str) -> None:
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(model_id)
        cfg = backbone.config
        patch_size = int(getattr(cfg, "patch_size", 16))
        num_regs = int(getattr(cfg, "num_register_tokens", 0))
        out_ch = int(getattr(cfg, "hidden_size", getattr(cfg, "embed_dim", 384)))
        super().__init__(
            backbone=backbone,
            out_channels=out_ch,
            patch_size=patch_size,
            num_prefix_tokens=1 + num_regs,
            normalize_imagenet=True,
        )


class TimmTeacher(PretrainedBackboneTeacher):
    """Frozen ``timm`` CNN/ViT teacher (supports ``vit_small_patch16_dinov3.lvd1689m``, ConvNeXt, ResNet, etc.)."""

    def __init__(self, model_name: str, pretrained: bool = True) -> None:
        import timm

        # Try features_only=True for CNNs (ResNet, ConvNeXt, Swin); fallback to ViT forward_features
        try:
            backbone = timm.create_model(model_name, pretrained=pretrained, features_only=True)
            out_ch = int(backbone.feature_info.channels()[-1])
            patch_size = 16
            num_prefix = 0
        except Exception:
            backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            out_ch = int(getattr(backbone, "num_features", getattr(backbone, "embed_dim", 384)))
            ps = getattr(getattr(backbone, "patch_embed", None), "patch_size", 16)
            patch_size = int(ps[0] if isinstance(ps, (tuple, list)) else ps)
            num_prefix = int(getattr(backbone, "num_prefix_tokens", 1))

        super().__init__(
            backbone=backbone,
            out_channels=out_ch,
            patch_size=patch_size,
            num_prefix_tokens=num_prefix,
            normalize_imagenet=True,
        )


def build_teacher(
    teacher_spec: str,
    weights: Optional[str] = None,
    repo_dir: Optional[str] = None,
) -> BaseFrozenTeacher:
    """Universal factory for MorphoDet pretrained teachers.

    Supported specs:
        - ``synthetic``                                -> offline deterministic teacher (unit tests)
        - ``dinov3_vits16`` / ``dinov3_vitb16`` / ...  -> Meta DINOv3 via PyTorch Hub (or local ``repo_dir``)
        - ``dinov2_vits14`` / ``dinov2_vitb14`` / ...  -> Meta DINOv2 via PyTorch Hub
        - ``hf:<repo_id>``                             -> HuggingFace AutoModel (e.g. ``hf:facebook/dinov3-vits16-pretrain-lvd1689m``)
        - ``timm:<model_name>``                        -> timm CNN/ViT (e.g. ``timm:vit_small_patch16_dinov3.lvd1689m``)
    """
    spec = teacher_spec.strip()
    low = spec.lower()
    if low == "synthetic":
        return SyntheticTeacher(out_channels=128)
    if low.startswith("dinov3"):
        return DINOv3Teacher(model_name=spec, weights=weights, repo_dir=repo_dir)
    if low.startswith("dinov2"):
        return DINOv2Teacher(model_name=spec, repo_dir=repo_dir)
    if low.startswith("hf:"):
        return HuggingFaceTeacher(model_id=spec[3:].strip())
    if low.startswith("timm:"):
        return TimmTeacher(model_name=spec[5:].strip(), pretrained=True)
    raise ValueError(
        f"Unknown teacher spec '{teacher_spec}'. Expected one of: "
        "'synthetic', 'dinov3_*', 'dinov2_*', 'hf:<model_id>', or 'timm:<model_name>'."
    )


class FrozenTeacherDistiller(nn.Module):
    """Multi-scale Feature Trajectory + Vitality Saliency distiller (0 inference params/FLOPs).

    Aligns BOTH MorphoDet's coarse stride-16 cellular canvas (exact 1:1 grid match with
    DINOv3 patch-16!) and fine stride-8 foveated canvas with the frozen teacher, plus
    distills teacher spatial saliency directly into the Apoptosis Gate.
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
        # Separate lightweight 1x1 adapters for fine foveated & coarse grids (discarded at deployment)
        self.adapter = nn.Conv2d(student_channels, teacher.out_channels, kernel_size=1, bias=False)
        self.coarse_adapter = nn.Conv2d(student_channels, teacher.out_channels, kernel_size=1, bias=False)

    def train(self, mode: bool = True) -> "FrozenTeacherDistiller":
        super().train(mode)
        self.teacher.eval()
        return self

    @staticmethod
    def _feature_align_loss(student_proj: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        student_proj = student_proj.float()
        teacher_feat = teacher_feat.float()
        if student_proj.shape[-2:] != teacher_feat.shape[-2:]:
            student_proj = F.interpolate(
                student_proj,
                size=teacher_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        s_norm = F.normalize(student_proj, dim=1)
        t_norm = F.normalize(teacher_feat, dim=1)
        return (1.0 - (s_norm * t_norm).sum(dim=1)).mean() + 0.25 * F.mse_loss(s_norm, t_norm)

    def forward(
        self,
        images: torch.Tensor,
        student_outputs: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Compute Multi-Scale Feature Trajectory + Vitality Saliency distillation losses (FP32 AMP-safe)."""
        with torch.no_grad():
            teacher_feat, teacher_saliency = self.teacher(images)
        teacher_feat = teacher_feat.float()
        teacher_saliency = teacher_saliency.float()

        foveated_feat = student_outputs.get("foveated_features")
        coarse_feat = student_outputs.get("coarse_features")
        if foveated_feat is None and coarse_feat is None:
            raise ValueError(
                "student_outputs must include 'foveated_features' or 'coarse_features'. "
                "Call model(images, return_trajectory=True)."
            )

        loss_feature = torch.tensor(0.0, device=images.device, dtype=torch.float32)
        if foveated_feat is not None:
            loss_feature = loss_feature + self._feature_align_loss(
                self.adapter(foveated_feat), teacher_feat
            )
        if coarse_feat is not None:
            # Coarse stride-16 aligns 1:1 with DINOv3 patch-16 grid
            weight_c = 0.5 if foveated_feat is not None else 1.0
            loss_feature = loss_feature + weight_c * self._feature_align_loss(
                self.coarse_adapter(coarse_feat), teacher_feat
            )

        # Align Apoptosis Gate vitality map with teacher spatial energy
        vitality_logits = student_outputs["vitality_logits"].float()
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
