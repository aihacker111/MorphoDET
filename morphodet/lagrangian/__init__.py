"""LagNet (Lagrangian Vision — Moving Visual Particles) core package."""

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.field import ImageFieldEncoder, RMSNorm2d
from morphodet.lagrangian.losses import LagNetLoss, soft_cross_entropy, sparse_kd_loss
from morphodet.lagrangian.model import LagNet, LagNetDetector
from morphodet.lagrangian.particles import (
    LagrangianBlock,
    SinusoidalTimeFiLM,
    apply_2d_rope,
    build_2d_rope_freqs,
)

__all__ = [
    "LagNetConfig",
    "RMSNorm2d",
    "ImageFieldEncoder",
    "build_2d_rope_freqs",
    "apply_2d_rope",
    "SinusoidalTimeFiLM",
    "LagrangianBlock",
    "LagNet",
    "LagNetDetector",
    "LagNetLoss",
    "soft_cross_entropy",
    "sparse_kd_loss",
]
