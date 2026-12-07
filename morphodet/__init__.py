"""MorphoDet: LagNet — Lagrangian Vision with Moving Visual Particles."""

from morphodet.lagrangian import (
    ImageFieldEncoder,
    LagNet,
    LagNetConfig,
    LagNetDetector,
    LagNetLoss,
    LagrangianBlock,
    RMSNorm2d,
    SinusoidalTimeFiLM,
    apply_2d_rope,
    build_2d_rope_freqs,
    soft_cross_entropy,
    sparse_kd_loss,
)

__version__ = "6.0.0"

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
    "__version__",
]
