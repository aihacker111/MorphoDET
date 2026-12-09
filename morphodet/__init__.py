"""MorphoDet: LagNet v10.0 — Reverse-Hierarchy Top-Down Dynamic Cortex x Lean Executive Brain."""

from morphodet.lagrangian import (
    BaldwinConnectomeEvolver,
    ConnectomeGenome,
    ImageFieldEncoder,
    LagNet,
    LagNetConfig,
    LagNetDetector,
    LagNetLoss,
    LagrangianBlock,
    NeuronLevelTemporalCells,
    RMSNorm2d,
    SinusoidalTimeFiLM,
    TopDownFocusCortex,
    apply_2d_rope,
    build_2d_rope_freqs,
    soft_cross_entropy,
    sparse_kd_loss,
    sparse_kd_loss_per_sample,
    sparse_nckd_loss_per_sample,
)

__version__ = "10.0.0"

__all__ = [
    "LagNetConfig",
    "RMSNorm2d",
    "ImageFieldEncoder",
    "TopDownFocusCortex",
    "build_2d_rope_freqs",
    "apply_2d_rope",
    "SinusoidalTimeFiLM",
    "NeuronLevelTemporalCells",
    "LagrangianBlock",
    "ConnectomeGenome",
    "BaldwinConnectomeEvolver",
    "LagNet",
    "LagNetDetector",
    "LagNetLoss",
    "soft_cross_entropy",
    "sparse_kd_loss",
    "sparse_kd_loss_per_sample",
    "sparse_nckd_loss_per_sample",
    "__version__",
]
