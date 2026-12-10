"""LagNet v10.1 (Reverse-Hierarchy Top-Down Dynamic Cortex x Time-Autonomous Equilibrium Brain) core package."""

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.evolution import BaldwinConnectomeEvolver, ConnectomeGenome
from morphodet.lagrangian.field import ImageFieldEncoder, RMSNorm2d, TopDownFocusCortex
from morphodet.lagrangian.losses import (
    LagNetLoss,
    soft_cross_entropy,
    sparse_kd_loss,
    sparse_kd_loss_per_sample,
    sparse_nckd_loss_per_sample,
)
from morphodet.lagrangian.model import LagNet, LagNetDetector, NormLinear, RepNeXtClassifier
from morphodet.lagrangian.particles import (
    LagrangianBlock,
    NeuronLevelTemporalCells,
    SinusoidalTimeFiLM,
    apply_2d_rope,
    build_2d_rope_freqs,
)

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
    "NormLinear",
    "RepNeXtClassifier",
    "LagNetLoss",
    "soft_cross_entropy",
    "sparse_kd_loss",
    "sparse_kd_loss_per_sample",
    "sparse_nckd_loss_per_sample",
]
