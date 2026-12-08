"""LagNet v7.0 (16-Column Synchronized Sensorimotor Organism) core package."""

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.evolution import BaldwinConnectomeEvolver, ConnectomeGenome
from morphodet.lagrangian.field import ImageFieldEncoder, RMSNorm2d
from morphodet.lagrangian.losses import (
    LagNetLoss,
    SelfSupervisedSaccadeLoss,
    soft_cross_entropy,
    sparse_kd_loss,
    sparse_kd_loss_per_sample,
)
from morphodet.lagrangian.model import LagNet, LagNetDetector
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
    "SelfSupervisedSaccadeLoss",
    "soft_cross_entropy",
    "sparse_kd_loss",
    "sparse_kd_loss_per_sample",
]
