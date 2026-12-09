"""MorphoDet: LagNet v9.0 — Dendritic Star-Retina x Hyper-Synaptic Neuromodulation x Gershgorin Delta-Hebb."""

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
    apply_2d_rope,
    build_2d_rope_freqs,
    soft_cross_entropy,
    sparse_kd_loss,
    sparse_kd_loss_per_sample,
)

__version__ = "9.0.0"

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
    "soft_cross_entropy",
    "sparse_kd_loss",
    "sparse_kd_loss_per_sample",
    "__version__",
]
