"""Active Living Cortex: First-Principles Brain-Inspired Autonomous Vision Architecture.

Public exports:
  - LivingCortexConfig          : Genome configuration & tier presets (pico, nano, small)
  - FoveatedRetina, RMSNorm2d   : Dual-pathway Peripheral + Active Fovea eye
  - KuramotoOscillatorSheet     : Generalized Kuramoto phase-binding on unit spheres S^{d-1}
  - TripartiteLivingMemory      : Zero-backprop Three-Factor Astrocyte/Fast-Weight memory M_t
  - PyramidalCorticalColumn     : Two-compartment Basal x Apical predictive-coding cortex
  - ThalamocorticalGazeController: Active Inference gaze policy with Inhibition of Return
  - LivingCorticalCycle         : Single weight-shared living thought tick
  - LivingCortexLoss            : Anytime + Predictive Coding + Active Gaze + Criticality loss
  - ActiveCortexNet             : ImageNet-1K & streaming living vision classifier/backbone
  - ActiveCortexDetector        : Living cortical backbone + CompetitiveHunterAgents detector
"""

from morphodet.brain.config import LivingCortexConfig
from morphodet.brain.cortex import (
    InferotemporalVotingCortex,
    KuramotoOscillatorSheet,
    LivingCorticalCycle,
    PyramidalCorticalColumn,
    ThalamocorticalGazeController,
    TripartiteLivingMemory,
)
from morphodet.brain.losses import LivingCortexLoss, soft_cross_entropy, sparse_kd_loss
from morphodet.brain.organism import ActiveCortexDetector, ActiveCortexNet
from morphodet.brain.retina import FoveatedRetina, RMSNorm2d

__all__ = [
    "LivingCortexConfig",
    "RMSNorm2d",
    "FoveatedRetina",
    "KuramotoOscillatorSheet",
    "TripartiteLivingMemory",
    "PyramidalCorticalColumn",
    "InferotemporalVotingCortex",
    "ThalamocorticalGazeController",
    "LivingCorticalCycle",
    "LivingCortexLoss",
    "soft_cross_entropy",
    "sparse_kd_loss",
    "ActiveCortexNet",
    "ActiveCortexDetector",
]
