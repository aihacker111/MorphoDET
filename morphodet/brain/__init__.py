"""Active Living Cortex v5: Dual-System Multi-Hypothesis Debate Brain with 2D Continuous RoPE.

Public exports:
  - LivingCortexConfig          : Genome configuration & tier presets (pico, nano, small)
  - FoveatedRetina, RMSNorm2d   : System 1 Fast Peripheral + Exclusive High-Res Detail Cache F_fine
  - apply_2d_rope               : Exact 2D Continuous RoPE Grid-Cell relative geometry
  - SinusoidalTimeFiLM          : Continuous Fourier temporal modulation (scales T=1..32)
  - KuramotoOscillatorSheet     : Generalized Kuramoto phase-binding on unit spheres S^{d-1}
  - TripartiteLivingMemory      : Zero-backprop Three-Factor Astrocyte/Fast-Weight memory M_t
  - PyramidalCorticalColumn     : V4 Basal x Apical predictive coding with exact Bayesian VFE
  - MultiHypothesisDebateCortex : M competing hypotheses + 2D-RoPE Foveal Cross-Attn + Falsification + Debate SDPA
  - PonderHaltingGate           : Differentiable input-dependent halting policy (non-fixed T!)
  - LivingCorticalCycle         : Single System 2 living thought tick
  - LivingCortexLoss            : PonderNet + Metabolic Cost + Predictive Falsification + Diversity loss
  - ActiveCortexNet             : ImageNet-1K & streaming living vision classifier/backbone
  - ActiveCortexDetector        : Living cortical backbone + CompetitiveHunterAgents detector
"""

from morphodet.brain.config import LivingCortexConfig
from morphodet.brain.cortex import (
    AdaptiveElasticContourField,
    KuramotoOscillatorSheet,
    LivingCorticalCycle,
    MultiHypothesisDebateCortex,
    PonderHaltingGate,
    PyramidalCorticalColumn,
    SinusoidalTimeFiLM,
    TripartiteLivingMemory,
    apply_2d_rope,
    build_2d_rope_freqs,
)
from morphodet.brain.losses import LivingCortexLoss, soft_cross_entropy, sparse_kd_loss
from morphodet.brain.organism import ActiveCortexDetector, ActiveCortexNet
from morphodet.brain.retina import FoveatedRetina, RMSNorm2d

__all__ = [
    "LivingCortexConfig",
    "RMSNorm2d",
    "FoveatedRetina",
    "build_2d_rope_freqs",
    "apply_2d_rope",
    "SinusoidalTimeFiLM",
    "KuramotoOscillatorSheet",
    "TripartiteLivingMemory",
    "PyramidalCorticalColumn",
    "AdaptiveElasticContourField",
    "MultiHypothesisDebateCortex",
    "PonderHaltingGate",
    "LivingCorticalCycle",
    "LivingCortexLoss",
    "soft_cross_entropy",
    "sparse_kd_loss",
    "ActiveCortexNet",
    "ActiveCortexDetector",
]
