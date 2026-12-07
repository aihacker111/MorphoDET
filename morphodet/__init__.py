"""MorphoDet: Active Living Cortex v5 — Dual-System Multi-Hypothesis Debate Brain."""

from morphodet.brain import (
    ActiveCortexDetector,
    ActiveCortexNet,
    AdaptiveElasticContourField,
    FoveatedRetina,
    KuramotoOscillatorSheet,
    LivingCortexConfig,
    LivingCortexLoss,
    LivingCorticalCycle,
    MultiHypothesisDebateCortex,
    PonderHaltingGate,
    PyramidalCorticalColumn,
    RMSNorm2d,
    SinusoidalTimeFiLM,
    TripartiteLivingMemory,
    apply_2d_rope,
    build_2d_rope_freqs,
)

__version__ = "5.0.0"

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
    "ActiveCortexNet",
    "ActiveCortexDetector",
    "__version__",
]
