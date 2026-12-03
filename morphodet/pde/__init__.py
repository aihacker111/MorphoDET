"""First-Principles MorphoPDE Framework (Biology × Physics × Mathematics × ALife)."""

from morphodet.pde.config import MorphoPDEConfig
from morphodet.pde.operator import (
    AdaptiveMeshRefinement,
    AMROutput,
    DampedWaveMorphoPDE,
    MassActionReaction,
    MultigridBridge,
    PeronaMalikDiffusion,
    StepEpigeneticLoRA,
)
from morphodet.pde.organism import MorphoPDEDetector, MorphoPDENet, PDERegenerationHead
from morphodet.pde.plasticity import OntogeneticPlasticityController, PlasticityEvent

__all__ = [
    "MorphoPDEConfig",
    "StepEpigeneticLoRA",
    "PeronaMalikDiffusion",
    "MassActionReaction",
    "DampedWaveMorphoPDE",
    "MultigridBridge",
    "AdaptiveMeshRefinement",
    "AMROutput",
    "PDERegenerationHead",
    "MorphoPDENet",
    "MorphoPDEDetector",
    "OntogeneticPlasticityController",
    "PlasticityEvent",
]
