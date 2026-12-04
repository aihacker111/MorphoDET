"""Renormalization-Group MorphoPDE (ALife x Physics x Math): unified first-principles vision & detection."""

from morphodet.pde.config import MorphoPDEConfig
from morphodet.pde.operator import (
    DampedWaveMorphoPDE,
    FoveaNeckOutput,
    MassActionReaction,
    MultiscaleFoveaNeck,
    PatchStem,
    PeronaMalikDiffusion,
    RGCoarseGrain,
    StepEpigeneticLoRA,
)
from morphodet.pde.organism import MorphoPDEDetector, MorphoPDENet, PDERegenerationHead
from morphodet.pde.plasticity import OntogeneticPlasticityController, PlasticityEvent

__all__ = [
    "MorphoPDEConfig",
    "PatchStem",
    "RGCoarseGrain",
    "StepEpigeneticLoRA",
    "PeronaMalikDiffusion",
    "MassActionReaction",
    "DampedWaveMorphoPDE",
    "MultiscaleFoveaNeck",
    "FoveaNeckOutput",
    "PDERegenerationHead",
    "MorphoPDENet",
    "MorphoPDEDetector",
    "OntogeneticPlasticityController",
    "PlasticityEvent",
]
