"""Renormalization-Group MorphoPDE (ALife x Physics x Math): unified first-principles vision & detection."""

from morphodet.pde.config import MorphoPDEConfig
from morphodet.pde.operator import (
    CenterSurroundConv,
    DampedWaveMorphoPDE,
    FoveaNeckOutput,
    MassActionReaction,
    MultiscaleFoveaNeck,
    NonLocalChemotaxis,
    PatchStem,
    PeronaMalikDiffusion,
    RepDepthwiseConv,
    RetinaStem,
    RGCoarseGrain,
    StepEpigeneticLoRA,
)
from morphodet.pde.organism import MorphoPDEDetector, MorphoPDENet, PDERegenerationHead
from morphodet.pde.plasticity import OntogeneticPlasticityController, PlasticityEvent

__all__ = [
    "MorphoPDEConfig",
    "CenterSurroundConv",
    "RetinaStem",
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
