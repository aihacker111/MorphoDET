"""MorphoDet / RG-MorphoPDE: First-Principles ALife x Physics x Math Vision & Object Detection."""

from morphodet.pde import (
    DampedWaveMorphoPDE,
    FoveaNeckOutput,
    MorphoPDEConfig,
    MorphoPDEDetector,
    MorphoPDENet,
    MultiscaleFoveaNeck,
    OntogeneticPlasticityController,
    PatchStem,
    PDERegenerationHead,
    PlasticityEvent,
    RGCoarseGrain,
)

__version__ = "2.1.0"

__all__ = [
    "MorphoPDEConfig",
    "PatchStem",
    "RGCoarseGrain",
    "DampedWaveMorphoPDE",
    "MultiscaleFoveaNeck",
    "FoveaNeckOutput",
    "MorphoPDENet",
    "MorphoPDEDetector",
    "PDERegenerationHead",
    "OntogeneticPlasticityController",
    "PlasticityEvent",
    "__version__",
]
