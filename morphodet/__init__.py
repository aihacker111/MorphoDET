"""MorphoDet / MorphoPDE: First-Principles ALife x Physics x Math Vision & Object Detection."""

from morphodet.pde import (
    AdaptiveMeshRefinement,
    AMROutput,
    DampedWaveMorphoPDE,
    MorphoPDEConfig,
    MorphoPDEDetector,
    MorphoPDENet,
    MultigridBridge,
    OntogeneticPlasticityController,
    PDERegenerationHead,
    PlasticityEvent,
)

__version__ = "2.0.0"

__all__ = [
    "MorphoPDEConfig",
    "DampedWaveMorphoPDE",
    "MultigridBridge",
    "AdaptiveMeshRefinement",
    "AMROutput",
    "MorphoPDENet",
    "MorphoPDEDetector",
    "PDERegenerationHead",
    "OntogeneticPlasticityController",
    "PlasticityEvent",
    "__version__",
]
