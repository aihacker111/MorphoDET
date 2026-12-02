"""MorphoDet: Ultra-Tiny Sparse Morphogenetic & Evolutionary Object Detection."""

from morphodet.genome import MorphoGenome
from morphodet.models.detector import MorphoDet

__version__ = "1.0.0"
__all__ = ["MorphoGenome", "MorphoDet", "__version__"]
