"""Evo-Devo MAP-Elites Outer-Loop Architecture Evolution Engine (v1.0: Zero-Cost + BOP-Elites)."""

from morphodet.evolution.archive import ArchiveEntry, MAPElitesArchive
from morphodet.evolution.engine import EvolutionaryEngine
from morphodet.evolution.evaluator import EvaluationResult, FastLifeEvaluator
from morphodet.evolution.surrogate import BOPElitesSurrogate, encode_genome_vector
from morphodet.evolution.world_model import (
    ArchitecturalWorldModel,
    EvolutionTrajectory,
    compute_asymptotic_score,
)
from morphodet.evolution.zero_cost import ZeroCostScore, evaluate_zero_cost_proxy

__all__ = [
    "ArchiveEntry",
    "MAPElitesArchive",
    "EvaluationResult",
    "FastLifeEvaluator",
    "EvolutionaryEngine",
    "BOPElitesSurrogate",
    "encode_genome_vector",
    "ArchitecturalWorldModel",
    "EvolutionTrajectory",
    "compute_asymptotic_score",
    "ZeroCostScore",
    "evaluate_zero_cost_proxy",
]
