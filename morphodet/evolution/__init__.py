"""Evo-Devo MAP-Elites Outer-Loop Architecture Evolution Engine (v1.0: Zero-Cost + BOP-Elites)."""

from morphodet.evolution.archive import ArchiveEntry, MAPElitesArchive
from morphodet.evolution.engine import EvolutionaryEngine
from morphodet.evolution.evaluator import EvaluationResult, FastLifeEvaluator
from morphodet.evolution.surrogate import BOPElitesSurrogate, encode_genome_vector
from morphodet.evolution.zero_cost import ZeroCostScore, evaluate_zero_cost_proxy

__all__ = [
    "ArchiveEntry",
    "MAPElitesArchive",
    "EvaluationResult",
    "FastLifeEvaluator",
    "EvolutionaryEngine",
    "BOPElitesSurrogate",
    "encode_genome_vector",
    "ZeroCostScore",
    "evaluate_zero_cost_proxy",
]
