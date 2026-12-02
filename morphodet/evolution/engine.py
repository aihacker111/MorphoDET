"""MAP-Elites Evolutionary Engine orchestrating the Outer Evo-Devo Search Loop."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

from morphodet.evolution.archive import MAPElitesArchive
from morphodet.evolution.evaluator import EvaluationResult, FastLifeEvaluator
from morphodet.genome import MorphoGenome


class EvolutionaryEngine:
    """Runs Quality-Diversity (MAP-Elites) evolution over ``MorphoGenome`` space."""

    def __init__(
        self,
        evaluator: FastLifeEvaluator,
        archive: Optional[MAPElitesArchive] = None,
        seed: int = 42,
        crossover_prob: float = 0.40,
        mutation_rate: float = 0.35,
    ) -> None:
        self.evaluator = evaluator
        self.archive = archive if archive is not None else MAPElitesArchive()
        self.rng = random.Random(seed)
        self.crossover_prob = crossover_prob
        self.mutation_rate = mutation_rate
        self.history: List[EvaluationResult] = []

    def _spawn_offspring(self) -> MorphoGenome:
        """Produce a novel child genome via elite selection, crossover, and mutation."""
        for _ in range(16):
            if len(self.archive.grid) >= 2 and self.rng.random() < self.crossover_prob:
                pa = self.archive.sample_parent(self.rng)
                pb = self.archive.sample_parent(self.rng)
                child = MorphoGenome.crossover(pa, pb, rng=self.rng)
                child = child.mutate(mutation_rate=self.mutation_rate * 0.7, rng=self.rng)
            else:
                parent = self.archive.sample_parent(self.rng)
                child = parent.mutate(mutation_rate=self.mutation_rate, rng=self.rng)

            if child.genome_id() not in self.archive.seen_genome_ids:
                return child
        return MorphoGenome.random(self.rng)

    def run(
        self,
        initial_population: int = 6,
        generations: int = 5,
        children_per_gen: int = 3,
        seed_genomes: Optional[List[MorphoGenome]] = None,
        save_path: Optional[str | Path] = None,
        verbose: bool = True,
    ) -> MAPElitesArchive:
        """Execute full MAP-Elites evolution and optionally persist the archive."""
        # Generation 0: Seed initial ecological niches
        init_candidates: List[MorphoGenome] = list(seed_genomes or [])
        while len(init_candidates) < initial_population:
            init_candidates.append(MorphoGenome.random(self.rng))

        if verbose:
            print(f"[Evo-Devo] Generation 0: Evaluating {len(init_candidates)} initial organisms...")

        for genome in init_candidates:
            res = self.evaluator.evaluate(genome)
            self.history.append(res)
            added = self.archive.try_add(
                genome=res.genome,
                fitness=res.fitness,
                accuracy_score=res.accuracy_score,
                val_loss=res.val_loss,
                params=res.params,
                gflops=res.gflops,
                latency_ms=res.latency_ms,
                generation=0,
            )
            if verbose:
                tag = "ELITE+" if added else "pruned"
                print(
                    f"  [{tag:6s}] id={genome.genome_id()} params={res.params:,d} "
                    f"gflops={res.gflops:.3f} lat={res.latency_ms:.2f}ms "
                    f"acc={res.accuracy_score:.3f} fit={res.fitness:.3f}"
                )

        # Subsequent evolutionary generations
        for gen in range(1, generations + 1):
            if verbose:
                print(f"\n[Evo-Devo] Generation {gen}/{generations}: Spawning {children_per_gen} offspring...")
            for _ in range(children_per_gen):
                child = self._spawn_offspring()
                res = self.evaluator.evaluate(child)
                self.history.append(res)
                added = self.archive.try_add(
                    genome=res.genome,
                    fitness=res.fitness,
                    accuracy_score=res.accuracy_score,
                    val_loss=res.val_loss,
                    params=res.params,
                    gflops=res.gflops,
                    latency_ms=res.latency_ms,
                    generation=gen,
                )
                if verbose:
                    tag = "ELITE+" if added else "pruned"
                    print(
                        f"  [{tag:6s}] id={child.genome_id()} params={res.params:,d} "
                        f"gflops={res.gflops:.3f} lat={res.latency_ms:.2f}ms "
                        f"acc={res.accuracy_score:.3f} fit={res.fitness:.3f}"
                    )

            if save_path is not None:
                self.archive.save(save_path)

        if verbose:
            print("\n" + self.archive.summary_table())

        return self.archive
