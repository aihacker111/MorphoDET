"""MAP-Elites Evolutionary Engine (v1.0: Zero-Cost Proxy + BOP-Elites Surrogate UCB)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

from morphodet.evolution.archive import MAPElitesArchive
from morphodet.evolution.evaluator import EvaluationResult, FastLifeEvaluator
from morphodet.evolution.surrogate import BOPElitesSurrogate
from morphodet.evolution.zero_cost import evaluate_zero_cost_proxy
from morphodet.genome import MorphoGenome


class EvolutionaryEngine:
    """Runs Surrogate & Zero-Cost Accelerated MAP-Elites evolution over ``MorphoGenome`` space."""

    def __init__(
        self,
        evaluator: FastLifeEvaluator,
        archive: Optional[MAPElitesArchive] = None,
        seed: int = 42,
        crossover_prob: float = 0.40,
        mutation_rate: float = 0.35,
        use_zero_cost_filter: bool = True,
        use_surrogate: bool = True,
        pool_multiplier: int = 4,
    ) -> None:
        self.evaluator = evaluator
        self.archive = archive if archive is not None else MAPElitesArchive()
        self.rng = random.Random(seed)
        self.crossover_prob = crossover_prob
        self.mutation_rate = mutation_rate
        self.use_zero_cost_filter = use_zero_cost_filter
        self.use_surrogate = use_surrogate
        self.pool_multiplier = max(1, int(pool_multiplier))
        self.surrogate = BOPElitesSurrogate() if use_surrogate else None
        self.history: List[EvaluationResult] = []

    def _mutate_or_crossover_once(self) -> MorphoGenome:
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

    def _spawn_offspring(self) -> MorphoGenome:
        """Produce a high-potential child using Zero-Cost Proxy + BOP-Elites Surrogate UCB."""
        pool_size = self.pool_multiplier if (self.use_zero_cost_filter or self.use_surrogate) else 1
        candidates: List[MorphoGenome] = []
        seen_local: set[str] = set()
        for _ in range(pool_size * 2):
            if len(candidates) >= pool_size:
                break
            c = self._mutate_or_crossover_once()
            cid = c.genome_id()
            if cid not in seen_local:
                seen_local.add(cid)
                candidates.append(c)

        if len(candidates) == 1:
            return candidates[0]

        # Fit BOP-Elites GP surrogate on evaluated history
        if self.surrogate is not None and len(self.history) >= 3:
            self.surrogate.fit(
                [h.genome for h in self.history],
                [h.fitness for h in self.history],
            )

        best_candidate = candidates[0]
        best_acq = -1e9
        for cand in candidates:
            acq = 0.0
            if self.use_zero_cost_filter:
                zc = evaluate_zero_cost_proxy(
                    cand,
                    num_classes=self.evaluator.num_classes,
                    img_size=min(128, self.evaluator.img_size),
                    device=self.evaluator.device,
                    target_params=self.evaluator.target_params,
                )
                acq += 0.35 * zc.combined
            if self.surrogate is not None and self.surrogate.is_fitted:
                _, _, ucb = self.surrogate.predict(cand)
                acq += 0.65 * ucb
            if acq > best_acq:
                best_acq = acq
                best_candidate = cand

        return best_candidate

    def run(
        self,
        initial_population: int = 6,
        generations: int = 5,
        children_per_gen: int = 3,
        seed_genomes: Optional[List[MorphoGenome]] = None,
        save_path: Optional[str | Path] = None,
        verbose: bool = True,
    ) -> MAPElitesArchive:
        """Execute Surrogate-Assisted MAP-Elites evolution and optionally persist the archive."""
        init_candidates: List[MorphoGenome] = list(seed_genomes or [])
        while len(init_candidates) < initial_population:
            init_candidates.append(MorphoGenome.random(self.rng))

        if verbose:
            mode = (
                f"ZC={'ON' if self.use_zero_cost_filter else 'OFF'} | "
                f"BOP-Surrogate={'ON' if self.use_surrogate else 'OFF'} (pool={self.pool_multiplier}x)"
            )
            print(f"[Evo-Devo v1.0 | {mode}] Generation 0: Evaluating {len(init_candidates)} initial organisms...")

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

        for gen in range(1, generations + 1):
            if verbose:
                print(f"\n[Evo-Devo v1.0] Generation {gen}/{generations}: Screening & spawning {children_per_gen} offspring...")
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
