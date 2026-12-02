"""MAP-Elites Quality-Diversity Archive for MorphoDet Evolution.

Maintains a diverse repertoire of elite organisms indexed by a 2D behavioral
descriptor space:
    - Axis 0: Parameter Budget (thousands of parameters)
    - Axis 1: Real Edge Latency (milliseconds per image)

Within each ecological niche (bin), only the highest-fitness organism survives,
naturally uncovering the entire Params vs. Latency vs. Accuracy Pareto frontier
instead of collapsing into a single greedy architecture.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from morphodet.genome import MorphoGenome


@dataclass
class ArchiveEntry:
    """Single elite organism stored in a MAP-Elites behavioral niche."""

    genome: MorphoGenome
    fitness: float
    accuracy_score: float
    val_loss: float
    params: int
    gflops: float
    latency_ms: float
    generation: int
    niche: Tuple[int, int]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["genome"] = self.genome.to_dict()
        d["genome_id"] = self.genome.genome_id()
        d["niche"] = list(self.niche)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchiveEntry":
        return cls(
            genome=MorphoGenome.from_dict(data["genome"]),
            fitness=float(data["fitness"]),
            accuracy_score=float(data["accuracy_score"]),
            val_loss=float(data["val_loss"]),
            params=int(data["params"]),
            gflops=float(data["gflops"]),
            latency_ms=float(data["latency_ms"]),
            generation=int(data["generation"]),
            niche=(int(data["niche"][0]), int(data["niche"][1])),
        )


class MAPElitesArchive:
    """2D MAP-Elites grid over ``(params_k, latency_ms)``."""

    def __init__(
        self,
        param_bins: Sequence[float] = (120.0, 200.0, 300.0, 420.0, 600.0),
        latency_bins_ms: Sequence[float] = (5.0, 10.0, 20.0, 40.0, 80.0),
    ) -> None:
        self.param_bins = list(param_bins)
        self.latency_bins_ms = list(latency_bins_ms)
        self.grid: Dict[Tuple[int, int], ArchiveEntry] = {}
        self.seen_genome_ids: set[str] = set()

    @staticmethod
    def _bin_index(value: float, edges: Sequence[float]) -> int:
        for idx, edge in enumerate(edges):
            if value <= edge:
                return idx
        return len(edges)

    def compute_niche(self, params: int, latency_ms: float) -> Tuple[int, int]:
        params_k = params / 1000.0
        p_bin = self._bin_index(params_k, self.param_bins)
        l_bin = self._bin_index(latency_ms, self.latency_bins_ms)
        return (p_bin, l_bin)

    def try_add(
        self,
        genome: MorphoGenome,
        fitness: float,
        accuracy_score: float,
        val_loss: float,
        params: int,
        gflops: float,
        latency_ms: float,
        generation: int,
    ) -> bool:
        """Attempt to insert an evaluated organism into its niche.

        Returns True if the organism colonized an empty niche or dethroned the incumbent.
        """
        self.seen_genome_ids.add(genome.genome_id())
        niche = self.compute_niche(params, latency_ms)
        incumbent = self.grid.get(niche)
        if incumbent is None or fitness > incumbent.fitness:
            self.grid[niche] = ArchiveEntry(
                genome=genome,
                fitness=fitness,
                accuracy_score=accuracy_score,
                val_loss=val_loss,
                params=params,
                gflops=gflops,
                latency_ms=latency_ms,
                generation=generation,
                niche=niche,
            )
            return True
        return False

    def sample_parent(self, rng: random.Random | None = None) -> MorphoGenome:
        """Uniformly sample an elite parent across all occupied niches (promotes diversity)."""
        if not self.grid:
            raise RuntimeError("Cannot sample parent from an empty MAP-Elites archive.")
        r = rng or random
        entry = r.choice(list(self.grid.values()))
        return entry.genome

    def best(self) -> Optional[ArchiveEntry]:
        """Return the highest-fitness elite across the entire archive."""
        if not self.grid:
            return None
        return max(self.grid.values(), key=lambda e: e.fitness)

    def pareto_frontier(self) -> List[ArchiveEntry]:
        """Extract non-dominated elites optimizing ``(accuracy_score ↑, params ↓, latency_ms ↓)``."""
        entries = list(self.grid.values())
        frontier: List[ArchiveEntry] = []
        for cand in entries:
            dominated = False
            for other in entries:
                if other is cand:
                    continue
                better_or_eq = (
                    other.accuracy_score >= cand.accuracy_score
                    and other.params <= cand.params
                    and other.latency_ms <= cand.latency_ms
                )
                strictly_better = (
                    other.accuracy_score > cand.accuracy_score
                    or other.params < cand.params
                    or other.latency_ms < cand.latency_ms
                )
                if better_or_eq and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(cand)
        frontier.sort(key=lambda e: e.params)
        return frontier

    def summary_table(self) -> str:
        """Render a clean text summary of the MAP-Elites Pareto frontier."""
        frontier = self.pareto_frontier()
        if not frontier:
            return "(empty archive)"
        lines = [
            f"MAP-Elites Archive: {len(self.grid)} occupied niches | {len(frontier)} Pareto elites",
            f"{'ID':<12} | {'Params':>9} | {'GFLOPs':>7} | {'Lat(ms)':>8} | {'Acc':>6} | {'Fit':>7} | {'DNA Summary'}",
            "-" * 96,
        ]
        for e in frontier:
            g = e.genome
            dna = f"C={g.channels} T={g.coarse_steps}+{g.fine_steps} K={g.keep_ratio:.2f} N={g.num_agents} {g.mixing_op}"
            lines.append(
                f"{g.genome_id():<12} | {e.params:>9,d} | {e.gflops:>7.3f} | "
                f"{e.latency_ms:>8.2f} | {e.accuracy_score:>6.3f} | {e.fitness:>7.3f} | {dna}"
            )
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "param_bins": self.param_bins,
            "latency_bins_ms": self.latency_bins_ms,
            "entries": [e.to_dict() for e in self.grid.values()],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MAPElitesArchive":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        archive = cls(
            param_bins=payload["param_bins"],
            latency_bins_ms=payload["latency_bins_ms"],
        )
        for item in payload["entries"]:
            entry = ArchiveEntry.from_dict(item)
            archive.grid[entry.niche] = entry
            archive.seen_genome_ids.add(entry.genome.genome_id())
        return archive
