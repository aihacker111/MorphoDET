"""Evolutionary Genome (DNA) specification for MorphoDet.

A ``MorphoGenome`` encodes the complete developmental rules of a MorphoDet organism:
- Shared cellular state dimensionality and perception filters (local, dilated, Sobel, Laplacian)
- Evolved cellular mixing topology (SwiGLU, GEGLU, MLP-SiLU, Gated-Conv)
- Temporal Gene Expression modulation (step-conditioned FiLM)
- Apoptosis survival ratio (Top-K structured block sparsity)
- Competitive Hunter Agent population and foraging behavior

The genome supports serialization, structural hashing, biologically inspired
mutation, and crossover for MAP-Elites open-ended / quality-diversity search.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

VALID_CHANNELS: Tuple[int, ...] = (48, 64, 80, 96, 112, 128)
VALID_FINE_STEM_CHANNELS: Tuple[int, ...] = (16, 24, 32, 48)
VALID_PERCEPTION_OPS: Tuple[str, ...] = (
    "local_3x3",
    "dilated_3x3",
    "sobel_xy",
    "laplacian",
    "local_5x5",
)
VALID_MIXING_OPS: Tuple[str, ...] = ("swiglu", "geglu", "mlp_silu", "gated_conv")
VALID_EXPAND_RATIOS: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
VALID_KEEP_RATIOS: Tuple[float, ...] = (0.12, 0.16, 0.20, 0.25, 0.30, 0.40)
VALID_NUM_AGENTS: Tuple[int, ...] = (32, 48, 64, 80, 100, 128)
VALID_FORAGE_POINTS: Tuple[int, ...] = (4, 8)
VALID_NUM_HEADS: Tuple[int, ...] = (2, 4, 8)


@dataclass
class MorphoGenome:
    """Compact DNA encoding a MorphoDet organism's morphology and metabolism."""

    channels: int = 96
    fine_stem_channels: int = 32
    coarse_steps: int = 2
    fine_steps: int = 3
    keep_ratio: float = 0.20
    num_agents: int = 100
    agent_steps: int = 2
    perception_ops: List[str] = field(default_factory=lambda: ["local_3x3", "dilated_3x3"])
    mixing_op: str = "swiglu"
    expand_ratio: float = 2.0
    use_step_film: bool = True
    use_hormonal_context: bool = True
    forage_points: int = 4
    lateral_inhibition: bool = True
    num_heads: int = 4

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate architectural invariants so every genome builds a valid network."""
        if self.channels <= 0 or self.channels % 8 != 0:
            raise ValueError(f"channels must be positive and divisible by 8, got {self.channels}")
        if self.fine_stem_channels <= 0 or self.fine_stem_channels % 4 != 0:
            raise ValueError(
                f"fine_stem_channels must be positive and divisible by 4, got {self.fine_stem_channels}"
            )
        if not (1 <= self.coarse_steps <= 6):
            raise ValueError(f"coarse_steps must be in [1, 6], got {self.coarse_steps}")
        if not (1 <= self.fine_steps <= 6):
            raise ValueError(f"fine_steps must be in [1, 6], got {self.fine_steps}")
        if not (0.05 <= self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in [0.05, 1.0], got {self.keep_ratio}")
        if not (8 <= self.num_agents <= 300):
            raise ValueError(f"num_agents must be in [8, 300], got {self.num_agents}")
        if not (1 <= self.agent_steps <= 4):
            raise ValueError(f"agent_steps must be in [1, 4], got {self.agent_steps}")
        if not self.perception_ops:
            raise ValueError("perception_ops must contain at least one perception operator")
        for op in self.perception_ops:
            if op not in VALID_PERCEPTION_OPS:
                raise ValueError(f"Unknown perception op '{op}'. Valid: {VALID_PERCEPTION_OPS}")
        # Deduplicate while preserving canonical order
        self.perception_ops = sorted(set(self.perception_ops))
        if self.mixing_op not in VALID_MIXING_OPS:
            raise ValueError(f"Unknown mixing op '{self.mixing_op}'. Valid: {VALID_MIXING_OPS}")
        if self.expand_ratio < 1.0 or self.expand_ratio > 4.0:
            raise ValueError(f"expand_ratio must be in [1.0, 4.0], got {self.expand_ratio}")
        if self.forage_points not in VALID_FORAGE_POINTS:
            raise ValueError(f"forage_points must be in {VALID_FORAGE_POINTS}, got {self.forage_points}")
        # Ensure num_heads divides channels cleanly
        if self.channels % self.num_heads != 0:
            valid_divisors = [h for h in VALID_NUM_HEADS if self.channels % h == 0]
            self.num_heads = valid_divisors[-1] if valid_divisors else 1

    @property
    def total_morpho_steps(self) -> int:
        """Total developmental steps shared by MorphoCell DNA."""
        return self.coarse_steps + self.fine_steps

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MorphoGenome":
        return cls(**copy.deepcopy(data))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "MorphoGenome":
        return cls.from_dict(json.loads(raw))

    def genome_id(self) -> str:
        """Deterministic short SHA-256 hash identifying this exact architecture DNA."""
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    @classmethod
    def random(cls, rng: random.Random | None = None) -> "MorphoGenome":
        """Sample a random valid genome from the developmental search space."""
        r = rng or random
        channels = r.choice(VALID_CHANNELS)
        valid_heads = [h for h in VALID_NUM_HEADS if channels % h == 0]
        n_ops = r.randint(1, 3)
        perception_ops = sorted(r.sample(list(VALID_PERCEPTION_OPS), k=n_ops))
        return cls(
            channels=channels,
            fine_stem_channels=r.choice(VALID_FINE_STEM_CHANNELS),
            coarse_steps=r.randint(1, 3),
            fine_steps=r.randint(1, 4),
            keep_ratio=r.choice(VALID_KEEP_RATIOS),
            num_agents=r.choice(VALID_NUM_AGENTS),
            agent_steps=r.randint(1, 3),
            perception_ops=perception_ops,
            mixing_op=r.choice(VALID_MIXING_OPS),
            expand_ratio=r.choice(VALID_EXPAND_RATIOS),
            use_step_film=r.choice([True, True, False]),
            use_hormonal_context=r.choice([True, True, False]),
            forage_points=r.choice(VALID_FORAGE_POINTS),
            lateral_inhibition=r.choice([True, True, False]),
            num_heads=r.choice(valid_heads),
        )

    def mutate(self, mutation_rate: float = 0.30, rng: random.Random | None = None) -> "MorphoGenome":
        """Create a mutated offspring genome preserving structural validity."""
        r = rng or random
        data = self.to_dict()
        mutated = False

        def maybe_step_choice(key: str, choices: Sequence[Any]) -> None:
            nonlocal mutated
            if r.random() < mutation_rate:
                idx = choices.index(data[key]) if data[key] in choices else 0
                delta = r.choice([-1, 1])
                new_idx = max(0, min(len(choices) - 1, idx + delta))
                if new_idx == idx and len(choices) > 1:
                    new_idx = r.choice([i for i in range(len(choices)) if i != idx])
                data[key] = choices[new_idx]
                mutated = True

        maybe_step_choice("channels", VALID_CHANNELS)
        maybe_step_choice("fine_stem_channels", VALID_FINE_STEM_CHANNELS)
        maybe_step_choice("keep_ratio", VALID_KEEP_RATIOS)
        maybe_step_choice("num_agents", VALID_NUM_AGENTS)
        maybe_step_choice("expand_ratio", VALID_EXPAND_RATIOS)

        if r.random() < mutation_rate:
            data["coarse_steps"] = max(1, min(4, data["coarse_steps"] + r.choice([-1, 1])))
            mutated = True
        if r.random() < mutation_rate:
            data["fine_steps"] = max(1, min(5, data["fine_steps"] + r.choice([-1, 1])))
            mutated = True
        if r.random() < mutation_rate:
            data["agent_steps"] = max(1, min(3, data["agent_steps"] + r.choice([-1, 1])))
            mutated = True
        if r.random() < mutation_rate:
            data["mixing_op"] = r.choice(VALID_MIXING_OPS)
            mutated = True
        if r.random() < mutation_rate:
            ops = list(data["perception_ops"])
            action = r.choice(["add", "remove", "swap"])
            if action == "add" and len(ops) < 4:
                candidates = [op for op in VALID_PERCEPTION_OPS if op not in ops]
                if candidates:
                    ops.append(r.choice(candidates))
            elif action == "remove" and len(ops) > 1:
                ops.pop(r.randrange(len(ops)))
            else:
                idx = r.randrange(len(ops))
                candidates = [op for op in VALID_PERCEPTION_OPS if op not in ops]
                if candidates:
                    ops[idx] = r.choice(candidates)
            data["perception_ops"] = sorted(set(ops))
            mutated = True
        if r.random() < mutation_rate * 0.5:
            data["use_step_film"] = not data["use_step_film"]
            mutated = True
        if r.random() < mutation_rate * 0.5:
            data["use_hormonal_context"] = not data["use_hormonal_context"]
            mutated = True
        if r.random() < mutation_rate * 0.5:
            data["forage_points"] = r.choice(VALID_FORAGE_POINTS)
            mutated = True
        if r.random() < mutation_rate * 0.5:
            data["lateral_inhibition"] = not data["lateral_inhibition"]
            mutated = True

        # Guarantee at least one mutation occurred
        if not mutated:
            data["mixing_op"] = r.choice([m for m in VALID_MIXING_OPS if m != data["mixing_op"]])

        return MorphoGenome.from_dict(data)

    @classmethod
    def crossover(
        cls,
        parent_a: "MorphoGenome",
        parent_b: "MorphoGenome",
        rng: random.Random | None = None,
    ) -> "MorphoGenome":
        """Uniform genetic recombination between two parent genomes."""
        r = rng or random
        da = parent_a.to_dict()
        db = parent_b.to_dict()
        child: Dict[str, Any] = {}
        for key in da:
            if key == "perception_ops":
                union_ops = sorted(set(da[key]) | set(db[key]))
                k = r.randint(1, min(3, len(union_ops)))
                child[key] = sorted(r.sample(union_ops, k=k))
            else:
                child[key] = da[key] if r.random() < 0.5 else db[key]
        return cls.from_dict(child)
