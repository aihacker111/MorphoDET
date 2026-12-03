"""Evolutionary Genome (DNA) specification for MorphoDet v2 (Bio-DNA).

A ``MorphoGenome`` encodes the complete developmental rules of a MorphoDet / MorphoNet organism:
- Shared cellular state dimensionality and multi-scale perception filters
  (local 3x3/5x5/7x7, dilated, Sobel, Laplacian, stride-32 paracrine macro-diffusion)
- Evolved cellular mixing topology (Star-DWConv, SwiGLU, GEGLU, MLP-SiLU, Gated-Conv)
- Alternative RNA Splicing / KernelWarehouse dynamic gene bank (``warehouse_cells``)
- Epigenetic Low-Rank Gene Expression per developmental step (``epigenetic_rank``)
- Multi-Compartment Hyper-Connections (``hyper_streams``) & Soft Mixture-of-Recursions
- Structural Re-parameterization during training (``use_rep_perception``, 0 inference cost)
- Hierarchical Stride-32 Macro Stage with optional Single-Head Attention (SHViT)
- Apoptosis survival ratio (Top-K structured sparsity) & Competitive Hunter Agents

100% backward-compatible with v1.0 genome JSON files.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

VALID_CHANNELS: Tuple[int, ...] = (48, 64, 80, 96, 112, 128, 160, 192, 224, 256)
VALID_FINE_STEM_CHANNELS: Tuple[int, ...] = (16, 24, 32, 48, 64)
VALID_PERCEPTION_OPS: Tuple[str, ...] = (
    "local_3x3",
    "dilated_3x3",
    "sobel_xy",
    "laplacian",
    "local_5x5",
    "local_7x7",
    "macro_diffusion",
)
VALID_MIXING_OPS: Tuple[str, ...] = ("swiglu", "geglu", "mlp_silu", "gated_conv", "star_dw")
VALID_EXPAND_RATIOS: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
VALID_KEEP_RATIOS: Tuple[float, ...] = (0.12, 0.16, 0.20, 0.25, 0.30, 0.40)
VALID_NUM_AGENTS: Tuple[int, ...] = (32, 48, 64, 80, 100, 128)
VALID_FORAGE_POINTS: Tuple[int, ...] = (4, 8)
VALID_NUM_HEADS: Tuple[int, ...] = (2, 4, 8)
VALID_EPIGENETIC_RANKS: Tuple[int, ...] = (0, 8, 16, 24, 32)
VALID_WAREHOUSE_CELLS: Tuple[int, ...] = (1, 2, 4, 6, 8)
VALID_HYPER_STREAMS: Tuple[int, ...] = (1, 2)

# Search-space bounds per target parameter tier (Micro <= 0.5M, Pico <= 1.0M, Nano <= 2.0M)
TIER_SEARCH_BOUNDS: Dict[str, Dict[str, Any]] = {
    "micro": {
        "max_params": 500_000,
        "channels": (64, 80, 96, 112, 128),
        "fine_stem_channels": (16, 24, 32),
        "coarse_steps": (2, 4),
        "macro_steps": (1, 2),
        "fine_steps": (1, 3),
        "expand_ratios": (1.5, 2.0, 2.5),
        "epigenetic_ranks": (0, 8, 16),
        "warehouse_cells": (1, 2, 4),
    },
    "pico": {
        "max_params": 1_000_000,
        "channels": (112, 128, 160, 192),
        "fine_stem_channels": (24, 32, 48),
        "coarse_steps": (2, 5),
        "macro_steps": (1, 3),
        "fine_steps": (1, 3),
        "expand_ratios": (1.5, 2.0, 2.5, 3.0),
        "epigenetic_ranks": (8, 16, 24),
        "warehouse_cells": (1, 2, 4, 6),
    },
    "nano": {
        "max_params": 2_000_000,
        "channels": (160, 192, 224, 256),
        "fine_stem_channels": (32, 48, 64),
        "coarse_steps": (3, 6),
        "macro_steps": (2, 4),
        "fine_steps": (2, 4),
        "expand_ratios": (2.0, 2.5, 3.0),
        "epigenetic_ranks": (8, 16, 24, 32),
        "warehouse_cells": (2, 4, 6, 8),
    },
}


@dataclass
class MorphoGenome:
    """Compact Bio-DNA encoding a MorphoDet / MorphoNet organism's morphology and metabolism."""

    # Core v1.0 genes (defaults preserve exact v1.0 behavior)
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

    # MorphoCell v2 Bio-DNA genes (defaults = off/1 so v1.0 JSONs load identically)
    epigenetic_rank: int = 0
    warehouse_cells: int = 1
    hyper_streams: int = 1
    use_rep_perception: bool = False
    macro_steps: int = 0
    use_macro_sh_attn: bool = False
    use_soft_recursion: bool = False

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
        if not (0 <= self.macro_steps <= 4):
            raise ValueError(f"macro_steps must be in [0, 4], got {self.macro_steps}")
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
        self.perception_ops = sorted(set(self.perception_ops))
        if self.mixing_op not in VALID_MIXING_OPS:
            raise ValueError(f"Unknown mixing op '{self.mixing_op}'. Valid: {VALID_MIXING_OPS}")
        if self.expand_ratio < 1.0 or self.expand_ratio > 4.0:
            raise ValueError(f"expand_ratio must be in [1.0, 4.0], got {self.expand_ratio}")
        if self.forage_points not in VALID_FORAGE_POINTS:
            raise ValueError(f"forage_points must be in {VALID_FORAGE_POINTS}, got {self.forage_points}")
        if self.epigenetic_rank < 0 or self.epigenetic_rank > 64:
            raise ValueError(f"epigenetic_rank must be in [0, 64], got {self.epigenetic_rank}")
        if self.warehouse_cells < 1 or self.warehouse_cells > 16:
            raise ValueError(f"warehouse_cells must be in [1, 16], got {self.warehouse_cells}")
        if self.hyper_streams not in VALID_HYPER_STREAMS:
            raise ValueError(f"hyper_streams must be in {VALID_HYPER_STREAMS}, got {self.hyper_streams}")
        # Ensure num_heads divides channels cleanly
        if self.channels % self.num_heads != 0:
            valid_divisors = [h for h in VALID_NUM_HEADS if self.channels % h == 0]
            self.num_heads = valid_divisors[-1] if valid_divisors else 1

    @property
    def total_morpho_steps(self) -> int:
        """Total developmental steps shared by MorphoCell DNA (coarse + macro + fine)."""
        return self.coarse_steps + self.macro_steps + self.fine_steps

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MorphoGenome":
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: copy.deepcopy(v) for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "MorphoGenome":
        return cls.from_dict(json.loads(raw))

    def genome_id(self) -> str:
        """Deterministic short SHA-256 hash identifying this exact architecture DNA."""
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    def summary(self) -> str:
        """Compact human-readable DNA summary string."""
        v2_tags = []
        if self.warehouse_cells > 1:
            v2_tags.append(f"KW={self.warehouse_cells}")
        if self.epigenetic_rank > 0:
            v2_tags.append(f"r={self.epigenetic_rank}")
        if self.hyper_streams > 1:
            v2_tags.append(f"HC={self.hyper_streams}")
        if self.use_rep_perception:
            v2_tags.append("Rep")
        if self.use_macro_sh_attn and self.macro_steps > 0:
            v2_tags.append("SHAttn")
        if self.use_soft_recursion:
            v2_tags.append("SoftMoR")
        tag_str = (" " + "+".join(v2_tags)) if v2_tags else ""
        t_str = (
            f"{self.coarse_steps}+{self.macro_steps}+{self.fine_steps}"
            if self.macro_steps > 0
            else f"{self.coarse_steps}+{self.fine_steps}"
        )
        return (
            f"C={self.channels} T={t_str} K={self.keep_ratio:.2f} "
            f"N={self.num_agents} {self.mixing_op}{tag_str}"
        )

    @classmethod
    def preset(cls, tier: str) -> "MorphoGenome":
        """Return a calibrated MorphoCell v2 Bio-DNA starter genome for Micro / Pico / Nano tiers."""
        t = tier.lower().strip()
        if t == "micro":
            # Target: <= 0.5M backbone / detector params
            return cls(
                channels=112,
                fine_stem_channels=32,
                coarse_steps=3,
                macro_steps=2,
                fine_steps=2,
                keep_ratio=0.25,
                num_agents=100,
                agent_steps=2,
                perception_ops=["local_3x3", "local_7x7", "macro_diffusion"],
                mixing_op="star_dw",
                expand_ratio=2.0,
                use_step_film=True,
                use_hormonal_context=True,
                forage_points=4,
                lateral_inhibition=True,
                num_heads=4,
                epigenetic_rank=8,
                warehouse_cells=4,
                hyper_streams=2,
                use_rep_perception=True,
                use_macro_sh_attn=True,
                use_soft_recursion=True,
            )
        if t == "pico":
            # Target: <= 1.0M backbone / detector params
            return cls(
                channels=160,
                fine_stem_channels=48,
                coarse_steps=4,
                macro_steps=2,
                fine_steps=2,
                keep_ratio=0.25,
                num_agents=100,
                agent_steps=2,
                perception_ops=["local_3x3", "local_7x7", "macro_diffusion"],
                mixing_op="star_dw",
                expand_ratio=2.0,
                use_step_film=True,
                use_hormonal_context=True,
                forage_points=4,
                lateral_inhibition=True,
                num_heads=4,
                epigenetic_rank=16,
                warehouse_cells=4,
                hyper_streams=2,
                use_rep_perception=True,
                use_macro_sh_attn=True,
                use_soft_recursion=True,
            )
        if t == "nano":
            # Target: <= 2.0M backbone / detector params
            return cls(
                channels=224,
                fine_stem_channels=48,
                coarse_steps=4,
                macro_steps=3,
                fine_steps=2,
                keep_ratio=0.25,
                num_agents=100,
                agent_steps=2,
                perception_ops=["local_3x3", "local_7x7", "macro_diffusion"],
                mixing_op="star_dw",
                expand_ratio=2.5,
                use_step_film=True,
                use_hormonal_context=True,
                forage_points=4,
                lateral_inhibition=True,
                num_heads=4,
                epigenetic_rank=16,
                warehouse_cells=4,
                hyper_streams=2,
                use_rep_perception=True,
                use_macro_sh_attn=True,
                use_soft_recursion=True,
            )
        raise ValueError(f"Unknown MorphoGenome preset '{tier}'. Choose: micro | pico | nano")

    @classmethod
    def random(
        cls,
        rng: Optional[random.Random] = None,
        tier: Optional[str] = None,
        v2_dna: bool = False,
    ) -> "MorphoGenome":
        """Sample a random valid genome from the developmental search space."""
        r = rng or random
        if tier is not None and tier.lower() in TIER_SEARCH_BOUNDS:
            b = TIER_SEARCH_BOUNDS[tier.lower()]
            channels = r.choice(b["channels"])
            fine_ch = r.choice(b["fine_stem_channels"])
            c_steps = r.randint(*b["coarse_steps"])
            m_steps = r.randint(*b["macro_steps"])
            f_steps = r.randint(*b["fine_steps"])
            exp_ratio = r.choice(b["expand_ratios"])
            epi_rank = r.choice(b["epigenetic_ranks"])
            kw_cells = r.choice(b["warehouse_cells"])
            v2_dna = True
        else:
            channels = r.choice(VALID_CHANNELS[:6] if not v2_dna else VALID_CHANNELS)
            fine_ch = r.choice(VALID_FINE_STEM_CHANNELS[:4] if not v2_dna else VALID_FINE_STEM_CHANNELS)
            c_steps = r.randint(1, 3) if not v2_dna else r.randint(2, 5)
            m_steps = 0 if not v2_dna else r.randint(1, 3)
            f_steps = r.randint(1, 4)
            exp_ratio = r.choice(VALID_EXPAND_RATIOS)
            epi_rank = 0 if not v2_dna else r.choice(VALID_EPIGENETIC_RANKS)
            kw_cells = 1 if not v2_dna else r.choice(VALID_WAREHOUSE_CELLS)

        valid_heads = [h for h in VALID_NUM_HEADS if channels % h == 0]
        n_ops = r.randint(1, 3)
        ops_pool = list(VALID_PERCEPTION_OPS) if v2_dna else list(VALID_PERCEPTION_OPS[:5])
        perception_ops = sorted(r.sample(ops_pool, k=n_ops))
        mix_pool = VALID_MIXING_OPS if v2_dna else VALID_MIXING_OPS[:4]

        return cls(
            channels=channels,
            fine_stem_channels=fine_ch,
            coarse_steps=c_steps,
            macro_steps=m_steps,
            fine_steps=f_steps,
            keep_ratio=r.choice(VALID_KEEP_RATIOS),
            num_agents=r.choice(VALID_NUM_AGENTS),
            agent_steps=r.randint(1, 3),
            perception_ops=perception_ops,
            mixing_op=r.choice(mix_pool),
            expand_ratio=exp_ratio,
            use_step_film=r.choice([True, True, False]),
            use_hormonal_context=r.choice([True, True, False]),
            forage_points=r.choice(VALID_FORAGE_POINTS),
            lateral_inhibition=r.choice([True, True, False]),
            num_heads=r.choice(valid_heads),
            epigenetic_rank=epi_rank,
            warehouse_cells=kw_cells,
            hyper_streams=r.choice(VALID_HYPER_STREAMS) if v2_dna else 1,
            use_rep_perception=r.choice([True, True, False]) if v2_dna else False,
            use_macro_sh_attn=(r.choice([True, True, False]) if m_steps > 0 else False),
            use_soft_recursion=r.choice([True, True, False]) if v2_dna else False,
        )

    def mutate(
        self,
        mutation_rate: float = 0.30,
        rng: Optional[random.Random] = None,
        tier: Optional[str] = None,
    ) -> "MorphoGenome":
        """Create a mutated offspring genome preserving structural validity and optional tier bounds."""
        r = rng or random
        data = self.to_dict()
        mutated = False

        bounds = TIER_SEARCH_BOUNDS.get(tier.lower()) if tier else None
        is_v2 = (
            bounds is not None
            or self.epigenetic_rank > 0
            or self.warehouse_cells > 1
            or self.hyper_streams > 1
            or self.macro_steps > 0
            or self.use_rep_perception
            or self.use_soft_recursion
            or self.mixing_op == "star_dw"
        )

        ch_choices = bounds["channels"] if bounds else (VALID_CHANNELS if is_v2 else VALID_CHANNELS[:6])
        fine_choices = (
            bounds["fine_stem_channels"]
            if bounds
            else (VALID_FINE_STEM_CHANNELS if is_v2 else VALID_FINE_STEM_CHANNELS[:4])
        )
        exp_choices = bounds["expand_ratios"] if bounds else VALID_EXPAND_RATIOS
        epi_choices = bounds["epigenetic_ranks"] if bounds else VALID_EPIGENETIC_RANKS
        kw_choices = bounds["warehouse_cells"] if bounds else VALID_WAREHOUSE_CELLS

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

        maybe_step_choice("channels", ch_choices)
        maybe_step_choice("fine_stem_channels", fine_choices)
        maybe_step_choice("keep_ratio", VALID_KEEP_RATIOS)
        maybe_step_choice("num_agents", VALID_NUM_AGENTS)
        maybe_step_choice("expand_ratio", exp_choices)

        c_lo, c_hi = bounds["coarse_steps"] if bounds else (1, 6 if is_v2 else 4)
        f_lo, f_hi = bounds["fine_steps"] if bounds else (1, 5)
        if r.random() < mutation_rate:
            data["coarse_steps"] = max(c_lo, min(c_hi, data["coarse_steps"] + r.choice([-1, 1])))
            mutated = True
        if r.random() < mutation_rate:
            data["fine_steps"] = max(f_lo, min(f_hi, data["fine_steps"] + r.choice([-1, 1])))
            mutated = True
        if r.random() < mutation_rate:
            data["agent_steps"] = max(1, min(3, data["agent_steps"] + r.choice([-1, 1])))
            mutated = True

        mix_pool = VALID_MIXING_OPS if is_v2 else VALID_MIXING_OPS[:4]
        if r.random() < mutation_rate:
            data["mixing_op"] = r.choice(mix_pool)
            mutated = True

        ops_pool = VALID_PERCEPTION_OPS if is_v2 else VALID_PERCEPTION_OPS[:5]
        if r.random() < mutation_rate:
            ops = list(data["perception_ops"])
            action = r.choice(["add", "remove", "swap"])
            if action == "add" and len(ops) < 4:
                candidates = [op for op in ops_pool if op not in ops]
                if candidates:
                    ops.append(r.choice(candidates))
            elif action == "remove" and len(ops) > 1:
                ops.pop(r.randrange(len(ops)))
            else:
                idx = r.randrange(len(ops))
                candidates = [op for op in ops_pool if op not in ops]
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

        # MorphoCell v2 Bio-DNA mutations
        if is_v2:
            maybe_step_choice("epigenetic_rank", epi_choices)
            maybe_step_choice("warehouse_cells", kw_choices)
            m_lo, m_hi = bounds["macro_steps"] if bounds else (0, 4)
            if r.random() < mutation_rate:
                data["macro_steps"] = max(m_lo, min(m_hi, data["macro_steps"] + r.choice([-1, 1])))
                mutated = True
            if r.random() < mutation_rate * 0.5:
                data["hyper_streams"] = 2 if data["hyper_streams"] == 1 else 1
                mutated = True
            if r.random() < mutation_rate * 0.5:
                data["use_rep_perception"] = not data["use_rep_perception"]
                mutated = True
            if r.random() < mutation_rate * 0.5:
                data["use_macro_sh_attn"] = not data["use_macro_sh_attn"]
                mutated = True
            if r.random() < mutation_rate * 0.5:
                data["use_soft_recursion"] = not data["use_soft_recursion"]
                mutated = True

        if not mutated:
            data["mixing_op"] = r.choice([m for m in mix_pool if m != data["mixing_op"]])

        return MorphoGenome.from_dict(data)

    @classmethod
    def crossover(
        cls,
        parent_a: "MorphoGenome",
        parent_b: "MorphoGenome",
        rng: Optional[random.Random] = None,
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
