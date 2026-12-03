"""Configuration & First-Principles Scaling Laws for MorphoPDE (ALife × Physics × Math).

Every MorphoPDE organism is uniquely defined by a compact set of physical PDE parameters:
    - ``channels`` (C): dimensionality of the cellular morphogen field u(x, t)
    - ``fine_stem_channels`` (C_f): photoreceptor boundary cache width at stride-8
    - ``step_ranks`` (r_0..r_{T-1}): per-step low-rank epigenetic perturbation ranks
    - ``expand_ratio`` (E): mass-action bilinear reaction width ratio
    - ``coarse_steps`` (T_c), ``macro_steps`` (T_m), ``fine_steps`` (T_f): PDE integration horizons
    - ``keep_ratio`` (K): Adaptive Mesh Refinement (AMR: Apoptosis/Mitosis) survival fraction
    - ``diffusion_kernel`` (k): spatial radius of Perona-Malik anisotropic diffusion

Provides calibrated presets for ``micro`` (<= 0.5M), ``pico`` (<= 1.0M), and ``nano`` (<= 2.0M).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MorphoPDEConfig:
    """Minimalist first-principles physical specification of a MorphoPDE organism."""

    # Field & stem geometry
    channels: int = 112
    fine_stem_channels: int = 32
    expand_ratio: float = 2.0
    diffusion_kernel: int = 7

    # Multigrid & Adaptive Mesh Refinement (AMR) integration horizons
    coarse_steps: int = 4
    macro_steps: int = 2
    fine_steps: int = 2
    keep_ratio: float = 0.25

    # Per-step epigenetic low-rank perturbation W(t) = W_0 + U_t V_t
    base_rank: int = 12
    step_ranks: Optional[List[int]] = None

    # Detection readout (Lagrangian interacting particle probes; unused by classifier)
    num_agents: int = 100
    agent_steps: int = 2
    forage_points: int = 4
    num_heads: int = 4

    # Metabolic resource cap for Online Ontogenetic Self-Evolution (full detector params)
    max_detector_params: int = 500_000

    def __post_init__(self) -> None:
        self.validate()

    @property
    def total_steps(self) -> int:
        return self.coarse_steps + self.macro_steps + self.fine_steps

    def resolved_step_ranks(self) -> List[int]:
        """Return exact list of per-step low-rank dimensions of length ``total_steps``."""
        if self.step_ranks is None or len(self.step_ranks) != self.total_steps:
            return [self.base_rank] * self.total_steps
        return [int(r) for r in self.step_ranks]

    def validate(self) -> None:
        if self.channels <= 0 or self.channels % 8 != 0:
            raise ValueError(f"channels must be positive and divisible by 8, got {self.channels}")
        if self.fine_stem_channels <= 0 or self.fine_stem_channels % 4 != 0:
            raise ValueError(f"fine_stem_channels must be divisible by 4, got {self.fine_stem_channels}")
        if not (1 <= self.coarse_steps <= 8):
            raise ValueError(f"coarse_steps must be in [1, 8], got {self.coarse_steps}")
        if not (0 <= self.macro_steps <= 6):
            raise ValueError(f"macro_steps must be in [0, 6], got {self.macro_steps}")
        if not (1 <= self.fine_steps <= 6):
            raise ValueError(f"fine_steps must be in [1, 6], got {self.fine_steps}")
        if not (0.05 <= self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in [0.05, 1.0], got {self.keep_ratio}")
        if self.diffusion_kernel not in (3, 5, 7, 9):
            raise ValueError(f"diffusion_kernel must be odd in {{3,5,7,9}}, got {self.diffusion_kernel}")
        if self.base_rank < 0 or self.base_rank > 64:
            raise ValueError(f"base_rank must be in [0, 64], got {self.base_rank}")
        if self.step_ranks is None:
            self.step_ranks = [self.base_rank] * self.total_steps
        elif len(self.step_ranks) != self.total_steps:
            # Pad or trim gracefully
            ranks = list(self.step_ranks)
            while len(ranks) < self.total_steps:
                ranks.append(self.base_rank)
            self.step_ranks = ranks[: self.total_steps]
        if self.channels % self.num_heads != 0:
            for h in (8, 4, 2, 1):
                if self.channels % h == 0:
                    self.num_heads = h
                    break

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MorphoPDEConfig":
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: copy.deepcopy(v) for k, v in data.items() if k in valid})

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "MorphoPDEConfig":
        return cls.from_dict(json.loads(raw))

    def config_id(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    def summary(self) -> str:
        ranks = self.resolved_step_ranks()
        r_str = (
            f"r={ranks[0]}"
            if len(set(ranks)) == 1
            else f"r=[{','.join(str(x) for x in ranks)}]"
        )
        return (
            f"C={self.channels} T=({self.coarse_steps},{self.macro_steps},{self.fine_steps}) "
            f"k={self.diffusion_kernel} K={self.keep_ratio:.2f} {r_str}"
        )

    @classmethod
    def preset(cls, tier: str) -> "MorphoPDEConfig":
        """Return calibrated Micro (<=0.5M), Pico (<=1.0M), or Nano (<=2.0M) PDE configs."""
        t = tier.lower().strip()
        if t == "micro":
            return cls(
                channels=112,
                fine_stem_channels=32,
                expand_ratio=2.0,
                diffusion_kernel=7,
                coarse_steps=4,
                macro_steps=2,
                fine_steps=2,
                keep_ratio=0.25,
                base_rank=12,
                num_agents=100,
                max_detector_params=500_000,
            )
        if t == "pico":
            return cls(
                channels=160,
                fine_stem_channels=48,
                expand_ratio=2.0,
                diffusion_kernel=7,
                coarse_steps=4,
                macro_steps=2,
                fine_steps=2,
                keep_ratio=0.25,
                base_rank=16,
                num_agents=100,
                max_detector_params=1_000_000,
            )
        if t == "nano":
            return cls(
                channels=224,
                fine_stem_channels=48,
                expand_ratio=2.5,
                diffusion_kernel=7,
                coarse_steps=4,
                macro_steps=3,
                fine_steps=2,
                keep_ratio=0.25,
                base_rank=20,
                num_agents=100,
                max_detector_params=2_000_000,
            )
        raise ValueError(f"Unknown MorphoPDE tier '{tier}'. Choose: micro | pico | nano")
