"""Configuration & Calibrated Scale Presets for LagNet (Lagrangian Vision).

LagNet replaces Eulerian fixed-grid processing with continuous moving visual
particles P^(t) = {(x_i^(t), h_i^(t), m_i^(t))} advecting, interacting via
QK-Norm 2D Continuous RoPE N-body attention, and subdividing (Mitosis) over a
sharp 1-pass 3-scale continuous SPH image pyramid (28x28, 14x14, 7x7).

Strict parameter targets:
  - ``pico``  : ~2.40M total params (strictly 2.0M - 2.5M), ~0.72 GFLOPs @ 224x224
  - ``nano``  : ~3.55M total params, ~1.25 GFLOPs @ 224x224
  - ``small`` : ~5.10M total params, ~1.85 GFLOPs @ 224x224
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LagNetConfig:
    """Complete architectural configuration for LagNet & LagNetDetector."""

    tier: str = "pico"

    # 1. Continuous 3-Scale SPH Image Field (1-pass V1@56 -> V2@28 -> V4@14 -> V5@7)
    v1_dim: int = 32
    v2_dim: int = 64
    v4_dim: int = 128
    v5_dim: int = 200
    field_dim: int = 80  # Per-scale projected dim -> 3 * 80 = 240 total sensed dim

    # 2. Unified Weight-Shared Lagrangian Particle Block
    particle_dim: int = 224
    num_heads: int = 4
    block_depth: int = 2
    mlp_ratio: float = 2.0
    init_grid: int = 7  # N_0 = 7x7 = 49 exact Nyquist lattice matching V5 (7x7)!
    num_ticks: int = 3  # Default Lagrangian advection ticks (scales freely to T=1..32)
    mitosis_add: int = 8  # Batched Mitosis splits per tick (49 -> 57 -> 65)
    max_particles: int = 160  # Safety cap for unbounded inference-time Mitosis
    advect_dt: float = 0.28  # Max per-tick particle displacement in [-1, 1]^2
    repulsion_sigma: float = 0.14  # Short-range Gaussian repulsion radius
    split_offset: float = 0.06  # Initial child displacement along boundary tangent
    min_halt_ticks: int = 2  # Earliest tick for mechanical equilibrium halting

    # 3. Regularization
    drop_rate: float = 0.05
    drop_path: float = 0.04

    # 4. Downstream COCO Object Detection Head (LagNetDetector)
    det_channels: int = 128
    num_agents: int = 100
    agent_steps: int = 3
    forage_points: int = 4

    def __post_init__(self) -> None:
        if self.particle_dim % self.num_heads != 0:
            raise ValueError(
                f"particle_dim ({self.particle_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        head_dim = self.particle_dim // self.num_heads
        if head_dim % 4 != 0:
            raise ValueError(
                f"2D Continuous RoPE requires head_dim=particle_dim//num_heads ({head_dim}) divisible by 4"
            )
        if self.init_grid < 2:
            raise ValueError(f"init_grid must be >= 2, got {self.init_grid}")
        if self.num_ticks < 1:
            raise ValueError(f"num_ticks must be >= 1, got {self.num_ticks}")

    @property
    def init_particles(self) -> int:
        return self.init_grid * self.init_grid

    @classmethod
    def preset(cls, tier: str = "pico") -> "LagNetConfig":
        """Return calibrated scale presets (pico / nano / small)."""
        t = tier.lower().strip()
        if t == "pico":
            # Target: ~2.38M params (strictly in 2.0M - 2.5M), ~0.66 GFLOPs @ 224x224
            return cls(
                tier="pico",
                v1_dim=32,
                v2_dim=64,
                v4_dim=128,
                v5_dim=200,
                field_dim=80,
                particle_dim=224,
                num_heads=4,
                block_depth=2,
                mlp_ratio=2.0,
                init_grid=7,
                num_ticks=3,
                mitosis_add=8,
                max_particles=160,
                advect_dt=0.28,
                repulsion_sigma=0.14,
                split_offset=0.06,
                min_halt_ticks=2,
                drop_rate=0.05,
                drop_path=0.04,
                det_channels=128,
                num_agents=100,
                agent_steps=3,
                forage_points=4,
            )
        if t == "nano":
            # Target: ~3.50M params, ~1.05 GFLOPs @ 224x224
            return cls(
                tier="nano",
                v1_dim=40,
                v2_dim=80,
                v4_dim=152,
                v5_dim=240,
                field_dim=96,
                particle_dim=288,
                num_heads=6,
                block_depth=2,
                mlp_ratio=2.1,
                init_grid=7,
                num_ticks=3,
                mitosis_add=12,
                max_particles=192,
                advect_dt=0.28,
                repulsion_sigma=0.14,
                split_offset=0.06,
                min_halt_ticks=2,
                drop_rate=0.08,
                drop_path=0.06,
                det_channels=160,
                num_agents=150,
                agent_steps=3,
                forage_points=4,
            )
        if t == "small":
            # Target: ~5.10M params, ~1.85 GFLOPs @ 224x224
            return cls(
                tier="small",
                v1_dim=48,
                v2_dim=96,
                v4_dim=192,
                v5_dim=320,
                field_dim=112,
                particle_dim=336,
                num_heads=6,
                block_depth=2,
                mlp_ratio=2.5,
                init_grid=7,
                num_ticks=3,
                mitosis_add=16,
                max_particles=224,
                advect_dt=0.28,
                repulsion_sigma=0.13,
                split_offset=0.055,
                min_halt_ticks=2,
                drop_rate=0.10,
                drop_path=0.08,
                det_channels=192,
                num_agents=200,
                agent_steps=3,
                forage_points=4,
            )
        raise ValueError(f"Unknown LagNet tier '{tier}'. Choose from: pico, nano, small.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LagNetConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "LagNetConfig":
        return cls.from_dict(json.loads(text))

    def summary(self) -> str:
        n_end = self.init_particles + max(0, self.num_ticks - 1) * self.mitosis_add
        return (
            f"LagNet-{self.tier} SPH=({self.v1_dim}/{self.v2_dim}/{self.v4_dim}/{self.v5_dim}->{self.field_dim}x3) "
            f"D={self.particle_dim}x{self.block_depth} H={self.num_heads} "
            f"N={self.init_particles}->{n_end} T={self.num_ticks}"
        )
