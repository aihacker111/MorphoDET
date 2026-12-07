"""Configuration & Calibrated Scale Presets for LagNet (Lagrangian Vision).

LagNet replaces Eulerian fixed-grid processing with continuous moving visual
particles P^(t) = {(x_i^(t), h_i^(t), m_i^(t))} advecting, interacting via
QK-Norm 2D Continuous RoPE N-body attention, and subdividing (Mitosis) over a
sharp 1-pass asymmetric 3-scale continuous SPH image pyramid (28x28, 14x14, 7x7).

Strict parameter targets:
  - ``pico``  : ~2.45M total params (strictly 2.0M - 2.5M), ~0.64 GFLOPs @ 224x224
  - ``nano``  : ~3.60M total params, ~1.05 GFLOPs @ 224x224
  - ``small`` : ~5.25M total params, ~1.60 GFLOPs @ 224x224
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LagNetConfig:
    """Complete architectural configuration for LagNet & LagNetDetector."""

    tier: str = "pico"

    # 1. Continuous Asymmetric 3-Scale SPH Image Field (1-pass V1@56 -> V2@28 -> V4@14 -> V5@7)
    v1_dim: int = 32
    v2_dim: int = 64
    v4_dim: int = 128
    v5_dim: int = 192
    fine_field_dim: int = 48  # 28x28 fine texture/boundary field (1:2:4 SPH ratio!)
    mid_field_dim: int = 96  # 14x14 mid-level part field
    coarse_field_dim: int = 192  # 7x7 rich semantic field (100% lossless V5 channels!)

    # 2. Unified Weight-Shared Lagrangian Particle Block
    particle_dim: int = 192
    num_heads: int = 4
    block_depth: int = 2
    mlp_ratio: float = 2.0
    head_dim: int = 384  # Clean 2x high-rank classifier expansion (192 -> 384 -> 1000)
    init_grid: int = 7  # N_0 = 7x7 = 49 exact Nyquist lattice matching V5 (7x7)!
    num_ticks: int = 3  # Default Lagrangian advection ticks (scales smoothly to T=1..32)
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
        attn_head_dim = self.particle_dim // self.num_heads
        if attn_head_dim % 4 != 0:
            raise ValueError(
                f"2D Continuous RoPE requires head_dim=particle_dim//num_heads ({attn_head_dim}) divisible by 4"
            )
        if self.init_grid < 2:
            raise ValueError(f"init_grid must be >= 2, got {self.init_grid}")
        if self.num_ticks < 1:
            raise ValueError(f"num_ticks must be >= 1, got {self.num_ticks}")

    @property
    def sensed_dim(self) -> int:
        return self.fine_field_dim + self.mid_field_dim + self.coarse_field_dim

    @property
    def init_particles(self) -> int:
        return self.init_grid * self.init_grid

    @classmethod
    def preset(cls, tier: str = "pico") -> "LagNetConfig":
        """Return calibrated scale presets (pico / nano / small)."""
        t = tier.lower().strip()
        if t == "pico":
            # Clean 32/64/128/192 & 1:2:4 SPH (48/96/192), D=192 -> 384 -> 1000 (~2.38M, ~0.60G)
            return cls(
                tier="pico",
                v1_dim=32,
                v2_dim=64,
                v4_dim=128,
                v5_dim=192,
                fine_field_dim=48,
                mid_field_dim=96,
                coarse_field_dim=192,
                particle_dim=192,
                num_heads=4,
                block_depth=2,
                mlp_ratio=2.0,
                head_dim=384,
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
            # Pure powers-of-2: 32/64/128/256 & SPH (64/128/256), D=256 -> 512 -> 1000 (~3.65M, ~0.95G)
            return cls(
                tier="nano",
                v1_dim=32,
                v2_dim=64,
                v4_dim=128,
                v5_dim=256,
                fine_field_dim=64,
                mid_field_dim=128,
                coarse_field_dim=256,
                particle_dim=256,
                num_heads=4,
                block_depth=2,
                mlp_ratio=2.0,
                head_dim=512,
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
            # Clean 48/96/192/288 & SPH (64/128/256), D=320 -> 640 -> 1000 (~5.25M, ~1.48G)
            return cls(
                tier="small",
                v1_dim=48,
                v2_dim=96,
                v4_dim=192,
                v5_dim=288,
                fine_field_dim=64,
                mid_field_dim=128,
                coarse_field_dim=256,
                particle_dim=320,
                num_heads=5,
                block_depth=2,
                mlp_ratio=2.0,
                head_dim=640,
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
            f"LagNet-{self.tier} SPH=({self.v1_dim}/{self.v2_dim}/{self.v4_dim}/{self.v5_dim}"
            f"->{self.fine_field_dim}+{self.mid_field_dim}+{self.coarse_field_dim}) "
            f"D={self.particle_dim}x{self.block_depth}->{self.head_dim} H={self.num_heads} "
            f"N={self.init_particles}->{n_end} T={self.num_ticks}"
        )
