"""Configuration & Pure Power-of-2 Presets for LagNet (Living Active Bayesian Vision).

One single unified mathematical principle — Active Bayesian Inference over a
Frozen Visual World I, Active Continuous Probes (x_k, z_k), and Living Memory M^(t):

    p(y | I, M)  propto  p(I | y) * p(y | M)

Every behavior emerges directly from this single loop:
  - Anchored Frozen World I (Value Residual by construction; zero over-smoothing)
  - Contrastive Signal-vs-Background Cross-Attention (cancels clutter natively)
  - Continuous Probe Centroids x_k = E_{alpha+}[p] (0 extra advection params!)
  - Top-Down Spatial Active Foveal Zoom + Feature Precision Gain
  - Epistemic Curiosity / Inhibition of Return (IOR) modulated by Surprise
  - Contractive Surprise-Gated Living Memory M^(t) (persists across frames, 0 backprop)
  - Homeostatic KL Belief-Convergence Halting (0 extra halting network!)
  - Optional Darwinian Probe & Innate-Memory Selection (0% extra FLOPs)

Strict parameter targets (pure powers of 2 / multiples of 32):
  - ``pico``  : ~2.35M - 2.45M params (strictly 2.0M - 2.5M), ~0.52 GFLOPs @ 224x224
  - ``nano``  : ~3.55M params, ~0.82 GFLOPs @ 224x224
  - ``small`` : ~5.10M params, ~1.25 GFLOPs @ 224x224
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LagNetConfig:
    """Complete architectural configuration for Living Bayesian LagNet & LagNetDetector."""

    tier: str = "pico"

    # 1. Frozen Multi-Scale Visual World I (1-pass V1@56 -> V2@28 -> V4@14 -> V5@7)
    v1_dim: int = 32
    v2_dim: int = 64
    v4_dim: int = 128
    v5_dim: int = 256
    v4_blocks: int = 3
    v5_blocks: int = 2

    # 2. Unified Weight-Shared Living Bayesian Core
    embed_dim: int = 256
    num_heads: int = 4
    ffn_dim: int = 256  # Pure power-of-2 SwiGLU hidden dim (3 x 256x256 matrices)
    num_probes: int = 16  # K active continuous visual probes ("eyes")
    num_memory: int = 16  # E living associative memory slots ("mind")
    zoom_topk: int = 32  # Top-M fine 14x14+28x28 patches zoomed per active tick
    num_ticks: int = 4  # Default living inference ticks (scales cleanly to T=1..16)
    min_halt_ticks: int = 2  # Earliest tick for homeostatic KL belief halting

    # 3. Regularization
    drop_rate: float = 0.05
    drop_path: float = 0.05

    # 4. Downstream COCO Object Detection Head (LagNetDetector)
    det_channels: int = 128
    num_agents: int = 100
    agent_steps: int = 3
    forage_points: int = 4

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        head_dim = self.embed_dim // self.num_heads
        # Differential attention splits each head into 2 halves; each half uses 2D RoPE (divisible by 4)
        if head_dim % 8 != 0:
            raise ValueError(
                f"Contrastive 2D-RoPE requires head_dim=embed_dim//num_heads ({head_dim}) divisible by 8"
            )
        if self.num_probes < 2:
            raise ValueError(f"num_probes must be >= 2, got {self.num_probes}")
        if self.num_memory < 2:
            raise ValueError(f"num_memory must be >= 2, got {self.num_memory}")
        if self.num_ticks < 1:
            raise ValueError(f"num_ticks must be >= 1, got {self.num_ticks}")

    @classmethod
    def preset(cls, tier: str = "pico") -> "LagNetConfig":
        """Return calibrated pure-power-of-2 presets (pico / nano / small)."""
        t = tier.lower().strip()
        if t == "pico":
            # 100% pure powers of 2: 32/64/128/256, D=256, H=4x64, SwiGLU=256, K=16, E=16, Zoom=32, T=4
            return cls(
                tier="pico",
                v1_dim=32,
                v2_dim=64,
                v4_dim=128,
                v5_dim=256,
                v4_blocks=3,
                v5_blocks=2,
                embed_dim=256,
                num_heads=4,
                ffn_dim=256,
                num_probes=16,
                num_memory=16,
                zoom_topk=32,
                num_ticks=4,
                min_halt_ticks=2,
                drop_rate=0.05,
                drop_path=0.05,
                det_channels=128,
                num_agents=100,
                agent_steps=3,
                forage_points=4,
            )
        if t == "nano":
            # Target: ~3.60M params, ~0.73 GFLOPs @ 224x224
            return cls(
                tier="nano",
                v1_dim=32,
                v2_dim=64,
                v4_dim=160,
                v5_dim=320,
                v4_blocks=3,
                v5_blocks=2,
                embed_dim=320,
                num_heads=5,
                ffn_dim=320,
                num_probes=16,
                num_memory=16,
                zoom_topk=32,
                num_ticks=4,
                min_halt_ticks=2,
                drop_rate=0.08,
                drop_path=0.07,
                det_channels=160,
                num_agents=150,
                agent_steps=3,
                forage_points=4,
            )
        if t == "small":
            # Target: ~5.15M params, ~1.28 GFLOPs @ 224x224
            return cls(
                tier="small",
                v1_dim=48,
                v2_dim=96,
                v4_dim=192,
                v5_dim=384,
                v4_blocks=3,
                v5_blocks=2,
                embed_dim=384,
                num_heads=6,
                ffn_dim=384,
                num_probes=24,
                num_memory=24,
                zoom_topk=48,
                num_ticks=4,
                min_halt_ticks=2,
                drop_rate=0.10,
                drop_path=0.09,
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
        return (
            f"LagNet-{self.tier} World=({self.v1_dim}/{self.v2_dim}/{self.v4_dim}/{self.v5_dim}) "
            f"D={self.embed_dim} H={self.num_heads} Probes={self.num_probes} "
            f"Mem={self.num_memory} Zoom={self.zoom_topk} T={self.num_ticks}"
        )
