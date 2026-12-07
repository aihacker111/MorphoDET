"""Configuration for Active Living Cortex v4 (Hierarchical V1/V2 + Bidirectional V4 <-> IT).

Zero-bloat parameter allocation (<2.4M params, ~0.95 GFLOPs for pico):
  - Shared V1/V2 Retinal-LGN Visual Buffer (56x56 V1 & 28x28 V2 + 14x14 initial V4)
  - Active Foveal Zoom directly on V1/V2 feature buffers (0 redundant RGB conv passes!)
  - Bidirectional 2-Area Living Cortex: V4 (14x14) <-> IT (7x7, Thousand-Brains Lateral Voting)
  - Generalized Mexican-Hat Kuramoto Oscillators on S^{d_osc - 1}
  - Tripartite Three-Factor Fast-Weight Living Memory M_t (zero backprop at test time)
  - Per-Tick Theta-Gamma Temporal Specialization + Lyapunov-Bounded Damped Pre-Norm ODE
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LivingCortexConfig:
    """Complete architectural genome of an Active Living Cortex v4 organism."""

    tier: str = "pico"

    # Retinal V1/V2 visual buffer & active fovea window on feature buffers
    v1_dim: int = 48
    v2_dim: int = 96
    cortical_dim: int = 192  # V4 spatial sheet (14x14)
    it_dim: int = 288  # IT high-level spatial object cortex (7x7, 49 columns)
    cortical_grid: int = 14
    fovea_grid: int = 7
    fovea_min_scale: float = 0.25
    fovea_max_scale: float = 0.65

    # Cortical lateral receptive field & IT lateral voting heads
    cortex_kernel_size: int = 7
    it_num_heads: int = 4

    # Generalized Kuramoto oscillatory phase-binding (N_groups spheres of dim osc_dim)
    num_osc_groups: int = 8
    osc_dim: int = 4
    osc_step_size: float = 0.25

    # Tripartite Astrocyte / Three-Factor Fast-Weight Living Memory
    mem_heads: int = 4
    mem_key_dim: int = 32
    mem_val_dim: int = 32

    # Internal living thought ticks, Theta-Gamma bank, and gaze dynamics
    num_ticks: int = 4
    max_time_embeds: int = 12
    ior_decay: float = 0.78
    gaze_temp: float = 0.35

    # Regularization & downstream detection
    drop_rate: float = 0.02
    det_channels: int = 160
    num_agents: int = 100
    agent_steps: int = 2
    forage_points: int = 4

    @property
    def concept_dim(self) -> int:
        """Backward-compatible alias for higher-order IT semantic dimension."""
        return self.it_dim

    @property
    def osc_channels(self) -> int:
        return self.num_osc_groups * self.osc_dim

    @property
    def mem_total_dim(self) -> int:
        return self.mem_heads * self.mem_val_dim

    @classmethod
    def preset(cls, tier: str = "pico") -> "LivingCortexConfig":
        """Create calibrated v4 tier presets (pico ~2.35M/0.95G, nano ~3.6M/1.55G, small ~6.5M/3.1G)."""
        t = tier.lower()
        if t == "pico":
            return cls(
                tier="pico",
                v1_dim=48,
                v2_dim=96,
                cortical_dim=192,
                it_dim=288,
                cortical_grid=14,
                fovea_grid=7,
                cortex_kernel_size=7,
                it_num_heads=4,
                num_osc_groups=8,
                osc_dim=4,
                mem_heads=4,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=4,
                drop_rate=0.02,
                det_channels=160,
                num_agents=100,
                agent_steps=2,
            )
        if t == "nano":
            return cls(
                tier="nano",
                v1_dim=64,
                v2_dim=128,
                cortical_dim=224,
                it_dim=384,
                cortical_grid=14,
                fovea_grid=7,
                cortex_kernel_size=7,
                it_num_heads=6,
                num_osc_groups=12,
                osc_dim=4,
                mem_heads=6,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=4,
                drop_rate=0.04,
                det_channels=192,
                num_agents=150,
                agent_steps=3,
            )
        if t == "small":
            return cls(
                tier="small",
                v1_dim=64,
                v2_dim=128,
                cortical_dim=256,
                it_dim=512,
                cortical_grid=14,
                fovea_grid=7,
                cortex_kernel_size=7,
                it_num_heads=8,
                num_osc_groups=16,
                osc_dim=4,
                mem_heads=8,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=6,
                drop_rate=0.06,
                det_channels=224,
                num_agents=200,
                agent_steps=3,
            )
        raise ValueError(f"Unknown LivingCortex tier '{tier}'. Choose from: pico, nano, small.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LivingCortexConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "LivingCortexConfig":
        return cls.from_dict(json.loads(text))

    def summary(self) -> str:
        return (
            f"tier={self.tier} V1/V2/V4/IT=({self.v1_dim}/{self.v2_dim}/{self.cortical_dim}/{self.it_dim}) "
            f"grid={self.cortical_grid}x{self.cortical_grid} "
            f"osc={self.num_osc_groups}xS{self.osc_dim - 1} "
            f"mem={self.mem_heads}x{self.mem_key_dim} T={self.num_ticks}"
        )
