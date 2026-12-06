"""Configuration for Active Living Cortex (Autonomous Brain-Inspired Vision Architecture).

Defines the genome (slow structural hyperparameters) of the living cortical organism:
  - Dual-pathway eye: low-res Peripheral Gist + high-res Active Fovea
  - Recurrent 2-compartment Basal/Apical Predictive-Coding Cortical Sheet
  - Generalized Kuramoto Oscillatory Phase-Binding on hyperspheres S^{d_osc - 1}
  - Tripartite Astrocyte / Three-Factor Fast-Weight Living Memory
  - Thalamocortical Active Gaze (Expected Free Energy + Inhibition of Return)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LivingCortexConfig:
    """Complete architectural genome of an Active Living Cortex organism."""

    tier: str = "pico"

    # Dual-pathway biological eye (anti-shortcut: peripheral is low-res, fovea is sharp!)
    peripheral_size: int = 56
    fovea_size: int = 48
    cortical_grid: int = 14
    fovea_min_scale: float = 0.22
    fovea_max_scale: float = 0.65

    # Cortical column & higher-order IT dimensions
    cortical_dim: int = 128
    concept_dim: int = 256
    cortex_kernel_size: int = 7

    # Generalized Kuramoto oscillatory phase-binding (N_groups spheres of dim osc_dim)
    num_osc_groups: int = 8
    osc_dim: int = 4
    osc_step_size: float = 0.25

    # Tripartite Astrocyte / Three-Factor Fast-Weight Living Memory
    mem_heads: int = 4
    mem_key_dim: int = 32
    mem_val_dim: int = 32

    # Internal living thought ticks & autonomous halting
    num_ticks: int = 6
    ior_decay: float = 0.78
    gaze_temp: float = 0.75

    # Regularization & downstream detection
    drop_rate: float = 0.05
    det_channels: int = 128
    num_agents: int = 100
    agent_steps: int = 2
    forage_points: int = 4

    @property
    def osc_channels(self) -> int:
        return self.num_osc_groups * self.osc_dim

    @property
    def mem_total_dim(self) -> int:
        return self.mem_heads * self.mem_val_dim

    @classmethod
    def preset(cls, tier: str = "pico") -> "LivingCortexConfig":
        """Create a calibrated tier preset (pico ~1.6M, nano ~4.2M, small ~11M)."""
        t = tier.lower()
        if t == "pico":
            return cls(
                tier="pico",
                peripheral_size=56,
                fovea_size=48,
                cortical_grid=14,
                cortical_dim=128,
                concept_dim=256,
                cortex_kernel_size=7,
                num_osc_groups=8,
                osc_dim=4,
                mem_heads=4,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=6,
                drop_rate=0.03,
                det_channels=128,
                num_agents=100,
                agent_steps=2,
            )
        if t == "nano":
            return cls(
                tier="nano",
                peripheral_size=64,
                fovea_size=56,
                cortical_grid=14,
                cortical_dim=192,
                concept_dim=384,
                cortex_kernel_size=7,
                num_osc_groups=12,
                osc_dim=4,
                mem_heads=6,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=6,
                drop_rate=0.05,
                det_channels=160,
                num_agents=150,
                agent_steps=3,
            )
        if t == "small":
            return cls(
                tier="small",
                peripheral_size=64,
                fovea_size=64,
                cortical_grid=14,
                cortical_dim=256,
                concept_dim=512,
                cortex_kernel_size=7,
                num_osc_groups=16,
                osc_dim=4,
                mem_heads=8,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=8,
                drop_rate=0.08,
                det_channels=192,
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
            f"tier={self.tier} D={self.cortical_dim}/{self.concept_dim} "
            f"grid={self.cortical_grid}x{self.cortical_grid} "
            f"eye=({self.peripheral_size}p/{self.fovea_size}f) "
            f"osc={self.num_osc_groups}xS{self.osc_dim - 1} "
            f"mem={self.mem_heads}x{self.mem_key_dim} T={self.num_ticks}"
        )
