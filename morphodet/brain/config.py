"""Configuration for Active Living Cortex v5:
Dual-System Multi-Hypothesis Debate Brain with Asymmetric High-Res Fovea & 2D Continuous RoPE.

Architecture highlights:
  - System 1 (Fast Biological Peripheral Cortex): Fused-MBConv stem skipping heavy 56x56
    VRAM bottlenecks + an exclusive high-frequency Fine-Detail Cache F_fine (28x28 from 56x56)
    accessible ONLY to Active Foveal Attention (true biological information asymmetry).
  - System 2 (Adaptive Multi-Hypothesis Debate Workspace, 100% Flash SDPA):
      * M competing hypotheses H_1..H_M with 2D continuous spatial centroids p_m in [-1, 1]^2
      * Sparse Top-K Multi-Glance High-Res Foveal Attention (zero grid_sample bottleneck)
      * 2D Continuous RoPE Grid Cells encoding exact relative geometry (p_i - p_j)
      * Saccade-Conditioned Predictive Falsification E_m (Popper/Bayes competition)
      * Joint Flash Self-Attention Debate over [M Hypotheses + 49 IT Columns]
      * Mexican-Hat Generalized Kuramoto Phase-Binding on S^{d-1} (zero-padded cuDNN fast)
      * Zero-Backprop Contractive Three-Factor Fast Memory M_t
      * Continuous Sinusoidal Time FiLM (Lyapunov-stable zero-shot scaling to T=8..32)
      * Differentiable PonderNet Halting Gate with safe Metabolic Compute Cost (non-fixed T!)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LivingCortexConfig:
    """Complete architectural genome of an Active Living Cortex v5 organism."""

    tier: str = "pico"

    # System 1: Peripheral visual cortex + exclusive high-frequency detail cache
    v1_dim: int = 40
    v2_dim: int = 80
    cortical_dim: int = 144  # V4 spatial sheet (14x14)
    it_dim: int = 224  # IT 49-column object cortex (7x7) & Hypothesis Workspace dim
    cortical_grid: int = 14
    fovea_grid: int = 7  # Kept for config/export backward compatibility

    # Asymmetric High-Res NEM-Contours (Adaptive Subdivision Elastic Polygons) + Debate Workspace
    num_hypotheses: int = 4  # M competing hypotheses H_1..H_M (each owns an elastic contour!)
    contour_init_verts: int = 8  # Initial coarse vertices P_0 on continuous Fourier curve gamma_m(s)
    contour_add_verts: int = 4  # Adaptive curvature-driven vertices spawned per tick during batched training
    contour_harmonics: int = 4  # Fourier harmonics K_f for continuous closed curve gamma_m(s)
    fovea_topk: int = 36  # Backward-compatible config alias
    fovea_min_scale: float = 0.25
    fovea_max_scale: float = 0.65

    # Cortical lateral receptive field & Flash SDPA heads (it_dim // it_num_heads divisible by 4 for 2D RoPE)
    cortex_kernel_size: int = 7
    it_num_heads: int = 4
    v4_mlp_ratio: float = 1.0
    it_mlp_ratio: float = 1.15

    # Generalized Kuramoto oscillatory phase-binding (N_groups spheres of dim osc_dim)
    num_osc_groups: int = 8
    osc_dim: int = 4
    osc_step_size: float = 0.25

    # Tripartite Astrocyte / Three-Factor Fast-Weight Living Memory
    mem_heads: int = 4
    mem_key_dim: int = 32
    mem_val_dim: int = 32

    # Adaptive non-fixed thinking horizon & PonderNet halting parameters
    num_ticks: int = 3  # Default benchmark horizon (non-fixed adaptive ceiling up to max_ticks!)
    max_ticks: int = 6  # Dynamic ceiling for adaptive inference / hard examples
    min_halt_ticks: int = 2  # Minimum ticks before metabolic early halt (protects accuracy)
    max_time_embeds: int = 16  # Fourier frequency count for continuous sinusoidal Time FiLM
    ior_decay: float = 0.78
    gaze_temp: float = 0.35
    debate_temp: float = 0.50

    # Regularization & downstream COCO detection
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
        """Create calibrated v5 tier presets:
          - pico  : ~2.45M params, ~0.58 GFLOPs @ 224^2 (~3x lower VRAM traffic than v4!)
          - nano  : ~3.75M params, ~0.95 GFLOPs @ 224^2
          - small : ~5.45M params, ~1.55 GFLOPs @ 224^2
        """
        t = tier.lower()
        if t == "pico":
            return cls(
                tier="pico",
                v1_dim=40,
                v2_dim=80,
                cortical_dim=160,
                it_dim=256,
                cortical_grid=14,
                fovea_grid=7,
                num_hypotheses=4,
                contour_init_verts=8,
                contour_add_verts=4,
                contour_harmonics=4,
                fovea_topk=36,
                cortex_kernel_size=7,
                it_num_heads=4,
                v4_mlp_ratio=1.10,
                it_mlp_ratio=1.35,
                num_osc_groups=8,
                osc_dim=4,
                mem_heads=4,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=3,
                max_ticks=6,
                min_halt_ticks=2,
                drop_rate=0.02,
                det_channels=160,
                num_agents=100,
                agent_steps=2,
            )
        if t == "nano":
            return cls(
                tier="nano",
                v1_dim=48,
                v2_dim=96,
                cortical_dim=176,
                it_dim=288,
                cortical_grid=14,
                fovea_grid=7,
                num_hypotheses=4,
                contour_init_verts=8,
                contour_add_verts=4,
                contour_harmonics=4,
                fovea_topk=48,
                cortex_kernel_size=7,
                it_num_heads=6,
                v4_mlp_ratio=1.15,
                it_mlp_ratio=1.25,
                num_osc_groups=10,
                osc_dim=4,
                mem_heads=5,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=4,
                max_ticks=6,
                min_halt_ticks=2,
                drop_rate=0.04,
                det_channels=192,
                num_agents=150,
                agent_steps=3,
            )
        if t == "small":
            return cls(
                tier="small",
                v1_dim=56,
                v2_dim=112,
                cortical_dim=208,
                it_dim=360,
                cortical_grid=14,
                fovea_grid=7,
                num_hypotheses=6,
                contour_init_verts=8,
                contour_add_verts=4,
                contour_harmonics=5,
                fovea_topk=64,
                cortex_kernel_size=7,
                it_num_heads=6,
                v4_mlp_ratio=1.25,
                it_mlp_ratio=1.35,
                num_osc_groups=12,
                osc_dim=4,
                mem_heads=6,
                mem_key_dim=32,
                mem_val_dim=32,
                num_ticks=4,
                max_ticks=8,
                min_halt_ticks=2,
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
            f"v5-{self.tier} V1/V2/V4/IT=({self.v1_dim}/{self.v2_dim}/{self.cortical_dim}/{self.it_dim}) "
            f"M={self.num_hypotheses} NEM-P={self.contour_init_verts}+k*{self.contour_add_verts} "
            f"osc={self.num_osc_groups}xS{self.osc_dim - 1} "
            f"mem={self.mem_heads}x{self.mem_key_dim} T={self.num_ticks}..{self.max_ticks}"
        )
