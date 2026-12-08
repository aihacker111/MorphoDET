"""Configuration & Pure Power-of-2 Presets for LagNet v7.2 (16-Column Synchronized Organism).

Two biological organs governed by ONE unified temporal binding representation —
the Cross-Column Hebbian Synchronization Vector S^(t):

  Organ 1 — 1-Pass Biological Retina (32/64/128/256, 4x V4 blocks):
    * Peripheral Vision (7x7 = 49 tokens, 100% pixel coverage)
    * Crisp Strided V2 Detail (learned DWConv3x3 stride-2, zero blur, zero grid_sample!)
    * Dual-Aperture Free-Form Foveal Zoom: 16 Anchor Lock (0 IOR) + 16 IOR Explorer

  Organ 2 — 16 Living Cortical Columns (Thousand Brains x CTM Temporal Sync):
    * Fovea-Centered Grid Cells: 2D-RoPE on (p_j - g_c^(t)) + Efference Copy dg_c^(t)
    * Decoupled Nonlinear Superior Colliculus: pure trans-saccadic world-model predictor
      (zero L_task gradient hijacking) -> true monotonic surprise u^(t) & NE arousal
    * Horizontal 16-Column Cortical Voting + Private Neuron-Level Temporal Cells (BF16, H=4)
    * Semantic-Weighted Pure Coarse Salience + Cross-Column Hebbian Sync S^(t)
    * Dual-Order 512-d Readout: [LN(pop_z) || sync_mix * LN(S)] -> 1000 classes!

  Two-Timescale Living Learning & Evolution:
    * Within-Lifetime: Calibrated Certainty-Driven Self-Paced Loss (CE + Offline Top-K KD)
    * Generational: Population-Based Baldwin Connectome Evolution (P=16, 512-img EMA eval,
      annealed rewiring, strict min-gain acceptance, full Model+EMA sync)

Strict parameter targets (pure powers of 2 / clean multiples):
  - ``pico``  : ~2.49M params (strictly 2.0M - 2.5M), ~0.48 GFLOPs @ 224x224
  - ``nano``  : ~3.75M params, ~0.66 GFLOPs @ 224x224
  - ``small`` : ~5.40M params, ~1.22 GFLOPs @ 224x224
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LagNetConfig:
    """Complete architectural configuration for the Synchronized Sensorimotor Organism."""

    tier: str = "pico"

    # 1. Organ 1: Biological Retina (1-pass V1@56 -> V2@28 -> V4@14 -> V5@7)
    v1_dim: int = 32
    v2_dim: int = 64
    v4_dim: int = 128
    v5_dim: int = 256
    v4_blocks: int = 4
    v5_blocks: int = 2

    # 2. Organ 2: 16 Living Cortical Columns + Temporal Synchronization S^(t)
    embed_dim: int = 256  # D neurons per cortical column
    num_heads: int = 4  # Head dim = 64 (contrastive half-head = 32, % 4 == 0)
    ffn_dim: int = 256  # Pure power-of-2 SwiGLU hidden dim
    num_columns: int = 16  # C cortical columns (Thousand Brains voting!)
    sync_dim: int = 256  # Number of Hebbian synchronization connectome pairs (i_m, j_m)
    history_len: int = 4  # Per-neuron temporal trace window H (matches T=4 -> 0 dead slots!)
    cell_hidden: int = 8  # Private neuron-level temporal cell hidden width
    zoom_topk: int = 32  # Free-form foveal cells (16 Anchor Lock + 16 IOR Explorer)
    num_ticks: int = 4  # Default internal biological ticks (scales freely to T=1..16)
    min_halt_ticks: int = 2  # Earliest tick for certainty-driven halting
    cert_halt_thresh: float = 0.78  # Default biological certainty threshold tau_cert

    # 3. Regularization
    drop_rate: float = 0.05
    drop_path: float = 0.03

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
        if head_dim % 8 != 0:
            raise ValueError(
                f"Contrastive Grid-Cell 2D-RoPE requires head_dim=embed_dim//num_heads ({head_dim}) divisible by 8"
            )
        if self.num_columns < 2:
            raise ValueError(f"num_columns must be >= 2, got {self.num_columns}")
        if self.sync_dim < 8:
            raise ValueError(f"sync_dim must be >= 8, got {self.sync_dim}")
        if self.history_len < 2:
            raise ValueError(f"history_len must be >= 2, got {self.history_len}")
        if self.num_ticks < 1:
            raise ValueError(f"num_ticks must be >= 1, got {self.num_ticks}")

    @classmethod
    def preset(cls, tier: str = "pico") -> "LagNetConfig":
        """Return calibrated pure-power-of-2 / clean-multiple presets (pico / nano / small)."""
        t = tier.lower().strip()
        if t == "pico":
            # 100% pure powers of 2: 32/64/128/256, 4x V4, D=256, H=4x64, C=16, Sync=256 (512 Readout), Trace=4, Zoom=32, T=4
            return cls(
                tier="pico",
                v1_dim=32,
                v2_dim=64,
                v4_dim=128,
                v5_dim=256,
                v4_blocks=4,
                v5_blocks=2,
                embed_dim=256,
                num_heads=4,
                ffn_dim=256,
                num_columns=16,
                sync_dim=256,
                history_len=4,
                cell_hidden=8,
                zoom_topk=32,
                num_ticks=4,
                min_halt_ticks=2,
                cert_halt_thresh=0.78,
                drop_rate=0.05,
                drop_path=0.03,
                det_channels=128,
                num_agents=100,
                agent_steps=3,
                forage_points=4,
            )
        if t == "nano":
            return cls(
                tier="nano",
                v1_dim=32,
                v2_dim=64,
                v4_dim=160,
                v5_dim=320,
                v4_blocks=4,
                v5_blocks=2,
                embed_dim=320,
                num_heads=5,
                ffn_dim=320,
                num_columns=16,
                sync_dim=320,
                history_len=4,
                cell_hidden=8,
                zoom_topk=32,
                num_ticks=4,
                min_halt_ticks=2,
                cert_halt_thresh=0.78,
                drop_rate=0.08,
                drop_path=0.06,
                det_channels=160,
                num_agents=150,
                agent_steps=3,
                forage_points=4,
            )
        if t == "small":
            return cls(
                tier="small",
                v1_dim=48,
                v2_dim=96,
                v4_dim=192,
                v5_dim=384,
                v4_blocks=4,
                v5_blocks=2,
                embed_dim=384,
                num_heads=6,
                ffn_dim=384,
                num_columns=24,
                sync_dim=384,
                history_len=4,
                cell_hidden=8,
                zoom_topk=48,
                num_ticks=4,
                min_halt_ticks=2,
                cert_halt_thresh=0.78,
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
        return (
            f"BioSync-v7.2-{self.tier} Retina=({self.v1_dim}/{self.v2_dim}/{self.v4_dim}x{self.v4_blocks}/{self.v5_dim}) "
            f"Cols={self.num_columns}x{self.embed_dim} H={self.num_heads} "
            f"Sync={self.sync_dim}(Readout={self.embed_dim + self.sync_dim}) Trace={self.history_len} Zoom={self.zoom_topk} T={self.num_ticks}"
        )
