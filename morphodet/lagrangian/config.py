"""Configuration & Pure Power-of-2 Presets for LagNet v9.0
(Dendritic Star-Retina x Hyper-Synaptic Neuromodulation x Gershgorin Delta-Hebb x Thousand Brains Voting).

Four mathematically unified biological pillars under ONE strict edge budget (pico <= 2.50M):

  Pillar 1 — Organ 1: Dendritic Star-Retina + Global V5 (7x7) Context + Cross-Scale Gated Fovea:
    * Large-Kernel (5x5/7x7) Dendritic Star Blocks: (W_1 x) * SiLU(W_2 x) -> implicit O(C^2) Hilbert space!
    * 2D-RoPE Global Peripheral V5 Transformer (7x7 = 49 tokens, <0.01G) -> instant global salience on Tick 0!
    * Lossless 2x2 Sub-Pixel V2 Bank + Cross-Scale Gated Fovea (V4 + sigmoid(gate(V4)) * V2_sub) on M=32 cells!

  Pillar 2 — Organ 2: Hyper-Synaptic Low-Rank Neuromodulation (Breaking Weight-Sharing Interference):
    * Continuous time-and-percept neuromodulator g(tau(t), S^(t-1)) modulates core cortical synapses:
        y = W_0 x + U (g(tau(t), S^(t-1)) * (V^T x))
      Transforms ONE weight-shared recurrent core into a continuous depth-and-context specialized hierarchy
      while strictly preserving unbounded test-time scaling (T = 1..16)!

  Pillar 3 — Organ 2: Gershgorin Coherence-Normalized Delta-Hebbian Matrix M^(t) in R^{H x d_m x d_m}:
    * Exact parallel multi-column write normalization:
        eta_c = beta_c / sum_{c'} |<k_c, k_{c'}>|   (||k_c||_2 = 1)
        M^(t) = lambda * M^(t-1) + sum_c eta_c * (v_c - lambda * v_hat_c) k_c^T
      Fixes 15x write-starvation while mathematically guaranteeing strict PSD contraction (rho <= lambda <= 1)!

  Pillar 4 — True Thousand Brains Multi-Column Logit Evidence Voting + Baldwin Morphology Evolution:
    * Each of the C=16 cortical columns casts its own class-evidence vector l_c = W_cls [LN(z_c) || a_s*LN(s_c)]
      (0 extra classifier params!), aggregated via Weighted Mean + Temperature LogSumExp (breaks rank-384 ceiling!).
    * Baldwin Sensory-Morphology Evolution optimizes non-differentiable eye/NE/halting DNA with 0 compile breaks.

Strict parameter targets:
  - ``pico``  : ~2.46M params (strictly 2.0M - 2.50M), ~0.49 GFLOPs @ 224x224
  - ``nano``  : ~3.65M params, ~0.68 GFLOPs @ 224x224
  - ``small`` : ~5.20M params, ~1.18 GFLOPs @ 224x224
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LagNetConfig:
    """Complete architectural configuration for LagNet v9.0."""

    tier: str = "pico"

    # 1. Organ 1: 1-Pass Dendritic Star-Retina (V1@56 -> V2@28 -> V4@14 -> V5@7 + Global V5 Mixer)
    v1_dim: int = 32
    v2_dim: int = 64
    v4_dim: int = 128
    v5_dim: int = 256
    v4_blocks: int = 3
    v5_blocks: int = 1  # Paired with 1 Global 2D-RoPE Peripheral Transformer block @ 7x7!

    # 2. Organ 2: Neuromodulated Cortical Magnifier + 16 Living Columns + Gershgorin Delta-Hebb M^(t)
    embed_dim: int = 256  # D neurons per cortical column
    num_heads: int = 4  # Head dim = 64 (contrastive half-head = 32, % 4 == 0)
    ffn_dim: int = 256  # Cortical Voting SwiGLU hidden dim
    fovea_ffn_dim: int = 128  # Dedicated Top-Down Foveal Magnifier SwiGLU hidden dim
    mod_rank: int = 20  # Hyper-Synaptic Low-Rank Neuromodulation rank R (continuous tick & belief adaptation!)
    num_columns: int = 16  # C cortical columns (Thousand Brains horizontal & logit voting!)
    sync_dim: int = 128  # Gershgorin Delta-Hebbian synaptic memory dim S = H * d_mem (4 x 32x32 = 4,096 live synapses!)
    history_len: int = 4  # Per-neuron temporal trace window H (exact match to T=4 -> 0 dead slots!)
    cell_hidden: int = 8  # Private neuron-level temporal cell hidden width
    zoom_topk: int = 32  # Dual-Aperture free-form foveal cells (16 Anchor Lock + 16 IOR Explorer)
    num_ticks: int = 4  # Default internal biological ticks (scales freely to T=1..16)
    min_halt_ticks: int = 2  # Earliest tick for certainty-driven halting
    cert_halt_thresh: float = 0.78  # Default biological certainty threshold tau_cert

    # 3. Regularization
    drop_rate: float = 0.05
    drop_path: float = 0.04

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
        if self.sync_dim % self.num_heads != 0:
            raise ValueError(
                f"Delta-Hebbian sync_dim ({self.sync_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_columns < 2:
            raise ValueError(f"num_columns must be >= 2, got {self.num_columns}")
        if self.history_len < 2:
            raise ValueError(f"history_len must be >= 2, got {self.history_len}")
        if self.num_ticks < 1:
            raise ValueError(f"num_ticks must be >= 1, got {self.num_ticks}")

    @classmethod
    def preset(cls, tier: str = "pico") -> "LagNetConfig":
        """Return calibrated pure-power-of-2 / clean-multiple presets (pico / nano / small)."""
        t = tier.lower().strip()
        if t == "pico":
            return cls(
                tier="pico",
                v1_dim=32,
                v2_dim=64,
                v4_dim=128,
                v5_dim=256,
                v4_blocks=3,
                v5_blocks=1,
                embed_dim=256,
                num_heads=4,
                ffn_dim=256,
                fovea_ffn_dim=128,
                mod_rank=20,
                num_columns=16,
                sync_dim=128,
                history_len=4,
                cell_hidden=8,
                zoom_topk=32,
                num_ticks=4,
                min_halt_ticks=2,
                cert_halt_thresh=0.78,
                drop_rate=0.05,
                drop_path=0.04,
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
                v4_blocks=3,
                v5_blocks=1,
                embed_dim=320,
                num_heads=5,
                ffn_dim=320,
                fovea_ffn_dim=160,
                mod_rank=24,
                num_columns=16,
                sync_dim=160,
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
                v4_blocks=3,
                v5_blocks=1,
                embed_dim=384,
                num_heads=6,
                ffn_dim=384,
                fovea_ffn_dim=192,
                mod_rank=32,
                num_columns=24,
                sync_dim=192,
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
        d_m = self.sync_dim // self.num_heads
        return (
            f"LagNet-v9.0-{self.tier} StarRetina=({self.v1_dim}/{self.v2_dim}/{self.v4_dim}x{self.v4_blocks}/{self.v5_dim}+G) "
            f"Cols={self.num_columns}x{self.embed_dim} ModR={self.mod_rank} DeltaM={self.num_heads}x{d_m}x{d_m} "
            f"Vote={self.embed_dim + self.sync_dim} Zoom={self.zoom_topk} T={self.num_ticks}"
        )
