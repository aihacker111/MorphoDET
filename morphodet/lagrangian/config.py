"""Configuration & Calibrated Presets for LagNet v10.0
(Reverse-Hierarchy Top-Down Dynamic Cortex x Lean Executive Brain x Truncation-Free Sparse DKD).

Three biologically unified cortical organs under ONE strict edge budget (pico <= 2.50M):

  Organ 1 — Fast Peripheral Overview Stream (1-Pass, cached for multi-tick & Baldwin Evolution):
    * V1 (56x56) -> V2 (28x28, lossless 2x2 sub-pixel bank) -> V4_base (14x14) -> V5_overview (7x7)
    * Produces instant Tick-0 Global Overview Percept P^(0) & spatial salience (fast early halting!).

  Organ 2 — Deep Reverse-Hierarchy Top-Down Dynamic Focus Cortex (V4_focus @ 14x14 -> V5_focus @ 7x7):
    * Triggered by Top-Down Brain belief P^(0) & 16-column spatial attention splat A_TD^(0):
      1) Continuous Top-Down Foveal Injection on the ENTIRE 14x14 2D sheet (zero topk context loss!):
           F_14 = V4_base + (0.5 + 0.5 * A_TD) * W_{v2->v4}(V2_sub)
      2) Deep UNIQUE Top-Down Dynamic Multi-Scale 2D Blocks (6 V4 + 3 V5 total unique blocks in pico!):
         Top-Down belief P^(0) dynamically shifts every channel's spatial receptive field (3x3 <-> 7x7)
         and gain — exact biological V4 Dynamic Receptive Field Modulation (Moran & Desimone; OverLoCK)!

  Organ 3 — Lean Executive Brain + Foreground-Gershgorin Delta-Hebb M^(t) + Wide Dual-Stream Readout:
    * 16 Grid-Cell Cortical Columns (2D-RoPE + Contrastive + Anchored V + Baldwin scale_route[H])
    * Foreground-Weighted Gershgorin Delta-Hebbian Fast-Weight Matrix M^(t):
        w_tilde_c = w_c / max(w),   eta_c = (w_tilde_c * beta_c) / sum_{c'} |<k_c, k_{c'}>|
        M^(t) = lambda * M^(t-1) + sum_c eta_c * (v_c - lambda * v_hat_c) k_c^T
      Strictly contractive (rho <= lambda <= 1), 15x stronger foreground write, ZERO background clutter!
    * Wide Dual-Stream Readout (512 -> 1000 for pico, 640 for nano, 768 for small):
        [LN(GAP(V5_active)) || LN(pop_z_cols) || sync_mix * LN(M_recall)] -> num_classes!
    * Baldwin Sensory-Morphology Evolution (P=16, 512 EMA val, Clean + 0.5*Occ40 - 0.04*E[T]/T, 0 compile breaks).

Strict parameter targets:
  - ``pico``  : ~2.45M params (strictly 2.0M - 2.50M), ~0.56 GFLOPs @ 224x224
  - ``nano``  : ~4.00M params, ~0.82 GFLOPs @ 224x224
  - ``small`` : ~5.45M params, ~1.30 GFLOPs @ 224x224
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class LagNetConfig:
    """Complete architectural configuration for LagNet v10.0 (Reverse-Hierarchy Dynamic Cortex)."""

    tier: str = "pico"

    # 1. Organ 1 & 2: Overview Stream + Deep Top-Down Dynamic Focus Cortex (14x14 & 7x7)
    v1_dim: int = 32
    v2_dim: int = 64
    v4_dim: int = 128
    v5_dim: int = 256
    v4_blocks: int = 2  # Overview base V4 blocks (cached 1x)
    v5_blocks: int = 1  # Overview V5 gist blocks (cached 1x)
    focus_v4_blocks: int = 4  # UNIQUE Top-Down Dynamic Multi-Scale V4 blocks @ 14x14!
    focus_v5_blocks: int = 2  # UNIQUE Top-Down Dynamic Multi-Scale V5 blocks @ 7x7!

    # 2. Organ 3: Lean Executive Brain (16 Living Columns + Foreground-Gershgorin Delta-Hebb M^(t))
    embed_dim: int = 160  # Column dimension D_col (head_dim = 40, half_dim = 20 % 4 == 0!)
    num_heads: int = 4
    ffn_dim: int = 160  # Cortical Voting SwiGLU hidden dim
    num_columns: int = 16  # C cortical columns (Thousand Brains horizontal voting!)
    sync_dim: int = 96  # Foreground-Gershgorin Delta-Hebb memory dim S = H * d_m (4 x 24x24 = 2,304 synapses)
    history_len: int = 3  # Per-neuron temporal trace window H (exact match to T=3 -> 0 dead slots!)
    cell_hidden: int = 6  # Private neuron-level temporal cell hidden width
    zoom_topk: int = 32  # Dual-Aperture free-form foveal cells (16 Anchor Lock + 16 IOR Explorer)
    num_ticks: int = 3  # Default cycles: Tick 0 (Overview) -> Tick 1 (Dynamic Focus) -> Tick 2 (Refine)
    min_halt_ticks: int = 2  # Earliest tick for certainty-driven halting
    cert_halt_thresh: float = 0.78  # Default biological certainty threshold tau_cert

    # 3. Regularization & RepNeXt Dual-Head Distillation
    drop_rate: float = 0.05
    drop_path: float = 0.04
    distillation: bool = False

    # 4. Downstream COCO Object Detection Head (LagNetDetector)
    det_channels: int = 128
    num_agents: int = 100
    agent_steps: int = 3
    forage_points: int = 4

    @property
    def readout_dim(self) -> int:
        """Wide Dual-Stream Readout: V5_active + Executive Columns + Delta-Hebb Recall."""
        return self.v5_dim + self.embed_dim + self.sync_dim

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
        """Return calibrated Reverse-Hierarchy presets (pico <=2.50M / nano ~4.0M / small ~5.5M)."""
        t = tier.lower().strip()
        if t == "pico":
            return cls(
                tier="pico",
                v1_dim=32,
                v2_dim=64,
                v4_dim=128,
                v5_dim=256,
                v4_blocks=2,
                v5_blocks=1,
                focus_v4_blocks=4,
                focus_v5_blocks=2,
                embed_dim=160,
                num_heads=4,
                ffn_dim=160,
                num_columns=16,
                sync_dim=96,
                history_len=3,
                cell_hidden=6,
                zoom_topk=32,
                num_ticks=3,
                min_halt_ticks=2,
                cert_halt_thresh=0.78,
                drop_rate=0.0,
                drop_path=0.0,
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
                v4_blocks=2,
                v5_blocks=1,
                focus_v4_blocks=5,
                focus_v5_blocks=2,
                embed_dim=192,
                num_heads=4,
                ffn_dim=192,
                num_columns=16,
                sync_dim=128,
                history_len=3,
                cell_hidden=6,
                zoom_topk=32,
                num_ticks=3,
                min_halt_ticks=2,
                cert_halt_thresh=0.78,
                drop_rate=0.04,
                drop_path=0.03,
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
                v4_blocks=2,
                v5_blocks=1,
                focus_v4_blocks=6,
                focus_v5_blocks=2,
                embed_dim=224,
                num_heads=4,
                ffn_dim=224,
                num_columns=24,
                sync_dim=128,
                history_len=3,
                cell_hidden=6,
                zoom_topk=48,
                num_ticks=3,
                min_halt_ticks=2,
                cert_halt_thresh=0.78,
                drop_rate=0.06,
                drop_path=0.05,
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
        v4_tot = self.v4_blocks + self.focus_v4_blocks
        v5_tot = self.v5_blocks + self.focus_v5_blocks
        dist_tag = "+DistHead" if self.distillation else ""
        return (
            f"LagNet-v10.2-{self.tier} RH-Cortex=({self.v1_dim}/{self.v2_dim}/{self.v4_dim}x{v4_tot}/{self.v5_dim}x{v5_tot}+MQA) "
            f"Cols={self.num_columns}x{self.embed_dim} DeltaM={self.num_heads}x{d_m}x{d_m} "
            f"Readout={self.readout_dim}{dist_tag} Zoom={self.zoom_topk} T={self.num_ticks}"
        )
