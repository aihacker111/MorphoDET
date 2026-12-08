"""Organ 2: 16 Living Cortical Columns + Superior Colliculus + Neuron-Level Temporal Cells
+ Norepinephrine-Modulated Hebbian Temporal Synchronization S^(t).

Exact biological sensorimotor loop per internal tick t = 1..T:
  1. Foveal Eye & Grid Cells (Thousand Brains Reference Frame):
     - Free-Form Foveal Zoom gathers Top-32 non-box/non-polygon fine cells (14x14 + 28x28).
     - Contrastive Cross-Attention with Fovea-Centered 2D Continuous RoPE (p_j - g_c^(t-1))
       and Anchored Value Residual extracts foveal sight o_c^(t) and continuous gaze g_c^(t).
     - Computes exact Motor Efference Copy dg_c^(t) = g_c^(t) - g_c^(t-1).
  2. Superior Colliculus (Trans-Saccadic Prediction Error):
     - Predicts expected sight o_hat_c^(t) from previous synchronization S^(t-1) + dg_c^(t).
     - Computes surprise error e_c^(t) = o_c^(t) - o_hat_c^(t) and arousal ||e^(t)||.
  3. 16 Living Cortical Columns (Horizontal Voting + Private Neuron-Level Temporal Cells):
     - Integrates basal sight o_c^(t), surprise e_c^(t), and efference copy dg_c^(t).
     - 16 columns vote laterally via 2D-RoPE Self-Attention + SwiGLU -> pre-activation a^(t).
     - Each neuron i in 0..D-1 processes its OWN private H-step history trace via
       Cell_i(a_{c,i}^{t-H+1:t}) -> naturally generating refractory rhythms & curiosity!
  4. Norepinephrine Neuromodulation & Hebbian Temporal Synchronization S^(t):
     - Surprise ||e^(t)|| modulates forgetting rate: gamma_eff = gamma * (1 + alpha_NE * ||e||).
     - Accumulates paired Hebbian phase-locking along discrete Connectome wiring (i_m, j_m):
         S_m^(t) = (sum_tau exp(-gamma_eff*(t-tau)) * z_{i_m}^(tau) * z_{j_m}^(tau)) / sqrt(Z_m)
     - S^(t) simultaneously acts as Working/Long-Term Memory (persists across video frames
       with 0 backprop!), Temporal Binding percept, and next-tick Eye Motor command!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.field import ImageFieldEncoder


def build_2d_rope_freqs(head_dim: int, base: float = 10000.0) -> torch.Tensor:
    """Create 2D Continuous RoPE angular frequencies for coordinates in [-1, 1]^2."""
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
    quarter = head_dim // 4
    exp = torch.arange(0, quarter, dtype=torch.float32) / float(quarter)
    return math.pi * (base ** (-exp))


def apply_2d_rope(
    x: torch.Tensor,
    coords: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Apply exact 2D Continuous Rotary Position Embedding to Q or K tensors.

    Satisfies exact Fovea-Centered Grid-Cell translation equivariance:
        ``<RoPE(q_c, g_c), RoPE(k_j, p_j)> = <q_c, R(p_j - g_c) k_j>``.
    """
    orig_dtype = x.dtype
    freqs = inv_freq.to(device=x.device, dtype=torch.float32)
    c = coords.float()
    ang_x = c[..., 0:1] * freqs
    ang_y = c[..., 1:2] * freqs
    angles = torch.cat([ang_x, ang_y], dim=-1)

    cos = torch.cos(angles).unsqueeze(1).to(dtype=orig_dtype)
    sin = torch.sin(angles).unsqueeze(1).to(dtype=orig_dtype)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


class _RMSNorm1d(nn.Module):
    """Fast FP32-safe RMSNorm over last dimension."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(dtype=orig_dtype)


class _SwiGLU(nn.Module):
    """Multiplicative SwiGLU synaptic mixing inside each cortical column."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=True)
        self.w_down = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class _DropPath(nn.Module):
    """Stochastic depth per sample for residual branches."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class SinusoidalTimeFiLM(nn.Module):
    """Bounded Asymptotic Time FiLM: tau(t) = 1 - exp(-0.6*t) in [0, 1)."""

    def __init__(self, dim: int, num_freqs: int = 16) -> None:
        super().__init__()
        self.dim = dim
        freqs = torch.exp(torch.linspace(math.log(0.5), math.log(4.0 * math.pi), num_freqs))
        self.register_buffer("freqs", freqs, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(num_freqs * 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, dim * 2),
        )
        nn.init.normal_(self.mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        tick_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tau = 1.0 - math.exp(-0.6 * float(tick_idx))
        t = torch.tensor(tau, device=device, dtype=torch.float32)
        ang = t * self.freqs.to(device=device)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        raw = 0.5 * torch.tanh(self.mlp(emb.to(dtype=self.mlp[0].weight.dtype)).float())
        scale = raw[: self.dim].view(1, 1, self.dim).to(dtype=dtype)
        shift = raw[self.dim :].view(1, 1, self.dim).to(dtype=dtype)
        return scale, shift


class NeuronLevelTemporalCells(nn.Module):
    """Private per-neuron temporal membrane dynamics Cell_i(a_i^{t-H+1 : t}) (CTM microcircuit).

    Every single neuron i in 0..D-1 owns UNIQUE private temporal weights (W1_i, b1_i, W2_i, b2_i)
    processing its own H-step pre-activation firing history — vectorized into a single GPU einsum!
    Naturally produces neuron-specific oscillatory rhythms, short-term trace memory, and refractory periods.
    """

    def __init__(self, dim: int, history_len: int = 6, hidden: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.history_len = history_len
        self.hidden = hidden

        # Private parameters per neuron i in 0..D-1
        self.w1 = nn.Parameter(torch.empty(dim, history_len, hidden))
        self.b1 = nn.Parameter(torch.zeros(dim, hidden))
        self.w2 = nn.Parameter(torch.empty(dim, hidden))
        self.b2 = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.w1, gain=0.6)
        nn.init.normal_(self.w2, std=0.05)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Process per-neuron trace [B, C, D, H] -> membrane update [B, C, D]."""
        orig_dtype = history.dtype
        # [B, C, D, H] x [D, H, R] -> [B, C, D, R]
        h = torch.einsum("bcdh,dhr->bcdr", history.float(), self.w1.float()) + self.b1.float()
        h = F.silu(h)
        out = (h * self.w2.float()).sum(dim=-1) + self.b2.float()
        return out.to(dtype=orig_dtype)


class _FovealGridCrossAttn(nn.Module):
    """Contrastive Grid-Cell Eye Cross-Attention with Fovea-Centered 2D-RoPE & Anchored Value Residual."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.half_dim = self.head_dim // 2

        self.q_norm_in = nn.LayerNorm(dim)
        self.kv_norm_in = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)

        self.q1_norm = _RMSNorm1d(self.half_dim)
        self.q2_norm = _RMSNorm1d(self.half_dim)
        self.k1_norm = _RMSNorm1d(self.half_dim)
        self.k2_norm = _RMSNorm1d(self.half_dim)

        self.raw_lambda_diff = nn.Parameter(torch.full((1, num_heads, 1, 1), -0.6))
        self.raw_lambda_val = nn.Parameter(torch.full((1, num_heads, 1, 1), -0.85))
        self.head_out_norm = _RMSNorm1d(self.head_dim)
        self.register_buffer("half_rope_freqs", build_2d_rope_freqs(self.half_dim), persistent=False)

    def forward(
        self,
        queries: torch.Tensor,
        gaze_coords: torch.Tensor,
        vis_raw: torch.Tensor,
        vis_coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend C columns at gaze_coords [B, C, 2] over retina tokens [B, S, D] at vis_coords [B, S, 2]."""
        b, c_len, d = queries.shape
        s_len = vis_raw.shape[1]

        q_in = self.q_norm_in(queries)
        kv_in = self.kv_norm_in(vis_raw)

        q = self.q_proj(q_in).view(b, c_len, self.num_heads, 2, self.half_dim).permute(3, 0, 2, 1, 4)
        k = self.k_proj(kv_in).view(b, s_len, self.num_heads, 2, self.half_dim).permute(3, 0, 2, 1, 4)
        q1, q2 = self.q1_norm(q[0]), self.q2_norm(q[1])
        k1, k2 = self.k1_norm(k[0]), self.k2_norm(k[1])

        # Exact Fovea-Centered Grid-Cell Rotation: <RoPE(q_c, g_c), RoPE(k_j, p_j)> = <q_c, R(p_j - g_c) k_j>!
        q1 = apply_2d_rope(q1, gaze_coords, self.half_rope_freqs)
        q2 = apply_2d_rope(q2, gaze_coords, self.half_rope_freqs)
        k1 = apply_2d_rope(k1, vis_coords, self.half_rope_freqs)
        k2 = apply_2d_rope(k2, vis_coords, self.half_rope_freqs)

        # Anchored Value Residual: raw retina truth is never overwritten across ticks
        v_p = self.v_proj(kv_in).view(b, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_r = vis_raw.view(b, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        lam_v = torch.sigmoid(self.raw_lambda_val).to(dtype=v_p.dtype)
        v_eff = (1.0 - lam_v) * v_p + lam_v * v_r

        scale = 1.0 / math.sqrt(float(self.half_dim))
        a_pos = F.softmax(torch.matmul(q1.float(), k1.float().transpose(-2, -1)) * scale, dim=-1)
        a_neg = F.softmax(torch.matmul(q2.float(), k2.float().transpose(-2, -1)) * scale, dim=-1)

        lam_diff = 0.85 * torch.sigmoid(self.raw_lambda_diff).float()
        a_net = (a_pos - lam_diff * a_neg).to(dtype=v_eff.dtype)

        ctx = torch.matmul(a_net, v_eff)
        ctx = self.head_out_norm(ctx) * (1.0 - lam_diff.to(dtype=ctx.dtype))
        ctx = ctx.transpose(1, 2).contiguous().view(b, c_len, d)
        return self.o_proj(ctx), a_pos


class _CorticalVotingLayer(nn.Module):
    """Horizontal inter-column voting across C=16 Cortical Columns via 2D-RoPE + SwiGLU."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, drop_path: float = 0.0) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = _RMSNorm1d(self.head_dim)
        self.k_norm = _RMSNorm1d(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.drop_path1 = _DropPath(drop_path)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = _SwiGLU(dim, ffn_dim)
        self.drop_path2 = _DropPath(drop_path)

        self.gamma1 = nn.Parameter(torch.ones(dim))
        self.gamma2 = nn.Parameter(torch.ones(dim))
        self.register_buffer("rope_freqs", build_2d_rope_freqs(self.head_dim), persistent=False)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b, c, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, c, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = apply_2d_rope(self.q_norm(q), coords, self.rope_freqs)
        k = apply_2d_rope(self.k_norm(k), coords, self.rope_freqs)
        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, c, d)
        x = x + self.drop_path1(self.gamma1.to(dtype=x.dtype) * self.proj(attn_out))
        x = x + self.drop_path2(self.gamma2.to(dtype=x.dtype) * self.ffn(self.norm2(x)))
        return x


class LagrangianBlock(nn.Module):
    """Organ 2: Unified Weight-Shared 16-Column Synchronized Sensorimotor Brain.

    Contains:
      - Foveal Eye + Grid-Cell 2D-RoPE Cross-Attention (p_j - g_c)
      - Superior Colliculus Trans-Saccadic Expectation o_hat(S, dg) & Surprise Error e = o - o_hat
      - 16-Column Horizontal Cortical Voting + Private Neuron-Level Temporal Cells Cell_i(trace)
      - Norepinephrine Surprise-Modulated Hebbian Temporal Synchronization S^(t)
        along discrete evolvable Connectome pairs (pair_left, pair_right)!
    """

    def __init__(self, config: LagNetConfig) -> None:
        super().__init__()
        self.config = config
        d = config.embed_dim
        c = config.num_columns
        s_dim = config.sync_dim

        # Initial column states & spatial anchor grid (e.g. 4x4 for C=16)
        self.init_columns = nn.Parameter(torch.randn(1, c, d) * 0.04)
        g_c = max(2, int(round(math.sqrt(c))))
        lin = torch.linspace(-0.75, 0.75, g_c, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        base_pts = torch.stack([gx, gy], dim=-1).view(-1, 2)
        if base_pts.shape[0] < c:
            base_pts = torch.cat([base_pts, torch.zeros((c - base_pts.shape[0], 2))], dim=0)
        self.register_buffer("init_gaze_coords", base_pts[:c].unsqueeze(0), persistent=False)

        # Discrete Connectome Wiring (i_m, j_m) — non-differentiable, evolved by Baldwin Evolution!
        # Initialized cleanly so EVERY neuron 0..D-1 participates in balanced multi-lag pairs.
        idx_l = torch.arange(s_dim, dtype=torch.long) % d
        idx_r = (idx_l + 1 + (torch.arange(s_dim, dtype=torch.long) * 7) % (d - 1)) % d
        self.register_buffer("pair_left", idx_l)
        self.register_buffer("pair_right", idx_r)

        # Multi-timescale decay spectrum gamma_m (spans long-term memory ~0.05 to fast buffer ~1.5)
        init_gamma = torch.exp(torch.linspace(math.log(0.05), math.log(1.50), s_dim))
        self.raw_decay = nn.Parameter(torch.log(torch.expm1(init_gamma)))
        # Norepinephrine neuromodulation sensitivity alpha_NE
        self.raw_alpha_ne = nn.Parameter(torch.tensor(math.log(math.expm1(0.35))))

        # Continuous bounded time FiLM
        self.time_film = SinusoidalTimeFiLM(d)

        # 1. Foveal Grid-Cell Eye + Motor Feedback from Synchronization S^(t-1)
        self.sync_to_motor = nn.Linear(s_dim, d, bias=True)
        self.eye_attn = _FovealGridCrossAttn(d, config.num_heads)
        self.eye_drop = _DropPath(config.drop_path * 0.5)
        self.eye_norm = nn.LayerNorm(d)
        self.eye_ffn = _SwiGLU(d, config.ffn_dim)
        self.eye_ffn_drop = _DropPath(config.drop_path * 0.5)

        # 2. Superior Colliculus: Trans-Saccadic Expectation o_hat(S^(t-1), dg) & Efference Copy
        self.sc_expect = nn.Sequential(
            nn.LayerNorm(s_dim + 2),
            nn.Linear(s_dim + 2, d, bias=True),
        )
        self.efference_proj = nn.Linear(2, d, bias=True)
        self.err_gate = nn.Parameter(torch.full((1, 1, d), 0.35))

        # 3. 16-Column Horizontal Cortical Voting + Private Neuron-Level Temporal Cells
        self.voting = _CorticalVotingLayer(
            dim=d,
            num_heads=config.num_heads,
            ffn_dim=config.ffn_dim,
            drop_path=config.drop_path,
        )
        self.temporal_cells = NeuronLevelTemporalCells(
            dim=d,
            history_len=config.history_len,
            hidden=config.cell_hidden,
        )
        self.cell_norm = nn.LayerNorm(d)

        # 4. Synchronization Integration -> Unified Percept (combines 1st-order consensus + 2nd-order S^(t))
        self.sync_norm = nn.LayerNorm(s_dim)
        self.sync_to_percept = nn.Linear(s_dim, d, bias=False) if s_dim != d else nn.Identity()
        self.sync_mix = nn.Parameter(torch.full((1, d), 0.50))

        # 5. Stage-1 Active Saccade-JEPA Target Predictor (narrow bottleneck forces S^(t) to carry semantics)
        jepa_hidden = max(32, d // 4)
        self.jepa_predictor = nn.Sequential(
            nn.LayerNorm(s_dim + 2),
            nn.Linear(s_dim + 2, jepa_hidden),
            nn.SiLU(inplace=True),
            nn.Linear(jepa_hidden, d),
        )

    def init_state(
        self,
        coarse_tokens: torch.Tensor,
        sync_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Initialize organism state (columns, gaze, temporal trace, and Hebbian sync accumulators)."""
        b = coarse_tokens.shape[0]
        device = coarse_tokens.device
        dtype = coarse_tokens.dtype
        c = self.config.num_columns
        d = self.config.embed_dim
        h = self.config.history_len
        s_dim = self.config.sync_dim

        gist = coarse_tokens.float().mean(dim=1, keepdim=True).to(dtype=dtype)
        columns = self.init_columns.to(dtype=dtype).expand(b, -1, -1) + gist
        gaze = self.init_gaze_coords.to(device=device, dtype=torch.float32).expand(b, -1, -1).clone()
        history = torch.zeros((b, c, d, h), device=device, dtype=dtype)

        if sync_state is not None:
            sync_num = sync_state[0].to(device=device, dtype=torch.float32)
            sync_den = sync_state[1].to(device=device, dtype=torch.float32)
            if sync_num.shape[0] == 1 and b > 1:
                sync_num = sync_num.expand(b, -1).clone()
                sync_den = sync_den.expand(b, -1).clone()
            sync_vec = sync_num / torch.sqrt(sync_den + 1e-5)
        else:
            sync_num = torch.zeros((b, s_dim), device=device, dtype=torch.float32)
            sync_den = torch.zeros((b, s_dim), device=device, dtype=torch.float32)
            sync_vec = torch.zeros((b, s_dim), device=device, dtype=torch.float32)

        return {
            "columns": columns,
            "gaze": gaze,
            "history": history,
            "sync_num": sync_num,
            "sync_den": sync_den,
            "sync_vec": sync_vec,
        }

    def predict_masked_targets(
        self,
        sync_vec: torch.Tensor,
        target_coords: torch.Tensor,
    ) -> torch.Tensor:
        """Stage-1 Active Saccade-JEPA: predict latent retina features at masked/target coords."""
        b, m, _ = target_coords.shape
        s_exp = self.sync_norm(sync_vec.to(dtype=self.jepa_predictor[0].weight.dtype)).unsqueeze(1).expand(b, m, -1)
        inp = torch.cat([s_exp, target_coords.to(dtype=s_exp.dtype)], dim=-1)
        return self.jepa_predictor(inp)

    def forward(
        self,
        tick_idx: int,
        state: Dict[str, torch.Tensor],
        coarse_salience_prev: Optional[torch.Tensor],
        field_out: Dict[str, torch.Tensor],
        field_encoder: ImageFieldEncoder,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        pair_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        decay_override: Optional[torch.Tensor] = None,
        alpha_ne_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute ONE complete sensorimotor tick of the 16-Column Synchronized Organism."""
        columns_prev = state["columns"]  # [B, C, D]
        gaze_prev = state["gaze"]  # [B, C, 2]
        history_prev = state["history"]  # [B, C, D, H]
        sync_num_prev = state["sync_num"]  # [B, S]
        sync_den_prev = state["sync_den"]  # [B, S]
        sync_vec_prev = state["sync_vec"]  # [B, S]

        b, c, d = columns_prev.shape
        device = columns_prev.device
        dtype = columns_prev.dtype

        coarse_tokens = field_out["coarse_tokens"]  # [B, N_c, D]
        coarse_coords = field_out["coarse_coords"].expand(b, -1, -1)
        n_coarse = coarse_tokens.shape[1]
        hc, wc = field_out["coarse_hw"]
        hf, wf = field_out["fine_hw"]

        # --- Step 1: Free-Form Foveal Zoom (non-box, non-polygon, multi-cluster!) ---
        zoom_coords: Optional[torch.Tensor] = None
        if (tick_idx > 0) and (not disable_zoom) and (coarse_salience_prev is not None):
            rho_2d = coarse_salience_prev.float().view(b, 1, hc, wc)
            rho_fine = F.interpolate(rho_2d, size=(hf, wf), mode="bilinear", align_corners=False).view(b, hf * wf)
            zoom_tokens, zoom_coords, _ = field_encoder.gather_foveal_zoom(
                v2_normed=field_out["v2_normed"],
                v4_normed=field_out["v4_normed"],
                fine_coords=field_out["fine_coords"],
                zoom_scores=rho_fine,
                topk=self.config.zoom_topk,
            )
            vis_tokens = torch.cat([coarse_tokens, zoom_tokens], dim=1)
            vis_coords = torch.cat([coarse_coords, zoom_coords], dim=1)
        else:
            vis_tokens = coarse_tokens
            vis_coords = coarse_coords

        # Eye motor steering from previous temporal synchronization S^(t-1) + bounded time FiLM
        motor_bias = self.sync_to_motor(self.sync_norm(sync_vec_prev.to(dtype=dtype))).unsqueeze(1)  # [B, 1, D]
        t_scale, t_shift = self.time_film(tick_idx, device=device, dtype=dtype)
        eye_queries = (columns_prev + 0.5 * motor_bias) * (1.0 + t_scale) + t_shift

        # Fovea-Centered Grid-Cell Cross-Attention: (p_j - g_c^(t-1))
        sight_raw, a_pos = self.eye_attn(
            queries=eye_queries,
            gaze_coords=gaze_prev,
            vis_raw=vis_tokens,
            vis_coords=vis_coords,
        )
        # Actual foveal sight o^(t) [B, C, D]
        sight = sight_raw + self.eye_ffn_drop(self.eye_ffn(self.eye_norm(sight_raw)))

        # Exact continuous gaze fixation g^(t) = E_{A+}[p] and Motor Efference Copy dg^(t)
        a_pos_mean = a_pos.mean(dim=1)  # [B, C, N_vis]
        a_norm = a_pos_mean / a_pos_mean.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        gaze = torch.bmm(a_norm, vis_coords.float()).clamp(-0.98, 0.98)  # [B, C, 2]
        efference_dg = gaze - gaze_prev  # [B, C, 2]

        # Coarse evidence density & per-column salience
        coarse_salience = a_pos_mean[:, :, :n_coarse].mean(dim=1)  # [B, N_c]
        col_weights = a_pos_mean.max(dim=-1).values  # [B, C] peak foreground lock per column

        # --- Step 2: Superior Colliculus — Trans-Saccadic Expectation & Surprise Error e^(t) ---
        s_bc = self.sync_norm(sync_vec_prev.to(dtype=dtype)).unsqueeze(1).expand(b, c, -1)
        sc_in = torch.cat([s_bc, efference_dg.to(dtype=dtype)], dim=-1)  # [B, C, S + 2]
        expected_sight = self.sc_expect(sc_in)  # [B, C, D]
        pred_error = sight - expected_sight  # [B, C, D]

        # Scale-invariant relative surprise ||o - o_hat|| / ||o|| driving Norepinephrine neuromodulation
        # Naturally stays in [0, 2]: ~1.0 at init, decreases smoothly as SC learns, never saturates!
        sight_det = sight.detach().float()
        err_sq = pred_error.float().pow(2).mean(dim=(-2, -1))
        sight_sq = sight_det.pow(2).mean(dim=(-2, -1)).add(1e-4)
        surprise = (err_sq.add(1e-6).sqrt() / sight_sq.sqrt()).clamp(0.0, 2.0)  # [B]

        # Scale-matched trans-saccadic prediction error: aligns BOTH direction AND magnitude of o_hat to sg(o)
        # Uses sg(sight) strictly so SC chases real vision rather than collapsing sight toward a constant.
        cos_err = (1.0 - F.cosine_similarity(expected_sight.float(), sight_det, dim=-1, eps=1e-5)).mean(dim=-1)
        ts_err_sq = (expected_sight.float() - sight_det).pow(2).mean(dim=(-2, -1))
        rel_mse = (ts_err_sq / sight_sq).clamp(max=4.0)
        ts_cos_err = 0.5 * cos_err + 0.5 * rel_mse

        # --- Step 3: 16 Living Cortical Columns (Dendritic Input -> Horizontal Voting -> Temporal Cells) ---
        dendritic = sight + self.err_gate.to(dtype=dtype) * pred_error + self.efference_proj(efference_dg.to(dtype=dtype))
        col_in = columns_prev + self.eye_drop(dendritic)

        # Horizontal inter-column voting via 2D-RoPE (g_c' - g_c) + SwiGLU -> pre-activation a^(t)
        pre_act = self.voting(col_in, gaze)  # [B, C, D]

        # Update per-neuron H-step temporal trace & fire private Neuron-Level Temporal Cells!
        history = torch.cat([history_prev[..., 1:], pre_act.unsqueeze(-1)], dim=-1)  # [B, C, D, H]
        cell_delta = self.temporal_cells(history)  # [B, C, D]
        columns = self.cell_norm(pre_act + cell_delta)  # [B, C, D]

        # --- Step 4: Norepinephrine Neuromodulation & Hebbian Temporal Synchronization S^(t) ---
        # Salience-weighted cortical population vector bar_z^(t) [B, D]
        cw = col_weights / col_weights.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        pop_z = torch.bmm(cw.unsqueeze(1).to(dtype=dtype), columns).squeeze(1)  # [B, D]

        p_left = self.pair_left if pair_override is None else pair_override[0]
        p_right = self.pair_right if pair_override is None else pair_override[1]
        r_decay = self.raw_decay if decay_override is None else decay_override
        r_ne = self.raw_alpha_ne if alpha_ne_override is None else alpha_ne_override

        # Norepinephrine modulates forgetting rate: high surprise -> faster forgetting of stale belief!
        base_gamma = F.softplus(r_decay.float()).clamp(min=0.01, max=4.0).unsqueeze(0)  # [1, S]
        alpha_ne = F.softplus(r_ne.float()).clamp(max=2.0)
        gamma_eff = base_gamma * (1.0 + alpha_ne * surprise.unsqueeze(-1))  # [B, S]
        decay_factor = torch.exp(-gamma_eff)  # [B, S] in (0, 1]

        # Exact paired Hebbian phase-locking along Connectome wiring (i_m, j_m)
        z_f = pop_z.float()
        pair_prod = z_f[:, p_left] * z_f[:, p_right]  # [B, S]
        sync_num = decay_factor * sync_num_prev + pair_prod
        sync_den = decay_factor * sync_den_prev + 1.0
        sync_vec = sync_num / torch.sqrt(sync_den + 1e-5)  # [B, S]

        # Unified Percept combining 1st-order cortical consensus + 2nd-order Hebbian temporal synchronization
        if disable_sync:
            percept = pop_z
        else:
            s_proj = self.sync_to_percept(self.sync_norm(sync_vec.to(dtype=dtype)))
            percept = pop_z + self.sync_mix.to(dtype=dtype) * s_proj

        next_state = {
            "columns": columns,
            "gaze": gaze,
            "history": history,
            "sync_num": sync_num,
            "sync_den": sync_den,
            "sync_vec": sync_vec,
        }
        return {
            "state": next_state,
            "percept": percept,  # [B, D]
            "sync_vec": sync_vec,  # [B, S]
            "columns": columns,  # [B, C, D]
            "gaze": gaze,  # [B, C, 2]
            "efference_dg": efference_dg,  # [B, C, 2]
            "col_weights": col_weights,  # [B, C]
            "coarse_salience": coarse_salience,  # [B, N_c]
            "surprise": surprise,  # [B]
            "ts_cos_err": ts_cos_err,  # [B]
            "zoom_coords": zoom_coords,  # Optional [B, M, 2]
        }
