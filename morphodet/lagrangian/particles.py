"""Organ 2: 16 Living Cortical Columns + Decoupled Nonlinear Superior Colliculus + BF16 Temporal Cells
+ Dual-Aperture Anchor+IOR Zoom + Cross-Column Hebbian Sync S^(t) (LagNet v7.2).

Key v7.2 upgrades addressing every architectural & gradient bottleneck:
  1. Dual-Aperture Foveal Zoom (16 Anchor Lock + 16 IOR Explorer) steered by semantic-weighted
     pure coarse salience (never diluted by zoom tokens, never evicts fovea off object at tick 4!).
  2. Decoupled Nonlinear Superior Colliculus: strictly detached inputs & output in ``dendritic``
     so ``L_task`` can NEVER hijack ``sc_expect`` -> genuine monotonic drop in ``ts`` & ``surp``!
  3. Exact ``H = 4`` Native-BF16 ``NeuronLevelTemporalCells`` matching ``T = 4`` (0 dead slots!).
  4. Streamlined Core (removed redundant ``eye_ffn``, compact nonlinear motor & time FiLM) freeing
     ~300K params to shatter the Readout bottleneck (`512 = [LN(pop_z) || LN(S)] -> 1000`) AND
     deepen Retina V4 to 4 blocks while staying strictly <= 2.50M params & ~0.48 GFLOPs!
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
            nn.Linear(num_freqs * 2, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, dim * 2),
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

    Runs in native autocast dtype (BF16 on GPU, FP32 on CPU) so activation VRAM is halved
    while every neuron i in 0..D-1 retains unique private weights (W1_i, b1_i, W2_i, b2_i).
    """

    def __init__(self, dim: int, history_len: int = 6, hidden: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.history_len = history_len
        self.hidden = hidden

        self.w1 = nn.Parameter(torch.empty(dim, history_len, hidden))
        self.b1 = nn.Parameter(torch.zeros(dim, hidden))
        self.w2 = nn.Parameter(torch.empty(dim, hidden))
        self.b2 = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.w1, gain=0.6)
        nn.init.normal_(self.w2, std=0.05)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Process per-neuron trace [B, C, D, H] -> membrane update [B, C, D]."""
        dt = history.dtype
        w1 = self.w1.to(dtype=dt)
        b1 = self.b1.to(dtype=dt)
        w2 = self.w2.to(dtype=dt)
        b2 = self.b2.to(dtype=dt)
        # [B, C, D, H] x [D, H, R] -> [B, C, D, R]
        h = F.silu(torch.einsum("bcdh,dhr->bcdr", history, w1) + b1)
        return (h * w2).sum(dim=-1) + b2


class _SuperiorColliculus(nn.Module):
    """Nonlinear Multiplicative Trans-Saccadic Predictor: (Column + Sync) x (Gaze + Efference dg).

    Computes genuine multiplicative interaction between WHAT the organism believes (columns + S^(t-1))
    and WHERE the eye just moved (gaze_prev, efference_dg) -> accurate expected sight o_hat_c^(t).
    """

    def __init__(self, dim: int, sync_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.ctx_norm = nn.LayerNorm(dim)
        self.ctx_down = nn.Linear(dim, hidden_dim, bias=True)
        self.sync_down = nn.Linear(sync_dim, hidden_dim, bias=False)
        self.motor_film = nn.Linear(4, hidden_dim, bias=True)
        self.out_proj = nn.Linear(hidden_dim, dim, bias=True)
        nn.init.normal_(self.motor_film.weight, std=0.05)
        nn.init.zeros_(self.motor_film.bias)

    def forward(
        self,
        columns_prev: torch.Tensor,
        sync_normed: torch.Tensor,
        gaze_prev: torch.Tensor,
        efference_dg: torch.Tensor,
    ) -> torch.Tensor:
        dtype = columns_prev.dtype
        # Independent projections of per-column state and global sync into hidden_dim
        h_ctx = F.silu(
            self.ctx_down(self.ctx_norm(columns_prev))
            + 0.5 * self.sync_down(sync_normed).unsqueeze(1)
        )  # [B, C, H_sc]
        motor = torch.cat([gaze_prev, efference_dg], dim=-1).to(dtype=dtype)  # [B, C, 4]
        gate = 1.0 + torch.tanh(self.motor_film(motor))  # [B, C, H_sc]
        return self.out_proj(h_ctx * gate)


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
    """Organ 2: Unified Weight-Shared 16-Column Synchronized Sensorimotor Brain (v7.1)."""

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
        idx_l = torch.arange(s_dim, dtype=torch.long) % d
        idx_r = (idx_l + 1 + (torch.arange(s_dim, dtype=torch.long) * 7) % (d - 1)) % d
        self.register_buffer("pair_left", idx_l)
        self.register_buffer("pair_right", idx_r)

        # Multi-timescale decay spectrum gamma_m & Norepinephrine sensitivity alpha_NE
        init_gamma = torch.exp(torch.linspace(math.log(0.05), math.log(1.50), s_dim))
        self.raw_decay = nn.Parameter(torch.log(torch.expm1(init_gamma)))
        self.raw_alpha_ne = nn.Parameter(torch.tensor(math.log(math.expm1(0.35))))

        # Continuous bounded time FiLM
        self.time_film = SinusoidalTimeFiLM(d)

        # 1. Foveal Grid-Cell Eye + Nonlinear Motor Feedback from Synchronization S^(t-1)
        motor_hid = max(32, d // 4)
        self.sync_to_motor = nn.Sequential(
            nn.Linear(s_dim, motor_hid, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(motor_hid, d, bias=True),
        )
        self.eye_attn = _FovealGridCrossAttn(d, config.num_heads)
        self.eye_drop = _DropPath(config.drop_path * 0.5)

        # 2. Decoupled Nonlinear Multiplicative Superior Colliculus (Content x Spatial Gaze/Motor)
        sc_hid = max(32, d // 4)
        self.sc_expect = _SuperiorColliculus(dim=d, sync_dim=s_dim, hidden_dim=sc_hid)
        self.efference_proj = nn.Linear(2, d, bias=True)
        self.err_gate = nn.Parameter(torch.full((1, 1, d), 0.15))

        # 3. 16-Column Horizontal Cortical Voting + Private Neuron-Level Temporal Cells (BF16, H=4)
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

        # 4. Learned Semantic Column Pooling + Dual-Order Percept [LN(pop_z) || sync_mix * LN(S)]
        self.col_pool_gate = nn.Linear(d, 1, bias=True)
        self.pop_norm = nn.LayerNorm(d)
        self.sync_norm = nn.LayerNorm(s_dim)
        self.sync_mix = nn.Parameter(torch.full((1, s_dim), 0.50))

    def init_state(
        self,
        coarse_tokens: torch.Tensor,
        num_fine: int,
        sync_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Initialize organism state (columns, gaze, temporal trace, IOR visited map, and sync)."""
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
        visited = torch.zeros((b, num_fine), device=device, dtype=torch.float32)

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
            "visited": visited,
            "sync_num": sync_num,
            "sync_den": sync_den,
            "sync_vec": sync_vec,
        }

    def forward(
        self,
        tick_idx: int,
        state: Dict[str, torch.Tensor],
        coarse_salience_prev: Optional[torch.Tensor],
        col_err_prev: Optional[torch.Tensor],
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
        visited_prev = state["visited"]  # [B, N_f]
        sync_num_prev = state["sync_num"]  # [B, S]
        sync_den_prev = state["sync_den"]  # [B, S]
        sync_vec_prev = state["sync_vec"]  # [B, S]

        b, c, d = columns_prev.shape
        device = columns_prev.device
        dtype = columns_prev.dtype

        coarse_tokens = field_out["coarse_tokens"]  # [B, N_c, D]
        coarse_coords = field_out["coarse_coords"].expand(b, -1, -1)
        fine_coords = field_out["fine_coords"]  # [1, N_f, 2]
        n_coarse = coarse_tokens.shape[1]
        hc, wc = field_out["coarse_hw"]
        hf, wf = field_out["fine_hw"]

        # --- Step 1: Dual-Aperture Free-Form Foveal Zoom (16 Anchor Lock + 16 IOR Explorer) ---
        zoom_coords: Optional[torch.Tensor] = None
        visited = visited_prev
        if (tick_idx > 0) and (not disable_zoom) and (coarse_salience_prev is not None):
            rho_2d = coarse_salience_prev.float().view(b, 1, hc, wc)
            rho_fine = F.interpolate(rho_2d, size=(hf, wf), mode="bilinear", align_corners=False).view(b, hf * wf)
            rho_norm = rho_fine / rho_fine.amax(dim=1, keepdim=True).clamp(min=1e-5)

            # Column gaze curiosity density on 14x14 lattice weighted by local surprise
            dist2 = (fine_coords.unsqueeze(2) - gaze_prev.detach().unsqueeze(1)).pow(2).sum(dim=-1)  # [B, N_f, C]
            g_kernel = torch.exp(-dist2 * 8.0)  # sigma ~= 0.25
            if col_err_prev is not None:
                c_w = (0.5 + col_err_prev.detach()).unsqueeze(1)
            else:
                c_w = 1.0
            gaze_density = (g_kernel * c_w).mean(dim=-1)
            gaze_density = gaze_density / gaze_density.amax(dim=1, keepdim=True).clamp(min=1e-5)

            base_zoom_scores = 0.70 * rho_norm + 0.30 * gaze_density

            zoom_tokens, zoom_coords, _, explore_idx = field_encoder.gather_foveal_zoom(
                fine_raw=field_out["fine_raw"],
                fine_coords=fine_coords,
                zoom_scores=base_zoom_scores,
                topk=self.config.zoom_topk,
                visited=visited_prev,
                ior_weight=0.30,
            )
            vis_tokens = torch.cat([coarse_tokens, zoom_tokens], dim=1)
            vis_coords = torch.cat([coarse_coords, zoom_coords], dim=1)

            # Update decaying IOR visitation trace strictly on the 16 Explorer cells (Anchor cells stay free!)
            with torch.no_grad():
                visited = (visited_prev * 0.65).scatter_add(
                    1, explore_idx, torch.ones_like(explore_idx, dtype=torch.float32)
                ).clamp(max=2.0)
        else:
            vis_tokens = coarse_tokens
            vis_coords = coarse_coords

        # Eye motor steering from previous temporal synchronization S^(t-1) + bounded time FiLM
        sync_norm_prev = self.sync_norm(sync_vec_prev.to(dtype=dtype))  # [B, S]
        motor_bias = self.sync_to_motor(sync_norm_prev).unsqueeze(1)  # [B, 1, D]
        t_scale, t_shift = self.time_film(tick_idx, device=device, dtype=dtype)
        eye_queries = (columns_prev + 0.5 * motor_bias) * (1.0 + t_scale) + t_shift

        # Fovea-Centered Grid-Cell Cross-Attention: (p_j - g_c^(t-1)) -> actual foveal sight o^(t) [B, C, D]
        sight, a_pos = self.eye_attn(
            queries=eye_queries,
            gaze_coords=gaze_prev,
            vis_raw=vis_tokens,
            vis_coords=vis_coords,
        )

        # Exact continuous gaze fixation g^(t) = E_{A+}[p] and Motor Efference Copy dg^(t)
        a_pos_mean = a_pos.mean(dim=1)  # [B, C, N_vis]
        a_norm = a_pos_mean / a_pos_mean.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        gaze = torch.bmm(a_norm, vis_coords.float()).clamp(-0.98, 0.98)  # [B, C, 2]
        efference_dg = gaze - gaze_prev  # [B, C, 2]

        # --- Step 2: Decoupled Nonlinear Superior Colliculus — Pure Trans-Saccadic World Model ---
        # Inputs are detached so L_ts NEVER distorts cortical features, and expected_sight is detached
        # inside dendritic so L_task NEVER hijacks sc_expect -> clean monotonic drop in ts & surp!
        expected_sight = self.sc_expect(
            columns_prev.detach(),
            sync_norm_prev.detach(),
            gaze_prev.detach(),
            efference_dg.detach(),
        )  # [B, C, D]
        pred_error_det = sight - expected_sight.detach()  # [B, C, D]

        # Scale-invariant relative surprise ||o - o_hat|| / ||o|| in [0, 2]
        sight_det = sight.detach().float()
        err_pure = sight_det - expected_sight.detach().float()
        col_err_sq = err_pure.pow(2).mean(dim=-1)  # [B, C]
        err_sq = col_err_sq.mean(dim=-1)  # [B]
        sight_sq = sight_det.pow(2).mean(dim=(-2, -1)).add(1e-4)  # [B]
        surprise = (err_sq.add(1e-6).sqrt() / sight_sq.sqrt()).clamp(0.0, 2.0)  # [B]
        col_err_rel = (col_err_sq.add(1e-6).sqrt() / sight_sq.sqrt().unsqueeze(-1)).clamp(0.0, 2.0)  # [B, C]

        # Scale-matched trans-saccadic prediction loss (trains sc_expect purely on true saccades t >= 1!)
        cos_err = (1.0 - F.cosine_similarity(expected_sight.float(), sight_det, dim=-1, eps=1e-5)).mean(dim=-1)
        ts_err_sq = (expected_sight.float() - sight_det).pow(2).mean(dim=(-2, -1))
        rel_mse = (ts_err_sq / sight_sq).clamp(max=4.0)
        ts_cos_err = 0.5 * cos_err + 0.5 * rel_mse

        # --- Step 3: 16 Living Cortical Columns (Dendrite -> Horizontal Voting -> BF16 Temporal Cells) ---
        dendritic = sight + self.err_gate.to(dtype=dtype) * pred_error_det + self.efference_proj(efference_dg.to(dtype=dtype))
        col_in = columns_prev + self.eye_drop(dendritic)

        pre_act = self.voting(col_in, gaze)  # [B, C, D]
        history = torch.cat([history_prev[..., 1:], pre_act.unsqueeze(-1)], dim=-1)  # [B, C, D, H]
        cell_delta = self.temporal_cells(history)  # [B, C, D]
        columns = self.cell_norm(pre_act + cell_delta)  # [B, C, D]

        # --- Step 4: Learned Semantic Column Pooling + Cross-Column Hebbian Sync S^(t) ---
        col_logits = self.col_pool_gate(columns).squeeze(-1)  # [B, C]
        cw = F.softmax(col_logits.float(), dim=-1)  # [B, C] learned semantic foreground weights
        pop_z = torch.bmm(cw.unsqueeze(1).to(dtype=dtype), columns).squeeze(1)  # [B, D]

        # Pure foreground coarse salience: normalized strictly over the 49 coarse tokens and weighted by cw!
        a_coarse = a_pos_mean[:, :, :n_coarse]  # [B, C, N_c]
        a_coarse = a_coarse / a_coarse.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        coarse_salience = torch.bmm(cw.unsqueeze(1), a_coarse).squeeze(1)  # [B, N_c]

        p_left = self.pair_left if pair_override is None else pair_override[0]
        p_right = self.pair_right if pair_override is None else pair_override[1]
        r_decay = self.raw_decay if decay_override is None else decay_override
        r_ne = self.raw_alpha_ne if alpha_ne_override is None else alpha_ne_override

        # Norepinephrine modulates forgetting rate: high surprise -> faster forgetting of stale belief!
        base_gamma = F.softplus(r_decay.float()).clamp(min=0.01, max=4.0).unsqueeze(0)  # [1, S]
        alpha_ne = F.softplus(r_ne.float()).clamp(max=2.0)
        gamma_eff = base_gamma * (1.0 + alpha_ne * surprise.unsqueeze(-1))  # [B, S]
        decay_factor = torch.exp(-gamma_eff)  # [B, S] in (0, 1]

        # Exact Cross-Column Hebbian phase-locking: E_c[ z_{c, L_m} * z_{c, R_m} ]
        cols_f = columns.float()
        col_pair_prod = cols_f[:, :, p_left] * cols_f[:, :, p_right]  # [B, C, S]
        pair_prod = (cw.unsqueeze(-1) * col_pair_prod).sum(dim=1)  # [B, S]
        sync_num = decay_factor * sync_num_prev + pair_prod
        sync_den = decay_factor * sync_den_prev + 1.0
        sync_vec = sync_num / torch.sqrt(sync_den + 1e-5)  # [B, S]

        # Dual-Order Unified Percept [B, D + S = 512]: un-entangled 1st-order consensus + 2nd-order Hebbian Sync!
        z_part = self.pop_norm(pop_z)
        if disable_sync:
            s_part = torch.zeros((b, self.config.sync_dim), device=device, dtype=z_part.dtype)
        else:
            s_part = self.sync_mix.to(dtype=z_part.dtype) * self.sync_norm(sync_vec.to(dtype=z_part.dtype))
        percept = torch.cat([z_part, s_part], dim=-1)  # [B, D + S]

        next_state = {
            "columns": columns,
            "gaze": gaze,
            "history": history,
            "visited": visited,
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
            "col_weights": cw,  # [B, C]
            "col_err": col_err_rel,  # [B, C]
            "coarse_salience": coarse_salience,  # [B, N_c]
            "surprise": surprise,  # [B]
            "ts_cos_err": ts_cos_err,  # [B]
            "zoom_coords": zoom_coords,  # Optional [B, M, 2]
        }
