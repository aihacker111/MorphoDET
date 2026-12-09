"""Organ 3: Time-Autonomous Lean Executive Brain — 16 Living Cortical Columns
+ Directional-Cosine-Surprise Foreground-Gershgorin Delta-Hebb Matrix M^(t) (LagNet v10.1).

Paired with Organ 1 (Fast Overview Stream) and Organ 2 (Deep Reverse-Hierarchy Top-Down
Dynamic Focus Cortex), Organ 3 is a 100% Time-Autonomous Dynamical System for all t >= 1:

  1. Time-Autonomous Phase Modulation (No Explicit Clock t!):
       Uses a 2-state phase modulator (Phase 0: Overview vs Phase 1: Focused Equilibrium),
       forcing the core to learn a true contractive fixed-point operator z* = F(z*, M*, V_focus)
       that generalizes seamlessly to ANY inference depth T without clock dependence!

  2. Amplitude-Invariant Directional Cosine Surprise + Foreground-Gershgorin Delta-Hebb M^(t):
       v_hat     = M^(t-1) k        (||k||_2 = 1)
       u^(t)     = clamp(1 - cos(v_hat, v), 0, 2)   (100% invariant to decay*eta amplitude!)
       lambda    = exp(-softplus(gamma) * (1 + softplus(alpha_NE) * u^(t)))
       w_fg_c    = w_c / max_{c'} w_{c'}   in (0, 1]
       eta_c     = (w_fg_c * beta_c) / sum_{c'} |<k_c, k_{c'}>|
       M^(t)     = lambda * M^(t-1) + sum_c eta_c * (v_c - lambda * v_hat_c) k_c^T
     Eliminates the self-amplifying RMS-decay spiral while guaranteeing strict contraction
     (rho <= lambda <= 1) and reporting exact state-equilibrium residual ||z^(t)-z^(t-1)||/||z^(t)||!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.field import ImageFieldEncoder, apply_2d_rope, build_2d_rope_freqs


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
    """Multiplicative SwiGLU synaptic mixing."""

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
    """Private per-neuron temporal membrane dynamics Cell_i(a_i^{t-H+1 : t}) in native BF16."""

    def __init__(self, dim: int, history_len: int = 3, hidden: int = 6) -> None:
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
        h = F.silu(torch.einsum("bcdh,dhr->bcdr", history, w1) + b1)
        return (h * w2).sum(dim=-1) + b2


class _FovealGridCrossAttn(nn.Module):
    """Contrastive Grid-Cell Eye Cross-Attention with 2D-RoPE, Anchored V & Baldwin Scale Routing."""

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
        n_coarse: int,
        scale_route: Optional[torch.Tensor] = None,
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

        q1 = apply_2d_rope(q1, gaze_coords, self.half_rope_freqs)
        q2 = apply_2d_rope(q2, gaze_coords, self.half_rope_freqs)
        k1 = apply_2d_rope(k1, vis_coords, self.half_rope_freqs)
        k2 = apply_2d_rope(k2, vis_coords, self.half_rope_freqs)

        v_p = self.v_proj(kv_in).view(b, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_r = vis_raw.view(b, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        lam_v = torch.sigmoid(self.raw_lambda_val).to(dtype=v_p.dtype)
        v_eff = (1.0 - lam_v) * v_p + lam_v * v_r

        scale = 1.0 / math.sqrt(float(self.half_dim))
        logits_pos = torch.matmul(q1.float(), k1.float().transpose(-2, -1)) * scale
        logits_neg = torch.matmul(q2.float(), k2.float().transpose(-2, -1)) * scale

        if scale_route is not None and s_len > n_coarse:
            sr = scale_route.float().view(1, self.num_heads, 1, 1)
            logits_pos = torch.cat(
                [logits_pos[..., :n_coarse] - 0.5 * sr, logits_pos[..., n_coarse:] + 0.5 * sr],
                dim=-1,
            )

        a_pos = F.softmax(logits_pos, dim=-1)
        a_neg = F.softmax(logits_neg, dim=-1)

        lam_diff = 0.85 * torch.sigmoid(self.raw_lambda_diff).float()
        a_net = (a_pos - lam_diff * a_neg).to(dtype=v_eff.dtype)

        ctx = torch.matmul(a_net, v_eff)
        # Canonical Diff-Transformer fixed amplitude constant (1 - lambda_init = 0.70) so stronger
        # learned clutter cancellation lam_diff is never penalized by output norm shrinkage!
        ctx = self.head_out_norm(ctx) * 0.70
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
    """Organ 3: Time-Autonomous Executive Brain — 16 Living Columns + Cosine-Surprise Gershgorin M^(t) (v10.2)."""

    def __init__(self, config: LagNetConfig) -> None:
        super().__init__()
        self.config = config
        d = config.embed_dim
        c = config.num_columns
        h_cnt = config.num_heads
        s_dim = config.sync_dim
        d_mem = s_dim // h_cnt
        self.num_heads = h_cnt
        self.d_mem = d_mem

        # Initial column states & spatial anchor grid (4x4 for C=16)
        self.init_columns = nn.Parameter(torch.randn(1, c, d) * 0.04)
        g_c = max(2, int(round(math.sqrt(c))))
        lin = torch.linspace(-0.75, 0.75, g_c, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        base_pts = torch.stack([gx, gy], dim=-1).view(-1, 2)
        if base_pts.shape[0] < c:
            base_pts = torch.cat([base_pts, torch.zeros((c - base_pts.shape[0], 2))], dim=0)
        self.register_buffer("init_gaze_coords", base_pts[:c].unsqueeze(0), persistent=False)

        # ---- Baldwin-Evolved Non-Differentiable Sensory Morphology & Survival DNA ----
        # Stored as fixed-shape GPU buffers -> ZERO torch.compile graph breaks!
        self.register_buffer("morph_ior_weight", torch.tensor(0.28, dtype=torch.float32))
        self.register_buffer("morph_ior_decay", torch.tensor(0.65, dtype=torch.float32))
        self.register_buffer("morph_curiosity", torch.tensor(0.30, dtype=torch.float32))
        self.register_buffer("scale_route", torch.zeros(h_cnt, dtype=torch.float32))

        # Per-head multi-timescale forgetting spectrum & Norepinephrine surprise sensitivity
        init_gamma = torch.exp(torch.linspace(math.log(0.06), math.log(0.80), h_cnt))
        self.raw_decay = nn.Parameter(torch.log(torch.expm1(init_gamma)))
        self.raw_alpha_ne = nn.Parameter(torch.full((h_cnt,), math.log(math.expm1(0.35))))

        # Time-Autonomous 2-Phase Modulator (Phase 0: Overview vs Phase 1: Focused Equilibrium — NO clock t!)
        self.phase_scale = nn.Parameter(torch.zeros(2, 1, 1, d))
        self.phase_shift = nn.Parameter(torch.zeros(2, 1, 1, d))

        # 1. Foveal Grid-Cell Eye + Nonlinear Motor Steering from Delta-Hebbian Memory Recall
        motor_hid = max(32, d // 4)
        self.sync_to_motor = nn.Sequential(
            nn.Linear(s_dim, motor_hid, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(motor_hid, d, bias=True),
        )
        self.eye_attn = _FovealGridCrossAttn(d, h_cnt)
        self.eye_drop = _DropPath(config.drop_path * 0.5)

        # 2. Foreground-Weighted Gershgorin Delta-Hebbian Fast-Weight Matrix M^(t) [B, H, d_m, d_m]
        self.mem_k_norm = nn.LayerNorm(d)
        self.mem_v_norm = nn.LayerNorm(d)
        self.mem_q_norm = nn.LayerNorm(d)
        self.mem_k_proj = nn.Linear(d + 4, s_dim, bias=True)
        self.mem_v_proj = nn.Linear(d, s_dim, bias=True)
        self.mem_q_proj = nn.Linear(d, s_dim, bias=True)
        self.mem_beta_proj = nn.Linear(d, h_cnt, bias=True)
        nn.init.zeros_(self.mem_beta_proj.bias)

        self.err_to_col = nn.Linear(s_dim, d, bias=False)
        self.efference_proj = nn.Linear(2, d, bias=True)
        self.err_gate = nn.Parameter(torch.full((1, 1, d), 0.15))

        # 3. 16-Column Horizontal Cortical Voting + Private Neuron-Level Temporal Cells (BF16, H=3)
        self.voting = _CorticalVotingLayer(
            dim=d,
            num_heads=h_cnt,
            ffn_dim=config.ffn_dim,
            drop_path=config.drop_path,
        )
        self.temporal_cells = NeuronLevelTemporalCells(
            dim=d,
            history_len=config.history_len,
            hidden=config.cell_hidden,
        )
        self.cell_norm = nn.LayerNorm(d)

        # 4. Wide Dual-Stream Percept Assembly: [LN(GAP(V5_active)) || LN(pop_z) || sync_mix * LN(M_recall)]
        self.col_pool_gate = nn.Linear(d, 1, bias=False)  # Zero dead bias in softmax!
        self.v5_pool_norm = nn.LayerNorm(config.v5_dim)
        self.pop_norm = nn.LayerNorm(d)
        self.sync_norm = nn.LayerNorm(s_dim)
        self.sync_mix = nn.Parameter(torch.full((1, s_dim), 0.50))

    def init_state(
        self,
        coarse_tokens: torch.Tensor,
        num_fine: int,
        sync_state: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Initialize organism executive state (columns, gaze, trace, IOR map, and live synaptic matrix M)."""
        b = coarse_tokens.shape[0]
        device = coarse_tokens.device
        dtype = coarse_tokens.dtype
        c = self.config.num_columns
        d = self.config.embed_dim
        h_len = self.config.history_len
        h_cnt = self.num_heads
        d_m = self.d_mem
        s_dim = self.config.sync_dim

        gist = coarse_tokens.float().mean(dim=1, keepdim=True).to(dtype=dtype)
        columns = self.init_columns.to(dtype=dtype).expand(b, -1, -1) + gist
        gaze = self.init_gaze_coords.to(device=device, dtype=torch.float32).expand(b, -1, -1).clone()
        history = torch.zeros((b, c, d, h_len), device=device, dtype=dtype)
        visited = torch.zeros((b, num_fine), device=device, dtype=torch.float32)

        if sync_state is not None:
            m_mem = sync_state[0].to(device=device, dtype=torch.float32)
            if m_mem.shape[0] == 1 and b > 1:
                m_mem = m_mem.expand(b, -1, -1, -1).clone()
            q0 = self.mem_q_proj(self.mem_q_norm(columns)).view(b, c, h_cnt, d_m).transpose(1, 2)
            q0 = F.normalize(q0.float(), dim=-1, eps=1e-5)
            s0 = torch.matmul(q0, m_mem.transpose(-2, -1)).transpose(1, 2).contiguous().view(b, c, s_dim)
            sync_vec = s0.mean(dim=1)
        else:
            m_mem = torch.zeros((b, h_cnt, d_m, d_m), device=device, dtype=torch.float32)
            sync_vec = torch.zeros((b, s_dim), device=device, dtype=torch.float32)

        return {
            "columns": columns,
            "gaze": gaze,
            "history": history,
            "visited": visited,
            "m_mem": m_mem,
            "sync_vec": sync_vec,
        }

    def forward(
        self,
        tick_idx: int,
        state: Dict[str, torch.Tensor],
        coarse_salience_prev: Optional[torch.Tensor],
        col_err_prev: Optional[torch.Tensor],
        v5_active: torch.Tensor,
        coarse_tokens: torch.Tensor,
        coarse_coords: torch.Tensor,
        coarse_hw: Tuple[int, int],
        fine_raw: Optional[torch.Tensor],
        fine_coords: torch.Tensor,
        fine_hw: Tuple[int, int],
        field_encoder: ImageFieldEncoder,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        morph_override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute ONE complete executive sensorimotor tick of LagNet v10.0."""
        columns_prev = state["columns"]  # [B, C, D]
        gaze_prev = state["gaze"]  # [B, C, 2]
        history_prev = state["history"]  # [B, C, D, H]
        visited_prev = state["visited"]  # [B, N_f]
        m_prev = state["m_mem"]  # [B, H, d_m, d_m]
        sync_vec_prev = state["sync_vec"]  # [B, S]

        b, c, d = columns_prev.shape
        device = columns_prev.device
        dtype = columns_prev.dtype
        h_cnt = self.num_heads
        d_m = self.d_mem
        s_dim = self.config.sync_dim

        # Resolve Baldwin Sensory-Morphology DNA (live buffers or candidate genome overrides!)
        ior_w = self.morph_ior_weight if (morph_override is None or "ior_weight" not in morph_override) else morph_override["ior_weight"]
        ior_d = self.morph_ior_decay if (morph_override is None or "ior_decay" not in morph_override) else morph_override["ior_decay"]
        cur_mix = self.morph_curiosity if (morph_override is None or "curiosity" not in morph_override) else morph_override["curiosity"]
        s_route = self.scale_route if (morph_override is None or "scale_route" not in morph_override) else morph_override["scale_route"]
        r_decay = self.raw_decay if (morph_override is None or "raw_decay" not in morph_override) else morph_override["raw_decay"]
        r_ne = self.raw_alpha_ne if (morph_override is None or "raw_alpha_ne" not in morph_override) else morph_override["raw_alpha_ne"]

        coarse_coords_exp = coarse_coords.expand(b, -1, -1)
        n_coarse = coarse_tokens.shape[1]
        hc, wc = coarse_hw
        hf, wf = fine_hw

        # --- Step 1: Dual-Aperture Foveal Sampling over Top-Down-Refined V4_focus + V2_sub ---
        zoom_coords: Optional[torch.Tensor] = None
        visited = visited_prev
        if (tick_idx > 0) and (not disable_zoom) and (coarse_salience_prev is not None) and (fine_raw is not None):
            rho_2d = coarse_salience_prev.float().view(b, 1, hc, wc)
            rho_fine = F.interpolate(rho_2d, size=(hf, wf), mode="bilinear", align_corners=False).view(b, hf * wf)
            rho_norm = rho_fine / rho_fine.amax(dim=1, keepdim=True).clamp(min=1e-5)

            dist2 = (fine_coords.unsqueeze(2) - gaze_prev.detach().unsqueeze(1)).pow(2).sum(dim=-1)
            g_kernel = torch.exp(-dist2 * 8.0)
            c_w = (0.5 + col_err_prev.detach()).unsqueeze(1) if col_err_prev is not None else 1.0
            gaze_density = (g_kernel * c_w).mean(dim=-1)
            gaze_density = gaze_density / gaze_density.amax(dim=1, keepdim=True).clamp(min=1e-5)

            cm = cur_mix.float().clamp(0.05, 0.55)
            base_zoom_scores = (1.0 - cm) * rho_norm + cm * gaze_density

            zoom_tokens, zoom_coords, _, explore_idx = field_encoder.gather_foveal_zoom(
                fine_raw=fine_raw,
                fine_coords=fine_coords,
                zoom_scores=base_zoom_scores,
                topk=self.config.zoom_topk,
                visited=visited_prev,
                ior_weight=ior_w,
            )
            vis_tokens = torch.cat([coarse_tokens, zoom_tokens], dim=1)
            vis_coords = torch.cat([coarse_coords_exp, zoom_coords], dim=1)

            with torch.no_grad():
                visited = (visited_prev * ior_d.float().clamp(0.30, 0.95)).scatter_add(
                    1, explore_idx, torch.ones_like(explore_idx, dtype=torch.float32)
                ).clamp(max=2.0)
        else:
            vis_tokens = coarse_tokens
            vis_coords = coarse_coords_exp

        # --- Step 2: Time-Autonomous Fovea-Centered Grid-Cell Eye (NO explicit clock t!) ---
        sync_norm_prev = self.sync_norm(sync_vec_prev.to(dtype=dtype))
        motor_bias = self.sync_to_motor(sync_norm_prev).unsqueeze(1)
        phase_idx = 0 if tick_idx == 0 else 1
        p_scale = (0.5 * torch.tanh(self.phase_scale[phase_idx].float())).to(dtype=dtype)
        p_shift = (0.5 * torch.tanh(self.phase_shift[phase_idx].float())).to(dtype=dtype)
        eye_queries = (columns_prev + 0.5 * motor_bias) * (1.0 + p_scale) + p_shift

        sight, a_pos = self.eye_attn(
            queries=eye_queries,
            gaze_coords=gaze_prev,
            vis_raw=vis_tokens,
            vis_coords=vis_coords,
            n_coarse=n_coarse,
            scale_route=s_route,
        )

        # Continuous gaze fixation g^(t) = E_{A+}[p] and Motor Efference Copy dg^(t)
        a_pos_mean = a_pos.mean(dim=1)  # [B, C, N_vis]
        a_norm = a_pos_mean / a_pos_mean.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        gaze = torch.bmm(a_norm, vis_coords.float()).clamp(-0.98, 0.98)
        efference_dg = gaze - gaze_prev

        # --- Step 3: Delta-Hebbian Expectation & Scale-Invariant Surprise (FROM LIVE M^(t-1)!) ---
        k_in = torch.cat(
            [self.mem_k_norm(columns_prev), gaze_prev.to(dtype=dtype), efference_dg.to(dtype=dtype)],
            dim=-1,
        )
        k_mem = self.mem_k_proj(k_in).view(b, c, h_cnt, d_m).transpose(1, 2)
        k_mem = F.normalize(k_mem.float(), dim=-1, eps=1e-5)  # [B, H, C, d_m], ||k||_2 == 1

        v_mem = self.mem_v_proj(self.mem_v_norm(sight)).view(b, c, h_cnt, d_m).transpose(1, 2).float()
        v_hat = torch.matmul(k_mem, m_prev.transpose(-2, -1))

        # Amplitude-Invariant Directional Cosine Surprise u^(t) in [0, 2]:
        #   u_{b,c} = 1 - mean_h cos(v_hat_{b,h,c}, v_{b,h,c})
        #   100% invariant to decay*eta amplitude scaling -> ZERO self-amplifying NE forgetting spiral!
        v_det = v_mem.detach()
        v_hat_det = v_hat.detach()
        cos_det = F.cosine_similarity(v_hat_det, v_det, dim=-1, eps=1e-5)  # [B, H, C] in [-1, 1]
        col_err_rel = (1.0 - cos_det.mean(dim=1)).clamp(0.0, 2.0)  # [B, C] in [0, 2]
        surprise = col_err_rel.mean(dim=-1)  # [B] in [0, 2]

        # Auxiliary trans-saccadic world-model directional alignment on true saccades (t >= 1)
        v_hat_sc = torch.matmul(k_mem, m_prev.detach().transpose(-2, -1))
        ts_cos_err = (1.0 - F.cosine_similarity(v_hat_sc, v_det, dim=-1, eps=1e-5)).mean(dim=(1, 2))

        # --- Step 4: 16 Living Cortical Columns (Dendrite -> Horizontal Voting -> BF16 H=3 Temporal Cells) ---
        err_flat = (v_mem - v_hat.detach()).transpose(1, 2).contiguous().view(b, c, s_dim).to(dtype=dtype)
        dendritic = (
            sight
            + self.err_gate.to(dtype=dtype) * self.err_to_col(err_flat)
            + self.efference_proj(efference_dg.to(dtype=dtype))
        )
        col_in = columns_prev + self.eye_drop(dendritic)

        pre_act = self.voting(col_in, gaze)
        history = torch.cat([history_prev[..., 1:], pre_act.unsqueeze(-1)], dim=-1)
        cell_delta = self.temporal_cells(history)
        columns = self.cell_norm(pre_act + cell_delta)

        # Relative state-equilibrium residual ||z^(t) - z^(t-1)||_RMS / ||z^(t)||_RMS for T-free halting!
        with torch.no_grad():
            dz_rms = (columns.float() - columns_prev.float()).pow(2).mean(dim=(1, 2)).add(1e-8).sqrt()
            z_rms = columns.float().pow(2).mean(dim=(1, 2)).add(1e-6).sqrt()
            state_delta = (dz_rms / z_rms).clamp(0.0, 4.0)  # [B]

        # --- Step 5: Foreground Consensus + Foreground-Weighted Gershgorin Delta-Hebb M^(t) ---
        col_logits = self.col_pool_gate(columns).squeeze(-1)  # [B, C]
        cw = F.softmax(col_logits.float(), dim=-1)  # [B, C]
        # Average foreground columns BEFORE LayerNorm -> 4x background noise cancellation!
        pop_z = torch.bmm(cw.unsqueeze(1).to(dtype=dtype), columns).squeeze(1)  # [B, D]

        a_coarse = a_pos_mean[:, :, :n_coarse]
        a_coarse = a_coarse / a_coarse.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        coarse_salience = torch.bmm(cw.unsqueeze(1), a_coarse).squeeze(1)  # [B, N_c]

        # Norepinephrine surprise-modulated forgetting rate per head
        base_gamma = F.softplus(r_decay.float()).clamp(min=0.01, max=4.0).view(1, h_cnt, 1, 1)
        alpha_ne = F.softplus(r_ne.float()).clamp(max=2.0).view(1, h_cnt, 1, 1)
        gamma_eff = base_gamma * (1.0 + alpha_ne * surprise.view(b, 1, 1, 1))
        decay = torch.exp(-gamma_eff)

        # Foreground-Weighted Gershgorin Coherence-Normalized Parallel Delta-Rule Rewrite:
        #   w_fg_c = w_c / max_{c'} w_{c'} in (0, 1] -> foreground writes full strength, clutter writes ~0!
        #   eta_c  = (w_fg_c * beta_c) / sum_{c'} |<k_c, k_{c'}>|  (beta_c in (0, 0.90))
        #   Theorem: 0 <= eig(sum_c eta_c k_c k_c^T) <= 0.90  =>  spectral radius <= decay <= 1!
        w_fg = cw / cw.amax(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, C] in (0, 1]
        beta = 0.90 * torch.sigmoid(self.mem_beta_proj(columns).float()).transpose(1, 2)  # [B, H, C]
        gram_abs = torch.matmul(k_mem, k_mem.transpose(-2, -1)).abs().sum(dim=-1, keepdim=True).clamp(min=1.0)
        eta_write = (w_fg.unsqueeze(1) * beta).unsqueeze(-1) / gram_abs  # [B, H, C, 1]
        err_write = v_mem - decay * v_hat
        delta_m = torch.matmul((eta_write * err_write).transpose(-2, -1), k_mem)
        m_next = decay * m_prev + delta_m

        # Associative Synaptic Readout from freshly updated M^(t)
        q_mem = self.mem_q_proj(self.mem_q_norm(columns)).view(b, c, h_cnt, d_m).transpose(1, 2)
        q_mem = F.normalize(q_mem.float(), dim=-1, eps=1e-5)
        s_col = torch.matmul(q_mem, m_next.transpose(-2, -1)).transpose(1, 2).contiguous().view(b, c, s_dim)
        sync_vec = (cw.unsqueeze(-1) * s_col).sum(dim=1)  # [B, S]

        # Wide Dual-Stream Percept [B, v5_dim + col_dim + sync_dim]:
        #   1) Attention-Anchored 2D Cortical Sheet (0.5*GAP + 0.5*coarse_salience-weighted V5 -> filters clutter
        #      AND evolves cleanly across ticks t=1..T with direct classification gradient into coarse_salience!)
        #   2) Foreground-Averaged 16 Cortical Columns
        #   3) Foreground-Gershgorin Delta-Hebb Associative Recall
        v5_flat = v5_active.flatten(2).transpose(1, 2)  # [B, N_c, v5_dim]
        v5_gap = v5_flat.float().mean(dim=1)  # [B, v5_dim]
        v5_att = torch.bmm(coarse_salience.unsqueeze(1).float(), v5_flat.float()).squeeze(1)  # [B, v5_dim]
        v5_vec = (0.5 * v5_gap + 0.5 * v5_att).to(dtype=dtype)
        v5_part = self.v5_pool_norm(v5_vec)
        z_part = self.pop_norm(pop_z)
        if disable_sync:
            s_part = torch.zeros((b, s_dim), device=device, dtype=z_part.dtype)
        else:
            s_part = self.sync_mix.to(dtype=z_part.dtype) * self.sync_norm(sync_vec.to(dtype=z_part.dtype))
        percept = torch.cat([v5_part, z_part, s_part], dim=-1)

        next_state = {
            "columns": columns,
            "gaze": gaze,
            "history": history,
            "visited": visited,
            "m_mem": m_next,
            "sync_vec": sync_vec,
        }
        return {
            "state": next_state,
            "percept": percept,  # [B, v5_dim + D + S]
            "sync_vec": sync_vec,  # [B, S]
            "m_mem": m_next,  # [B, H, d_m, d_m]
            "columns": columns,  # [B, C, D]
            "gaze": gaze,  # [B, C, 2]
            "efference_dg": efference_dg,  # [B, C, 2]
            "col_weights": cw,  # [B, C]
            "col_err": col_err_rel,  # [B, C]
            "coarse_salience": coarse_salience,  # [B, N_c]
            "surprise": surprise,  # [B]
            "state_delta": state_delta,  # [B] relative equilibrium residual
            "ts_cos_err": ts_cos_err,  # [B]
            "zoom_coords": zoom_coords,  # Optional [B, M, 2]
        }
