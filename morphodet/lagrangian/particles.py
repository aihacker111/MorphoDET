"""Unified Weight-Shared Living Bayesian Core (LagNet v6.5 — Living Active Bayesian Vision).

All perception, active vision, curiosity, bidirectional feedback, and living memory
emerge from ONE unified Bayesian inference block iterated T times on state:

    S^(t) = ( belief y^(t),  probes {(x_k^(t), z_k^(t))}_{k=1}^K,  living_memory M^(t) )

Each tick executes 3 tightly coupled steps:
  1. Perceive & Recall Together (Contrastive 2D-RoPE Bayesian Cross-Attention):
     - Queries = [y^(t-1), z_1..z_K] attend simultaneously over [World_coarse (49) ||
       Top-Down Zoomed_fine (32) || Living_Memory M^(t-1) (16)]!
     - Contrastive likelihood ratio (A+ - lambda * A-) cancels background clutter.
     - Anchored Value Residual (V_eff = (1-lambda_v)*V + lambda_v*V_raw) keeps raw world
       truth uncorrupted across arbitrary test-time ticks T=1..16!
     - Continuous probe coordinates emerge with 0 extra params: x_k = E_{A+}[p].
     - Top-Down Feature Precision Gain modulates zoomed fine tokens from y^(t-1).
  2. Think & Reconcile (2D-RoPE Self-Attention + SwiGLU over ONLY K+1=17 tokens!):
     - Reconciles relative 2D geometry (x_j - x_i) among probes & updates belief y^(t).
  3. Consolidate Memory & Trigger Epistemic Curiosity:
     - Surprise delta_t = ||y^(t) - y^(t-1)|| / sqrt(D) gates BOTH:
         (a) Contractive online memory write M^(t-1) -> M^(t) (persists across frames!)
         (b) Inhibition of Return (IOR) curiosity pushing eyes to unexplored regions!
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

    Args:
        x: ``[B, H, N, D_h]`` query or key tensor.
        coords: ``[B, N, 2]`` continuous 2D coordinates in ``[-1, 1]^2``.
        inv_freq: ``[D_h // 4]`` frequency spectrum.

    Satisfies exact continuous translation equivariance:
        ``<RoPE(q_i, p_i), RoPE(k_j, p_j)> = <q_i, R(p_j - p_i) k_j>``.
    """
    orig_dtype = x.dtype
    freqs = inv_freq.to(device=x.device, dtype=torch.float32)
    c = coords.float()
    ang_x = c[..., 0:1] * freqs
    ang_y = c[..., 1:2] * freqs
    angles = torch.cat([ang_x, ang_y], dim=-1)  # [B, N, D_h // 2]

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
    """Multiplicative Star/SwiGLU FFN for high polynomial expressivity at low param count."""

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
    """Bounded Asymptotic Time FiLM: tau(t) = 1 - exp(-0.6*t) in [0, 1).

    Never goes out-of-distribution at arbitrary test-time compute T = 1..32!
    """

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


class _ContrastiveBayesianCrossAttn(nn.Module):
    """Unified World+Memory Contrastive Cross-Attention with Anchored Value Residual & 2D-RoPE.

    Computes Foreground-minus-Background likelihood-ratio attention:
        Out = RMSNorm( (softmax(Q1 K1^T / sqrt(d/2)) - lambda * softmax(Q2 K2^T / sqrt(d/2))) V_eff )
    where V_eff = (1 - lambda_v) * V_proj + lambda_v * V_raw anchors every tick to raw
    sensory evidence I and raw memory M without over-smoothing!
    """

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

        # QK-RMSNorm per contrastive half-head for high-LR stability
        self.q1_norm = _RMSNorm1d(self.half_dim)
        self.q2_norm = _RMSNorm1d(self.half_dim)
        self.k1_norm = _RMSNorm1d(self.half_dim)
        self.k2_norm = _RMSNorm1d(self.half_dim)

        # Per-head learnable differential cancellation factor lambda in (0, 0.9)
        self.raw_lambda_diff = nn.Parameter(torch.full((1, num_heads, 1, 1), -0.6))
        # Per-head learnable anchored Value Residual weight lambda_v in (0, 1)
        self.raw_lambda_val = nn.Parameter(torch.full((1, num_heads, 1, 1), -0.85))
        # Per-head output RMSNorm (standard Differential Attention stabilization)
        self.head_out_norm = _RMSNorm1d(self.head_dim)

        self.register_buffer("half_rope_freqs", build_2d_rope_freqs(self.half_dim), persistent=False)

    def forward(
        self,
        queries: torch.Tensor,
        query_coords: torch.Tensor,
        kv_raw: torch.Tensor,
        kv_coords: torch.Tensor,
        num_visual_kv: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cross-attend queries [B, Q, D] over unified [World || Memory] kv_raw [B, S, D].

        Returns:
            ``(out [B, Q, D], pos_attn [B, H, Q, S])`` where ``pos_attn`` is the
            positive foreground evidence distribution A+ (used for exact probe centroids,
            top-down zoom density, and Darwinian fitness!).
        """
        b, q_len, d = queries.shape
        s_len = kv_raw.shape[1]

        q_in = self.q_norm_in(queries)
        kv_in = self.kv_norm_in(kv_raw)

        q = self.q_proj(q_in).view(b, q_len, self.num_heads, 2, self.half_dim).permute(3, 0, 2, 1, 4)
        k = self.k_proj(kv_in).view(b, s_len, self.num_heads, 2, self.half_dim).permute(3, 0, 2, 1, 4)
        q1, q2 = self.q1_norm(q[0]), self.q2_norm(q[1])
        k1, k2 = self.k1_norm(k[0]), self.k2_norm(k[1])

        # Exact 2D Continuous RoPE on queries and visual keys (memory slots have coords=(0,0) -> identity!)
        q1 = apply_2d_rope(q1, query_coords, self.half_rope_freqs)
        q2 = apply_2d_rope(q2, query_coords, self.half_rope_freqs)
        k1 = apply_2d_rope(k1, kv_coords, self.half_rope_freqs)
        k2 = apply_2d_rope(k2, kv_coords, self.half_rope_freqs)

        # Anchored Value Residual: mix learned V_proj with raw uncorrupted V_raw!
        v_p = self.v_proj(kv_in).view(b, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_r = kv_raw.view(b, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        lam_v = torch.sigmoid(self.raw_lambda_val).to(dtype=v_p.dtype)
        v_eff = (1.0 - lam_v) * v_p + lam_v * v_r

        # Explicit attention scores (Q=17, S=65..97 -> tiny [B, 4, 17, 97] tensor!)
        scale = 1.0 / math.sqrt(float(self.half_dim))
        logits_pos = torch.matmul(q1.float(), k1.float().transpose(-2, -1)) * scale
        logits_neg = torch.matmul(q2.float(), k2.float().transpose(-2, -1)) * scale

        a_pos = F.softmax(logits_pos, dim=-1)  # [B, H, Q, S]
        a_neg = F.softmax(logits_neg, dim=-1)  # [B, H, Q, S]

        # Contrastive background cancellation: subtract null-hypothesis map A-
        lam_diff = 0.85 * torch.sigmoid(self.raw_lambda_diff).float()
        a_net = (a_pos - lam_diff * a_neg).to(dtype=v_eff.dtype)

        ctx = torch.matmul(a_net, v_eff)  # [B, H, Q, D_h]
        ctx = self.head_out_norm(ctx) * (1.0 - lam_diff.to(dtype=ctx.dtype))
        ctx = ctx.transpose(1, 2).contiguous().view(b, q_len, d)
        out = self.o_proj(ctx)
        return out, a_pos


class _BeliefSelfAttnLayer(nn.Module):
    """2D-RoPE QK-Norm Self-Attention + SwiGLU FFN over ONLY K+1 tokens [Belief, Probes]."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        drop_path: float = 0.0,
    ) -> None:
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
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = apply_2d_rope(self.q_norm(q), coords, self.rope_freqs)
        k = apply_2d_rope(self.k_norm(k), coords, self.rope_freqs)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.drop_path1(self.gamma1.to(dtype=x.dtype) * self.proj(attn_out))
        x = x + self.drop_path2(self.gamma2.to(dtype=x.dtype) * self.ffn(self.norm2(x)))
        return x


class LagrangianBlock(nn.Module):
    """THE single unified weight-shared Living Active Bayesian Vision Block.

    Unifies:
      - Learned Innate Instincts: K initial probes + E innate memory prototypes M_innate
      - Top-Down Spatial Active Foveal Zoom (guided by evidence density - curiosity * visited)
      - Top-Down Feature Precision Gain (belief y^(t-1) modulates zoomed fine tokens)
      - Contrastive 2D-RoPE Bayesian Cross-Attention over [World || Zoom || Living Memory]
      - Exact Continuous Probe Centroids x_k = E_{A+}[p] (zero extra advection params!)
      - 2D-RoPE Belief-Probe Reconciliation Self-Attention + SwiGLU (only K+1=17 tokens!)
      - Surprise-Gated Contractive Living Memory Consolidation M^(t-1) -> M^(t)
    """

    def __init__(self, config: LagNetConfig) -> None:
        super().__init__()
        self.config = config
        d = config.embed_dim
        k = config.num_probes
        e = config.num_memory

        # Innate genetic priors: 1 global belief seed + K visual probes + E living memory prototypes
        self.init_belief = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.init_probes = nn.Parameter(torch.randn(1, k, d) * 0.04)
        self.innate_memory = nn.Parameter(torch.randn(1, e, d) * 0.04)

        # Initial uniform spatial anchor grid for K probes (e.g. 4x4 for K=16)
        g_p = max(2, int(round(math.sqrt(k))))
        lin = torch.linspace(-0.75, 0.75, g_p, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        base_pts = torch.stack([gx, gy], dim=-1).view(-1, 2)
        if base_pts.shape[0] < k:
            extra = torch.zeros((k - base_pts.shape[0], 2), dtype=torch.float32)
            base_pts = torch.cat([base_pts, extra], dim=0)
        self.register_buffer("init_probe_coords", base_pts[:k].unsqueeze(0), persistent=False)

        # Continuous bounded time modulation (smoothly extrapolates to T=1..32!)
        self.time_film = SinusoidalTimeFiLM(d)

        # Top-Down Feature Precision Gain: belief y^(t-1) amplifies diagnostic fine channels!
        self.td_precision_gain = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d, bias=True),
        )
        nn.init.normal_(self.td_precision_gain[-1].weight, std=0.02)
        nn.init.zeros_(self.td_precision_gain[-1].bias)

        # Step 1: Unified World+Memory Contrastive Bayesian Cross-Attention + SwiGLU
        self.cross_attn = _ContrastiveBayesianCrossAttn(d, config.num_heads)
        self.cross_drop = _DropPath(config.drop_path * 0.5)
        self.cross_norm = nn.LayerNorm(d)
        self.cross_ffn = _SwiGLU(d, config.ffn_dim)
        self.cross_ffn_drop = _DropPath(config.drop_path * 0.5)

        # Step 2: Belief <-> Probes Joint 2D-RoPE Reconciliation Self-Attention + SwiGLU
        self.self_layer = _BeliefSelfAttnLayer(
            dim=d,
            num_heads=config.num_heads,
            ffn_dim=config.ffn_dim,
            drop_path=config.drop_path,
        )
        self.post_norm = nn.LayerNorm(d)

        # Step 3: Surprise-Gated Contractive Living Memory Writer + Epistemic Curiosity Scalar
        self.mem_write_proj = nn.Linear(d, d, bias=True)
        self.mem_norm = nn.LayerNorm(d)
        self.raw_mem_eta = nn.Parameter(torch.tensor(-0.4))  # sigmoid(-0.4) ~ 0.40 plasticity
        self.raw_curiosity = nn.Parameter(torch.tensor(math.log(math.expm1(0.35))))

    def init_state(
        self,
        coarse_tokens: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Initialize organism state (belief, probes, probe_coords, living_memory)."""
        b = coarse_tokens.shape[0]
        device = coarse_tokens.device
        dtype = coarse_tokens.dtype

        # Seed initial belief with global peripheral gist + innate belief seed
        gist = coarse_tokens.float().mean(dim=1, keepdim=True).to(dtype=dtype)
        belief = self.init_belief.to(dtype=dtype).expand(b, -1, -1) + gist
        probes = self.init_probes.to(dtype=dtype).expand(b, -1, -1).clone()
        probe_coords = self.init_probe_coords.to(device=device, dtype=torch.float32).expand(b, -1, -1).clone()

        if memory is not None:
            mem = memory.to(device=device, dtype=dtype)
            if mem.shape[0] == 1 and b > 1:
                mem = mem.expand(b, -1, -1).clone()
        else:
            mem = self.innate_memory.to(dtype=dtype).expand(b, -1, -1).clone()
        return belief, probes, probe_coords, mem

    def forward(
        self,
        tick_idx: int,
        belief_prev: torch.Tensor,
        probes_prev: torch.Tensor,
        probe_coords_prev: torch.Tensor,
        memory_prev: torch.Tensor,
        visited_prev: torch.Tensor,
        coarse_salience_prev: Optional[torch.Tensor],
        surprise_prev: torch.Tensor,
        field_out: Dict[str, torch.Tensor],
        field_encoder: ImageFieldEncoder,
        disable_zoom: bool = False,
        disable_memory: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Execute ONE unified Living Bayesian tick: Zoom -> Perceive+Recall -> Think -> Consolidate."""
        b = belief_prev.shape[0]
        k = probes_prev.shape[1]
        e = memory_prev.shape[1]
        device = belief_prev.device
        dtype = belief_prev.dtype

        coarse_tokens = field_out["coarse_tokens"]  # [B, N_c, D]
        coarse_coords = field_out["coarse_coords"].expand(b, -1, -1)  # [B, N_c, 2]
        n_coarse = coarse_tokens.shape[1]
        hc, wc = field_out["coarse_hw"]
        hf, wf = field_out["fine_hw"]

        # --- Top-Down Active Foveal Zoom + Feature Precision Gain (ticks t >= 1) ---
        visited = visited_prev
        zoom_coords: Optional[torch.Tensor] = None
        if (tick_idx > 0) and (not disable_zoom) and (coarse_salience_prev is not None):
            # Upsample coarse evidence density rho^(t-1) from 7x7 -> 14x14
            rho_2d = coarse_salience_prev.float().view(b, 1, hc, wc)
            rho_fine = F.interpolate(rho_2d, size=(hf, wf), mode="bilinear", align_corners=False).view(b, hf * wf)
            # Normalize rho_fine to unit mean for scale-invariant IOR curiosity balance
            rho_fine = rho_fine / (rho_fine.mean(dim=-1, keepdim=True).clamp(min=1e-5))

            # Epistemic Curiosity / IOR: high surprise pushes eyes to unexplored regions!
            beta_cur = F.softplus(self.raw_curiosity).float().clamp(max=2.0)
            curiosity_weight = (beta_cur * (0.35 + surprise_prev.float())).unsqueeze(-1)  # [B, 1]
            zoom_scores = rho_fine - curiosity_weight * visited_prev.float()

            zoom_tokens, zoom_coords, top_idx = field_encoder.gather_foveal_zoom(
                v2_normed=field_out["v2_normed"],
                v4_normed=field_out["v4_normed"],
                fine_coords=field_out["fine_coords"],
                zoom_scores=zoom_scores,
                topk=self.config.zoom_topk,
            )

            # Top-Down Feature Precision Gain from current belief y^(t-1)!
            td_gain = 1.0 + 0.5 * torch.tanh(self.td_precision_gain(belief_prev).float()).to(dtype=dtype)
            zoom_tokens = zoom_tokens * td_gain  # [B, M, D]

            # Update IOR visitation map cleanly (no in-place autograd issue)
            visit_add = torch.zeros_like(visited_prev)
            visit_add.scatter_(1, top_idx, 1.0)
            visited = 0.60 * visited_prev + visit_add

            visual_tokens = torch.cat([coarse_tokens, zoom_tokens], dim=1)
            visual_coords = torch.cat([coarse_coords, zoom_coords], dim=1)
        else:
            visual_tokens = coarse_tokens
            visual_coords = coarse_coords

        n_visual = visual_tokens.shape[1]

        # --- Unified [External World || Internal Living Memory] Key/Value Bank ---
        mem_coords = torch.zeros((b, e, 2), device=device, dtype=torch.float32)
        if disable_memory:
            kv_tokens = visual_tokens
            kv_coords = visual_coords
        else:
            kv_tokens = torch.cat([visual_tokens, memory_prev], dim=1)
            kv_coords = torch.cat([visual_coords, mem_coords], dim=1)

        # Build K+1 reasoning queries [Belief, Probes] with bounded asymptotic Time FiLM
        belief_coord = probe_coords_prev.mean(dim=1, keepdim=True)  # [B, 1, 2]
        query_coords = torch.cat([belief_coord, probe_coords_prev], dim=1)  # [B, 1+K, 2]
        tokens_prev = torch.cat([belief_prev, probes_prev], dim=1)  # [B, 1+K, D]

        t_scale, t_shift = self.time_film(tick_idx, device=device, dtype=dtype)
        q_mod = tokens_prev * (1.0 + t_scale) + t_shift

        # --- Step 1: Contrastive Bayesian Cross-Attention (Perceive World + Recall Memory!) ---
        ev_out, a_pos = self.cross_attn(
            queries=q_mod,
            query_coords=query_coords,
            kv_raw=kv_tokens,
            kv_coords=kv_coords,
            num_visual_kv=n_visual,
        )
        tokens_mid = tokens_prev + self.cross_drop(ev_out)
        tokens_mid = tokens_mid + self.cross_ffn_drop(self.cross_ffn(self.cross_norm(tokens_mid)))

        # Extract exact Continuous Lagrangian Probe Coordinates x_k = E_{A+}[p] (0 extra params!)
        a_pos_mean = a_pos.mean(dim=1)  # [B, 1+K, S]
        probe_vis_attn = a_pos_mean[:, 1:, :n_visual]  # [B, K, N_vis]
        probe_vis_norm = probe_vis_attn / probe_vis_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        probe_coords = torch.bmm(probe_vis_norm, visual_coords.float()).clamp(-0.98, 0.98)  # [B, K, 2]

        # Spatial evidence density on 7x7 coarse grid for next tick's Top-Down Zoom
        coarse_salience = a_pos_mean[:, :, :n_coarse].mean(dim=1)  # [B, N_c]
        # Per-probe visual mass & per-memory recall fitness (used for COCO splat & Darwinian selection!)
        probe_fitness = probe_vis_attn.sum(dim=-1)  # [B, K]
        if not disable_memory:
            mem_fitness = a_pos_mean[:, :, n_visual:].mean(dim=1)  # [B, E]
        else:
            mem_fitness = torch.zeros((b, e), device=device, dtype=torch.float32)

        # --- Step 2: Belief <-> Probes Joint 2D-RoPE Self-Attention + SwiGLU (ONLY K+1=17 tokens!) ---
        new_belief_coord = probe_coords.mean(dim=1, keepdim=True)
        new_query_coords = torch.cat([new_belief_coord, probe_coords], dim=1)
        tokens_out = self.post_norm(self.self_layer(tokens_mid, new_query_coords))

        belief = tokens_out[:, :1, :]  # [B, 1, D]
        probes = tokens_out[:, 1:, :]  # [B, K, D]

        # Epistemic Surprise: normalized belief change ||y^(t) - y^(t-1)|| / sqrt(D)
        belief_delta = (belief.float() - belief_prev.float()).pow(2).mean(dim=(-2, -1)).add(1e-8).sqrt()  # [B]

        # --- Step 3: Surprise-Gated Contractive Living Memory Consolidation ---
        if disable_memory:
            memory_next = memory_prev
        else:
            # Summarize new experience from belief + foreground-weighted probes
            p_w = probe_fitness / probe_fitness.sum(dim=-1, keepdim=True).clamp(min=1e-5)
            probe_summary = torch.bmm(p_w.unsqueeze(1).to(dtype=dtype), probes)  # [B, 1, D]
            exp_vec = self.mem_write_proj(belief + probe_summary)  # [B, 1, D]

            # Competitive slot routing: write primarily to most relevant memory slots
            sim = torch.bmm(exp_vec.float(), memory_prev.float().transpose(1, 2)) / math.sqrt(float(self.config.embed_dim))
            write_w = F.softmax(sim, dim=-1).squeeze(1)  # [B, E]

            eta_base = torch.sigmoid(self.raw_mem_eta).float()
            eta_eff = (eta_base * (0.25 + belief_delta).clamp(0.25, 1.0)).unsqueeze(-1)  # [B, 1]
            gate = (eta_eff * write_w).unsqueeze(-1).clamp(0.0, 0.85).to(dtype=dtype)  # [B, E, 1]

            # Convex contractive update + LayerNorm -> strictly bounded for 10,000+ streaming frames!
            memory_next = self.mem_norm((1.0 - gate) * memory_prev + gate * exp_vec.expand(-1, e, -1))

        return {
            "belief": belief,  # [B, 1, D]
            "probes": probes,  # [B, K, D]
            "probe_coords": probe_coords,  # [B, K, 2]
            "memory": memory_next,  # [B, E, D]
            "visited": visited,  # [B, H_f*W_f]
            "coarse_salience": coarse_salience,  # [B, N_c]
            "surprise": belief_delta,  # [B]
            "probe_fitness": probe_fitness,  # [B, K]
            "mem_fitness": mem_fitness,  # [B, E]
            "zoom_coords": zoom_coords,  # Optional [B, M, 2]
        }
