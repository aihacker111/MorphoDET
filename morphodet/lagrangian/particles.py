"""Unified Weight-Shared Lagrangian Particle Block (LagNet Core).

Every LagNet behavior emerges from ONE single weight-shared ``LagrangianBlock``
iterated over ticks t = 1..T on continuous moving particles P^(t) = {(x_i, h_i, m_i)}:

  Eq. 1 — Multi-Scale Continuous Sensing:
      s_i^(t) = I(x_i^(t))  (bilinear sampling of fine 28x28 & coarse 14x14 fields)
      h_tilde_i = h_i + g_i * LN(W_s s_i^(t))

  Eq. 2 — 2D Continuous RoPE Geometric N-Body Interaction (Flash SDPA):
      Mass-weighted attention with exact continuous translation-equivariant
      2D Rotary Position Embeddings <RoPE(q_i, x_i), RoPE(k_j, x_j)> and
      continuous Sinusoidal Time FiLM (generalizes cleanly to T = 1..32).

  Eq. 3 — Physical-Semantic Lagrangian Advection, Flow Consistency & Adaptive Mitosis:
      v_i = vel_head(h_i, s_i) + alpha_img * grad_x U(x_i) + alpha_rep * F_repel(x_i)
      x_i^(t+1) = clamp(x_i^(t) + dt * tanh(v_i), -0.96, 0.96)
      e_i = 1 - cos(flow_pred(h_i, dx_i), sg(I(x_i^(t+1))))
      m_i^(t+1) = mass_update(h_i, e_i, ||dx_i||)
      Adaptive Mitosis splits highest-(m_i * surprise_i) particles along boundary tangents!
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
        coords: ``[B, N, 2]`` continuous 2D particle coordinates in ``[-1, 1]^2``.
        inv_freq: ``[D_h // 4]`` frequency spectrum from ``build_2d_rope_freqs``.

    Satisfies exact continuous translation equivariance:
        ``<RoPE(q_i, x_i), RoPE(k_j, x_j)> = <q_i, R(x_j - x_i) k_j>``.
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


class SinusoidalTimeFiLM(nn.Module):
    """Continuous Fourier tick modulation (scales smoothly to arbitrary T = 1..32!)."""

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
        t = torch.tensor(float(tick_idx), device=device, dtype=torch.float32)
        ang = t * self.freqs.to(device=device)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        raw = 0.5 * torch.tanh(self.mlp(emb.to(dtype=self.mlp[0].weight.dtype)).float())
        scale = raw[: self.dim].view(1, 1, self.dim).to(dtype=dtype)
        shift = raw[self.dim :].view(1, 1, self.dim).to(dtype=dtype)
        return scale, shift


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


class _GeometricNBodyLayer(nn.Module):
    """Single Mass-Weighted 2D-RoPE Flash SDPA + GELU FFN layer over continuous particles."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 2.25,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.drop_path1 = _DropPath(drop_path)

        hidden = int(round(dim * mlp_ratio))
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)
        self.drop_path2 = _DropPath(drop_path)

        # LayerScale for smooth deep recurrent training
        self.gamma1 = nn.Parameter(torch.full((dim,), 0.85))
        self.gamma2 = nn.Parameter(torch.full((dim,), 0.85))

    def forward(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        masses: torch.Tensor,
        rope_freqs: torch.Tensor,
    ) -> torch.Tensor:
        b, n, d = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each [B, H, N, D_h]

        q = apply_2d_rope(q, coords, rope_freqs)
        k = apply_2d_rope(k, coords, rope_freqs)

        # Mass attention bias: low-mass background particles naturally vanish from interaction!
        log_m = torch.log(masses.float().clamp(min=0.05, max=1.0)).to(dtype=q.dtype)
        attn_bias = log_m.view(b, 1, 1, n).expand(b, 1, n, n)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n, d)
        h = h + self.drop_path1(self.gamma1.to(dtype=h.dtype) * self.proj(attn_out))

        ffn_out = self.fc2(F.gelu(self.fc1(self.norm2(h))))
        h = h + self.drop_path2(self.gamma2.to(dtype=h.dtype) * ffn_out)
        return h


class LagrangianBlock(nn.Module):
    """THE single unified weight-shared Lagrangian Vision Block.

    Encapsulates all three equations of LagNet:
      1. Multi-Scale Continuous Sensing & Gated Fusion
      2. 2D Continuous RoPE Geometric N-Body Interaction (with Time FiLM & Lyapunov damping)
      3. Physical-Semantic Advection + Short-Range Repulsion + Flow Consistency + Mass + Mitosis
    """

    def __init__(self, config: LagNetConfig) -> None:
        super().__init__()
        self.config = config
        d = config.particle_dim
        s_in = config.field_dim * 2  # fine (28x28) + coarse (14x14)
        head_dim = d // config.num_heads

        # Exact uniform initial G_0 x G_0 lattice in [-1, 1]^2 (Eulerian floor guarantee!)
        g = config.init_grid
        lin = torch.linspace(-1.0 + 1.0 / g, 1.0 - 1.0 / g, g, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer(
            "init_lattice",
            torch.stack([gx, gy], dim=-1).view(1, g * g, 2),
            persistent=False,
        )
        self.register_buffer("rope_freqs", build_2d_rope_freqs(head_dim), persistent=False)

        # Eq. 1: Multi-Scale Sensing Projection & Gated Residual Fusion (NO silent dilution!)
        self.sense_proj = nn.Linear(s_in, d, bias=True)
        self.sense_norm = nn.LayerNorm(d)
        self.sense_gate = nn.Linear(d * 2, d, bias=True)
        nn.init.xavier_uniform_(self.sense_proj.weight, gain=1.0)
        nn.init.zeros_(self.sense_proj.bias)
        nn.init.zeros_(self.sense_gate.bias)

        # Eq. 2: Continuous Sinusoidal Time FiLM + Depth-stacked 2D-RoPE N-Body Layers
        self.time_film = SinusoidalTimeFiLM(d)
        self.layers = nn.ModuleList(
            [
                _GeometricNBodyLayer(
                    dim=d,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    drop_path=config.drop_path * float(i + 1) / float(max(1, config.block_depth)),
                )
                for i in range(config.block_depth)
            ]
        )
        self.post_norm = nn.LayerNorm(d)

        # Eq. 3a: Physical-Semantic Velocity Field (Semantic + Image Boundary Force + Repulsion)
        vel_mid = max(64, d // 4)
        self.vel_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, vel_mid),
            nn.SiLU(inplace=True),
            nn.Linear(vel_mid, 2),
        )
        nn.init.xavier_uniform_(self.vel_head[-1].weight, gain=0.25)
        nn.init.zeros_(self.vel_head[-1].bias)

        # Learnable positive physical force couplings (softplus-bounded)
        self.raw_alpha_img = nn.Parameter(torch.tensor(math.log(math.expm1(0.25))))
        self.raw_alpha_rep = nn.Parameter(torch.tensor(math.log(math.expm1(0.40))))
        self.raw_advect_dt = nn.Parameter(torch.tensor(math.log(math.expm1(config.advect_dt))))

        # Eq. 3b: Lagrangian Flow Consistency Predictor: (h_i, dx_i) -> predicted next sensed I(x + dx)
        flow_mid = max(128, d // 2)
        self.flow_pred = nn.Sequential(
            nn.Linear(d + 2, flow_mid),
            nn.SiLU(inplace=True),
            nn.Linear(flow_mid, s_in),
        )

        # Eq. 3c: Particle Mass Update Gate: (h_i, flow_err_i, speed_i) -> m_i in [0.1, 1.0]
        self.mass_head = nn.Sequential(
            nn.Linear(d + 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.mass_head[-1].bias, 1.2)  # Start high-mass so all lattice particles contribute early

        # Eq. 3d: Adaptive Mitosis sibling state differentiation vector
        self.child_embed = nn.Parameter(torch.randn(1, 1, d) * 0.04)

    def init_particles(
        self,
        fine_field: torch.Tensor,
        coarse_field: torch.Tensor,
        grad_potential: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Initialize N_0 = G_0^2 particles on exact uniform lattice and perform initial sensing.

        Returns:
            ``(coords [B, N_0, 2], states [B, N_0, D], masses [B, N_0],
               sensed [B, N_0, 2*C_f], grad_u [B, N_0, 2])``
        """
        b = fine_field.shape[0]
        coords = self.init_lattice.to(device=fine_field.device, dtype=torch.float32).expand(b, -1, -1).clone()
        sensed, grad_u = ImageFieldEncoder.sample_fields(fine_field, coarse_field, grad_potential, coords)
        states = self.sense_norm(self.sense_proj(sensed))
        masses = torch.ones((b, coords.shape[1]), device=fine_field.device, dtype=torch.float32)
        return coords, states, masses, sensed, grad_u

    def _compute_repulsion(self, coords: torch.Tensor, masses: torch.Tensor) -> torch.Tensor:
        """Smooth, bounded short-range Gaussian pairwise repulsion preventing particle collapse."""
        c = coords.float()  # [B, N, 2]
        n = c.shape[1]
        sigma = max(self.config.repulsion_sigma, 1e-3)
        diff = c.unsqueeze(2) - c.unsqueeze(1)  # [B, N, N, 2] = x_i - x_j
        dist2 = diff.pow(2).sum(dim=-1)  # [B, N, N]
        kernel = torch.exp(-dist2 / (2.0 * sigma * sigma))
        # Zero self-interaction on diagonal
        eye = torch.eye(n, device=c.device, dtype=torch.bool).unsqueeze(0)
        kernel = kernel.masked_fill(eye, 0.0)
        weights = kernel * masses.float().unsqueeze(1)  # [B, N, N]
        # Normalized push vector scaled by 1/sigma so peak magnitude is O(1)
        force = (weights.unsqueeze(-1) * diff).sum(dim=2) / (sigma * (weights.sum(dim=-1, keepdim=True) + 1.0))
        return force

    def _adaptive_mitosis(
        self,
        coords: torch.Tensor,
        states: torch.Tensor,
        masses: torch.Tensor,
        flow_err: torch.Tensor,
        grad_u: torch.Tensor,
        dx: torch.Tensor,
        k_split: int,
        mitosis_thresh: float = 0.0,
        max_particles: int = 160,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Adaptive Particle Mitosis: spawn child particles on high-mass, high-surprise structures.

        Supports BOTH:
          - Batched training mode (``mitosis_thresh <= 0``): deterministic Top-K split (``+k_split``)
            so tensors stay rectangular for full GPU Tensor-Core & ``torch.compile`` throughput.
          - Unbounded inference mode (``mitosis_thresh > 0``): splits ALL particles whose
            ``priority = mass * (0.5 + flow_err)`` exceeds ``mitosis_thresh`` (up to ``max_particles``),
            adapting particle count dynamically per image!
        """
        b, n, d = states.shape
        budget = max(0, int(max_particles) - n)
        if budget <= 0:
            return coords, states, masses

        # Priority combines foreground relevance (mass) & geometric surprise (flow_err)
        priority = masses.float() * (0.5 + flow_err.float())  # [B, N]

        if (not self.training) and mitosis_thresh > 0.0:
            # Unbounded per-image Mitosis: decide dynamic k from max exceeding count in batch
            exceed_counts = (priority > mitosis_thresh).sum(dim=1)
            k = min(int(exceed_counts.max().item()), budget, n)
            if k <= 0:
                return coords, states, masses
        else:
            k = min(int(k_split), budget, n)
            if k <= 0:
                return coords, states, masses

        top_scores, top_idx = torch.topk(priority, k=k, dim=1, largest=True, sorted=False)  # [B, K]
        idx_2 = top_idx.unsqueeze(-1).expand(-1, -1, 2)
        idx_d = top_idx.unsqueeze(-1).expand(-1, -1, d)

        p_coords = torch.gather(coords, dim=1, index=idx_2)  # [B, K, 2]
        p_states = torch.gather(states, dim=1, index=idx_d)  # [B, K, D]
        p_masses = torch.gather(masses, dim=1, index=top_idx)  # [B, K]
        p_grad = torch.gather(grad_u, dim=1, index=idx_2)  # [B, K, 2]
        p_dx = torch.gather(dx, dim=1, index=idx_2)  # [B, K, 2]

        # Offset children perpendicular to local boundary gradient (spreading ALONG object edges!)
        dir_raw = p_grad + 0.5 * p_dx
        tangent = torch.stack([-dir_raw[..., 1], dir_raw[..., 0]], dim=-1)
        t_norm = tangent.pow(2).sum(dim=-1, keepdim=True).sqrt()
        # Deterministic fallback direction if gradient is near zero
        fallback = torch.tensor([1.0, 0.0], device=coords.device, dtype=torch.float32).view(1, 1, 2)
        unit_tan = torch.where(t_norm > 1e-4, tangent / t_norm.clamp(min=1e-4), fallback)

        c_coords = (p_coords + self.config.split_offset * unit_tan).clamp(-0.96, 0.96)

        # Differentiable priority gate keeps gradients flowing into mass & flow surprise!
        split_gate = torch.sigmoid(top_scores - 0.5)  # [B, K] in (0, 1)
        c_states = p_states + self.child_embed.to(dtype=p_states.dtype)
        if (not self.training) and mitosis_thresh > 0.0:
            # For samples with fewer than k exceeding particles, assign minimal mass to padding slots
            active_mask = (top_scores > mitosis_thresh).float()
            c_masses = (0.75 * p_masses * split_gate * active_mask).clamp(min=0.05, max=1.0)
        else:
            c_masses = (0.75 * p_masses * (0.4 + 0.6 * split_gate)).clamp(min=0.1, max=1.0)

        new_coords = torch.cat([coords, c_coords], dim=1)
        new_states = torch.cat([states, c_states], dim=1)
        new_masses = torch.cat([masses, c_masses], dim=1)
        return new_coords, new_states, new_masses

    def forward(
        self,
        tick_idx: int,
        coords: torch.Tensor,
        states: torch.Tensor,
        masses: torch.Tensor,
        sensed: torch.Tensor,
        grad_u: torch.Tensor,
        fine_field: torch.Tensor,
        coarse_field: torch.Tensor,
        grad_potential: torch.Tensor,
        do_mitosis: bool = False,
        mitosis_thresh: float = 0.0,
        max_particles: Optional[int] = None,
        disable_advection: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Execute ONE unified Lagrangian tick: Sense -> 2D-RoPE N-Body -> Advect & Mitosis."""
        # --- Eq. 1: Multi-Scale Sensory Fusion (tick 0 states already came from sense_proj in init_particles!) ---
        if tick_idx > 0:
            s_emb = self.sense_norm(self.sense_proj(sensed))
            gate = torch.sigmoid(self.sense_gate(torch.cat([states, s_emb], dim=-1)))
            h = states + gate * s_emb
        else:
            s_emb = states
            h = states

        # --- Eq. 2: Continuous Time FiLM + 2D Continuous RoPE Geometric N-Body Interaction ---
        t_scale, t_shift = self.time_film(tick_idx, device=h.device, dtype=h.dtype)
        h_in = h * (1.0 + t_scale) + t_shift

        for layer in self.layers:
            h_in = layer(h_in, coords, masses, self.rope_freqs)

        # Lyapunov-contractive damped state update (guarantees finite bounded states at T=24+!)
        delta = h_in - states
        h_updated = self.post_norm(0.92 * states + 0.85 * (3.0 * torch.tanh(delta / 3.0)))

        # --- Eq. 3a: Physical-Semantic Lagrangian Advection ---
        vel_sem = self.vel_head(h_updated + 0.5 * s_emb).float()  # [B, N, 2]
        alpha_img = F.softplus(self.raw_alpha_img).float().clamp(max=1.5)
        alpha_rep = F.softplus(self.raw_alpha_rep).float().clamp(max=1.5)
        dt_adv = F.softplus(self.raw_advect_dt).float().clamp(min=0.05, max=0.50)

        repel_force = self._compute_repulsion(coords, masses)
        vel_total = vel_sem + alpha_img * grad_u.float() + alpha_rep * repel_force

        if disable_advection:
            dx = torch.zeros_like(coords)
            coords_moved = coords
        else:
            dx = dt_adv * torch.tanh(vel_total)
            coords_moved = (coords.float() + dx).clamp(-0.96, 0.96)

        # --- Eq. 3b: Sense at new advected positions & compute Lagrangian Flow Consistency ---
        sensed_next, grad_u_next = ImageFieldEncoder.sample_fields(
            fine_field, coarse_field, grad_potential, coords_moved
        )
        pred_s = self.flow_pred(torch.cat([h_updated, dx.to(dtype=h_updated.dtype)], dim=-1))
        cos_sim = F.cosine_similarity(pred_s.float(), sensed_next.detach().float(), dim=-1, eps=1e-5)
        flow_err = (1.0 - cos_sim).clamp(min=0.0, max=2.0)  # [B, N]

        # --- Eq. 3c: Particle Mass Update ---
        if disable_advection:
            speed = torch.zeros((coords.shape[0], coords.shape[1]), device=coords.device, dtype=torch.float32)
        else:
            speed = dx.pow(2).sum(dim=-1).add(1e-10).sqrt()  # [B, N]
        mass_in = torch.cat(
            [
                h_updated,
                flow_err.unsqueeze(-1).to(dtype=h_updated.dtype),
                speed.unsqueeze(-1).to(dtype=h_updated.dtype),
            ],
            dim=-1,
        )
        m_raw = 0.1 + 0.9 * torch.sigmoid(self.mass_head(mass_in).squeeze(-1).float())
        masses_moved = (0.35 * masses.float() + 0.65 * m_raw).clamp(min=0.1, max=1.0)

        # Mass-weighted mean speed (natural mechanical equilibrium halting signal!)
        m_sum = masses_moved.sum(dim=-1).clamp(min=1e-5)
        mean_speed = (masses_moved * speed).sum(dim=-1) / m_sum  # [B]

        # --- Eq. 3d: Adaptive Mitosis (between ticks) ---
        if do_mitosis and (self.config.mitosis_add > 0 or mitosis_thresh > 0.0):
            cap = self.config.max_particles if max_particles is None else max_particles
            coords_next, states_next, masses_next = self._adaptive_mitosis(
                coords=coords_moved,
                states=h_updated,
                masses=masses_moved,
                flow_err=flow_err,
                grad_u=grad_u_next,
                dx=dx,
                k_split=self.config.mitosis_add,
                mitosis_thresh=mitosis_thresh,
                max_particles=cap,
            )
            # Re-sense ONLY for newly spawned children if particle count grew
            n_old = coords_moved.shape[1]
            if coords_next.shape[1] > n_old:
                s_child, g_child = ImageFieldEncoder.sample_fields(
                    fine_field, coarse_field, grad_potential, coords_next[:, n_old:, :]
                )
                sensed_out = torch.cat([sensed_next, s_child], dim=1)
                grad_u_out = torch.cat([grad_u_next, g_child], dim=1)
            else:
                sensed_out = sensed_next
                grad_u_out = grad_u_next
        else:
            coords_next = coords_moved
            states_next = h_updated
            masses_next = masses_moved
            sensed_out = sensed_next
            grad_u_out = grad_u_next

        # State change norm (for diagnostics & equilibrium residual in detection)
        delta_norm = delta.float().pow(2).mean(dim=(-2, -1)).add(1e-8).sqrt()  # [B]

        return {
            "coords": coords_moved,  # [B, N_t, 2] post-advection coords of current tick
            "states": h_updated,  # [B, N_t, D] post-interaction states of current tick
            "masses": masses_moved,  # [B, N_t]
            "coords_next": coords_next,  # [B, N_{t+1}, 2] post-Mitosis coords for next tick
            "states_next": states_next,  # [B, N_{t+1}, D]
            "masses_next": masses_next,  # [B, N_{t+1}]
            "sensed_next": sensed_out,  # [B, N_{t+1}, 2*C_f]
            "grad_u_next": grad_u_out,  # [B, N_{t+1}, 2]
            "flow_err": flow_err.mean(dim=-1),  # [B]
            "flow_err_particles": flow_err,  # [B, N_t]
            "mean_speed": mean_speed,  # [B]
            "delta_norm": delta_norm,  # [B]
        }
