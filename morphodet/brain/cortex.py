"""Core Living Brain Dynamics (v5 — NEM-Contours + Multi-Hypothesis 2D-RoPE Debate + PonderNet):
  1. apply_2d_rope                  — Exact 2D Continuous Rotary Position Embedding (Grid Cells)
  2. SinusoidalTimeFiLM             — Continuous tick modulation (zero collapse at T=8..32)
  3. KuramotoOscillatorSheet        — Mexican-Hat Generalized Kuramoto on S^{d-1} (cuDNN fast)
  4. TripartiteLivingMemory         — Zero-backprop contractive Three-Factor Fast-Weight memory M_t
  5. PyramidalCorticalColumn        — V4 (14x14) Basal x Apical Predictive Coding + Bayesian VFE
  6. AdaptiveElasticContourField    — Neural Elastic-Morpho Contours (NEM-Contours):
                                      * Continuous Fourier closed-curve decoder gamma_m(s)
                                      * Physical Force-Guided Contour PDE (F_ext + F_int + F_sem)
                                      * Circular Ring Conv1D + local curvature geometry kappa_j
                                      * Per-Vertex Predictive Falsification e_{m,j} & Vertex Vitality Gate
                                      * Curvature-Driven Adaptive Edge Subdivision (UNBOUNDED at inference!)
  7. MultiHypothesisDebateCortex    — M competing hypotheses + 2D-RoPE Contour Cross-Attention
                                      + Joint Flash SDPA Debate over [M Hypotheses + 49 IT Columns]
  8. PonderHaltingGate              — Differentiable adaptive halting policy (non-fixed T!)
  9. LivingCorticalCycle            — Unified System 2 thought tick (cuDNN zero-padded fast)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.brain.config import LivingCortexConfig
from morphodet.brain.retina import RMSNorm2d


def build_2d_rope_freqs(head_dim: int, base: float = 10000.0) -> torch.Tensor:
    """Create 2D continuous RoPE angular frequencies for coordinates in [-1, 1]^2."""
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

    Inner product satisfies ``<RoPE(q_i, p_i), RoPE(k_j, p_j)> = <q_i, R(p_j - p_i) k_j>``.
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


class _GRN2d(nn.Module):
    """Biological Global Response Normalization (FP32-safe inter-channel competition)."""

    def __init__(self, channels: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        gx = torch.sqrt(xf.pow(2).mean(dim=(-2, -1), keepdim=True) + self.eps)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        out = xf + self.gamma.float() * (xf * nx) + self.beta.float()
        return out.to(dtype=orig_dtype)


class SinusoidalTimeFiLM(nn.Module):
    """Continuous Fourier Theta-Gamma Time FiLM (generalizes smoothly to arbitrary T=1..32!)."""

    def __init__(self, v4_dim: int, it_dim: int, num_freqs: int = 16) -> None:
        super().__init__()
        self.v4_dim = v4_dim
        self.it_dim = it_dim
        freqs = torch.exp(torch.linspace(math.log(0.5), math.log(4.0 * math.pi), num_freqs))
        self.register_buffer("freqs", freqs, persistent=False)

        in_dim = num_freqs * 2
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2 * v4_dim + 2 * it_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        tick_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = torch.tensor(float(tick_idx), device=device, dtype=torch.float32)
        ang = t * self.freqs.to(device=device)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        raw = 0.5 * torch.tanh(self.mlp(emb.to(dtype=self.mlp[0].weight.dtype)).float())
        d4, di = self.v4_dim, self.it_dim
        v4_s = raw[:d4].view(1, d4, 1, 1).to(dtype=dtype)
        v4_b = raw[d4 : 2 * d4].view(1, d4, 1, 1).to(dtype=dtype)
        it_s = raw[2 * d4 : 2 * d4 + di].view(1, di, 1, 1).to(dtype=dtype)
        it_b = raw[2 * d4 + di :].view(1, di, 1, 1).to(dtype=dtype)
        return v4_s, v4_b, it_s, it_b


class KuramotoOscillatorSheet(nn.Module):
    """Mexican-Hat Generalized Kuramoto vector oscillators evolving on unit spheres S^{d_osc - 1}."""

    def __init__(
        self,
        cortical_dim: int,
        num_groups: int = 8,
        osc_dim: int = 4,
        step_size: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.osc_dim = osc_dim
        self.osc_channels = num_groups * osc_dim

        self.omega_raw = nn.Parameter(torch.randn(num_groups, osc_dim, osc_dim) * 0.15)
        self.local_couple = nn.Conv2d(
            self.osc_channels,
            self.osc_channels,
            kernel_size=5,
            padding=2,
            groups=self.osc_channels,
            bias=False,
        )
        self.cross_couple = nn.Conv2d(self.osc_channels, self.osc_channels, kernel_size=1, bias=False)
        self.semantic_drive = nn.Conv2d(cortical_dim, self.osc_channels, kernel_size=1, bias=False)
        self.init_from_cortex = nn.Conv2d(cortical_dim, self.osc_channels, kernel_size=1, bias=True)
        self.raw_step = nn.Parameter(torch.tensor(math.log(math.expm1(step_size))))

    def _normalize_spheres(self, phi: torch.Tensor) -> torch.Tensor:
        b, _, h, w = phi.shape
        x = phi.float().view(b, self.num_groups, self.osc_dim, h, w)
        return F.normalize(x, p=2, dim=2, eps=1e-5).view(b, self.osc_channels, h, w)

    def init_phase(self, u0: torch.Tensor) -> torch.Tensor:
        return self._normalize_spheres(self.init_from_cortex(u0))

    def forward(
        self,
        phi: torch.Tensor,
        u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = phi.shape
        phi_in = phi.to(dtype=u.dtype)

        c_lat = self.cross_couple(self.local_couple(phi_in))
        c_sem = self.semantic_drive(u)
        c_raw = (c_lat + c_sem).float()
        c_raw = c_raw - 0.5 * c_raw.mean(dim=(-2, -1), keepdim=True)
        c_tot = c_raw.view(b, self.num_groups, self.osc_dim, h, w)

        phi_f = phi.float().view(b, self.num_groups, self.osc_dim, h, w)
        omega = self.omega_raw.float() - self.omega_raw.float().transpose(-1, -2)
        rot = torch.einsum("gij,bgjhw->bgihw", omega, phi_f)

        dot = (c_tot * phi_f).sum(dim=2, keepdim=True)
        c_tan = c_tot - dot * phi_f

        dt = F.softplus(self.raw_step.float()).clamp(0.05, 0.65)
        phi_next = F.normalize(phi_f + dt * (rot + c_tan), p=2, dim=2, eps=1e-5)
        phi_flat = phi_next.view(b, self.osc_channels, h, w)

        nbr_mean = F.avg_pool2d(phi_flat, kernel_size=3, stride=1, padding=1)
        nbr_g = nbr_mean.view(b, self.num_groups, self.osc_dim, h, w)
        local_cos = (phi_next * F.normalize(nbr_g, p=2, dim=2, eps=1e-5)).sum(dim=2)
        sync_map = (0.5 * (local_cos.mean(dim=1, keepdim=True) + 1.0)).clamp(0.0, 1.0)

        mean_vec = phi_next.mean(dim=(-2, -1))
        order_param = mean_vec.norm(p=2, dim=-1).mean(dim=-1).clamp(0.0, 1.0)
        return phi_flat, sync_map, order_param


class TripartiteLivingMemory(nn.Module):
    """Tripartite Synapse (Neuron-Astrocyte) Fast-Weight Living Memory M_t (zero backprop at test time)."""

    def __init__(
        self,
        it_dim: int,
        evidence_dim: int,
        num_heads: int = 4,
        key_dim: int = 32,
        val_dim: int = 32,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.total_val_dim = num_heads * val_dim

        in_dim = it_dim + evidence_dim
        mid_dim = max(96, num_heads * key_dim)
        self.in_compress = nn.Sequential(
            nn.Linear(in_dim, mid_dim, bias=False),
            nn.LayerNorm(mid_dim),
            nn.SiLU(inplace=True),
        )
        self.q_proj = nn.Linear(it_dim, num_heads * key_dim, bias=False)
        self.k_proj = nn.Linear(mid_dim, num_heads * key_dim, bias=False)
        self.v_proj = nn.Linear(mid_dim, num_heads * val_dim, bias=False)

        self.gate_proj = nn.Linear(mid_dim, num_heads * 2)
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            self.gate_proj.bias[:num_heads].fill_(1.5)
            self.gate_proj.bias[num_heads:].fill_(-0.5)

        self.out_norm = nn.LayerNorm(self.total_val_dim)
        self.out_proj = nn.Linear(self.total_val_dim, it_dim)

    def init_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            (batch_size, self.num_heads, self.key_dim, self.val_dim),
            device=device,
            dtype=torch.float32,
        )

    def read(self, memory: torch.Tensor, concept: torch.Tensor) -> torch.Tensor:
        b = concept.shape[0]
        q = F.normalize(
            self.q_proj(concept).float().view(b, self.num_heads, self.key_dim),
            p=2,
            dim=-1,
            eps=1e-5,
        )
        recalled = torch.einsum("bhk,bhkv->bhv", q, memory.float())
        recalled_flat = recalled.reshape(b, self.total_val_dim).to(dtype=concept.dtype)
        return self.out_proj(self.out_norm(recalled_flat))

    def update(
        self,
        memory: torch.Tensor,
        concept: torch.Tensor,
        fovea_vec: torch.Tensor,
        dopamine: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = concept.shape[0]
        feat = self.in_compress(torch.cat([concept, fovea_vec], dim=-1))

        k = F.normalize(
            self.k_proj(feat).float().view(b, self.num_heads, self.key_dim),
            p=2,
            dim=-1,
            eps=1e-5,
        )
        v = torch.tanh(self.v_proj(feat).float().view(b, self.num_heads, self.val_dim))

        gates = self.gate_proj(feat).float()
        lam = 0.65 + 0.34 * torch.sigmoid(gates[:, : self.num_heads])
        eta = 0.02 + 0.43 * torch.sigmoid(gates[:, self.num_heads :])

        da = dopamine.float().clamp(0.05, 1.0).view(b, 1)
        lr_eff = (eta * da).view(b, self.num_heads, 1, 1)

        mem_f = memory.float()
        v_pred = torch.einsum("bhk,bhkv->bhv", k, mem_f)
        delta = v - v_pred
        mem_error = delta.pow(2).mean(dim=(-2, -1))

        outer = torch.einsum("bhk,bhv->bhkv", k, delta)
        mem_next = lam.view(b, self.num_heads, 1, 1) * mem_f + lr_eff * outer
        return mem_next, mem_error


class PyramidalCorticalColumn(nn.Module):
    """V4 (14x14) Two-Compartment Basal x Apical Predictive-Coding Cortical Sheet."""

    def __init__(
        self,
        cortical_dim: int,
        osc_channels: int,
        kernel_size: int = 7,
        mlp_ratio: float = 1.10,
    ) -> None:
        super().__init__()
        self.cortical_dim = cortical_dim
        self.pi_min = 0.15
        self.pi_max = 3.0

        self.pre_norm = RMSNorm2d(cortical_dim)

        ach_mid = max(24, cortical_dim // 6)
        self.ach_precision = nn.Sequential(
            nn.Conv2d(cortical_dim * 2, ach_mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(ach_mid, cortical_dim, kernel_size=1),
        )
        nn.init.zeros_(self.ach_precision[-1].weight)
        nn.init.constant_(self.ach_precision[-1].bias, -0.85)

        self.phi_proj = nn.Conv2d(osc_channels, cortical_dim, kernel_size=1, bias=False)
        self.basal_dw = nn.Conv2d(
            cortical_dim,
            cortical_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=cortical_dim,
            bias=False,
        )
        self.basal_norm = RMSNorm2d(cortical_dim)
        hidden = max(cortical_dim, int(round(cortical_dim * mlp_ratio)))
        self.basal_mlp = nn.Sequential(
            nn.Conv2d(cortical_dim, hidden, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            _GRN2d(hidden),
            nn.Conv2d(hidden, cortical_dim, kernel_size=1, bias=False),
        )
        nn.init.normal_(self.basal_mlp[-1].weight, std=0.02)

        self.apical_gate = nn.Sequential(
            nn.Conv2d(cortical_dim, ach_mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(ach_mid, cortical_dim, kernel_size=1),
            nn.Tanh(),
        )
        nn.init.zeros_(self.apical_gate[2].weight)
        nn.init.zeros_(self.apical_gate[2].bias)

        self.raw_leak = nn.Parameter(torch.full((1, cortical_dim, 1, 1), -0.9))

    def forward(
        self,
        u_prev: torch.Tensor,
        basal_sensory: torch.Tensor,
        u_hat: torch.Tensor,
        phi: torch.Tensor,
        time_scale: Optional[torch.Tensor] = None,
        time_shift: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_n = self.pre_norm(u_prev)
        if time_scale is not None and time_shift is not None:
            u_n = u_n * (1.0 + time_scale) + time_shift

        pi_f = self.pi_min + (self.pi_max - self.pi_min) * torch.sigmoid(
            self.ach_precision(torch.cat([basal_sensory, u_hat], dim=1)).float()
        )
        raw_err = basal_sensory.float() - u_hat.float()
        pred_error = (pi_f * raw_err).to(dtype=u_prev.dtype)

        err_sq = raw_err.pow(2)
        vfe_map = 0.5 * (pi_f * err_sq + torch.log(self.pi_max / pi_f))
        spatial_surprise = (pi_f * err_sq).mean(dim=1, keepdim=True)
        free_energy = vfe_map.mean(dim=(-3, -2, -1))

        basal_x = u_n + 0.45 * pred_error + 0.35 * basal_sensory + 0.25 * self.phi_proj(phi.to(dtype=u_prev.dtype))
        basal_lat = self.basal_mlp(self.basal_norm(basal_x + self.basal_dw(basal_x)))

        coincidence = 1.0 + 0.5 * self.apical_gate(u_hat)
        drive = coincidence * basal_lat

        bounded_drive = (3.0 * torch.tanh(drive.float() / 3.0)).to(dtype=u_prev.dtype)
        dt = (0.05 + 0.35 * torch.sigmoid(self.raw_leak)).to(dtype=u_prev.dtype)
        u_next = 0.90 * u_prev + dt * bounded_drive

        delta_norm = (u_next.float() - u_prev.float()).pow(2).mean(dim=(-3, -2, -1)).sqrt()
        return u_next, pred_error, spatial_surprise, free_energy, delta_norm


class AdaptiveElasticContourField(nn.Module):
    """Neural Elastic-Morpho Contours (NEM-Contours) — Strictly Beyond Deformable Conv/Attention:

    1. Continuous Fourier Closed-Curve Decoder gamma_m(s) (s in [0, 1)):
       Can evaluate & dynamically spawn an ARBITRARY number of vertices (no hardcoded vertex count!).
    2. Closed-Loop Physical Force-Guided Contour Evolution PDE:
       p_j^{(t)} = clamp(p_j^{(t-1)} + 0.22*tanh(a_ext*F_ext + a_int*F_int + a_sem*F_sem))
       where F_ext = grad(Kuramoto Boundary + V4 Surprise), F_int = Closed-Ring Curve Laplacian
       + anti-collapse pressure, and F_sem = Circular-Ring semantic force pulling vertices out of occlusion.
    3. Circular Ring Conv1D + Local Curvature Geometry (e_plus, e_minus, kappa_j):
       Adjacent vertices communicate directly around the closed contour to understand 2D shape!
    4. Per-Vertex Predictive Falsification e_{m,j} & Vertex Vitality Gate v_{m,j}:
       Automatically suppresses occluded/noisy vertices and learns variable active vertex counts.
    5. Curvature-Driven Adaptive Edge Subdivision (exact cyclic argsort ordering):
       - Batched GPU mode: spawns top-k highest-complexity edge midpoints per tick (8 -> 12 -> 16 -> ...)
       - Unbounded Inference mode: splits ALL edges exceeding complexity threshold (unbounded P!).
    """

    def __init__(
        self,
        it_dim: int,
        fine_dim: int,
        num_hypotheses: int = 4,
        init_verts: int = 8,
        add_verts_per_tick: int = 4,
        harmonics: int = 4,
    ) -> None:
        super().__init__()
        self.it_dim = it_dim
        self.fine_dim = fine_dim
        self.num_hypotheses = num_hypotheses
        self.init_verts = init_verts
        self.add_verts_per_tick = add_verts_per_tick
        self.harmonics = harmonics

        # 1. Continuous Fourier Closed-Curve Generator: H_m -> (center_offset(2), radius(1), harmonics(4*K_f))
        self.fourier_head = nn.Sequential(
            nn.Linear(it_dim, max(64, it_dim // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(64, it_dim // 4), 3 + 4 * harmonics),
        )
        nn.init.zeros_(self.fourier_head[-1].weight)
        nn.init.zeros_(self.fourier_head[-1].bias)

        # Quadrant-spread initial contour anchors
        angles = torch.linspace(0.0, 2.0 * math.pi, num_hypotheses + 1)[:-1] + (math.pi / 4.0)
        anchors = 0.28 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # [M, 2]
        self.register_buffer("anchors", anchors.unsqueeze(0), persistent=False)

        # 2. Decoupled Exclusive High-Res Feature & Local Ring Geometry Encoders -> Circular Ring Conv1D
        #    Keeping fine_proj separate from geom_proj prevents LayerNorm from hiding fine_map signals!
        self.fine_proj = nn.Sequential(
            nn.Linear(fine_dim, it_dim, bias=False),
            nn.LayerNorm(it_dim),
            nn.SiLU(inplace=True),
        )
        self.geom_proj = nn.Sequential(
            nn.Linear(7, max(32, it_dim // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(32, it_dim // 4), it_dim),
        )
        # Circular Ring Conv1D (depthwise k=3 + pointwise along closed polygon ring!)
        self.ring_dw = nn.Conv1d(it_dim, it_dim, kernel_size=3, padding=0, groups=it_dim, bias=False)
        self.ring_pw = nn.Conv1d(it_dim, it_dim, kernel_size=1, bias=False)
        self.ring_norm = nn.LayerNorm(it_dim)
        nn.init.xavier_uniform_(self.ring_pw.weight, gain=0.5)

        # 3. Per-Vertex Predictive Falsification: (H_m, rel_pos(2), curvature(1)) -> expected vertex feat
        self.vertex_falsify_pred = nn.Sequential(
            nn.Linear(it_dim + 3, max(96, it_dim // 2)),
            nn.SiLU(inplace=True),
            nn.Linear(max(96, it_dim // 2), it_dim),
        )

        # 4. Vertex Vitality Gate v_{m,j} in (0, 1) (learns dynamic active vertex count!)
        self.vitality_gate = nn.Sequential(
            nn.Linear(it_dim + 2, max(48, it_dim // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(48, it_dim // 4), 1),
        )
        nn.init.zeros_(self.vitality_gate[-1].weight)
        nn.init.constant_(self.vitality_gate[-1].bias, 1.0)  # start alive (~0.73) then prune redundant verts

        # 5. Closed-Loop Semantic Displacement Force F_sem (pulls occluded/high-error vertices to clean edges)
        self.sem_force_head = nn.Sequential(
            nn.Linear(it_dim * 2 + 2, max(64, it_dim // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(64, it_dim // 4), 2),
        )
        nn.init.zeros_(self.sem_force_head[-1].weight)
        nn.init.zeros_(self.sem_force_head[-1].bias)

        # Positive learnable physical force gains (initialized smoothly to prevent early jitter)
        self.raw_alpha_ext = nn.Parameter(torch.tensor(-1.5))  # softplus(-1.5) ~= 0.20
        self.raw_alpha_int = nn.Parameter(torch.tensor(-1.4))  # softplus(-1.4) ~= 0.22
        self.raw_alpha_sem = nn.Parameter(torch.tensor(-1.2))  # softplus(-1.2) ~= 0.26

    def init_contours(self, hyps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate continuous Fourier closed curves gamma_m(s) at P_0 initial cyclic parameters."""
        b, m, _ = hyps.shape
        device = hyps.device
        p0 = self.init_verts

        s = torch.linspace(0.0, 1.0 - 1.0 / p0, p0, device=device, dtype=torch.float32)  # [P0]
        s_grid = s.view(1, 1, p0).expand(b, m, p0).contiguous()  # [B, M, P0]

        params = self.fourier_head(hyps).float()  # [B, M, 3 + 4*K]
        c_off = 0.25 * torch.tanh(params[..., 0:2])  # [B, M, 2]
        center = self.anchors.to(device=device, dtype=torch.float32) + c_off  # [B, M, 2]
        radius = 0.22 + 0.22 * torch.sigmoid(params[..., 2:3])  # [B, M, 1] in [0.22, 0.44]

        # Base smooth circle ensures non-self-intersecting closed topology at initialization
        theta = 2.0 * math.pi * s_grid  # [B, M, P0]
        base_x = torch.cos(theta)
        base_y = torch.sin(theta)
        verts = center.unsqueeze(2) + radius.unsqueeze(2) * torch.stack([base_x, base_y], dim=-1)

        # Continuous Fourier harmonic deformations gamma_m(s)
        h_raw = 0.08 * torch.tanh(params[..., 3:]).view(b, m, self.harmonics, 4)  # ax, bx, ay, by
        for k_idx in range(self.harmonics):
            k = float(k_idx + 1)
            ck = torch.cos(k * theta)  # [B, M, P0]
            sk = torch.sin(k * theta)
            dx = h_raw[:, :, k_idx, 0:1] * ck + h_raw[:, :, k_idx, 1:2] * sk
            dy = h_raw[:, :, k_idx, 2:3] * ck + h_raw[:, :, k_idx, 3:4] * sk
            verts = verts + torch.stack([dx, dy], dim=-1) / k

        return verts.clamp(-0.92, 0.92), s_grid

    @staticmethod
    def compute_ring_geometry(
        verts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact closed-ring edge vectors, curvature kappa_j, and internal elastic force F_int."""
        v = verts.float()
        v_prev = torch.roll(v, shifts=1, dims=2)
        v_next = torch.roll(v, shifts=-1, dims=2)

        e_plus = v_next - v  # [B, M, P, 2]
        e_minus = v - v_prev  # [B, M, P, 2]
        lap = 0.5 * (v_prev + v_next) - v  # Discrete closed-ring curve Laplacian
        curv = (lap.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()  # [B, M, P, 1]

        # Anti-collapse outward radial pressure prevents polygon collapse to a single point
        ctr = v.mean(dim=2, keepdim=True)
        rad_vec = v - ctr
        rad = (rad_vec.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        f_press = F.relu(0.14 - rad) * (rad_vec / rad)

        f_int = lap + 1.5 * f_press
        return e_plus, e_minus, curv, f_int, ctr.squeeze(2)

    def _circular_ring_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact circular Conv1D along the closed polygon ring [B, M, P, C] -> [B, M, P, C]."""
        b, m, p, c = x.shape
        xt = x.view(b * m, p, c).transpose(1, 2).contiguous()  # [B*M, C, P]
        # Exact circular wrap padding (1 vertex on each end, 100% ONNX/compile/BF16-safe!)
        x_pad = torch.cat([xt[:, :, -1:], xt, xt[:, :, :1]], dim=-1)  # [B*M, C, P+2]
        out = self.ring_pw(F.silu(self.ring_dw(x_pad), inplace=True))
        out = out.transpose(1, 2).contiguous().view(b, m, p, c)
        return self.ring_norm(x + out)

    @staticmethod
    def subdivide_polygon(
        verts: torch.Tensor,
        s_params: torch.Tensor,
        edge_complexity: torch.Tensor,
        k_add: int = 4,
        subdivide_thresh: float = 0.0,
        max_verts: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Adaptive Curvature-Driven Edge Subdivision preserving exact closed-ring cyclic order!

        - When ``subdivide_thresh > 0.0`` and ``B == 1`` (unbounded adaptive inference):
          Splits EVERY edge whose complexity exceeds ``subdivide_thresh`` simultaneously
          (0 splits on smooth shapes -> keeps 8 verts; complex shapes spawn 12, 23, 45+ verts!).
        - Otherwise (batched GPU training):
          Spawns ``k_add`` new vertices at the highest-complexity edge midpoints per polygon,
          maintaining exact cyclic order via vectorized ``argsort(s_all)``.
        """
        b, m, p, _ = verts.shape
        if p >= max_verts:
            return verts, s_params

        v_next = torch.roll(verts, shifts=-1, dims=2)
        s_next = torch.roll(s_params, shifts=-1, dims=2)
        # Wrap final cyclic interval [s_{P-1}, 1.0)
        s_next_wrapped = torch.where(s_next <= s_params, s_next + 1.0, s_next)
        s_mid = torch.remainder(0.5 * (s_params + s_next_wrapped), 1.0)  # [B, M, P]
        v_mid = 0.5 * (verts + v_next)  # [B, M, P, 2]

        # Unbounded adaptive inference mode (variable vertex count per image!)
        if subdivide_thresh > 0.0 and b == 1:
            split_mask = edge_complexity > subdivide_thresh  # [1, M, P]
            # Equalize count across M contours cleanly by taking max triggered edges (or 0 if all smooth!)
            counts = split_mask.sum(dim=-1)  # [1, M]
            k_dyn = int(counts.max().item())
            if k_dyn <= 0:
                return verts, s_params
            k_sel = min(k_dyn, p, max_verts - p)
        else:
            k_sel = min(max(0, int(k_add)), p, max_verts - p)
            if k_sel <= 0:
                return verts, s_params

        top_idx = torch.topk(edge_complexity.float(), k=k_sel, dim=-1, largest=True).indices  # [B, M, k_sel]
        s_new = torch.gather(s_mid, dim=2, index=top_idx)  # [B, M, k_sel]
        v_new = torch.gather(v_mid, dim=2, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, 2))  # [B, M, k_sel, 2]

        s_all = torch.cat([s_params, s_new], dim=2)  # [B, M, P + k_sel]
        v_all = torch.cat([verts, v_new], dim=2)  # [B, M, P + k_sel, 2]

        order = torch.argsort(s_all, dim=2)
        s_sorted = torch.gather(s_all, dim=2, index=order)
        v_sorted = torch.gather(v_all, dim=2, index=order.unsqueeze(-1).expand(-1, -1, -1, 2))
        return v_sorted, s_sorted

    def forward(
        self,
        hyps: torch.Tensor,
        verts_prev: torch.Tensor,
        s_prev: torch.Tensor,
        fine_vert_feats: torch.Tensor,
        f_ext: torch.Tensor,
        do_subdivide: bool = True,
        subdivide_thresh: float = 0.0,
        max_verts: int = 64,
    ) -> Dict[str, torch.Tensor]:
        """Execute one closed-loop NEM-Contour physical evolution + falsification + subdivision step."""
        b, m, p, _ = verts_prev.shape
        dtype = hyps.dtype

        # 1. Closed-ring local geometry & internal elastic forces
        e_plus, e_minus, curv, f_int, ctr_prev = self.compute_ring_geometry(verts_prev)

        # 2. Fuse exclusive high-res vertex features with ring geometry + Circular Ring Conv1D
        geom_7 = torch.cat(
            [
                e_plus.to(dtype=dtype),
                e_minus.to(dtype=dtype),
                curv.to(dtype=dtype),
                verts_prev.to(dtype=dtype),
            ],
            dim=-1,
        )
        # Preserve true zero-fovea sensitivity: fine_proj carries dominant high-res signal
        fine_embed = self.fine_proj(fine_vert_feats)
        v_feat = self._circular_ring_conv(fine_embed + 0.30 * self.geom_proj(geom_7))  # [B, M, P, it_dim]

        # 3. Per-Vertex Predictive Falsification e_{m,j} & Bounded Vertex Vitality Gate v_{m,j} in [0.25, 1.0]
        rel_pos = verts_prev.float() - ctr_prev.unsqueeze(2)  # [B, M, P, 2]
        h_exp = hyps.unsqueeze(2).expand(-1, -1, p, -1)  # [B, M, P, it_dim]
        pred_in = torch.cat([h_exp, rel_pos.to(dtype=dtype), curv.to(dtype=dtype)], dim=-1)
        v_pred = self.vertex_falsify_pred(pred_in)  # [B, M, P, it_dim]

        vp_n = F.normalize(v_pred.float(), p=2, dim=-1, eps=1e-5)
        vf_n = F.normalize(v_feat.detach().float(), p=2, dim=-1, eps=1e-5)
        vert_error = (2.0 - 2.0 * (vp_n * vf_n).sum(dim=-1)).clamp(0.0, 4.0)  # [B, M, P]

        vit_in = torch.cat([v_feat, curv.to(dtype=dtype), vert_error.unsqueeze(-1).to(dtype=dtype)], dim=-1)
        # Bounded in [0.25, 1.0]: gives 4x sharp contrast without ever collapsing all vertices to 0!
        vitality = 0.25 + 0.75 * torch.sigmoid(self.vitality_gate(vit_in).squeeze(-1).float())  # [B, M, P]

        # 4. Closed-Loop Semantic Correction Force F_sem (pulls occluded/noisy vertices toward clean edges)
        sem_in = torch.cat(
            [v_feat, h_exp, vert_error.unsqueeze(-1).to(dtype=dtype), curv.to(dtype=dtype)],
            dim=-1,
        )
        f_sem = self.sem_force_head(sem_in).float()  # [B, M, P, 2]

        # 5. Lyapunov-Bounded Physical Contour Evolution PDE
        a_ext = F.softplus(self.raw_alpha_ext.float()).clamp(0.02, 0.80)
        a_int = F.softplus(self.raw_alpha_int.float()).clamp(0.02, 0.80)
        a_sem = F.softplus(self.raw_alpha_sem.float()).clamp(0.02, 0.80)
        f_tot = a_ext * f_ext.float() + a_int * f_int + a_sem * f_sem
        verts_evolved = (verts_prev.float() + 0.22 * torch.tanh(f_tot)).clamp(-0.95, 0.95)  # [B, M, P, 2]

        # Vitality-weighted polygon centroid & contour-level falsification energy E_m
        vit_sum = vitality.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        hyp_centroid = (verts_evolved * (vitality / vit_sum).unsqueeze(-1)).sum(dim=2)  # [B, M, 2]
        contour_energy = (vert_error * (vitality / vit_sum)).sum(dim=-1)  # [B, M]

        # 6. Edge Complexity Score -> Adaptive Curvature-Driven Subdivision for NEXT tick!
        e_len = (e_plus.pow(2).sum(dim=-1) + 1e-6).sqrt()  # [B, M, P]
        curv_s = curv.squeeze(-1)
        curv_next = torch.roll(curv_s, shifts=-1, dims=2)
        err_next = torch.roll(vert_error, shifts=-1, dims=2)
        edge_complexity = (curv_s + curv_next) + 0.35 * (vert_error + err_next) + 0.60 * e_len

        if do_subdivide:
            verts_next, s_next = self.subdivide_polygon(
                verts=verts_evolved,
                s_params=s_prev,
                edge_complexity=edge_complexity,
                k_add=self.add_verts_per_tick,
                subdivide_thresh=subdivide_thresh,
                max_verts=max_verts,
            )
        else:
            verts_next, s_next = verts_evolved, s_prev

        return {
            "vert_feats": v_feat,  # [B, M, P, it_dim]
            "verts_evolved": verts_evolved,  # [B, M, P, 2]
            "verts_next": verts_next,  # [B, M, P_next, 2]
            "s_next": s_next,  # [B, M, P_next]
            "vitality": vitality,  # [B, M, P]
            "vert_error": vert_error,  # [B, M, P]
            "contour_energy": contour_energy,  # [B, M]
            "hyp_centroid": hyp_centroid,  # [B, M, 2]
            "edge_complexity": edge_complexity,  # [B, M, P]
        }


class MultiHypothesisDebateCortex(nn.Module):
    """System 2 Multi-Hypothesis Latent Debate Workspace with NEM-Contours & 2D Continuous RoPE."""

    def __init__(
        self,
        cortical_dim: int,
        it_dim: int,
        fine_dim: int = 80,
        num_hypotheses: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 1.35,
        debate_temp: float = 0.50,
        contour_init_verts: int = 8,
        contour_add_verts: int = 4,
        contour_harmonics: int = 4,
    ) -> None:
        super().__init__()
        self.cortical_dim = cortical_dim
        self.it_dim = it_dim
        self.num_hypotheses = num_hypotheses
        self.num_heads = num_heads
        self.debate_temp = debate_temp

        if it_dim % num_heads != 0 or (it_dim // num_heads) % 4 != 0:
            raise ValueError(
                f"it_dim ({it_dim}) must be divisible by num_heads ({num_heads}) "
                f"and head_dim ({it_dim // num_heads}) must be divisible by 4 for 2D RoPE!"
            )
        self.head_dim = it_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.register_buffer("rope_freqs", build_2d_rope_freqs(self.head_dim), persistent=False)
        self.hyp_prototypes = nn.Parameter(torch.randn(1, num_hypotheses, it_dim) * 0.04)

        # Neural Elastic-Morpho Contours (NEM-Contours) engine
        self.contours = AdaptiveElasticContourField(
            it_dim=it_dim,
            fine_dim=fine_dim,
            num_hypotheses=num_hypotheses,
            init_verts=contour_init_verts,
            add_verts_per_tick=contour_add_verts,
            harmonics=contour_harmonics,
        )

        # Bottom-Up V4 (14x14) -> IT (7x7) & Top-Down Apical IT -> V4 bridges (cuDNN zero-padded)
        self.bu_bridge = nn.Sequential(
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, stride=2, padding=1, groups=cortical_dim, bias=False),
            nn.Conv2d(cortical_dim, it_dim, kernel_size=1, bias=False),
            RMSNorm2d(it_dim),
        )
        self.td_bridge = nn.Sequential(
            nn.Conv2d(it_dim, cortical_dim, kernel_size=1, bias=False),
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, padding=1, groups=cortical_dim, bias=False),
            RMSNorm2d(cortical_dim),
        )

        # Pha A: Hypothesis-Driven 2D-RoPE Cross-Attention across all M*P Elastic Contour Vertices
        self.fov_q_norm = nn.LayerNorm(it_dim)
        self.fov_kv_norm = nn.LayerNorm(it_dim)
        self.fov_q = nn.Linear(it_dim, it_dim, bias=False)
        self.fov_k = nn.Linear(it_dim, it_dim, bias=False)
        self.fov_v = nn.Linear(it_dim, it_dim, bias=False)
        self.fov_out = nn.Linear(it_dim, it_dim, bias=False)
        nn.init.xavier_uniform_(self.fov_out.weight, gain=0.6)

        # Pha B: Saccade-Conditioned Hypothesis Falsification + Confidence Head
        self.falsify_pred = nn.Sequential(
            nn.Linear(it_dim + 4, it_dim),
            nn.LayerNorm(it_dim),
            nn.SiLU(inplace=True),
            nn.Linear(it_dim, it_dim),
        )
        self.hyp_conf_head = nn.Sequential(
            nn.Linear(it_dim * 2, max(48, it_dim // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(48, it_dim // 4), 1),
        )
        nn.init.zeros_(self.hyp_conf_head[-1].weight)
        nn.init.zeros_(self.hyp_conf_head[-1].bias)

        # Pha C: Joint 2D-RoPE Latent Debate Flash Self-Attention ([M Hyps + 49 IT Cols])
        self.debate_norm = nn.LayerNorm(it_dim)
        self.debate_qkv = nn.Linear(it_dim, it_dim * 3, bias=False)
        self.debate_out = nn.Linear(it_dim, it_dim, bias=False)
        nn.init.normal_(self.debate_out.weight, std=0.02)

        self.it_pre_norm = RMSNorm2d(it_dim)
        self.it_dw = nn.Conv2d(it_dim, it_dim, kernel_size=5, padding=2, groups=it_dim, bias=False)
        self.it_norm = RMSNorm2d(it_dim)
        it_hid = max(it_dim, int(round(it_dim * mlp_ratio)))
        self.it_mlp = nn.Sequential(
            nn.Conv2d(it_dim, it_hid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            _GRN2d(it_hid),
            nn.Conv2d(it_hid, it_dim, kernel_size=1, bias=False),
        )
        nn.init.normal_(self.it_mlp[-1].weight, std=0.02)
        self.raw_it_dt = nn.Parameter(torch.full((1, it_dim, 1, 1), -0.7))

        self.hyp_ffn_norm = nn.LayerNorm(it_dim)
        hyp_hid = max(it_dim, int(round(it_dim * 1.25)))
        self.hyp_ffn = nn.Sequential(
            nn.Linear(it_dim, hyp_hid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hyp_hid, it_dim, bias=False),
        )
        nn.init.normal_(self.hyp_ffn[-1].weight, std=0.02)
        self.raw_hyp_dt = nn.Parameter(torch.full((1, 1, it_dim), -0.5))

    def _grid_coords(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        ly = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device)
        lx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device)
        gy, gx = torch.meshgrid(ly, lx, indexing="ij")
        return torch.stack([gx, gy], dim=-1).view(1, h * w, 2)

    def init_state(
        self,
        u0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Initialize 7x7 IT cortex, M hypotheses H_0, initial Fourier contours (verts_0, s_0), centroids & weights."""
        b = u0.shape[0]
        z_it = self.bu_bridge(u0)
        gist = z_it.mean(dim=(-2, -1), keepdim=False).unsqueeze(1)
        hyps = gist + self.hyp_prototypes.to(dtype=z_it.dtype)
        verts_0, s_0 = self.contours.init_contours(hyps)  # [B, M, P0, 2], [B, M, P0]
        hyp_pos = verts_0.mean(dim=2)  # [B, M, 2]
        hyp_w = torch.full((b, self.num_hypotheses), 1.0 / self.num_hypotheses, device=u0.device, dtype=torch.float32)
        return z_it, hyps, verts_0, s_0, hyp_pos, hyp_w

    def top_down_predict(
        self,
        z_it: torch.Tensor,
        h_consensus: torch.Tensor,
        mem_prior: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        ctx = (0.25 * h_consensus + 0.30 * mem_prior).unsqueeze(-1).unsqueeze(-1)
        z_up = F.interpolate(z_it + ctx, size=target_hw, mode="bilinear", align_corners=False)
        return self.td_bridge(z_up)

    def attend_contours_and_falsify(
        self,
        hyps: torch.Tensor,
        hyp_pos_prev: torch.Tensor,
        contour_out: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pha A + Pha B: 2D-RoPE Cross-Attention over all M*P Elastic Contour Vertices (gated by
        Vertex Vitality & Per-Vertex Falsification) + Saccade-Conditioned Hypothesis Competition."""
        b, m, d = hyps.shape
        vert_feats = contour_out["vert_feats"]  # [B, M, P, D]
        verts_ev = contour_out["verts_evolved"]  # [B, M, P, 2]
        vitality = contour_out["vitality"]  # [B, M, P]
        vert_err = contour_out["vert_error"]  # [B, M, P]
        contour_e = contour_out["contour_energy"]  # [B, M]
        p = vert_feats.shape[2]
        n_v = m * p

        flat_feats = vert_feats.reshape(b, n_v, d)
        flat_coords = verts_ev.reshape(b, n_v, 2)
        # Per-vertex reliability bias: alive & low-error vertices dominate; occluded/noisy vertices -> suppressed!
        flat_rel_bias = (torch.log(vitality.clamp(min=1e-4)) - 0.5 * vert_err).reshape(b, 1, 1, n_v)

        qn = self.fov_q_norm(hyps)
        kvn = self.fov_kv_norm(flat_feats)

        q = self.fov_q(qn).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        kk = self.fov_k(kvn).view(b, n_v, self.num_heads, self.head_dim).transpose(1, 2)
        vv = self.fov_v(kvn).view(b, n_v, self.num_heads, self.head_dim).transpose(1, 2)

        q_rot = apply_2d_rope(q, hyp_pos_prev, self.rope_freqs)
        k_rot = apply_2d_rope(kk, flat_coords, self.rope_freqs)

        logits = torch.matmul(q_rot.float(), k_rot.float().transpose(-2, -1)) * self.scale + flat_rel_bias
        attn_heads = F.softmax(logits, dim=-1)  # [B, H, M, M*P]
        ev = torch.matmul(attn_heads.to(dtype=vv.dtype), vv).transpose(1, 2).contiguous().view(b, m, d)
        ev_m = self.fov_out(ev)

        alpha = attn_heads.mean(dim=1)  # [B, M, M*P]
        # Combine polygon centroid with attention-focused centroid smoothly
        attn_pos = torch.matmul(alpha, flat_coords.float())
        hyp_pos_next = (0.55 * contour_out["hyp_centroid"] + 0.45 * attn_pos).clamp(-0.95, 0.95)
        saccade_disp = hyp_pos_next - hyp_pos_prev.float()

        # Hypothesis-level saccade falsification + per-vertex contour falsification
        pred_in = torch.cat(
            [hyps, saccade_disp.to(dtype=hyps.dtype), hyp_pos_next.to(dtype=hyps.dtype)],
            dim=-1,
        )
        ev_pred = self.falsify_pred(pred_in)
        ep_n = F.normalize(ev_pred.float(), p=2, dim=-1, eps=1e-5)
        ev_n = F.normalize(ev_m.detach().float(), p=2, dim=-1, eps=1e-5)
        hyp_saccade_e = (2.0 - 2.0 * (ep_n * ev_n).sum(dim=-1)).clamp(0.0, 4.0)

        hyp_energy = 0.55 * hyp_saccade_e + 0.45 * contour_e  # Combined hypothesis + per-vertex falsification!

        conf_bias = self.hyp_conf_head(torch.cat([hyps, ev_m], dim=-1)).squeeze(-1).float()
        debate_logits = -hyp_energy / max(self.debate_temp, 0.1) + conf_bias
        hyp_weights = F.softmax(debate_logits, dim=-1)

        return ev_m, hyp_pos_next, alpha, hyp_energy, hyp_weights, saccade_disp

    def debate_and_update(
        self,
        z_prev: torch.Tensor,
        hyps_prev: torch.Tensor,
        u_v4: torch.Tensor,
        ev_m: torch.Tensor,
        hyp_weights: torch.Tensor,
        hyp_pos_next: torch.Tensor,
        mem_post: torch.Tensor,
        time_scale: Optional[torch.Tensor] = None,
        time_shift: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pha C: Joint 2D-RoPE Latent Debate Flash Self-Attention over [M Hypotheses + 49 IT Cols]."""
        b, c, h, w = z_prev.shape
        m = hyps_prev.shape[1]
        n_it = h * w

        bu = self.bu_bridge(u_v4)
        if bu.shape[-2:] != (h, w):
            bu = F.interpolate(bu, size=(h, w), mode="bilinear", align_corners=False)

        mem_sp = mem_post.unsqueeze(-1).unsqueeze(-1)
        ev_win = (ev_m.float() * hyp_weights.unsqueeze(-1)).sum(dim=1).to(dtype=z_prev.dtype)
        z_in = z_prev + 0.40 * bu + 0.35 * ev_win.unsqueeze(-1).unsqueeze(-1) + 0.25 * mem_sp
        if time_scale is not None and time_shift is not None:
            z_in = z_in * (1.0 + time_scale) + time_shift

        w_mod = (0.5 + m * hyp_weights).clamp(0.4, 2.0).unsqueeze(-1).to(dtype=hyps_prev.dtype)
        h_in = hyps_prev + 0.70 * (ev_m * w_mod) + 0.25 * mem_post.unsqueeze(1)
        if time_scale is not None and time_shift is not None:
            h_in = (
                h_in * (1.0 + time_scale.squeeze(-1).squeeze(-1).unsqueeze(1))
                + time_shift.squeeze(-1).squeeze(-1).unsqueeze(1)
            )

        it_tokens = z_in.flatten(2).transpose(1, 2)
        joint_tokens = torch.cat([h_in, it_tokens], dim=1)
        it_coords = self._grid_coords(h, w, z_prev.device).expand(b, -1, -1)
        joint_coords = torch.cat([hyp_pos_next, it_coords], dim=1)

        n_tot = m + n_it
        jn = self.debate_norm(joint_tokens)
        qkv = self.debate_qkv(jn).view(b, n_tot, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = apply_2d_rope(q, joint_coords, self.rope_freqs)
        k = apply_2d_rope(k, joint_coords, self.rope_freqs)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n_tot, c)
        joint_post = joint_tokens + self.debate_out(attn_out)

        h_debated = joint_post[:, :m, :]
        z_debated = joint_post[:, m:, :].transpose(1, 2).contiguous().view(b, c, h, w)

        zn = self.it_pre_norm(z_debated)
        delta_z = self.it_mlp(self.it_norm(zn + self.it_dw(zn)))
        bounded_z = (3.0 * torch.tanh(delta_z.float() / 3.0)).to(dtype=z_prev.dtype)
        dt_z = (0.10 + 0.35 * torch.sigmoid(self.raw_it_dt)).to(dtype=z_prev.dtype)
        z_next = 0.90 * z_prev + dt_z * bounded_z

        delta_h = self.hyp_ffn(self.hyp_ffn_norm(h_debated))
        bounded_h = (3.0 * torch.tanh(delta_h.float() / 3.0)).to(dtype=hyps_prev.dtype)
        dt_h = (0.12 + 0.38 * torch.sigmoid(self.raw_hyp_dt)).to(dtype=hyps_prev.dtype)
        hyps_next = 0.88 * hyps_prev + dt_h * bounded_h

        return z_next, hyps_next


class PonderHaltingGate(nn.Module):
    """Differentiable PonderNet Halting Gate (learns input-dependent dynamic thinking depth!)."""

    def __init__(self, it_dim: int) -> None:
        super().__init__()
        in_dim = it_dim + 7
        hid = max(48, it_dim // 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.SiLU(inplace=True),
            nn.Linear(hid, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -1.25)

    def forward(
        self,
        h_consensus: torch.Tensor,
        hyp_weights: torch.Tensor,
        hyp_energy: torch.Tensor,
        free_energy: torch.Tensor,
        certainty: torch.Tensor,
        tick_idx: int,
    ) -> torch.Tensor:
        b = h_consensus.shape[0]
        device = h_consensus.device

        if hyp_weights.shape[1] >= 2:
            top2_w = torch.topk(hyp_weights.float(), k=2, dim=-1).values
            margin = top2_w[:, 0] - top2_w[:, 1]
        else:
            margin = torch.ones(b, device=device, dtype=torch.float32)

        min_e = hyp_energy.float().min(dim=-1).values
        mean_e = hyp_energy.float().mean(dim=-1)
        t_sin = torch.full((b,), math.sin(0.7 * tick_idx), device=device, dtype=torch.float32)
        t_cos = torch.full((b,), math.cos(0.7 * tick_idx), device=device, dtype=torch.float32)

        scalars = torch.stack(
            [margin, min_e, mean_e, free_energy.float(), certainty.float(), t_sin, t_cos],
            dim=-1,
        ).to(dtype=h_consensus.dtype)
        logit = self.net(torch.cat([h_consensus, scalars], dim=-1)).squeeze(-1).float()
        return torch.sigmoid(logit).clamp(1e-4, 1.0 - 1e-4)


class LivingCorticalCycle(nn.Module):
    """Unified System 2 Living Thought Tick (v5 + NEM-Contours):
    Adaptive Subdivision Neural Elastic Polygons + Kuramoto Boundary Forces +
    2D Continuous RoPE Multi-Hypothesis Debate + Per-Vertex Falsification + Fast Memory.
    """

    def __init__(self, cfg: LivingCortexConfig, fine_dim: int = 80) -> None:
        super().__init__()
        self.cfg = cfg

        self.time_film = SinusoidalTimeFiLM(cfg.cortical_dim, cfg.it_dim, num_freqs=cfg.max_time_embeds)
        self.kuramoto = KuramotoOscillatorSheet(
            cortical_dim=cfg.cortical_dim,
            num_groups=cfg.num_osc_groups,
            osc_dim=cfg.osc_dim,
            step_size=cfg.osc_step_size,
        )
        self.memory = TripartiteLivingMemory(
            it_dim=cfg.it_dim,
            evidence_dim=cfg.it_dim,
            num_heads=cfg.mem_heads,
            key_dim=cfg.mem_key_dim,
            val_dim=cfg.mem_val_dim,
        )
        self.cortex = PyramidalCorticalColumn(
            cortical_dim=cfg.cortical_dim,
            osc_channels=cfg.osc_channels,
            kernel_size=cfg.cortex_kernel_size,
            mlp_ratio=cfg.v4_mlp_ratio,
        )
        self.debate = MultiHypothesisDebateCortex(
            cortical_dim=cfg.cortical_dim,
            it_dim=cfg.it_dim,
            fine_dim=fine_dim,
            num_hypotheses=cfg.num_hypotheses,
            num_heads=cfg.it_num_heads,
            mlp_ratio=cfg.it_mlp_ratio,
            debate_temp=cfg.debate_temp,
            contour_init_verts=cfg.contour_init_verts,
            contour_add_verts=cfg.contour_add_verts,
            contour_harmonics=cfg.contour_harmonics,
        )
        self.halt_gate = PonderHaltingGate(it_dim=cfg.it_dim)

        # Boundary-Surprise Potential Combiner driving external contour force F_ext = grad(U_ext)
        self.w_s1 = nn.Parameter(torch.tensor(0.50))
        self.w_surprise = nn.Parameter(torch.tensor(0.65))
        self.w_boundary = nn.Parameter(torch.tensor(0.55))
        self.w_ior = nn.Parameter(torch.tensor(0.35))

        self.sync_attn_conv = nn.Conv2d(cfg.cortical_dim + 1, 1, kernel_size=1)
        self.da_gain = nn.Parameter(torch.tensor(1.5))
        self.da_bias = nn.Parameter(torch.tensor(0.0))

    def compute_boundary_potential(
        self,
        s1_salience: torch.Tensor,
        spatial_surprise: torch.Tensor,
        sync_map: torch.Tensor,
        ior_map: torch.Tensor,
    ) -> torch.Tensor:
        """Build 14x14 boundary/surprise potential U_ext attracting NEM-Contour vertices to object contours."""
        surp_log = torch.log1p(spatial_surprise.float().clamp(min=0.0))
        phase_bnd = (1.0 - sync_map.float()).clamp(0.0, 1.0)
        return (
            F.softplus(self.w_s1.float()) * s1_salience.float()
            + F.softplus(self.w_surprise.float()) * surp_log
            + F.softplus(self.w_boundary.float()) * phase_bnd
            - F.softplus(self.w_ior.float()) * ior_map.float().clamp(0.0, 4.0)
        )

    def forward(
        self,
        tick_idx: int,
        u_prev: torch.Tensor,
        z_prev: torch.Tensor,
        hyps_prev: torch.Tensor,
        verts_prev: torch.Tensor,
        s_prev: torch.Tensor,
        hyp_pos_prev: torch.Tensor,
        hyp_w_prev: torch.Tensor,
        phi_prev: torch.Tensor,
        mem_prev: torch.Tensor,
        ior_prev: torch.Tensor,
        v4_sensory_base: torch.Tensor,
        s1_salience: torch.Tensor,
        fine_vert_feats: torch.Tensor,
        f_ext_prev: torch.Tensor,
        do_subdivide: bool = True,
        subdivide_thresh: float = 0.0,
        max_verts: int = 64,
        lesion_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute one complete System 2 NEM-Contour + Multi-Hypothesis Debate thought tick."""
        b = u_prev.shape[0]
        dtype = u_prev.dtype
        device = u_prev.device

        # 0. Continuous Sinusoidal Time FiLM
        v4_ts, v4_tb, it_ts, it_tb = self.time_film(tick_idx, device=device, dtype=dtype)

        # 1. Causal Prior Recall from M_{t-1} & Top-Down Apical Prediction IT -> V4
        h_prev_cons = (hyps_prev.float() * hyp_w_prev.float().unsqueeze(-1)).sum(dim=1).to(dtype=dtype)
        mem_prior = self.memory.read(mem_prev, h_prev_cons)
        u_hat = self.debate.top_down_predict(z_prev, h_prev_cons, mem_prior, target_hw=u_prev.shape[-2:])

        # 2. V4 Basal x Apical Predictive Coding update (Exact Bayesian VFE)
        u_next, pred_error, spatial_surprise, free_energy, delta_norm = self.cortex(
            u_prev=u_prev,
            basal_sensory=v4_sensory_base,
            u_hat=u_hat,
            phi=phi_prev,
            time_scale=v4_ts,
            time_shift=v4_tb,
        )
        if lesion_mask is not None:
            u_next = u_next * lesion_mask.to(dtype=u_next.dtype)

        # 3. Mexican-Hat Generalized Kuramoto synchronization on V4
        phi_next, sync_map, order_param = self.kuramoto(phi_prev, u_next)

        # 4. NEM-Contours Physical Evolution + Circular Ring Geometry + Per-Vertex Falsification + Subdivision
        contour_out = self.debate.contours(
            hyps=hyps_prev,
            verts_prev=verts_prev,
            s_prev=s_prev,
            fine_vert_feats=fine_vert_feats,
            f_ext=f_ext_prev,
            do_subdivide=do_subdivide,
            subdivide_thresh=subdivide_thresh,
            max_verts=max_verts,
        )

        # 5. Pha A + Pha B: 2D-RoPE Cross-Attention across all Elastic Contour Vertices + Competition w_m
        ev_m, hyp_pos_next, hyp_attn, hyp_energy, hyp_weights, saccade_disp = self.debate.attend_contours_and_falsify(
            hyps=hyps_prev,
            hyp_pos_prev=hyp_pos_prev,
            contour_out=contour_out,
        )

        pc_fovea_loss = (hyp_energy * hyp_weights).sum(dim=-1)
        ev_win = (ev_m.float() * hyp_weights.unsqueeze(-1)).sum(dim=1).to(dtype=dtype)

        # 6. Dopamine surprise neuromodulator -> local Three-Factor Fast Memory update
        surp_scalar = spatial_surprise.mean(dim=(-3, -2, -1))
        da_gate = torch.sigmoid(self.da_gain.float() * torch.log1p(surp_scalar + pc_fovea_loss) + self.da_bias.float())
        mem_next, mem_error = self.memory.update(mem_prev, h_prev_cons, ev_win, da_gate)

        # 7. Posterior Recall from updated M_t -> Pha C: Joint 2D-RoPE Flash Self-Attention Debate
        mem_post = self.memory.read(mem_next, h_prev_cons)
        z_next, hyps_next = self.debate.debate_and_update(
            z_prev=z_prev,
            hyps_prev=hyps_prev,
            u_v4=u_next,
            ev_m=ev_m,
            hyp_weights=hyp_weights,
            hyp_pos_next=hyp_pos_next,
            mem_post=mem_post,
            time_scale=it_ts,
            time_shift=it_tb,
        )

        h_win = (hyps_next.float() * hyp_weights.unsqueeze(-1)).sum(dim=1).to(dtype=dtype)
        h_it = z_next.float().mean(dim=(-2, -1)).to(dtype=dtype)
        h_next = 0.45 * h_win + 0.35 * h_it + 0.20 * ev_win

        # 8. Phase-synchronized V4 pooling & next Boundary-Surprise Potential Field
        pool_logits = self.sync_attn_conv(torch.cat([u_next, sync_map.to(dtype=dtype)], dim=1)).float()
        pool_w = F.softmax(pool_logits.view(b, -1), dim=-1).view(b, 1, u_next.shape[2], u_next.shape[3])
        u_pooled = (u_next.float() * pool_w).sum(dim=(-2, -1)).to(dtype=dtype)

        gaze_center = (hyp_pos_next * hyp_weights.unsqueeze(-1)).sum(dim=1)
        spread = (
            ((hyp_pos_next - gaze_center.unsqueeze(1)).pow(2).sum(dim=-1) * hyp_weights).sum(dim=-1).sqrt()
        ).clamp(self.cfg.fovea_min_scale, self.cfg.fovea_max_scale)
        gaze_summary = torch.cat([gaze_center, spread.unsqueeze(-1)], dim=-1)

        boundary_potential = self.compute_boundary_potential(s1_salience, spatial_surprise, sync_map, ior_prev)
        salience_prob = F.softmax(boundary_potential.view(b, -1) / max(self.cfg.gaze_temp, 0.2), dim=-1).view(
            b, 1, u_next.shape[2], u_next.shape[3]
        )

        return {
            "u": u_next,
            "z_it": z_next,
            "hyps": hyps_next,
            "verts_evolved": contour_out["verts_evolved"],
            "verts_next": contour_out["verts_next"],
            "s_next": contour_out["s_next"],
            "vitality": contour_out["vitality"],
            "vert_error": contour_out["vert_error"],
            "edge_complexity": contour_out["edge_complexity"],
            "hyp_pos": hyp_pos_next,
            "hyp_weights": hyp_weights,
            "hyp_energy": hyp_energy,
            "hyp_attn": hyp_attn,
            "saccade_disp": saccade_disp,
            "phi": phi_next,
            "h": h_next,
            "h_win": h_win,
            "memory": mem_next,
            "gaze_summary": gaze_summary,
            "u_pooled": u_pooled,
            "mem_recall": mem_post,
            "free_energy": free_energy,
            "pc_fovea_loss": pc_fovea_loss,
            "mem_error": mem_error,
            "dopamine": da_gate,
            "order_param": order_param,
            "delta_norm": delta_norm,
            "sync_map": sync_map,
            "spatial_surprise": spatial_surprise,
            "boundary_potential": boundary_potential,
            "salience_map": salience_prob,
        }
