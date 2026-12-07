"""Core Living Brain Dynamics (v4 — Bidirectional V4 <-> IT + Thousand-Brains Voting):
  1. KuramotoOscillatorSheet      — Mexican-Hat Generalized Kuramoto phase-binding on S^{d-1}
  2. TripartiteLivingMemory       — Zero-backprop contractive Three-Factor Fast-Weight memory M_t
  3. PyramidalCorticalColumn      — V4 (14x14) Basal x Apical Predictive Coding + Bayesian VFE
  4. InferotemporalVotingCortex   — IT (7x7) Thousand-Brains 49-Column Lateral Voting + Top-Down Bridge
  5. ThalamocorticalGazeController— Smooth C^infty Active Inference saccade controller with IOR
  6. LivingCorticalCycle          — Unified V4 <-> IT living tick with Theta-Gamma temporal FiLM
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.brain.config import LivingCortexConfig
from morphodet.brain.retina import RMSNorm2d


class _GRN2d(nn.Module):
    """Biological Global Response Normalization (FP32-safe, zero-NaN inter-channel competition)."""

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


class KuramotoOscillatorSheet(nn.Module):
    """Mexican-Hat Generalized Kuramoto vector oscillators evolving on unit spheres S^{d_osc - 1}.

    Short-range lateral phase coupling + global spatial mean inhibition prevent trivial
    global phase collapse (R -> 1.0), promoting unsupervised foreground-background binding
    with exact norm conservation (||phi||_2 = 1 forever, even at T=32).
    """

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
            padding_mode="replicate",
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
        # Mexican-Hat global inhibition prevents global phase collapse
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
    """Tripartite Synapse (Neuron-Astrocyte) Fast-Weight Living Memory M_t.

    Updated locally at every tick (and across test-time image streams with ZERO labels
    and ZERO backprop) via a strictly contractive Three-Factor Surprise-Gated Delta Rule:

        M_t = lambda_t * M_{t-1} + (eta_t * DA_t) * k_t (x) (v_t - k_t^T M_{t-1})
    """

    def __init__(
        self,
        it_dim: int,
        cortical_dim: int,
        num_heads: int = 4,
        key_dim: int = 32,
        val_dim: int = 32,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.total_val_dim = num_heads * val_dim

        # Compact bottleneck input saves parameters while preserving full IT + Fovea context
        in_dim = it_dim + cortical_dim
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
    """V4 (14x14) Two-Compartment Basal x Apical Predictive-Coding Cortical Sheet.

    - Apical Dendrite receives the spatial Top-Down prediction u_hat from IT (7x7 -> 14x14).
    - Exact Bayesian Variational Free Energy VFE = 0.5*(Pi*e^2 + log(Pi_max/Pi)) >= 0
      prevents ACh precision collapse.
    - Lyapunov-contractive damped Pre-Norm Residual ODE guarantees boundedness at all T.
    """

    def __init__(
        self,
        cortical_dim: int,
        it_dim: int,
        osc_channels: int,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.cortical_dim = cortical_dim
        self.pi_min = 0.15
        self.pi_max = 3.0

        self.pre_norm = RMSNorm2d(cortical_dim)

        # Compact bottleneck ACh Precision Gate (Pi in (0.15, 3.0))
        ach_mid = max(24, cortical_dim // 6)
        self.ach_precision = nn.Sequential(
            nn.Conv2d(cortical_dim * 2, ach_mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(ach_mid, cortical_dim, kernel_size=1),
        )
        nn.init.zeros_(self.ach_precision[-1].weight)
        nn.init.constant_(self.ach_precision[-1].bias, -0.85)  # init Pi ~= 1.0

        # Self-supervised JEPA foveal expectation predictor (IT concept + gaze -> expected fovea)
        self.fovea_predictor = nn.Sequential(
            nn.Linear(it_dim + 3, cortical_dim),
            nn.LayerNorm(cortical_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cortical_dim, cortical_dim),
        )

        # Compact phase projection (osc_channels -> cortical_dim) + additive basal drive
        self.phi_proj = nn.Conv2d(osc_channels, cortical_dim, kernel_size=1, bias=False)
        self.basal_dw = nn.Conv2d(
            cortical_dim,
            cortical_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode="replicate",
            groups=cortical_dim,
            bias=False,
        )
        self.basal_norm = RMSNorm2d(cortical_dim)
        hidden = int(round(cortical_dim * 1.5))
        self.basal_mlp = nn.Sequential(
            nn.Conv2d(cortical_dim, hidden, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            _GRN2d(hidden),
            nn.Conv2d(hidden, cortical_dim, kernel_size=1, bias=False),
        )
        nn.init.normal_(self.basal_mlp[-1].weight, std=0.02)

        # Compact Apical Calcium-Spike Coincidence Gate (multiplicative gain in [0.5, 1.5])
        self.apical_gate = nn.Sequential(
            nn.Conv2d(cortical_dim, ach_mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(ach_mid, cortical_dim, kernel_size=1),
            nn.Tanh(),
        )
        nn.init.zeros_(self.apical_gate[2].weight)
        nn.init.zeros_(self.apical_gate[2].bias)

        self.raw_leak = nn.Parameter(torch.full((1, cortical_dim, 1, 1), -0.9))

    def predict_fovea(self, concept: torch.Tensor, gaze: torch.Tensor) -> torch.Tensor:
        return self.fovea_predictor(torch.cat([concept, gaze.to(dtype=concept.dtype)], dim=-1))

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

        # Exact Gaussian Variational Free Energy with ACh Precision Pi in (0.15, 3.0)
        pi_f = self.pi_min + (self.pi_max - self.pi_min) * torch.sigmoid(
            self.ach_precision(torch.cat([basal_sensory, u_hat], dim=1)).float()
        )
        raw_err = basal_sensory.float() - u_hat.float()
        pred_error = (pi_f * raw_err).to(dtype=u_prev.dtype)

        err_sq = raw_err.pow(2)
        vfe_map = 0.5 * (pi_f * err_sq + torch.log(self.pi_max / pi_f))
        spatial_surprise = (pi_f * err_sq).mean(dim=1, keepdim=True)
        free_energy = vfe_map.mean(dim=(-3, -2, -1))

        # Additive precision-weighted basal integration + 7x7 lateral cortical wave + GRN MLP
        basal_x = u_n + 0.45 * pred_error + 0.35 * basal_sensory + 0.25 * self.phi_proj(phi.to(dtype=u_prev.dtype))
        basal_lat = self.basal_mlp(self.basal_norm(basal_x + self.basal_dw(basal_x)))

        # Apical calcium-spike coincidence modulation
        coincidence = 1.0 + 0.5 * self.apical_gate(u_hat)
        drive = coincidence * basal_lat

        # Lyapunov-contractive soft-bounded damped Pre-Norm ODE
        bounded_drive = (3.0 * torch.tanh(drive.float() / 3.0)).to(dtype=u_prev.dtype)
        dt = (0.05 + 0.35 * torch.sigmoid(self.raw_leak)).to(dtype=u_prev.dtype)
        u_next = 0.90 * u_prev + dt * bounded_drive

        delta_norm = (u_next.float() - u_prev.float()).pow(2).mean(dim=(-3, -2, -1)).sqrt()
        return u_next, pred_error, spatial_surprise, free_energy, delta_norm


class InferotemporalVotingCortex(nn.Module):
    """IT (7x7 = 49 Columns) Semantic Object Cortex with Thousand-Brains Lateral Voting.

    - Bottom-Up Bridge: V4 (14x14, cortical_dim) -> IT (7x7, it_dim).
    - Lateral Voting: Multi-head self-attention consensus across the 49 spatial IT columns
      with compact QK projection for parameter efficiency.
    - Spatial Object FFN: 5x5 Depthwise Conv + GRN inverted MLP + Lyapunov damped ODE.
    - Top-Down Apical Bridge: IT (7x7, it_dim) -> V4 (14x14, cortical_dim).
    """

    def __init__(
        self,
        cortical_dim: int,
        it_dim: int,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.cortical_dim = cortical_dim
        self.it_dim = it_dim
        self.num_heads = num_heads

        # Bottom-Up Bridge V4 (14x14) -> IT (7x7)
        self.bu_bridge = nn.Sequential(
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, stride=2, padding=1, groups=cortical_dim, bias=False),
            nn.Conv2d(cortical_dim, it_dim, kernel_size=1, bias=False),
            RMSNorm2d(it_dim),
        )
        # Fovea high-res summary -> IT semantic space
        self.fovea_to_it = nn.Linear(cortical_dim, it_dim, bias=False)

        # Thousand-Brains Lateral Voting across 7x7 = 49 IT cortical columns (compact QK)
        qk_dim = max(num_heads * 24, it_dim // 2)
        qk_dim = (qk_dim // num_heads) * num_heads
        self.qk_head_dim = qk_dim // num_heads
        self.v_head_dim = it_dim // num_heads
        self.vote_scale = self.qk_head_dim ** -0.5

        self.vote_norm = nn.LayerNorm(it_dim)
        self.q_proj = nn.Linear(it_dim, qk_dim, bias=False)
        self.k_proj = nn.Linear(it_dim, qk_dim, bias=False)
        self.v_proj = nn.Linear(it_dim, it_dim, bias=False)
        self.vote_out = nn.Linear(it_dim, it_dim, bias=False)
        nn.init.normal_(self.vote_out.weight, std=0.02)

        # Spatial ConvNeXt + GRN cortical column refinement on 7x7 IT sheet
        self.ffn_pre_norm = RMSNorm2d(it_dim)
        self.it_dw = nn.Conv2d(it_dim, it_dim, kernel_size=5, padding=2, padding_mode="replicate", groups=it_dim, bias=False)
        self.it_norm = RMSNorm2d(it_dim)
        hidden = int(round(it_dim * 1.4))
        self.it_mlp = nn.Sequential(
            nn.Conv2d(it_dim, hidden, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            _GRN2d(hidden),
            nn.Conv2d(hidden, it_dim, kernel_size=1, bias=False),
        )
        nn.init.normal_(self.it_mlp[-1].weight, std=0.02)
        self.raw_dt = nn.Parameter(torch.full((1, it_dim, 1, 1), -0.7))

        # Top-Down Apical Bridge IT (7x7) -> V4 (14x14)
        self.td_bridge = nn.Sequential(
            nn.Conv2d(it_dim, cortical_dim, kernel_size=1, bias=False),
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, padding=1, padding_mode="replicate", groups=cortical_dim, bias=False),
            RMSNorm2d(cortical_dim),
        )

    def init_from_v4(self, u0: torch.Tensor) -> torch.Tensor:
        """Initialize 7x7 IT spatial cortex from initial 14x14 V4 cortical sheet."""
        return self.bu_bridge(u0)

    def top_down_predict(
        self,
        z_it: torch.Tensor,
        mem_prior: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Project IT spatial field + prior Fast Memory top-down into V4 Apical prediction u_hat."""
        z_ctx = z_it + 0.35 * mem_prior.unsqueeze(-1).unsqueeze(-1)
        z_up = F.interpolate(z_ctx, size=target_hw, mode="bilinear", align_corners=False)
        return self.td_bridge(z_up)

    def forward(
        self,
        z_prev: torch.Tensor,
        u_v4: torch.Tensor,
        fovea_vec: torch.Tensor,
        mem_post: torch.Tensor,
        time_scale: Optional[torch.Tensor] = None,
        time_shift: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Update 7x7 IT semantic cortex via Bottom-Up V4 + Lateral Voting + GRN + Lyapunov ODE."""
        b, c, h, w = z_prev.shape
        bu = self.bu_bridge(u_v4)
        if bu.shape[-2:] != (h, w):
            bu = F.interpolate(bu, size=(h, w), mode="bilinear", align_corners=False)

        fov_it = self.fovea_to_it(fovea_vec).unsqueeze(-1).unsqueeze(-1)
        mem_it = mem_post.unsqueeze(-1).unsqueeze(-1)

        # Combine recurrent IT state with Bottom-Up V4 evidence, foveal detail, and posterior memory
        z_in = z_prev + 0.40 * bu + 0.25 * fov_it + 0.25 * mem_it
        if time_scale is not None and time_shift is not None:
            z_in = z_in * (1.0 + time_scale) + time_shift

        # 1. Thousand-Brains Multi-Head Lateral Voting across N = H*W (49) IT columns
        n = h * w
        tokens = z_in.flatten(2).transpose(1, 2)  # [B, N, C]
        tn = self.vote_norm(tokens)
        q = self.q_proj(tn).view(b, n, self.num_heads, self.qk_head_dim).transpose(1, 2)
        k = self.k_proj(tn).view(b, n, self.num_heads, self.qk_head_dim).transpose(1, 2)
        v = self.v_proj(tn).view(b, n, self.num_heads, self.v_head_dim).transpose(1, 2)

        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.vote_scale
        probs = F.softmax(attn, dim=-1).to(dtype=v.dtype)
        voted = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, n, c)
        z_voted = z_in + self.vote_out(voted).transpose(1, 2).view(b, c, h, w)

        # 2. Spatial 5x5 ConvNeXt + GRN refinement + Lyapunov-contractive damped ODE
        zn = self.ffn_pre_norm(z_voted)
        delta_z = self.it_mlp(self.it_norm(zn + self.it_dw(zn)))
        bounded = (3.0 * torch.tanh(delta_z.float() / 3.0)).to(dtype=z_prev.dtype)
        dt = (0.10 + 0.35 * torch.sigmoid(self.raw_dt)).to(dtype=z_prev.dtype)
        return 0.90 * z_prev + dt * bounded


class ThalamocorticalGazeController(nn.Module):
    """Smooth C^infty Active Inference Gaze Controller with biological Inhibition of Return."""

    def __init__(
        self,
        cortical_dim: int,
        it_dim: int,
        cortical_grid: int = 14,
        fovea_min_scale: float = 0.25,
        fovea_max_scale: float = 0.65,
        gaze_temp: float = 0.35,
        ior_decay: float = 0.78,
    ) -> None:
        super().__init__()
        self.cortical_grid = cortical_grid
        self.fovea_min_scale = fovea_min_scale
        self.fovea_max_scale = fovea_max_scale
        self.gaze_temp = gaze_temp
        self.ior_decay = ior_decay

        sal_mid = max(24, cortical_dim // 4)
        self.salience_conv = nn.Sequential(
            nn.Conv2d(cortical_dim + 3, sal_mid, kernel_size=3, padding=1, bias=False),
            RMSNorm2d(sal_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(sal_mid, 1, kernel_size=1),
        )
        # Low-rank top-down task query (compact param budget)
        q_rank = max(24, cortical_dim // 4)
        self.td_query = nn.Sequential(
            nn.Linear(it_dim, q_rank, bias=False),
            nn.Linear(q_rank, cortical_dim, bias=False),
        )

        self.w_surprise = nn.Parameter(torch.tensor(0.35))
        self.w_boundary = nn.Parameter(torch.tensor(0.25))
        self.w_ior = nn.Parameter(torch.tensor(0.05))

        self.fine_action = nn.Sequential(
            nn.Linear(it_dim + 2, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 3),
        )
        nn.init.zeros_(self.fine_action[-1].weight)
        nn.init.zeros_(self.fine_action[-1].bias)

        lin = torch.linspace(-1.0 + 1.0 / cortical_grid, 1.0 - 1.0 / cortical_grid, cortical_grid)
        cy, cx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([cx, cy], dim=-1).view(1, cortical_grid * cortical_grid, 2), persistent=False)
        self.register_buffer("center_prior", (-0.25 * (cx * cx + cy * cy)).view(1, 1, cortical_grid, cortical_grid), persistent=False)

    def init_gaze(self, batch_size: int, device: torch.device) -> torch.Tensor:
        gaze = torch.zeros((batch_size, 3), device=device, dtype=torch.float32)
        gaze[:, 2] = 0.5 * (self.fovea_min_scale + self.fovea_max_scale)
        return gaze

    def forward(
        self,
        u: torch.Tensor,
        concept: torch.Tensor,
        spatial_surprise: torch.Tensor,
        sync_map: torch.Tensor,
        ior_map: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = u.shape
        surp_log = torch.log1p(spatial_surprise.float().clamp(min=0.0))
        phase_boundary = (1.0 - sync_map.float()).clamp(0.0, 1.0)
        ior_f = ior_map.float().clamp(0.0, 4.0)

        td_q = self.td_query(concept).view(b, c, 1, 1)
        td_match = (u.float() * td_q.float()).mean(dim=1, keepdim=True)

        sal_in = torch.cat(
            [
                u,
                surp_log.to(dtype=u.dtype),
                phase_boundary.to(dtype=u.dtype),
                td_match.to(dtype=u.dtype),
            ],
            dim=1,
        )
        base_logits = self.salience_conv(sal_in).float()
        efe_logits = (
            base_logits
            + self.center_prior.float()
            + F.softplus(self.w_surprise.float()) * surp_log
            + F.softplus(self.w_boundary.float()) * phase_boundary
            - F.softplus(self.w_ior.float()) * ior_f
        )

        probs = F.softmax(efe_logits.view(b, h * w) / max(self.gaze_temp, 0.2), dim=-1)
        coarse_xy = torch.matmul(probs, self.grid_xy.float().squeeze(0))

        fine = self.fine_action(torch.cat([concept.float(), coarse_xy], dim=-1).to(dtype=concept.dtype)).float()
        next_xy = (coarse_xy + 0.15 * torch.tanh(fine[:, :2])).clamp(-0.82, 0.82)
        next_scale = self.fovea_min_scale + (self.fovea_max_scale - self.fovea_min_scale) * torch.sigmoid(fine[:, 2:3])

        next_gaze = torch.cat([next_xy, next_scale], dim=-1)
        return next_gaze, probs.view(b, 1, h, w)


class LivingCorticalCycle(nn.Module):
    """Unified Bidirectional V4 (14x14) <-> IT (7x7) Living Cortical Cycle with Theta-Gamma Timing."""

    def __init__(self, cfg: LivingCortexConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.kuramoto = KuramotoOscillatorSheet(
            cortical_dim=cfg.cortical_dim,
            num_groups=cfg.num_osc_groups,
            osc_dim=cfg.osc_dim,
            step_size=cfg.osc_step_size,
        )
        self.memory = TripartiteLivingMemory(
            it_dim=cfg.it_dim,
            cortical_dim=cfg.cortical_dim,
            num_heads=cfg.mem_heads,
            key_dim=cfg.mem_key_dim,
            val_dim=cfg.mem_val_dim,
        )
        self.cortex = PyramidalCorticalColumn(
            cortical_dim=cfg.cortical_dim,
            it_dim=cfg.it_dim,
            osc_channels=cfg.osc_channels,
            kernel_size=cfg.cortex_kernel_size,
        )
        self.it_cortex = InferotemporalVotingCortex(
            cortical_dim=cfg.cortical_dim,
            it_dim=cfg.it_dim,
            num_heads=cfg.it_num_heads,
        )
        self.thalamus = ThalamocorticalGazeController(
            cortical_dim=cfg.cortical_dim,
            it_dim=cfg.it_dim,
            cortical_grid=cfg.cortical_grid,
            fovea_min_scale=cfg.fovea_min_scale,
            fovea_max_scale=cfg.fovea_max_scale,
            gaze_temp=cfg.gaze_temp,
            ior_decay=cfg.ior_decay,
        )

        # Phase-synchronized spatial readout on V4
        self.sync_attn_conv = nn.Conv2d(cfg.cortical_dim + 1, 1, kernel_size=1)

        # Theta-Gamma Per-Tick Temporal FiLM specialization (<12K params total, zero-init identity!)
        self.time_v4_scale = nn.Parameter(torch.zeros(cfg.max_time_embeds, cfg.cortical_dim))
        self.time_v4_shift = nn.Parameter(torch.zeros(cfg.max_time_embeds, cfg.cortical_dim))
        self.time_it_scale = nn.Parameter(torch.zeros(cfg.max_time_embeds, cfg.it_dim))
        self.time_it_shift = nn.Parameter(torch.zeros(cfg.max_time_embeds, cfg.it_dim))

        # Dopamine neuromodulator gain/threshold
        self.da_gain = nn.Parameter(torch.tensor(1.5))
        self.da_bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        tick_idx: int,
        u_prev: torch.Tensor,
        z_prev: torch.Tensor,
        phi_prev: torch.Tensor,
        mem_prev: torch.Tensor,
        ior_prev: torch.Tensor,
        gaze_cur: torch.Tensor,
        v4_sensory_base: torch.Tensor,
        fovea_vec: torch.Tensor,
        fovea_splat: torch.Tensor,
        gaze_mask: torch.Tensor,
        lesion_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute one complete bidirectional V4 <-> IT living cortical thought tick."""
        b = u_prev.shape[0]
        dtype = u_prev.dtype
        t_clamped = min(tick_idx, self.cfg.max_time_embeds - 1)

        # 1. Causal Prior Recall from fast synapses M_{t-1} & Top-Down Apical Prediction IT -> V4
        h_prev = z_prev.float().mean(dim=(-2, -1)).to(dtype=dtype)
        mem_prior = self.memory.read(mem_prev, h_prev)
        concept_ctx = h_prev + mem_prior

        u_hat = self.it_cortex.top_down_predict(z_prev, mem_prior, target_hw=u_prev.shape[-2:])

        # 2. Scale-invariant JEPA Cosine Predictive Coding foveal expectation
        fovea_pred = self.cortex.predict_fovea(concept_ctx, gaze_cur)
        fp_n = F.normalize(fovea_pred.float(), p=2, dim=-1, eps=1e-5)
        fv_n = F.normalize(fovea_vec.detach().float(), p=2, dim=-1, eps=1e-5)
        pc_fovea_loss = 2.0 - 2.0 * (fp_n * fv_n).sum(dim=-1)

        # 3. V4 Basal x Apical Predictive Coding update (with Theta-Gamma temporal FiLM)
        basal_sensory = v4_sensory_base + fovea_splat
        v4_ts = self.time_v4_scale[t_clamped].view(1, -1, 1, 1).to(dtype=dtype)
        v4_tb = self.time_v4_shift[t_clamped].view(1, -1, 1, 1).to(dtype=dtype)
        u_next, pred_error, spatial_surprise, free_energy, delta_norm = self.cortex(
            u_prev=u_prev,
            basal_sensory=basal_sensory,
            u_hat=u_hat,
            phi=phi_prev,
            time_scale=v4_ts,
            time_shift=v4_tb,
        )

        if lesion_mask is not None:
            u_next = u_next * lesion_mask.to(dtype=u_next.dtype)

        # 4. Mexican-Hat Generalized Kuramoto synchronization on V4
        phi_next, sync_map, order_param = self.kuramoto(phi_prev, u_next)

        # 5. Dopamine surprise neuromodulator -> local Three-Factor Fast Memory update
        surp_scalar = spatial_surprise.mean(dim=(-3, -2, -1))
        da_gate = torch.sigmoid(self.da_gain.float() * torch.log1p(surp_scalar + pc_fovea_loss) + self.da_bias.float())
        mem_next, mem_error = self.memory.update(mem_prev, h_prev, fovea_vec, da_gate)

        # 6. Posterior Recall from updated M_t -> IT (7x7) Thousand-Brains Lateral Voting & update
        mem_post = self.memory.read(mem_next, h_prev)
        it_ts = self.time_it_scale[t_clamped].view(1, -1, 1, 1).to(dtype=dtype)
        it_tb = self.time_it_shift[t_clamped].view(1, -1, 1, 1).to(dtype=dtype)
        z_next = self.it_cortex(
            z_prev=z_prev,
            u_v4=u_next,
            fovea_vec=fovea_vec,
            mem_post=mem_post,
            time_scale=it_ts,
            time_shift=it_tb,
        )
        h_next = z_next.float().mean(dim=(-2, -1)).to(dtype=dtype)

        # 7. Phase-synchronized V4 pooling + Thalamocortical Active Gaze & IOR update
        pool_logits = self.sync_attn_conv(torch.cat([u_next, sync_map.to(dtype=dtype)], dim=1)).float()
        pool_w = F.softmax(pool_logits.view(b, -1), dim=-1).view(b, 1, u_next.shape[2], u_next.shape[3])
        u_pooled = (u_next.float() * pool_w).sum(dim=(-2, -1)).to(dtype=dtype)

        ior_next = self.cfg.ior_decay * ior_prev.float() + gaze_mask.float()
        gaze_next, salience_map = self.thalamus(
            u=u_next,
            concept=h_next,
            spatial_surprise=spatial_surprise,
            sync_map=sync_map,
            ior_map=ior_next,
        )

        return {
            "u": u_next,
            "z_it": z_next,
            "phi": phi_next,
            "h": h_next,
            "memory": mem_next,
            "ior": ior_next,
            "gaze_next": gaze_next,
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
            "salience_map": salience_map,
        }
