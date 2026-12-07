"""Core Living Brain Dynamics:
  1. KuramotoOscillatorSheet  — Generalized Kuramoto phase-binding on hyperspheres S^{d-1}
  2. TripartiteLivingMemory   — Zero-backprop Three-Factor Astrocyte/Fast-Weight memory M_t
  3. PyramidalCorticalColumn  — Two-compartment Basal x Apical predictive-coding cortical sheet
  4. ThalamocorticalGaze      — Active Inference saccade controller with Inhibition of Return
  5. LivingCorticalCycle      — One complete bidirectional living thought tick
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.brain.config import LivingCortexConfig
from morphodet.brain.retina import RMSNorm2d


class KuramotoOscillatorSheet(nn.Module):
    """Generalized Kuramoto vector oscillators evolving on unit spheres S^{d_osc - 1}.

    Each spatial column (y, x) carries ``num_groups`` unit-norm vector oscillators.
    Local lateral coupling + semantic drive pull object-belonging columns into
    synchronized phase clusters, yielding emergent unsupervised figure-ground
    binding and exact norm conservation (||phi||_2 = 1 forever, even at T=32+).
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
        self.step_size = step_size

        # Learnable skew-symmetric natural frequency matrices Omega_g = A_g - A_g^T
        self.omega_raw = nn.Parameter(torch.randn(num_groups, osc_dim, osc_dim) * 0.15)

        # Local lateral phase coupling (Neumann replicate padding -> zero border artifacts)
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

        # Learnable coupling gain (bounded > 0)
        self.raw_step = nn.Parameter(torch.tensor(math.log(math.expm1(step_size))))

    def _normalize_spheres(self, phi: torch.Tensor) -> torch.Tensor:
        """Project [B, G*D, H, W] onto exact unit spheres S^{D-1} in FP32."""
        b, _, h, w = phi.shape
        x = phi.float().view(b, self.num_groups, self.osc_dim, h, w)
        x = F.normalize(x, p=2, dim=2, eps=1e-5)
        return x.view(b, self.osc_channels, h, w)

    def init_phase(self, u0: torch.Tensor) -> torch.Tensor:
        """Initialize unit-sphere phase field [B, osc_ch, H, W] (FP32) from initial cortical state."""
        return self._normalize_spheres(self.init_from_cortex(u0))

    def forward(
        self,
        phi: torch.Tensor,
        u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance Kuramoto oscillators by one tick on S^{d_osc - 1}.

        Returns:
            ``(phi_next [B, osc_ch, H, W] FP32, sync_map [B, 1, H, W] FP32, order_param [B] FP32)``
        """
        b, _, h, w = phi.shape
        phi_in = phi.to(dtype=u.dtype)

        # Coupling drive = lateral phase interaction + cortical semantic forcing
        # Mexican-Hat global inhibition (subtract 0.5 * spatial mean) prevents trivial
        # global phase collapse (R -> 1.0) and promotes figure-ground phase segregation!
        c_lat = self.cross_couple(self.local_couple(phi_in))
        c_sem = self.semantic_drive(u)
        c_raw = (c_lat + c_sem).float()
        c_raw = c_raw - 0.5 * c_raw.mean(dim=(-2, -1), keepdim=True)
        c_tot = c_raw.view(b, self.num_groups, self.osc_dim, h, w)

        phi_f = phi.float().view(b, self.num_groups, self.osc_dim, h, w)

        # Natural rotation: strictly skew-symmetric Omega = A - A^T -> orthogonal tangent vector
        omega = self.omega_raw.float() - self.omega_raw.float().transpose(-1, -2)
        rot = torch.einsum("gij,bgjhw->bgihw", omega, phi_f)

        # Exact Riemannian tangent-space projection on S^{d-1}: c_tan = c - <c, phi> phi
        dot = (c_tot * phi_f).sum(dim=2, keepdim=True)
        c_tan = c_tot - dot * phi_f

        dt = F.softplus(self.raw_step.float()).clamp(0.05, 0.65)
        phi_next = F.normalize(phi_f + dt * (rot + c_tan), p=2, dim=2, eps=1e-5)
        phi_flat = phi_next.view(b, self.osc_channels, h, w)

        # Local 3x3 synchronization coherence map in [0, 1] (high inside objects, low at edges!)
        nbr_mean = F.avg_pool2d(phi_flat, kernel_size=3, stride=1, padding=1)
        nbr_g = nbr_mean.view(b, self.num_groups, self.osc_dim, h, w)
        local_cos = (phi_next * F.normalize(nbr_g, p=2, dim=2, eps=1e-5)).sum(dim=2)  # [B, G, H, W]
        sync_map = (0.5 * (local_cos.mean(dim=1, keepdim=True) + 1.0)).clamp(0.0, 1.0)

        # Global Kuramoto order parameter R in [0, 1]
        mean_vec = phi_next.mean(dim=(-2, -1))  # [B, G, D]
        order_param = mean_vec.norm(p=2, dim=-1).mean(dim=-1).clamp(0.0, 1.0)  # [B]

        return phi_flat, sync_map, order_param


class TripartiteLivingMemory(nn.Module):
    """Tripartite Synapse (Neuron-Astrocyte) Fast-Weight Living Memory.

    Updated locally at every thought tick (and optionally across a continuous
    stream of images at test time with ZERO labels and ZERO backpropagation!)
    via a strictly contractive Three-Factor Surprise-Gated Delta Rule:

        M_t = lambda_t * M_{t-1} + (eta_t * DA_t) * k_t (x) (v_t - k_t^T M_{t-1})

    Because ||k_t||_2 = 1, lambda_t in (0.65, 0.99), and eta_t * DA_t in (0, 0.45),
    the linear operator (lambda_t I - eta_t DA_t k_t k_t^T) has spectral radius < 1,
    guaranteeing boundedness across arbitrarily long test-time streams.
    """

    def __init__(
        self,
        concept_dim: int,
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

        in_dim = concept_dim + cortical_dim
        self.q_proj = nn.Linear(concept_dim, num_heads * key_dim, bias=False)
        self.k_proj = nn.Linear(in_dim, num_heads * key_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, num_heads * val_dim, bias=False)

        # Adaptive astrocyte retention (decay) & local plasticity rate
        self.gate_proj = nn.Linear(in_dim, num_heads * 2)
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            # Start with strong retention (~0.90) and moderate plasticity (~0.20)
            self.gate_proj.bias[:num_heads].fill_(1.5)
            self.gate_proj.bias[num_heads:].fill_(-0.5)

        self.out_norm = nn.LayerNorm(self.total_val_dim)
        self.out_proj = nn.Linear(self.total_val_dim, concept_dim)

    def init_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Create zero-initialized FP32 fast-weight memory [B, H, d_k, d_v]."""
        return torch.zeros(
            (batch_size, self.num_heads, self.key_dim, self.val_dim),
            device=device,
            dtype=torch.float32,
        )

    def read(self, memory: torch.Tensor, concept: torch.Tensor) -> torch.Tensor:
        """Associative recall from fast-weight memory M_{t-1} -> [B, concept_dim]."""
        b = concept.shape[0]
        q = self.q_proj(concept).float().view(b, self.num_heads, self.key_dim)
        q = F.normalize(q, p=2, dim=-1, eps=1e-5)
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
        """Apply local Three-Factor Surprise-Gated Delta-Rule update (FP32).

        Args:
            memory: ``[B, H, d_k, d_v]`` FP32.
            concept: ``[B, concept_dim]``.
            fovea_vec: ``[B, cortical_dim]``.
            dopamine: ``[B]`` surprise gate in ``(0, 1)``.

        Returns:
            ``(memory_next [B, H, d_k, d_v] FP32, mem_error [B] FP32)``
        """
        b = concept.shape[0]
        inp = torch.cat([concept, fovea_vec], dim=-1)

        k = F.normalize(
            self.k_proj(inp).float().view(b, self.num_heads, self.key_dim),
            p=2,
            dim=-1,
            eps=1e-5,
        )
        v = torch.tanh(self.v_proj(inp).float().view(b, self.num_heads, self.val_dim))

        gates = self.gate_proj(inp).float()
        lam = 0.65 + 0.34 * torch.sigmoid(gates[:, : self.num_heads])  # (0.65, 0.99)
        eta = 0.02 + 0.43 * torch.sigmoid(gates[:, self.num_heads :])  # (0.02, 0.45)

        da = dopamine.float().clamp(0.05, 1.0).view(b, 1)  # [B, 1]
        lr_eff = (eta * da).view(b, self.num_heads, 1, 1)

        mem_f = memory.float()
        v_pred = torch.einsum("bhk,bhkv->bhv", k, mem_f)
        delta = v - v_pred  # Local associative prediction error
        mem_error = delta.pow(2).mean(dim=(-2, -1))  # [B]

        outer = torch.einsum("bhk,bhv->bhkv", k, delta)
        mem_next = lam.view(b, self.num_heads, 1, 1) * mem_f + lr_eff * outer
        return mem_next, mem_error


class PyramidalCorticalColumn(nn.Module):
    """Two-Compartment Layer 2/3 & Layer 5 Pyramidal Cortical Sheet.

    - Apical Dendrite: receives top-down spatial & foveal predictions from IT + Memory.
    - Acetylcholine (ACh) Precision: dynamically weights sensory prediction error.
    - Basal Dendrite: integrates sensory drive, weighted error, lateral 7x7 cortical
      connectivity, and Kuramoto phase signals, multiplicatively gated by Apical
      coincidence (calcium spike mechanism) with criticality-preserving leak.
    """

    def __init__(
        self,
        cortical_dim: int,
        concept_dim: int,
        osc_channels: int,
        cortical_grid: int = 14,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.cortical_dim = cortical_dim
        self.concept_dim = concept_dim
        self.cortical_grid = cortical_grid

        # Shift-equivariant Top-Down Apical pathway: coarse higher-order spatial map
        # modulated by IT + Memory context, upsampled back to the cortical sheet.
        self.td_coarse_proj = nn.Sequential(
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, padding=1, padding_mode="replicate", groups=cortical_dim, bias=False),
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=1, bias=False),
            RMSNorm2d(cortical_dim),
        )
        self.topdown_film = nn.Sequential(
            nn.Linear(concept_dim, cortical_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(cortical_dim * 2, cortical_dim * 2),
        )
        self.topdown_refine = nn.Sequential(
            nn.Conv2d(
                cortical_dim,
                cortical_dim,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                groups=cortical_dim,
                bias=False,
            ),
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=1, bias=False),
            RMSNorm2d(cortical_dim),
        )

        # Self-supervised foveal expectation predictor (predicts fovea_vec given concept + gaze)
        self.fovea_predictor = nn.Sequential(
            nn.Linear(concept_dim + 3, cortical_dim),
            nn.LayerNorm(cortical_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cortical_dim, cortical_dim),
        )

        # Acetylcholine (ACh) Precision Gate: strictly positive precision in (0.15, 3.0)
        # Protected from precision collapse by the exact Bayesian -log(Pi) barrier in VFE!
        self.pi_min = 0.15
        self.pi_max = 3.0
        self.ach_precision = nn.Conv2d(cortical_dim * 2, cortical_dim, kernel_size=1)
        nn.init.zeros_(self.ach_precision.weight)
        nn.init.constant_(self.ach_precision.bias, -0.85)  # initial Pi ~= 1.0

        # Basal Dendrite: lateral cortical diffusion/waves + sensory & error integration
        self.basal_in = nn.Conv2d(cortical_dim * 3 + osc_channels, cortical_dim, kernel_size=1, bias=False)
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
        hidden = cortical_dim * 2
        self.basal_mlp = nn.Sequential(
            nn.Conv2d(cortical_dim, hidden, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, cortical_dim, kernel_size=1, bias=False),
        )

        # Apical Coincidence Gate (calcium spike multiplicative gain modulation)
        self.apical_gate = nn.Sequential(
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=1),
            nn.Tanh(),
        )

        # Pre-Norm Residual ODE step: guarantees an exact identity gradient highway across ticks!
        self.pre_norm = RMSNorm2d(cortical_dim)
        self.raw_leak = nn.Parameter(torch.full((1, cortical_dim, 1, 1), -1.2))  # init dt ~= 0.16
        nn.init.normal_(self.basal_mlp[-1].weight, std=0.02)

    def predict_fovea(self, concept: torch.Tensor, gaze: torch.Tensor) -> torch.Tensor:
        """Top-down expectation of what the fovea should observe at gaze=(cx, cy, s)."""
        return self.fovea_predictor(torch.cat([concept, gaze.to(dtype=concept.dtype)], dim=-1))

    def forward(
        self,
        u_prev: torch.Tensor,
        basal_sensory: torch.Tensor,
        concept_ctx: torch.Tensor,
        phi: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one bidirectional Basal x Apical predictive-coding cortical update.

        Returns:
            ``(u_next, pred_error, spatial_surprise [B,1,G,G], free_energy [B], delta_norm [B])``
        """
        b, _, h, w = u_prev.shape
        u_n = self.pre_norm(u_prev)

        # 1. Shift-equivariant Top-Down Apical Prediction u_hat from coarse cortical field + IT context
        coarse_h, coarse_w = max(2, h // 2), max(2, w // 2)
        u_coarse = F.adaptive_avg_pool2d(u_n, (coarse_h, coarse_w))
        u_coarse = self.td_coarse_proj(u_coarse)
        film = self.topdown_film(concept_ctx)
        scale, shift = film.chunk(2, dim=-1)
        u_coarse = u_coarse * (1.0 + 0.5 * torch.tanh(scale)).view(b, -1, 1, 1) + shift.view(b, -1, 1, 1)
        u_hat = F.interpolate(u_coarse, size=(h, w), mode="bilinear", align_corners=False)
        u_hat = self.topdown_refine(u_hat)

        # 2. Exact Gaussian Variational Free Energy with ACh Precision Pi in (0.15, 3.0):
        #    VFE = 0.5 * (Pi * (b - u_hat)^2 + log(Pi_max / Pi)) >= 0
        #    Analytical optimum: Pi* = clip(1 / (b - u_hat)^2, pi_min, pi_max) -> ZERO precision collapse!
        pi_f = self.pi_min + (self.pi_max - self.pi_min) * torch.sigmoid(
            self.ach_precision(torch.cat([basal_sensory, u_hat], dim=1)).float()
        )
        raw_err = basal_sensory.float() - u_hat.float()
        pred_error = (pi_f * raw_err).to(dtype=u_prev.dtype)

        err_sq = raw_err.pow(2)
        vfe_map = 0.5 * (pi_f * err_sq + torch.log(self.pi_max / pi_f))  # >= 0 everywhere
        spatial_surprise = (pi_f * err_sq).mean(dim=1, keepdim=True)  # [B, 1, G, G] FP32
        free_energy = vfe_map.mean(dim=(-3, -2, -1))  # [B] FP32 exact Variational Free Energy

        # 3. Basal Compartment + Lateral 7x7 Cortical Connectivity
        basal_cat = torch.cat([u_n, pred_error, basal_sensory, phi.to(dtype=u_prev.dtype)], dim=1)
        basal_x = self.basal_in(basal_cat)
        basal_lat = self.basal_mlp(self.basal_norm(basal_x + self.basal_dw(basal_x)))

        # 4. Apical Calcium-Spike Coincidence Modulation (bounded multiplicative gain in [0.5, 1.5])
        coincidence = 1.0 + 0.5 * self.apical_gate(u_hat)
        drive = coincidence * basal_lat

        # 5. Lyapunov-Contractive Soft-Bounded Damped Pre-Norm ODE Update:
        #    u_t = 0.90 * u_{t-1} + dt * 3*tanh(drive/3), dt in (0.05, 0.35)
        #    Guarantees bounded ||u_t||_inf for ALL T -> infinity while keeping a clean highway!
        bounded_drive = (3.0 * torch.tanh(drive.float() / 3.0)).to(dtype=u_prev.dtype)
        dt = (0.05 + 0.30 * torch.sigmoid(self.raw_leak)).to(dtype=u_prev.dtype)
        u_next = 0.90 * u_prev + dt * bounded_drive

        # Track update magnitude ratio for edge-of-chaos criticality monitoring
        delta_norm = (u_next.float() - u_prev.float()).pow(2).mean(dim=(-3, -2, -1)).sqrt()
        return u_next, pred_error, spatial_surprise, free_energy, delta_norm


class ThalamocorticalGazeController(nn.Module):
    """Active Inference Gaze Controller with biological Inhibition of Return (IOR).

    Selects the next high-resolution foveal saccade a_{t+1} = (cx, cy, scale)
    by combining Expected Free Energy (local prediction surprise + Kuramoto
    phase boundaries + top-down task salience) minus Inhibition of Return.
    Fully differentiable via spatial soft-argmax -> smooth end-to-end training.
    """

    def __init__(
        self,
        cortical_dim: int,
        concept_dim: int,
        cortical_grid: int = 14,
        fovea_min_scale: float = 0.22,
        fovea_max_scale: float = 0.65,
        gaze_temp: float = 0.75,
        ior_decay: float = 0.78,
    ) -> None:
        super().__init__()
        self.cortical_grid = cortical_grid
        self.fovea_min_scale = fovea_min_scale
        self.fovea_max_scale = fovea_max_scale
        self.gaze_temp = gaze_temp
        self.ior_decay = ior_decay

        self.salience_conv = nn.Sequential(
            nn.Conv2d(cortical_dim + 3, cortical_dim // 2, kernel_size=3, padding=1, bias=False),
            RMSNorm2d(cortical_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(cortical_dim // 2, 1, kernel_size=1),
        )
        self.td_query = nn.Linear(concept_dim, cortical_dim)

        # Learnable non-negative weights for surprise, phase boundary, and gentle IOR suppression
        # (gentle IOR avoids kicking gaze out into empty border corners on ticks 2..4!)
        self.w_surprise = nn.Parameter(torch.tensor(0.35))
        self.w_boundary = nn.Parameter(torch.tensor(0.25))
        self.w_ior = nn.Parameter(torch.tensor(0.05))  # softplus(0.05) ~= 0.72, gentle IOR

        # Fine sub-grid coordinate adjustment & adaptive zoom scale
        self.fine_action = nn.Sequential(
            nn.Linear(concept_dim + 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3),  # (dx, dy, scale_logit)
        )
        nn.init.zeros_(self.fine_action[-1].weight)
        nn.init.zeros_(self.fine_action[-1].bias)

        lin = torch.linspace(-1.0 + 1.0 / cortical_grid, 1.0 - 1.0 / cortical_grid, cortical_grid)
        cy, cx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([cx, cy], dim=-1).view(1, cortical_grid * cortical_grid, 2), persistent=False)
        # Mild biological center prior (-0.25 * r^2) keeps early exploration on scene foreground
        self.register_buffer("center_prior", (-0.25 * (cx * cx + cy * cy)).view(1, 1, cortical_grid, cortical_grid), persistent=False)

    def init_gaze(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initial central glimpse covering ~50% of the visual field."""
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
        """Compute next differentiable saccade gaze [B, 3] and salience attention map [B, 1, G, G]."""
        b, c, h, w = u.shape
        surp_log = torch.log1p(spatial_surprise.float().clamp(min=0.0))
        phase_boundary = (1.0 - sync_map.float()).clamp(0.0, 1.0)
        ior_f = ior_map.float().clamp(0.0, 4.0)

        # Top-down task relevance dot product with spatial columns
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

        # Expected Free Energy curiosity field + mild center prior - gentle IOR
        efe_logits = (
            base_logits
            + self.center_prior.float()
            + F.softplus(self.w_surprise.float()) * surp_log
            + F.softplus(self.w_boundary.float()) * phase_boundary
            - F.softplus(self.w_ior.float()) * ior_f
        )

        # Smooth C^infty sharp-temperature spatial attention (exact analytical gradients,
        # zero discontinuous argmax thrashing at higher learning rates!)
        efe_flat = efe_logits.view(b, h * w)
        probs = F.softmax(efe_flat / 0.35, dim=-1)
        coarse_xy = torch.matmul(probs, self.grid_xy.float().squeeze(0))  # [B, 2]

        fine = self.fine_action(torch.cat([concept.float(), coarse_xy], dim=-1).to(dtype=concept.dtype)).float()
        next_xy = (coarse_xy + 0.15 * torch.tanh(fine[:, :2])).clamp(-0.82, 0.82)
        next_scale = self.fovea_min_scale + (self.fovea_max_scale - self.fovea_min_scale) * torch.sigmoid(fine[:, 2:3])

        next_gaze = torch.cat([next_xy, next_scale], dim=-1)  # [B, 3] FP32
        return next_gaze, probs.view(b, 1, h, w)


class LivingCorticalCycle(nn.Module):
    """Unified single living thought tick (weight-shared across t = 1..T).

    Integrates:
      - Bidirectional Basal/Apical Predictive Coding
      - Generalized Kuramoto Phase Synchronization
      - Dopamine Surprise Neuromodulation
      - Tripartite Three-Factor Fast-Weight Memory
      - Higher-Order IT Concept Integrator
      - Thalamocortical Active Gaze Selection with IOR
    """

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
            concept_dim=cfg.concept_dim,
            cortical_dim=cfg.cortical_dim,
            num_heads=cfg.mem_heads,
            key_dim=cfg.mem_key_dim,
            val_dim=cfg.mem_val_dim,
        )
        self.cortex = PyramidalCorticalColumn(
            cortical_dim=cfg.cortical_dim,
            concept_dim=cfg.concept_dim,
            osc_channels=cfg.osc_channels,
            cortical_grid=cfg.cortical_grid,
            kernel_size=cfg.cortex_kernel_size,
        )
        self.thalamus = ThalamocorticalGazeController(
            cortical_dim=cfg.cortical_dim,
            concept_dim=cfg.concept_dim,
            cortical_grid=cfg.cortical_grid,
            fovea_min_scale=cfg.fovea_min_scale,
            fovea_max_scale=cfg.fovea_max_scale,
            gaze_temp=cfg.gaze_temp,
            ior_decay=cfg.ior_decay,
        )

        # Phase-weighted spatial readout from cortical sheet -> IT concept space
        self.sync_attn_conv = nn.Conv2d(cfg.cortical_dim + 1, 1, kernel_size=1)

        # Dopamine neuromodulator gain/threshold mapping Free Energy -> plasticity gate
        self.da_gain = nn.Parameter(torch.tensor(1.5))
        self.da_bias = nn.Parameter(torch.tensor(0.0))

        # Higher-order IT Concept Pre-Norm Residual ODE integrator
        it_in = cfg.cortical_dim * 2 + cfg.concept_dim * 2 + 3
        self.it_pre_norm = nn.LayerNorm(cfg.concept_dim)
        self.it_gate = nn.Linear(it_in, cfg.concept_dim)
        nn.init.constant_(self.it_gate.bias, -1.0)
        self.it_cand = nn.Sequential(
            nn.Linear(it_in, cfg.concept_dim * 2),
            nn.LayerNorm(cfg.concept_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(cfg.concept_dim * 2, cfg.concept_dim),
        )
        nn.init.normal_(self.it_cand[-1].weight, std=0.02)
        nn.init.zeros_(self.it_cand[-1].bias)

    def forward(
        self,
        u_prev: torch.Tensor,
        phi_prev: torch.Tensor,
        h_prev: torch.Tensor,
        mem_prev: torch.Tensor,
        ior_prev: torch.Tensor,
        gaze_cur: torch.Tensor,
        periph_feat: torch.Tensor,
        fovea_vec: torch.Tensor,
        fovea_splat: torch.Tensor,
        gaze_mask: torch.Tensor,
        lesion_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute one complete autonomous cortical thought tick."""
        b = u_prev.shape[0]
        dtype = u_prev.dtype

        # 1. Causal Prior Recall from fast synapses M_{t-1} BEFORE observing current fovea
        mem_prior = self.memory.read(mem_prev, h_prev)
        concept_ctx = h_prev + mem_prior

        # 2. Scale-invariant JEPA Cosine Predictive Coding expectation (bounded in [0, 4], no scale collapse)
        fovea_pred = self.cortex.predict_fovea(concept_ctx, gaze_cur)
        fp_n = F.normalize(fovea_pred.float(), p=2, dim=-1, eps=1e-5)
        fv_n = F.normalize(fovea_vec.detach().float(), p=2, dim=-1, eps=1e-5)
        pc_fovea_loss = 2.0 - 2.0 * (fp_n * fv_n).sum(dim=-1)

        # 3. Basal sensory drive: peripheral wide-field + exact retinotopic high-res foveal warp
        basal_sensory = periph_feat + fovea_splat

        # 4. Two-compartment Basal x Apical predictive-coding cortical update
        u_next, pred_error, spatial_surprise, free_energy, delta_norm = self.cortex(
            u_prev=u_prev,
            basal_sensory=basal_sensory,
            concept_ctx=concept_ctx,
            phi=phi_prev,
        )

        # Optional biological cortical lesion (for self-healing evaluation)
        if lesion_mask is not None:
            u_next = u_next * lesion_mask.to(dtype=u_next.dtype)

        # 5. Generalized Kuramoto oscillatory phase synchronization on S^{d-1}
        phi_next, sync_map, order_param = self.kuramoto(phi_prev, u_next)

        # 6. Dopamine surprise neuromodulator -> local Three-Factor Fast-Weight update
        surp_scalar = spatial_surprise.mean(dim=(-3, -2, -1))
        da_gate = torch.sigmoid(self.da_gain.float() * torch.log1p(surp_scalar + pc_fovea_loss) + self.da_bias.float())
        mem_next, mem_error = self.memory.update(mem_prev, h_prev, fovea_vec, da_gate)

        # 7. Posterior Recall from updated M_t + Phase-synchronized pooling -> Pre-Norm Residual IT ODE
        mem_post = self.memory.read(mem_next, h_prev)
        pool_logits = self.sync_attn_conv(torch.cat([u_next, sync_map.to(dtype=dtype)], dim=1)).float()
        pool_w = F.softmax(pool_logits.view(b, -1), dim=-1).view(b, 1, u_next.shape[2], u_next.shape[3])
        u_pooled = (u_next.float() * pool_w).sum(dim=(-2, -1)).to(dtype=dtype)

        h_n = self.it_pre_norm(h_prev)
        it_inp = torch.cat(
            [h_n, mem_post, u_pooled, fovea_vec, gaze_cur.to(dtype=dtype)],
            dim=-1,
        )
        z_gate = torch.sigmoid(self.it_gate(it_inp))
        h_cand = self.it_cand(it_inp)
        bounded_cand = (3.0 * torch.tanh(h_cand.float() / 3.0)).to(dtype=h_prev.dtype)
        h_next = 0.90 * h_prev + z_gate * bounded_cand

        # 8. Thalamocortical Active Gaze selection & IOR update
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
