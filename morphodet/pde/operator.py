"""Master Equation Implementation: Non-Autonomous Damped-Wave Morphogenetic PDE.

Implements the single first-principles governing equation uniting Biology, Physics, Mathematics,
and Artificial Life (ALife):

    d^2 u / dt^2 + gamma(t) * du / dt = D_t(u) + R_{theta(t)}(u, u_bar)

Discretized via a Semi-Implicit (Symplectic) 2nd-order Momentum Integrator:
    v_{t+1} = beta_t * v_t + D_t(u_t) + R_{theta(t)}(u_t, u_bar_t)
    u_{t+1} = u_t + dt_t * v_{t+1}

where:
    1. ``D_t(u)`` is Perona-Malik edge-preserving Anisotropic Diffusion (Physics)
    2. ``R_{theta(t)}(u, u_bar)`` is Mean-Field Endocrine + Bilinear Mass-Action Reaction
       with per-step Epigenetic Low-Rank modulation ``W(t) = W_0 + U_t V_t`` (Biology & Math)
    3. ``MultigridBridge`` solves the exact same PDE on ``Omega_32 <-> Omega_16``
    4. ``AdaptiveMeshRefinement`` (Apoptosis + Mitosis) solves the exact same PDE on Top-K
       subdivided fine patches ``Omega_16 -> Omega_8`` with Straight-Through Estimation (ALife)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class StepEpigeneticLoRA(nn.Module):
    """State-Dependent Gene-Regulated Low-Rank Operator ``U_t diag(alpha_t(u_bar)) V_t``.

    Unifies Epigenetic LoRA with Biological Gene Regulatory Networks (GRNs):
    the endocrine hormone vector ``h(u_bar)`` dynamically regulates each rank-1 gene
    pathway ``alpha_{t,k} = 1 + tanh(G_t h(u_bar)) in (0, 2)``, turning a compact
    shared-weight PDE into an input-adaptive Dynamic Neural Operator while supporting
    exact zero-spike online Neurogenesis & Synaptic Pruning.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rank: int,
        hormone_dim: int = 28,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hormone_dim = int(hormone_dim)
        self.rank = max(0, int(rank))
        if self.rank > 0:
            self.v = nn.Parameter(torch.empty(self.rank, in_channels))
            self.u = nn.Parameter(torch.zeros(out_channels, self.rank))
            nn.init.kaiming_uniform_(self.v, a=math.sqrt(5))
            # Zero-init gene gate -> alpha_t(u_bar) == 1.0 at birth (smooth start & zero-spike growth)
            self.gene_gate: Optional[nn.Linear] = nn.Linear(self.hormone_dim, self.rank, bias=True)
            nn.init.zeros_(self.gene_gate.weight)
            nn.init.zeros_(self.gene_gate.bias)
        else:
            self.register_parameter("v", None)
            self.register_parameter("u", None)
            self.gene_gate = None

    @property
    def scale(self) -> float:
        return 1.0 / math.sqrt(max(1, self.rank))

    def column_energies(self) -> torch.Tensor:
        """Return per-rank-dimension spectral contribution ``||u_k||_2 * ||v_k||_2``."""
        if self.rank == 0 or self.u is None or self.v is None:
            return torch.empty(0)
        with torch.no_grad():
            u_norm = self.u.float().norm(dim=0)  # [r]
            v_norm = self.v.float().norm(dim=1)  # [r]
            return u_norm * v_norm * self.scale

    def effective_rank_utilization(self) -> float:
        """Normalized Shannon entropy of rank energies in ``[0, 1]`` (1.0 = fully saturated)."""
        if self.rank <= 1:
            return 1.0 if self.rank == 1 else 0.0
        e = self.column_energies()
        total = float(e.sum().item())
        if total <= 1e-8:
            return 0.0
        p = (e / total).clamp(min=1e-12)
        entropy = float(-(p * p.log()).sum().item())
        return entropy / math.log(float(self.rank))

    def forward(self, x: torch.Tensor, hormone_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.rank == 0 or self.v is None or self.u is None:
            return x.new_zeros((x.shape[0], self.out_channels, x.shape[2], x.shape[3]))
        vw = self.v.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        uw = self.u.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        z = F.conv2d(x, vw)  # [B, r_t, H, W] (compact rank space)
        if hormone_vec is not None and self.gene_gate is not None:
            h_in = hormone_vec.to(dtype=self.gene_gate.weight.dtype)
            alpha = 1.0 + torch.tanh(self.gene_gate(h_in))  # [B, r_t] in (0, 2)
            z = z * alpha.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        return F.conv2d(z, uw) * self.scale


class PeronaMalikDiffusion(nn.Module):
    """Edge-preserving Anisotropic Diffusion ``D_t(u) = d_t * (DWConv_k(u) * sigma(g(u)))``."""

    def __init__(self, channels: int, kernel_size: int = 7, total_steps: int = 8) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dw_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        # Anisotropic edge conductance g(u) in (0, 1): open inside objects, closed across sharp edges
        self.conductance = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=True
        )
        nn.init.zeros_(self.conductance.bias)
        # Per-step scalar diffusivity vector d_t (stored as ParameterList for online step growth)
        self.diff_scales = nn.ParameterList(
            [nn.Parameter(torch.ones(1, channels, 1, 1)) for _ in range(max(1, total_steps))]
        )

    def insert_step(self, insert_idx: int, device: torch.device, dtype: torch.dtype) -> nn.Parameter:
        p = nn.Parameter(torch.ones(1, self.channels, 1, 1, device=device, dtype=dtype))
        items = list(self.diff_scales)
        items.insert(insert_idx, p)
        self.diff_scales = nn.ParameterList(items)
        return p

    def forward(self, x: torch.Tensor, step_idx: int) -> torch.Tensor:
        idx = min(step_idx, len(self.diff_scales) - 1)
        diffused = self.dw_conv(x)
        cond = torch.sigmoid(self.conductance(x))
        scale = self.diff_scales[idx].to(dtype=x.dtype)
        return scale * (diffused * cond)


class MassActionReaction(nn.Module):
    """State-Dependent Gene-Regulated Bilinear Mass-Action Kinetics.

    Implements the quasi-linear Morphogenetic PDE reaction operator:
        h(u_bar) = EndocrineEnc([AvgPool(u), MaxPool(u)])
        [p, q]   = (W_0^in  + U_t^in  diag(alpha_t^in(h))  V_t^in ) u
        R_t(u)   = (W_0^out + U_t^out diag(alpha_t^out(h)) V_t^out) (SiLU(p) * q)
    """

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 2.0,
        step_ranks: Sequence[int] = (12,),
    ) -> None:
        super().__init__()
        self.channels = channels
        self.hidden = max(16, int(round(channels * expand_ratio / 8.0)) * 8)

        # Compact Mean-Field Endocrine encoder (2C -> C/4) directly regulating epigenetic genes
        self.hormone_dim = max(16, channels // 4)
        self.endocrine_enc = nn.Sequential(
            nn.Conv2d(channels * 2, self.hormone_dim, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )

        # Shared core DNA weights W_0
        self.w_in = nn.Conv2d(channels, self.hidden * 2, kernel_size=1, bias=True)
        self.w_out = nn.Conv2d(self.hidden, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.w_out.weight)
        nn.init.zeros_(self.w_out.bias)

        # Per-step State-Dependent Epigenetic Gene Banks (independent dynamic rank r_t!)
        self.epi_in = nn.ModuleList(
            [StepEpigeneticLoRA(channels, self.hidden * 2, r, hormone_dim=self.hormone_dim) for r in step_ranks]
        )
        self.epi_out = nn.ModuleList(
            [StepEpigeneticLoRA(self.hidden, channels, r, hormone_dim=self.hormone_dim) for r in step_ranks]
        )

    def extract_hormone(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=(-2, -1), keepdim=True)
        max_p = x.amax(dim=(-2, -1), keepdim=True)
        return self.endocrine_enc(torch.cat([avg_p, max_p], dim=1))

    def insert_step(
        self, insert_idx: int, rank: int, device: torch.device, dtype: torch.dtype
    ) -> List[nn.Parameter]:
        lo_in = StepEpigeneticLoRA(
            self.channels, self.hidden * 2, rank, hormone_dim=self.hormone_dim
        ).to(device=device, dtype=dtype)
        lo_out = StepEpigeneticLoRA(
            self.hidden, self.channels, rank, hormone_dim=self.hormone_dim
        ).to(device=device, dtype=dtype)
        in_list = list(self.epi_in)
        out_list = list(self.epi_out)
        in_list.insert(insert_idx, lo_in)
        out_list.insert(insert_idx, lo_out)
        self.epi_in = nn.ModuleList(in_list)
        self.epi_out = nn.ModuleList(out_list)
        return [p for p in list(lo_in.parameters()) + list(lo_out.parameters())]

    def forward(
        self,
        x: torch.Tensor,
        step_idx: int,
        global_hormone: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        idx = min(step_idx, len(self.epi_in) - 1)
        h = self.extract_hormone(x)
        if global_hormone is not None:
            h = 0.5 * (h + global_hormone.to(dtype=h.dtype))
        h_vec = h.flatten(1)  # [B, hormone_dim]

        # State-Dependent Gene-Regulated Reaction: W_t(u_bar) = W_0 + U_t diag(alpha_t(h)) V_t
        proj = self.w_in(x) + self.epi_in[idx](x, h_vec)
        p, q = proj.chunk(2, dim=1)
        # Law of Mass Action: bilinear interaction of activator p and co-factor q
        reacted = F.silu(p) * q
        return self.w_out(reacted) + self.epi_out[idx](reacted, h_vec)


class DampedWaveMorphoPDE(nn.Module):
    """Unified Damped-Wave Morphogenetic PDE Operator & Symplectic 2nd-Order Integrator."""

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 2.0,
        diffusion_kernel: int = 7,
        step_ranks: Sequence[int] = (12, 12, 12, 12, 12, 12, 12, 12),
    ) -> None:
        super().__init__()
        self.channels = channels
        self.expand_ratio = expand_ratio
        self.diffusion_kernel = diffusion_kernel

        num_groups = 8 if channels % 8 == 0 else 4
        # Time-conditioned AdaGN: parameter-free GroupNorm + per-step affine (gamma_t, beta_t)
        # Allows early steps (edge detection) and late steps (high-level semantics) distinct scales!
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels, affine=False)
        self.norm_gammas = nn.ParameterList(
            [nn.Parameter(torch.ones(1, channels, 1, 1)) for _ in step_ranks]
        )
        self.norm_betas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, channels, 1, 1)) for _ in step_ranks]
        )
        self.diffusion = PeronaMalikDiffusion(channels, kernel_size=diffusion_kernel, total_steps=len(step_ranks))
        self.reaction = MassActionReaction(channels, expand_ratio=expand_ratio, step_ranks=step_ranks)

        # Symplectic 2nd-order integrator parameters per developmental step t:
        #   beta_t = sigmoid(damping_logits[t]) in (0, 1)  (damping / momentum persistence)
        #   dt_t   = softplus(dt_logits[t]) clamped <= 1.5 (integration step size)
        self.damping_logits = nn.ParameterList(
            [nn.Parameter(torch.tensor(0.0)) for _ in step_ranks]  # sigmoid(0) = 0.5 damping
        )
        self.dt_logits = nn.ParameterList(
            [nn.Parameter(torch.tensor(-0.4)) for _ in step_ranks]  # softplus(-0.4) ~= 0.51
        )

    @property
    def num_steps(self) -> int:
        return len(self.dt_logits)

    def current_step_ranks(self) -> List[int]:
        return [int(m.rank) for m in self.reaction.epi_in]

    def _norm_at(self, x: torch.Tensor, step_idx: int) -> torch.Tensor:
        idx = min(step_idx, len(self.norm_gammas) - 1)
        g = self.norm_gammas[idx].to(dtype=x.dtype)
        b = self.norm_betas[idx].to(dtype=x.dtype)
        return self.norm(x) * g + b

    def compute_global_hormone(self, coarse_state: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        return self.reaction.extract_hormone(self._norm_at(coarse_state, step_idx))

    def insert_developmental_step(
        self,
        insert_idx: int,
        rank: int,
        init_dt_logit: float = -3.0,  # softplus(-3.0) ~= 0.048 -> smooth zero-shock addition!
    ) -> List[nn.Parameter]:
        """Dynamically insert one new developmental step at ``insert_idx`` without shifting later stages."""
        ref = next(self.parameters())
        new_params: List[nn.Parameter] = []
        p_ng = nn.Parameter(torch.ones(1, self.channels, 1, 1, device=ref.device, dtype=ref.dtype))
        p_nb = nn.Parameter(torch.zeros(1, self.channels, 1, 1, device=ref.device, dtype=ref.dtype))
        ngs = list(self.norm_gammas)
        nbs = list(self.norm_betas)
        ngs.insert(insert_idx, p_ng)
        nbs.insert(insert_idx, p_nb)
        self.norm_gammas = nn.ParameterList(ngs)
        self.norm_betas = nn.ParameterList(nbs)
        new_params.extend([p_ng, p_nb])

        new_params.append(self.diffusion.insert_step(insert_idx, ref.device, ref.dtype))
        new_params.extend(self.reaction.insert_step(insert_idx, rank, ref.device, ref.dtype))
        p_damp = nn.Parameter(torch.tensor(0.0, device=ref.device, dtype=ref.dtype))
        p_dt = nn.Parameter(torch.tensor(init_dt_logit, device=ref.device, dtype=ref.dtype))
        damps = list(self.damping_logits)
        dts = list(self.dt_logits)
        damps.insert(insert_idx, p_damp)
        dts.insert(insert_idx, p_dt)
        self.damping_logits = nn.ParameterList(damps)
        self.dt_logits = nn.ParameterList(dts)
        new_params.extend([p_damp, p_dt])
        return new_params

    def rhs(
        self,
        u: torch.Tensor,
        step_idx: int,
        global_hormone: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate PDE right-hand side ``F_t(u) = D_t(AdaGN_t(u)) + R_t(AdaGN_t(u) + D_t)``."""
        u_norm = self._norm_at(u, step_idx)
        diff = self.diffusion(u_norm, step_idx=step_idx)
        return self.reaction(u_norm + diff, step_idx=step_idx, global_hormone=global_hormone)

    def integrate(
        self,
        u0: torch.Tensor,
        num_steps: int,
        step_offset: int = 0,
        global_hormone: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
        collect_telemetry: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[float], List[torch.Tensor]]:
        """Integrate the Damped-Wave Morphogenetic PDE for ``num_steps`` using Symplectic Momentum.

        Note: ``collect_telemetry=False`` avoids any per-step ``.item()`` GPU-CPU sync during hot loops.
        """
        u = u0
        v = torch.zeros_like(u0)
        traj: List[torch.Tensor] = []
        step_residuals: List[float] = []
        last_eq = u0.new_zeros((), dtype=torch.float32)

        for dt_i in range(num_steps):
            idx = min(step_offset + dt_i, self.num_steps - 1)
            u_prev = u
            force = self.rhs(u, step_idx=idx, global_hormone=global_hormone)

            beta = torch.sigmoid(self.damping_logits[idx]).to(dtype=u.dtype)
            dt = F.softplus(self.dt_logits[idx]).clamp(max=1.5).to(dtype=u.dtype)

            # Semi-implicit (Symplectic) 2nd-order Damped-Wave step
            v = beta * v + force.to(dtype=u.dtype)
            u = u + dt * v

            if dt_i == num_steps - 1 or collect_telemetry:
                last_eq = (u.float() - u_prev.float()).pow(2).mean() / (
                    u_prev.detach().float().pow(2).mean() + 1e-4
                )
            if collect_telemetry and not torch.jit.is_tracing():
                step_residuals.append(float(last_eq.detach().item()))
            if return_trajectory:
                traj.append(u)

        return u, last_eq, step_residuals, traj


class MultigridBridge(nn.Module):
    """Multigrid PDE Solver coupling ``Omega_16 <-> Omega_32`` using the EXACT SAME PDE operator."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        # Restriction operator R: Omega_16 -> Omega_32
        self.restrict = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        # Prolongation projection P: Omega_32 -> Omega_16 (zero-init for smooth residual coupling)
        self.prolong_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.prolong_proj.weight)
        nn.init.zeros_(self.prolong_proj.bias)
        self.couple_gain = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        u_16: torch.Tensor,
        pde: DampedWaveMorphoPDE,
        macro_steps: int,
        step_offset: int,
        collect_telemetry: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[float]]:
        """Restrict to ``Omega_32``, integrate ``pde``, and prolongate back to ``Omega_16``."""
        u_32 = self.restrict(u_16)
        u_32, eq_macro, res_list, _ = pde.integrate(
            u_32, num_steps=macro_steps, step_offset=step_offset, collect_telemetry=collect_telemetry
        )
        up = F.interpolate(
            self.prolong_proj(u_32), size=u_16.shape[-2:], mode="bilinear", align_corners=False
        )
        u_16_enriched = u_16 + self.couple_gain.to(dtype=u_16.dtype) * up.to(dtype=u_16.dtype)
        return u_16_enriched, u_32, eq_macro, res_list


@dataclass
class AMROutput:
    """Output of Differentiable Adaptive Mesh Refinement (Apoptosis + Mitosis)."""

    fine_patches: torch.Tensor       # [B, K, C, 4, 4]
    top_indices: torch.Tensor        # [B, K]
    top_scores: torch.Tensor         # [B, K]
    vitality_logits: torch.Tensor    # [B, 1, H_c, W_c]
    tile_grid_hw: Tuple[int, int]
    energy_coverage: float           # Fraction of total vitality energy captured in Top-K


class AdaptiveMeshRefinement(nn.Module):
    """Differentiable Top-K Adaptive Mesh Refinement (ALife Apoptosis + 1->4 Mitosis)."""

    def __init__(self, channels: int, fine_stem_channels: int, keep_ratio: float = 0.25) -> None:
        super().__init__()
        self.channels = channels
        self.fine_stem_channels = fine_stem_channels
        self.keep_ratio = float(keep_ratio)

        mid = max(16, channels // 4)
        self.vitality_head = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 1, kernel_size=1, bias=True),
        )
        nn.init.constant_(self.vitality_head[-1].bias, -1.5)

        self.boundary_proj = nn.Sequential(
            nn.Conv2d(fine_stem_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.mitosis_fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.boundary_gate = nn.Parameter(torch.tensor(0.5))
        self.raw_diversity_beta = nn.Parameter(torch.tensor(-0.8))

    @staticmethod
    def _grid_to_tiles(x: torch.Tensor, tile_size: int) -> torch.Tensor:
        b, c, h, w = x.shape
        ht, wt = h // tile_size, w // tile_size
        return (
            x.reshape(b, c, ht, tile_size, wt, tile_size)
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .reshape(b, ht * wt, c, tile_size, tile_size)
        )

    @staticmethod
    def _tiles_to_grid(tiles: torch.Tensor, ht: int, wt: int) -> torch.Tensor:
        b, _, c, s, _ = tiles.shape
        return (
            tiles.reshape(b, ht, wt, c, s, s)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .reshape(b, c, ht * s, wt * s)
        )

    def refine_mesh(
        self, u_16: torch.Tensor, fine_cache: torch.Tensor, collect_telemetry: bool = False
    ) -> AMROutput:
        b, c, hc, wc = u_16.shape
        ht, wt = hc // 2, wc // 2
        num_tiles = ht * wt
        k = max(1, min(num_tiles, int(round(num_tiles * self.keep_ratio))))

        vitality_logits = self.vitality_head(u_16)
        tile_logits = (
            0.7 * F.max_pool2d(vitality_logits, kernel_size=2, stride=2)
            + 0.3 * F.avg_pool2d(vitality_logits, kernel_size=2, stride=2)
        )
        tile_probs = torch.sigmoid(tile_logits)  # [B, 1, H_t, W_t]

        # Diversity-aware selection prevents one large object from monopolizing all fine cells
        tile_emb = F.normalize(F.avg_pool2d(u_16.detach(), kernel_size=2, stride=2), dim=1)
        nbr_emb = F.normalize(F.avg_pool2d(tile_emb, kernel_size=3, stride=1, padding=1), dim=1)
        redundancy = (tile_emb * nbr_emb).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        div_beta = 0.25 * F.softplus(self.raw_diversity_beta)
        sel_scores = (tile_probs - div_beta * redundancy).reshape(b, num_tiles)

        _, top_indices = torch.topk(sel_scores, k=k, dim=1, sorted=True)
        flat_probs = tile_probs.reshape(b, num_tiles)
        top_scores = torch.gather(flat_probs, dim=1, index=top_indices)

        coverage = 0.0
        if collect_telemetry and not torch.jit.is_tracing():
            with torch.no_grad():
                coverage = float(
                    (top_scores.float().sum() / flat_probs.float().sum().clamp(min=1e-6)).item()
                )

        coarse_tiles = self._grid_to_tiles(u_16, tile_size=2)
        gather_c = top_indices.view(b, k, 1, 1, 1).expand(-1, -1, c, 2, 2)
        kept_coarse = torch.gather(coarse_tiles, dim=1, index=gather_c)

        # Straight-Through Estimator (STE) preserves differentiability into vitality_head
        ste_gate = ((1.0 - top_scores).detach() + top_scores).view(b, k, 1, 1, 1).to(dtype=kept_coarse.dtype)
        kept_flat = (kept_coarse * ste_gate).view(b * k, c, 2, 2)
        divided = F.interpolate(kept_flat, size=(4, 4), mode="bilinear", align_corners=False)

        cf = fine_cache.shape[1]
        fine_tiles = self._grid_to_tiles(fine_cache, tile_size=4)
        gather_f = top_indices.view(b, k, 1, 1, 1).expand(-1, -1, cf, 4, 4)
        kept_boundary = torch.gather(fine_tiles, dim=1, index=gather_f).view(b * k, cf, 4, 4)

        injected = divided + self.boundary_gate.to(dtype=divided.dtype) * self.boundary_proj(
            kept_boundary
        ).to(dtype=divided.dtype)
        fine_patches = self.mitosis_fuse(injected).view(b, k, c, 4, 4)

        return AMROutput(
            fine_patches=fine_patches,
            top_indices=top_indices,
            top_scores=top_scores,
            vitality_logits=vitality_logits,
            tile_grid_hw=(ht, wt),
            energy_coverage=coverage,
        )

    def assemble_foveated_field(
        self,
        u_16: torch.Tensor,
        refined_patches: torch.Tensor,
        amr_out: AMROutput,
    ) -> torch.Tensor:
        b, k, c, _, _ = refined_patches.shape
        ht, wt = amr_out.tile_grid_hw
        peripheral = F.interpolate(u_16, scale_factor=2, mode="bilinear", align_corners=False)
        canvas_tiles = self._grid_to_tiles(peripheral, tile_size=4)
        scatter_idx = amr_out.top_indices.view(b, k, 1, 1, 1).expand(-1, -1, c, 4, 4)
        foveated_tiles = canvas_tiles.scatter(
            dim=1, index=scatter_idx, src=refined_patches.to(dtype=canvas_tiles.dtype)
        )
        return self._tiles_to_grid(foveated_tiles, ht, wt)
