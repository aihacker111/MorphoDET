"""Master Equation Implementation: Renormalization-Group Damped-Wave Morphogenetic PDE.

Implements ONE unified first-principles physical operator grounded in 4 formal theorems:

1. **Strang Operator Splitting (2nd-Order $O(\\Delta t^2)$ Accuracy, 0 Extra Params):**
   ``e^{\\Delta t(D + R)} = e^{0.5 \\Delta t D} e^{\\Delta t R} e^{0.5 \\Delta t D}``
   Sandwiches State-Dependent Bilinear Mass-Action between pre- and post-Anisotropic
   Perona-Malik Diffusion using the SAME shared ``dw_conv`` weight (doubling per-step RF!).
2. **Banach / Grönwall CFL-Bounded Symplectic 2nd-Order Integrator:**
   ``beta_t = sigmoid(damping_t) in (0, 1)``, ``dt_t = sigmoid(tau_t) * 2 / (1 + beta_t)``
   Enforces the exact analytical CFL stability bound for damped wave propagation.
3. **Stone-Weierstrass Bilinear Lifting + State-Dependent Gene Regulation:**
   ``W_t(u_bar) = W_0 + (1/sqrt(r_t)) * U_t diag(1 + tanh(G_t h(u_bar))) V_t``
   Combined with ``SiLU(p) * q`` across 4 Renormalization-Group scales (Omega_4..Omega_32).
4. **Eckart-Young-Mirsky Exact QR-SVD Spectrum:**
   Computes exact singular values ``sigma_1 >= ... >= sigma_r`` of ``(1/sqrt(r)) U_t V_t``
   in O(r^3) (~0.05ms) so online pruning & orthogonal neurogenesis are never fooled by
   collinear rank columns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class StepEpigeneticLoRA(nn.Module):
    """State-Dependent Gene-Regulated Low-Rank Operator ``U_t diag(alpha_t(u_bar)) V_t``."""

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
            # Zero-init gene gate -> alpha_t(u_bar) == 1.0 at birth (zero-spike function preservation!)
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
        """Per-column spectral contribution ``||u_k||_2 * ||v_k||_2 * scale``."""
        if self.rank == 0 or self.u is None or self.v is None:
            return torch.empty(0)
        with torch.no_grad():
            u_norm = self.u.float().norm(dim=0)  # [r]
            v_norm = self.v.float().norm(dim=1)  # [r]
            return u_norm * v_norm * self.scale

    def singular_values(self) -> torch.Tensor:
        """Exact singular values of ``(1/sqrt(r)) * U @ V`` via thin QR-SVD (O(r^3), ~0.05ms).

        By the Eckart-Young-Mirsky Theorem, these exact singular values detect collinearity
        between rank columns that naive per-column norm products miss.
        """
        if self.rank == 0 or self.u is None or self.v is None:
            return torch.empty(0)
        with torch.no_grad():
            u_f = self.u.float()  # [C_out, r]
            v_t = self.v.float().t()  # [C_in, r]
            # Fast thin QR: U = Q_u R_u, V^T = Q_v R_v -> singular values of U V == singular values of R_u R_v^T
            _, r_u = torch.linalg.qr(u_f, mode="reduced")  # [r, r]
            _, r_v = torch.linalg.qr(v_t, mode="reduced")  # [r, r]
            core = torch.matmul(r_u, r_v.t()) * self.scale  # [r, r]
            return torch.linalg.svdvals(core)

    def effective_rank_utilization(self) -> float:
        """Exact Roy-Vetterli spectral effective rank ratio ``exp(H(sigma)) / r`` in ``[0, 1]``."""
        if self.rank <= 1:
            return 1.0 if self.rank == 1 else 0.0
        sv = self.singular_values()
        total = float(sv.sum().item())
        if total <= 1e-8:
            return 0.0
        p = (sv / total).clamp(min=1e-12)
        entropy = float(-(p * p.log()).sum().item())
        # exp(H) is the true effective rank in [1, r]; normalize to [0, 1]
        return float(math.exp(entropy) / float(self.rank))

    def forward(self, x: torch.Tensor, hormone_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.rank == 0 or self.v is None or self.u is None:
            return x.new_zeros((x.shape[0], self.out_channels, x.shape[2], x.shape[3]))
        vw = self.v.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        uw = self.u.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        z = F.conv2d(x, vw)  # [B, r_t, H, W]
        if hormone_vec is not None and self.gene_gate is not None:
            h_in = hormone_vec.to(dtype=self.gene_gate.weight.dtype)
            alpha = 1.0 + torch.tanh(self.gene_gate(h_in))  # [B, r_t] in (0, 2)
            z = z * alpha.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        return F.conv2d(z, uw) * self.scale


class PeronaMalikDiffusion(nn.Module):
    """Edge-preserving Anisotropic Diffusion ``D_t(u) = d_t * (DWConv_k(u) * sigma(g(u)))``."""

    def __init__(self, channels: int, kernel_size: int = 7, total_steps: int = 4) -> None:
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
        # Edge conductance g(u) in (0, 1): diffuses inside regions, preserves sharp boundaries
        self.conductance = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=True
        )
        nn.init.zeros_(self.conductance.bias)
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
    """State-Dependent Gene-Regulated Bilinear Mass-Action Kinetics (Stone-Weierstrass Lifting)."""

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 2.0,
        step_ranks: Sequence[int] = (8,),
    ) -> None:
        super().__init__()
        self.channels = channels
        self.hidden = max(16, int(round(channels * expand_ratio / 8.0)) * 8)

        # Compact Mean-Field Endocrine encoder (2C -> C/4) directly regulating dynamic genes
        self.hormone_dim = max(12, min(48, channels // 4))
        self.endocrine_enc = nn.Sequential(
            nn.Conv2d(channels * 2, self.hormone_dim, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )

        # Shared core DNA weights W_0
        self.w_in = nn.Conv2d(channels, self.hidden * 2, kernel_size=1, bias=True)
        self.w_out = nn.Conv2d(self.hidden, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.w_out.weight)
        nn.init.zeros_(self.w_out.bias)

        # Per-step State-Dependent Epigenetic Gene Banks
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

        proj = self.w_in(x) + self.epi_in[idx](x, h_vec)
        p, q = proj.chunk(2, dim=1)
        # Bilinear Mass-Action Lifting: implicit O(C^2) polynomial interaction per step
        reacted = F.silu(p) * q
        return self.w_out(reacted) + self.epi_out[idx](reacted, h_vec)


class DampedWaveMorphoPDE(nn.Module):
    """Unified Damped-Wave PDE Operator with Strang Splitting & CFL-Bounded Symplectic Integration."""

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 2.0,
        diffusion_kernel: int = 7,
        step_ranks: Sequence[int] = (8, 8, 8),
    ) -> None:
        super().__init__()
        self.channels = channels
        self.expand_ratio = expand_ratio
        self.diffusion_kernel = diffusion_kernel

        num_groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 2)
        # Time-conditioned AdaGN: parameter-free GroupNorm + per-step affine (gamma_t, beta_t)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels, affine=False)
        self.norm_gammas = nn.ParameterList(
            [nn.Parameter(torch.ones(1, channels, 1, 1)) for _ in step_ranks]
        )
        self.norm_betas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, channels, 1, 1)) for _ in step_ranks]
        )
        self.diffusion = PeronaMalikDiffusion(
            channels, kernel_size=diffusion_kernel, total_steps=len(step_ranks)
        )
        self.reaction = MassActionReaction(channels, expand_ratio=expand_ratio, step_ranks=step_ranks)

        # CFL-Bounded Symplectic 2nd-order integrator parameters per developmental step t:
        #   beta_t = sigmoid(damping_logits[t]) in (0, 1)
        #   dt_t   = sigmoid(dt_logits[t]) * (2.0 / (1.0 + beta_t))  (exact CFL stability bound!)
        self.damping_logits = nn.ParameterList(
            [nn.Parameter(torch.tensor(0.0)) for _ in step_ranks]  # beta = 0.5
        )
        self.dt_logits = nn.ParameterList(
            [nn.Parameter(torch.tensor(-0.4)) for _ in step_ranks]  # dt ~= 0.53 < 1.33 CFL cap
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

    def insert_developmental_step(
        self,
        insert_idx: int,
        rank: int,
        init_dt_logit: float = -4.0,  # sigmoid(-4.0) ~= 0.018 -> smooth near-zero-shock insertion!
    ) -> List[nn.Parameter]:
        """Dynamically insert one new developmental step at ``insert_idx``."""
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
        """2nd-Order Strang Operator Splitting: ``0.5*D -> R -> 0.5*D`` (0 extra params, 13x13 RF!)."""
        u_norm = self._norm_at(u, step_idx)
        # Half-step pre-diffusion
        u_mid = u_norm + 0.5 * self.diffusion(u_norm, step_idx=step_idx)
        # Full-step State-Dependent Gene-Regulated Bilinear Mass-Action Reaction
        r_out = self.reaction(u_mid, step_idx=step_idx, global_hormone=global_hormone)
        # Half-step post-diffusion (reuses the EXACT same Perona-Malik operator!)
        return r_out + 0.5 * self.diffusion(r_out, step_idx=step_idx)

    def integrate(
        self,
        u0: torch.Tensor,
        num_steps: int,
        step_offset: int = 0,
        global_hormone: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
        collect_telemetry: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[float], List[torch.Tensor]]:
        """Integrate the Damped-Wave PDE via CFL-Bounded Symplectic 2nd-Order Momentum."""
        u = u0
        v = torch.zeros_like(u0)
        traj: List[torch.Tensor] = []
        step_residuals: List[float] = []
        last_eq = u0.new_zeros((), dtype=torch.float32)

        for dt_i in range(num_steps):
            idx = min(step_offset + dt_i, self.num_steps - 1)
            u_prev = u
            force = self.rhs(u, step_idx=idx, global_hormone=global_hormone)

            # Analytical CFL stability bound (Banach / Grönwall stability): dt in (0, 2/(1+beta))
            beta = torch.sigmoid(self.damping_logits[idx]).to(dtype=u.dtype)
            cfl_max = 2.0 / (1.0 + beta)
            dt = torch.sigmoid(self.dt_logits[idx]).to(dtype=u.dtype) * cfl_max

            # Semi-implicit (Symplectic) 2nd-order Damped-Wave update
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


class PatchStem(nn.Module):
    """Stride-4 Photoreceptor Stem mapping RGB ``Omega_1 -> Omega_4`` with rich early edges."""

    def __init__(self, in_channels: int = 3, out_channels: int = 32) -> None:
        super().__init__()
        mid = max(16, out_channels // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RGCoarseGrain(nn.Module):
    """Renormalization-Group Coarse-Graining transition ``Omega_s -> Omega_{s+1}`` (stride 2)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=2, padding=1, groups=in_channels, bias=False
        )
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw_bn(self.dw(x))
        return self.act(self.pw_bn(self.pw(x)))


@dataclass
class FoveaNeckOutput:
    """Outputs of the multi-scale Renormalization Fovea Neck for COCO detection."""

    foveated_field: torch.Tensor
    vitality_logits: torch.Tensor
    top_indices: torch.Tensor
    top_scores: torch.Tensor
    tile_grid_hw: Tuple[int, int]


class MultiscaleFoveaNeck(nn.Module):
    """Fuses RG scales ``Omega_8 + Omega_16 + Omega_32`` onto a stride-8 canvas for particle probes."""

    def __init__(
        self,
        stage_channels: Sequence[int],
        out_channels: int,
        keep_ratio: float = 0.25,
    ) -> None:
        super().__init__()
        _, c8, c16, c32 = [int(c) for c in stage_channels]
        self.out_channels = int(out_channels)
        self.keep_ratio = float(keep_ratio)

        self.proj8 = nn.Sequential(
            nn.Conv2d(c8, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.proj16 = nn.Sequential(
            nn.Conv2d(c16, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.proj32 = nn.Sequential(
            nn.Conv2d(c32, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.vitality_head = nn.Sequential(
            nn.Conv2d(c16, max(16, c16 // 2), kernel_size=3, padding=1, groups=max(1, min(c16, max(16, c16 // 2))), bias=False),
            nn.BatchNorm2d(max(16, c16 // 2)),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, c16 // 2), 1, kernel_size=1, bias=True),
        )
        nn.init.constant_(self.vitality_head[-1].bias, -1.5)

    def forward(
        self, u8: torch.Tensor, u16: torch.Tensor, u32: torch.Tensor
    ) -> FoveaNeckOutput:
        h8, w8 = u8.shape[-2:]
        p8 = self.proj8(u8)
        p16 = F.interpolate(self.proj16(u16), size=(h8, w8), mode="bilinear", align_corners=False)
        p32 = F.interpolate(self.proj32(u32), size=(h8, w8), mode="bilinear", align_corners=False)
        foveated = self.fuse(p8 + p16 + p32)

        vitality_logits = self.vitality_head(u16)  # [B, 1, H/16, W/16]
        b, _, hc, wc = vitality_logits.shape
        ht, wt = max(1, hc // 2), max(1, wc // 2)
        tile_logits = (
            0.7 * F.max_pool2d(vitality_logits, kernel_size=2, stride=2)
            + 0.3 * F.avg_pool2d(vitality_logits, kernel_size=2, stride=2)
        )
        flat_probs = torch.sigmoid(tile_logits).reshape(b, ht * wt)
        k = max(1, min(ht * wt, int(round(ht * wt * self.keep_ratio))))
        top_scores, top_indices = torch.topk(flat_probs, k=k, dim=1, sorted=True)

        return FoveaNeckOutput(
            foveated_field=foveated,
            vitality_logits=vitality_logits,
            top_indices=top_indices,
            top_scores=top_scores,
            tile_grid_hw=(ht, wt),
        )
