"""Core Living Brain Dynamics (v5 — Multi-Hypothesis Debate + 2D Continuous RoPE + PonderNet):
  1. apply_2d_rope                  — Exact 2D Continuous Rotary Position Embedding (Grid Cells)
  2. SinusoidalTimeFiLM             — Continuous tick modulation (zero collapse at T=8..32)
  3. KuramotoOscillatorSheet        — Mexican-Hat Generalized Kuramoto on S^{d-1} (cuDNN fast)
  4. TripartiteLivingMemory         — Zero-backprop contractive Three-Factor Fast-Weight memory M_t
  5. PyramidalCorticalColumn        — V4 (14x14) Basal x Apical Predictive Coding + Bayesian VFE
  6. MultiHypothesisDebateCortex    — M competing hypotheses + 2D-RoPE High-Res Foveal Cross-Attn
                                      + Saccade-Conditioned Predictive Falsification E_m
                                      + Joint Flash SDPA Debate over [M Hypotheses + 49 IT Columns]
  7. PonderHaltingGate              — Differentiable adaptive halting policy (non-fixed T!)
  8. LivingCorticalCycle            — Unified System 2 thought tick (100% zero-padded cuDNN fast)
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
    """Create 2D continuous RoPE angular frequencies for coordinates in [-1, 1]^2.

    Requires ``head_dim % 4 == 0`` (half channels encode x, half encode y).
    Scaled by ``pi`` so unit-range spatial displacements span full phase rotations.
    """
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
        coords: ``[B, N, 2]`` continuous 2D positions ``(x, y)`` in ``[-1, 1]^2``.
        inv_freq: ``[D_h // 4]`` frequency vector from ``build_2d_rope_freqs``.

    Inner product satisfies ``<RoPE(q_i, p_i), RoPE(k_j, p_j)> = <q_i, R(p_j - p_i) k_j>``,
    encoding exact relative geometry between heterogeneous Fovea, IT, and Hypothesis tokens!
    """
    orig_dtype = x.dtype
    freqs = inv_freq.to(device=x.device, dtype=torch.float32)  # [D_h // 4]
    c = coords.float()  # [B, N, 2]
    ang_x = c[..., 0:1] * freqs  # [B, N, D_h // 4]
    ang_y = c[..., 1:2] * freqs  # [B, N, D_h // 4]
    angles = torch.cat([ang_x, ang_y], dim=-1)  # [B, N, D_h // 2]

    cos = torch.cos(angles).unsqueeze(1).to(dtype=orig_dtype)  # [B, 1, N, D_h // 2]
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
        hid = 64
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.SiLU(inplace=True),
            nn.Linear(hid, 2 * v4_dim + 2 * it_dim),
        )
        # Zero-init final projection -> exact identity at initialization!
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
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [2*num_freqs]
        raw = 0.5 * torch.tanh(self.mlp(emb.to(dtype=self.mlp[0].weight.dtype)).float())
        d4, di = self.v4_dim, self.it_dim
        v4_s = raw[:d4].view(1, d4, 1, 1).to(dtype=dtype)
        v4_b = raw[d4 : 2 * d4].view(1, d4, 1, 1).to(dtype=dtype)
        it_s = raw[2 * d4 : 2 * d4 + di].view(1, di, 1, 1).to(dtype=dtype)
        it_b = raw[2 * d4 + di :].view(1, di, 1, 1).to(dtype=dtype)
        return v4_s, v4_b, it_s, it_b


class KuramotoOscillatorSheet(nn.Module):
    """Mexican-Hat Generalized Kuramoto vector oscillators evolving on unit spheres S^{d_osc - 1}.

    Strictly zero-padded depthwise Conv2d enables full cuDNN fusion (no slow replicate-pad
    atomicAdd backward), while preserving exact norm conservation ||phi||_2 = 1 forever.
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
        # Mexican-Hat global inhibition prevents global phase collapse (R -> 1.0)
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
    """V4 (14x14) Two-Compartment Basal x Apical Predictive-Coding Cortical Sheet.

    - Exact Bayesian Variational Free Energy VFE = 0.5*(Pi*e^2 + log(Pi_max/Pi)) >= 0
      prevents ACh precision collapse (Pi -> 0).
    - Zero-padded cuDNN-fast depthwise 7x7 wave + Lyapunov damped Pre-Norm ODE.
    """

    def __init__(
        self,
        cortical_dim: int,
        osc_channels: int,
        kernel_size: int = 7,
        mlp_ratio: float = 1.25,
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

        # Compact phase projection + zero-padded cuDNN-fast 7x7 lateral wave + GRN MLP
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

        # Apical Calcium-Spike Coincidence Gate (multiplicative gain in [0.5, 1.5])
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

        basal_x = u_n + 0.45 * pred_error + 0.35 * basal_sensory + 0.25 * self.phi_proj(phi.to(dtype=u_prev.dtype))
        basal_lat = self.basal_mlp(self.basal_norm(basal_x + self.basal_dw(basal_x)))

        coincidence = 1.0 + 0.5 * self.apical_gate(u_hat)
        drive = coincidence * basal_lat

        bounded_drive = (3.0 * torch.tanh(drive.float() / 3.0)).to(dtype=u_prev.dtype)
        dt = (0.05 + 0.35 * torch.sigmoid(self.raw_leak)).to(dtype=u_prev.dtype)
        u_next = 0.90 * u_prev + dt * bounded_drive

        delta_norm = (u_next.float() - u_prev.float()).pow(2).mean(dim=(-3, -2, -1)).sqrt()
        return u_next, pred_error, spatial_surprise, free_energy, delta_norm


class MultiHypothesisDebateCortex(nn.Module):
    """System 2 Multi-Hypothesis Latent Debate Workspace with 2D Continuous RoPE Grid Cells.

    Unifies three frontier mechanisms in 100% Flash SDPA:
      1. Pha A — Hypothesis-Driven 2D-RoPE Cross-Attention into exclusive High-Res Fovea tokens:
         Each hypothesis H_m queries K=36 fine detail tokens knowing exact relative positions
         (p_k - p_m), retrieving hypothesis-specific fine evidence ev_m and updating its live
         2D spatial gaze centroid p_m^{(t)} and saccade displacement Delta p_m.
      2. Pha B — Saccade-Conditioned Predictive Falsification (Popper/Bayes):
         Each hypothesis predicts expected fine evidence from (H_m, Delta p_m, p_m^{(t)});
         JEPA cosine falsification energy E_m scores how well H_m explains visual reality,
         updating competitive reliability weights w_m = softmax(-E_m / tau + conf_m).
      3. Pha C — Joint 2D-RoPE Latent Debate Flash Self-Attention over [M Hypotheses + 49 IT Cols]:
         Single Flash SDPA kernel where hypotheses debate each other & 49 IT columns using
         exact relative 2D geometry (p_i - p_j), followed by Lyapunov-bounded damped ODEs.
    """

    def __init__(
        self,
        cortical_dim: int,
        it_dim: int,
        num_hypotheses: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 1.35,
        debate_temp: float = 0.50,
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

        # Exact 2D Continuous RoPE Grid-Cell frequencies (0 trainable params!)
        self.register_buffer("rope_freqs", build_2d_rope_freqs(self.head_dim), persistent=False)

        # Learnable diverse initial hypothesis prototypes & quadrant-spread initial anchors
        self.hyp_prototypes = nn.Parameter(torch.randn(1, num_hypotheses, it_dim) * 0.04)
        angles = torch.linspace(0.0, 2.0 * math.pi, num_hypotheses + 1)[:-1] + (math.pi / 4.0)
        init_pos = 0.35 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # [M, 2]
        self.register_buffer("init_hyp_pos", init_pos.unsqueeze(0), persistent=False)

        # Bottom-Up V4 (14x14) -> IT (7x7) bridge (cuDNN zero-padded)
        self.bu_bridge = nn.Sequential(
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, stride=2, padding=1, groups=cortical_dim, bias=False),
            nn.Conv2d(cortical_dim, it_dim, kernel_size=1, bias=False),
            RMSNorm2d(it_dim),
        )

        # Top-Down Apical Bridge: IT (7x7) + Winning Hypothesis + Memory -> V4 (14x14)
        self.td_bridge = nn.Sequential(
            nn.Conv2d(it_dim, cortical_dim, kernel_size=1, bias=False),
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, padding=1, groups=cortical_dim, bias=False),
            RMSNorm2d(cortical_dim),
        )

        # --- Pha A: Hypothesis-Driven 2D-RoPE Cross-Attention into High-Res Fovea Tokens ---
        self.fov_q_norm = nn.LayerNorm(it_dim)
        self.fov_kv_norm = nn.LayerNorm(it_dim)
        self.fov_q = nn.Linear(it_dim, it_dim, bias=False)
        self.fov_k = nn.Linear(it_dim, it_dim, bias=False)
        self.fov_v = nn.Linear(it_dim, it_dim, bias=False)
        self.fov_out = nn.Linear(it_dim, it_dim, bias=False)
        nn.init.normal_(self.fov_out.weight, std=0.06)

        # --- Pha B: Saccade-Conditioned Predictive Falsification E_m & Confidence ---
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

        # --- Pha C: Joint 2D-RoPE Latent Debate Flash Self-Attention ([M Hyps + 49 IT Cols]) ---
        self.debate_norm = nn.LayerNorm(it_dim)
        self.debate_qkv = nn.Linear(it_dim, it_dim * 3, bias=False)
        self.debate_out = nn.Linear(it_dim, it_dim, bias=False)
        nn.init.normal_(self.debate_out.weight, std=0.02)

        # Compact spatial ConvNeXt + GRN refinement on 7x7 IT sheet (zero-padded!)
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

        # Hypothesis Debate FFN + Lyapunov damped ODE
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

    def init_state(self, u0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Initialize 7x7 IT cortex, M hypotheses H_0, initial 2D centroids p_0, and uniform weights w_0."""
        b = u0.shape[0]
        z_it = self.bu_bridge(u0)  # [B, it_dim, 7, 7]
        gist = z_it.mean(dim=(-2, -1), keepdim=False).unsqueeze(1)  # [B, 1, it_dim]
        hyps = gist + self.hyp_prototypes.to(dtype=z_it.dtype)  # [B, M, it_dim]
        hyp_pos = self.init_hyp_pos.to(device=u0.device, dtype=torch.float32).expand(b, -1, -1).clone()
        hyp_w = torch.full((b, self.num_hypotheses), 1.0 / self.num_hypotheses, device=u0.device, dtype=torch.float32)
        return z_it, hyps, hyp_pos, hyp_w

    def top_down_predict(
        self,
        z_it: torch.Tensor,
        h_consensus: torch.Tensor,
        mem_prior: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Project IT spatial field + Winning Hypothesis + Fast Memory top-down into V4 Apical u_hat."""
        ctx = (0.25 * h_consensus + 0.30 * mem_prior).unsqueeze(-1).unsqueeze(-1)
        z_up = F.interpolate(z_it + ctx, size=target_hw, mode="bilinear", align_corners=False)
        return self.td_bridge(z_up)

    def attend_fovea_and_falsify(
        self,
        hyps: torch.Tensor,
        hyp_pos_prev: torch.Tensor,
        fovea_tokens: torch.Tensor,
        fovea_coords: torch.Tensor,
        fovea_gates: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pha A + Pha B: 2D-RoPE Cross-Attention into exclusive high-res fovea + Falsification E_m.

        Returns:
            ``(ev_m [B, M, D], hyp_pos_next [B, M, 2], hyp_attn [B, M, K],
               hyp_energy [B, M], hyp_weights [B, M], saccade_disp [B, M, 2])``
        """
        b, m, d = hyps.shape
        k = fovea_tokens.shape[1]

        qn = self.fov_q_norm(hyps)
        kvn = self.fov_kv_norm(fovea_tokens)

        q = self.fov_q(qn).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, M, Dh]
        kk = self.fov_k(kvn).view(b, k, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, K, Dh]
        vv = self.fov_v(kvn).view(b, k, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply exact 2D Continuous RoPE -> attention depends strictly on (p_k - p_m)!
        q_rot = apply_2d_rope(q, hyp_pos_prev, self.rope_freqs)
        k_rot = apply_2d_rope(kk, fovea_coords, self.rope_freqs)

        # Include differentiable fovea priority gate as subtle attention bias
        gate_bias = (0.35 * torch.log(fovea_gates.float().clamp(min=1e-4))).view(b, 1, 1, k)
        logits = torch.matmul(q_rot.float(), k_rot.float().transpose(-2, -1)) * self.scale + gate_bias
        attn_heads = F.softmax(logits, dim=-1)  # [B, H, M, K] FP32
        ev = torch.matmul(attn_heads.to(dtype=vv.dtype), vv).transpose(1, 2).contiguous().view(b, m, d)
        ev_m = self.fov_out(ev)  # [B, M, D]

        # Exact continuous 2D spatial centroid where each hypothesis is looking now
        alpha = attn_heads.mean(dim=1)  # [B, M, K] FP32
        hyp_pos_next = torch.matmul(alpha, fovea_coords.float()).clamp(-0.95, 0.95)  # [B, M, 2]
        saccade_disp = hyp_pos_next - hyp_pos_prev.float()  # [B, M, 2]

        # Pha B: Saccade-Conditioned Predictive Falsification (Grid-Cell Popper/Bayes Check!)
        pred_in = torch.cat(
            [hyps, saccade_disp.to(dtype=hyps.dtype), hyp_pos_next.to(dtype=hyps.dtype)],
            dim=-1,
        )
        ev_pred = self.falsify_pred(pred_in)  # [B, M, D]
        ep_n = F.normalize(ev_pred.float(), p=2, dim=-1, eps=1e-5)
        ev_n = F.normalize(ev_m.detach().float(), p=2, dim=-1, eps=1e-5)
        hyp_energy = (2.0 - 2.0 * (ep_n * ev_n).sum(dim=-1)).clamp(0.0, 4.0)  # [B, M]

        # Bayesian hypothesis reliability weights (lower falsification error E_m -> higher weight w_m!)
        conf_bias = self.hyp_conf_head(torch.cat([hyps, ev_m], dim=-1)).squeeze(-1).float()  # [B, M]
        debate_logits = -hyp_energy / max(self.debate_temp, 0.1) + conf_bias
        hyp_weights = F.softmax(debate_logits, dim=-1)  # [B, M] FP32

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
        z_in = z_prev + 0.40 * bu + 0.25 * ev_win.unsqueeze(-1).unsqueeze(-1) + 0.25 * mem_sp
        if time_scale is not None and time_shift is not None:
            z_in = z_in * (1.0 + time_scale) + time_shift

        # Inject evidence + competition weight modulation + posterior memory into each hypothesis
        w_mod = (0.5 + m * hyp_weights).clamp(0.4, 2.0).unsqueeze(-1).to(dtype=hyps_prev.dtype)
        h_in = hyps_prev + 0.45 * (ev_m * w_mod) + 0.25 * mem_post.unsqueeze(1)
        if time_scale is not None and time_shift is not None:
            h_in = h_in * (1.0 + time_scale.squeeze(-1).squeeze(-1).unsqueeze(1)) + time_shift.squeeze(-1).squeeze(-1).unsqueeze(1)

        # Concatenate [M Hypotheses | 49 IT Spatial Columns] + exact 2D coordinates
        it_tokens = z_in.flatten(2).transpose(1, 2)  # [B, 49, C]
        joint_tokens = torch.cat([h_in, it_tokens], dim=1)  # [B, M + 49, C]
        it_coords = self._grid_coords(h, w, z_prev.device).expand(b, -1, -1)  # [B, 49, 2]
        joint_coords = torch.cat([hyp_pos_next, it_coords], dim=1)  # [B, M + 49, 2]

        # Single fused Flash SDPA kernel with exact 2D Continuous RoPE!
        n_tot = m + n_it
        jn = self.debate_norm(joint_tokens)
        qkv = self.debate_qkv(jn).view(b, n_tot, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, N, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = apply_2d_rope(q, joint_coords, self.rope_freqs)
        k = apply_2d_rope(k, joint_coords, self.rope_freqs)

        attn_out = F.scaled_dot_product_attention(q, k, v)  # FlashAttention / cuDNN SDPA!
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n_tot, c)
        joint_post = joint_tokens + self.debate_out(attn_out)

        h_debated = joint_post[:, :m, :]  # [B, M, C]
        z_debated = joint_post[:, m:, :].transpose(1, 2).contiguous().view(b, c, h, w)  # [B, C, 7, 7]

        # Spatial 5x5 ConvNeXt + GRN refinement on IT + Lyapunov damped ODE
        zn = self.it_pre_norm(z_debated)
        delta_z = self.it_mlp(self.it_norm(zn + self.it_dw(zn)))
        bounded_z = (3.0 * torch.tanh(delta_z.float() / 3.0)).to(dtype=z_prev.dtype)
        dt_z = (0.10 + 0.35 * torch.sigmoid(self.raw_it_dt)).to(dtype=z_prev.dtype)
        z_next = 0.90 * z_prev + dt_z * bounded_z

        # Hypothesis FFN + Lyapunov damped ODE
        delta_h = self.hyp_ffn(self.hyp_ffn_norm(h_debated))
        bounded_h = (3.0 * torch.tanh(delta_h.float() / 3.0)).to(dtype=hyps_prev.dtype)
        dt_h = (0.12 + 0.38 * torch.sigmoid(self.raw_hyp_dt)).to(dtype=hyps_prev.dtype)
        hyps_next = 0.88 * hyps_prev + dt_h * bounded_h

        return z_next, hyps_next


class PonderHaltingGate(nn.Module):
    """Differentiable PonderNet Halting Gate (learns input-dependent dynamic thinking depth!)."""

    def __init__(self, it_dim: int) -> None:
        super().__init__()
        # Takes [h_consensus (D), dominance_margin, min_E, mean_E, vfe, certainty, tick_sin, tick_cos]
        in_dim = it_dim + 7
        hid = max(48, it_dim // 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.SiLU(inplace=True),
            nn.Linear(hid, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -1.25)  # init h_t ~= 0.22 -> encourages multi-tick exploration!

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
        return torch.sigmoid(logit).clamp(1e-4, 1.0 - 1e-4)  # [B] FP32


class LivingCorticalCycle(nn.Module):
    """Unified System 2 Living Thought Tick (v5):
    Asymmetric High-Res Multi-Glance Fovea + 2D Continuous RoPE Multi-Hypothesis Debate +
    Saccade-Conditioned Falsification + Kuramoto Phase Binding + Zero-Backprop Fast Memory.
    """

    def __init__(self, cfg: LivingCortexConfig) -> None:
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
            num_hypotheses=cfg.num_hypotheses,
            num_heads=cfg.it_num_heads,
            mlp_ratio=cfg.it_mlp_ratio,
            debate_temp=cfg.debate_temp,
        )
        self.halt_gate = PonderHaltingGate(it_dim=cfg.it_dim)

        # Ultra-light Priority Salience Combiner (replaces 0.132G Conv3x3 Thalamus -> 0.002G!)
        self.w_s1 = nn.Parameter(torch.tensor(0.50))
        self.w_surprise = nn.Parameter(torch.tensor(0.65))
        self.w_boundary = nn.Parameter(torch.tensor(0.35))
        self.w_ior = nn.Parameter(torch.tensor(0.45))

        # Phase-synchronized spatial readout on V4
        self.sync_attn_conv = nn.Conv2d(cfg.cortical_dim + 1, 1, kernel_size=1)

        # Dopamine neuromodulator gain/threshold
        self.da_gain = nn.Parameter(torch.tensor(1.5))
        self.da_bias = nn.Parameter(torch.tensor(0.0))

    def compute_priority_map(
        self,
        s1_salience: torch.Tensor,
        spatial_surprise: torch.Tensor,
        sync_map: torch.Tensor,
        ior_map: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 14x14 foveal priority score map combining S1 ambiguity, V4 surprise, phase boundaries, and IOR."""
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
        hyp_pos_prev: torch.Tensor,
        hyp_w_prev: torch.Tensor,
        phi_prev: torch.Tensor,
        mem_prev: torch.Tensor,
        ior_prev: torch.Tensor,
        v4_sensory_base: torch.Tensor,
        s1_salience: torch.Tensor,
        fovea_tokens: torch.Tensor,
        fovea_coords: torch.Tensor,
        fovea_gates: torch.Tensor,
        lesion_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute one complete System 2 Multi-Hypothesis Debate & Predictive Coding tick."""
        b = u_prev.shape[0]
        dtype = u_prev.dtype
        device = u_prev.device

        # 0. Continuous Sinusoidal Time FiLM (scales cleanly to arbitrary T!)
        v4_ts, v4_tb, it_ts, it_tb = self.time_film(tick_idx, device=device, dtype=dtype)

        # 1. Causal Prior Recall from fast synapses M_{t-1} & Top-Down Apical Prediction IT -> V4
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

        # 4. Pha A + Pha B: 2D-RoPE Multi-Hypothesis Cross-Attention into exclusive High-Res Fovea
        #    + Saccade-Conditioned Predictive Falsification E_m -> Bayesian weights w_m
        ev_m, hyp_pos_next, hyp_attn, hyp_energy, hyp_weights, saccade_disp = self.debate.attend_fovea_and_falsify(
            hyps=hyps_prev,
            hyp_pos_prev=hyp_pos_prev,
            fovea_tokens=fovea_tokens,
            fovea_coords=fovea_coords,
            fovea_gates=fovea_gates,
        )

        # Winning hypothesis energy & evidence for Dopamine + Fast Memory update
        pc_fovea_loss = (hyp_energy * hyp_weights).sum(dim=-1)  # [B] weighted falsification error
        ev_win = (ev_m.float() * hyp_weights.unsqueeze(-1)).sum(dim=1).to(dtype=dtype)

        # 5. Dopamine surprise neuromodulator -> local Three-Factor Fast Memory update
        surp_scalar = spatial_surprise.mean(dim=(-3, -2, -1))
        da_gate = torch.sigmoid(self.da_gain.float() * torch.log1p(surp_scalar + pc_fovea_loss) + self.da_bias.float())
        mem_next, mem_error = self.memory.update(mem_prev, h_prev_cons, ev_win, da_gate)

        # 6. Posterior Recall from updated M_t -> Pha C: Joint 2D-RoPE Flash Self-Attention Debate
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

        # Consensus semantic representation (winning hypotheses + IT spatial summary)
        h_win = (hyps_next.float() * hyp_weights.unsqueeze(-1)).sum(dim=1).to(dtype=dtype)
        h_it = z_next.float().mean(dim=(-2, -1)).to(dtype=dtype)
        h_next = 0.55 * h_win + 0.45 * h_it

        # 7. Phase-synchronized V4 pooling & next priority map
        pool_logits = self.sync_attn_conv(torch.cat([u_next, sync_map.to(dtype=dtype)], dim=1)).float()
        pool_w = F.softmax(pool_logits.view(b, -1), dim=-1).view(b, 1, u_next.shape[2], u_next.shape[3])
        u_pooled = (u_next.float() * pool_w).sum(dim=(-2, -1)).to(dtype=dtype)

        # Winning gaze summary (cx, cy, spread) for backward-compatible telemetry
        gaze_center = (hyp_pos_next * hyp_weights.unsqueeze(-1)).sum(dim=1)  # [B, 2]
        spread = (
            ((hyp_pos_next - gaze_center.unsqueeze(1)).pow(2).sum(dim=-1) * hyp_weights).sum(dim=-1).sqrt()
        ).clamp(self.cfg.fovea_min_scale, self.cfg.fovea_max_scale)
        gaze_summary = torch.cat([gaze_center, spread.unsqueeze(-1)], dim=-1)  # [B, 3]

        next_priority = self.compute_priority_map(s1_salience, spatial_surprise, sync_map, ior_prev)
        salience_prob = F.softmax(next_priority.view(b, -1) / max(self.cfg.gaze_temp, 0.2), dim=-1).view(
            b, 1, u_next.shape[2], u_next.shape[3]
        )

        return {
            "u": u_next,
            "z_it": z_next,
            "hyps": hyps_next,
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
            "priority_map": next_priority,
            "salience_map": salience_prob,
        }
