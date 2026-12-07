"""Continuous 3-Scale SPH Image Field Encoder for LagNet.

Runs ONCE per image to construct a sharp, alias-free 3-scale continuous visual
environment I(x) inspired by Smoothed Particle Hydrodynamics (SPH):
  - ``fine_field``   : [B, field_dim, H/8,  W/8 ]  (28x28 high-res texture & edge field)
  - ``mid_field``    : [B, field_dim, H/16, W/16]  (14x14 mid-level part field)
  - ``coarse_field`` : [B, field_dim, H/32, W/32]  (7x7 full-receptive-field semantic field)
  - ``potential``    : [B, 1,         H/16, W/16]  (scalar boundary/object potential U(x))
  - ``grad_potential``: [B, 2,        H/16, W/16]  (normalized spatial force grad_x U(x))

Including the low-FLOP 7x7 stage-4 field guarantees 100% spatial pixel coverage
at t=0 (exact Nyquist match for N_0 = 7x7 = 49 particles, zero point-sampling
aliasing) while 28x28 & 14x14 supply sub-pixel detail wherever particles advect!
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm2d(nn.Module):
    """BF16/FP32-safe channel-wise RMSNorm for 2D feature fields."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + self.eps)
        out = xf * rms * self.weight.float() + self.bias.float()
        return out.to(dtype=orig_dtype)


class _SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel gain control."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(-2, -1), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(s), inplace=True)))
        return x * w


class _ConvBNAct(nn.Module):
    """Stationary 1-pass Conv2d + BatchNorm2d + SiLU (strictly zero-padded for cuDNN)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _SepDownsample(nn.Module):
    """Fast depthwise-separable stride-2 downsampler (minimal params & FLOPs)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=2,
            padding=kernel_size // 2,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn2(self.pw(self.act(self.bn1(self.dw(x))))))


class _SepConvRes(nn.Module):
    """Zero-expansion depthwise-separable residual block for high-res 56x56 V1."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        return x + self.bn2(self.pw(h))


class _InvertedResSE(nn.Module):
    """Compact inverted residual block with SE & BatchNorm2d for sharp multi-scale fields."""

    def __init__(self, channels: int, expand: float = 1.75, kernel_size: int = 3) -> None:
        super().__init__()
        hidden = int(round(channels * expand))
        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.dw = nn.Conv2d(
            hidden,
            hidden,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(hidden)
        self.se = _SEBlock(hidden, reduction=4)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.pw1(x)))
        h = self.se(self.act(self.bn2(self.dw(h))))
        return x + self.bn3(self.pw2(h))


class ImageFieldEncoder(nn.Module):
    """1-Pass Continuous 3-Scale SPH Image Field I(x) for Lagrangian Particles.

    Constructs a 4-stage visual pyramid (V1@56 -> V2@28 -> V4@14 -> V5@7) and
    projects the three active sensing scales (28x28, 14x14, 7x7) into a unified
    continuous field queried by advecting visual particles.
    """

    def __init__(
        self,
        v1_dim: int = 32,
        v2_dim: int = 64,
        v4_dim: int = 128,
        v5_dim: int = 200,
        fine_field_dim: int = 48,
        mid_field_dim: int = 80,
        coarse_field_dim: int = 160,
    ) -> None:
        super().__init__()
        self.v1_dim = v1_dim
        self.v2_dim = v2_dim
        self.v4_dim = v4_dim
        self.v5_dim = v5_dim
        self.fine_field_dim = fine_field_dim
        self.mid_field_dim = mid_field_dim
        self.coarse_field_dim = coarse_field_dim
        self.sensed_dim = fine_field_dim + mid_field_dim + coarse_field_dim
        c0 = max(20, v1_dim // 2)

        # Stage 1: Low-bandwidth 56x56 stem (H/4)
        self.v1_stage = nn.Sequential(
            _ConvBNAct(3, c0, kernel_size=3, stride=2),
            _ConvBNAct(c0, v1_dim, kernel_size=3, stride=2),
            _SepConvRes(v1_dim, kernel_size=3),
        )

        # Stage 2: Sharp 28x28 fine-detail field (H/8)
        self.v2_stage = nn.Sequential(
            _ConvBNAct(v1_dim, v2_dim, kernel_size=3, stride=2),
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=3),
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=5),
        )

        # Stage 3: Deep 14x14 mid-level part field (H/16)
        self.v4_stage = nn.Sequential(
            _ConvBNAct(v2_dim, v4_dim, kernel_size=3, stride=2),
            _InvertedResSE(v4_dim, expand=2.0, kernel_size=3),
            _InvertedResSE(v4_dim, expand=2.0, kernel_size=5),
            _InvertedResSE(v4_dim, expand=2.0, kernel_size=5),
        )

        # Stage 4: Full-image semantic 7x7 field (H/32, ultra-low FLOPs ~0.05G!)
        self.v5_stage = nn.Sequential(
            _SepDownsample(v4_dim, v5_dim, kernel_size=3),
            _InvertedResSE(v5_dim, expand=1.5, kernel_size=5),
            _InvertedResSE(v5_dim, expand=1.5, kernel_size=5),
            _InvertedResSE(v5_dim, expand=1.5, kernel_size=5),
        )

        # Asymmetric 3-Scale Continuous SPH Field Projections (preserves V5 semantic bandwidth!)
        self.proj_fine = nn.Sequential(
            nn.Conv2d(v2_dim, fine_field_dim, kernel_size=1, bias=False),
            RMSNorm2d(fine_field_dim),
        )
        self.proj_mid = nn.Sequential(
            nn.Conv2d(v4_dim, mid_field_dim, kernel_size=1, bias=False),
            RMSNorm2d(mid_field_dim),
        )
        self.proj_coarse = nn.Sequential(
            nn.Conv2d(v5_dim, coarse_field_dim, kernel_size=1, bias=False),
            RMSNorm2d(coarse_field_dim),
        )

        # Scalar object/boundary potential field U(x) on H/16
        pot_mid = max(24, v4_dim // 4)
        self.potential_head = nn.Sequential(
            nn.Conv2d(v4_dim, pot_mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(pot_mid, 1, kernel_size=1),
        )

    @staticmethod
    def compute_grad_potential(potential: torch.Tensor) -> torch.Tensor:
        """Compute scale-normalized central-difference spatial gradient grad_x U(x) -> [B, 2, H, W]."""
        u = potential.float()
        u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (u_pad[:, :, 1:-1, 2:] - u_pad[:, :, 1:-1, :-2])
        gy = 0.5 * (u_pad[:, :, 2:, 1:-1] - u_pad[:, :, :-2, 1:-1])
        grad = torch.cat([gx, gy], dim=1)
        rms = grad.pow(2).mean(dim=(-3, -2, -1), keepdim=True).sqrt().clamp(min=1e-4)
        return grad / rms

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode image once into 3-scale continuous fields & boundary force field."""
        v1 = self.v1_stage(images)
        v2 = self.v2_stage(v1)
        v4 = self.v4_stage(v2)
        v5 = self.v5_stage(v4)

        fine_field = self.proj_fine(v2)
        mid_field = self.proj_mid(v4)
        coarse_field = self.proj_coarse(v5)
        potential = self.potential_head(v4)
        grad_potential = self.compute_grad_potential(potential)

        return {
            "v1": v1,
            "v2": v2,
            "v4": v4,
            "v5": v5,
            "fine_field": fine_field,
            "mid_field": mid_field,
            "coarse_field": coarse_field,
            "potential": potential,
            "grad_potential": grad_potential,
        }

    @staticmethod
    def sample_fields(
        fine_field: torch.Tensor,
        mid_field: torch.Tensor,
        coarse_field: torch.Tensor,
        grad_potential: torch.Tensor,
        coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bilinearly sample 3-scale SPH features & boundary gradient at continuous particle coords.

        Args:
            fine_field: ``[B, C_f, H/8, W/8]`` (28x28 high-res texture field).
            mid_field: ``[B, C_f, H/16, W/16]`` (14x14 mid-level part field).
            coarse_field: ``[B, C_f, H/32, W/32]`` (7x7 full-receptive-field semantic field).
            grad_potential: ``[B, 2, H/16, W/16]`` FP32 normalized boundary force field.
            coords: ``[B, N, 2]`` continuous particle positions in ``[-1, 1]^2``.

        Returns:
            ``(sensed [B, N, 3 * C_f], grad_u [B, N, 2])``.
        """
        grid = coords.clamp(-0.98, 0.98).unsqueeze(2)  # [B, N, 1, 2]
        grid_f = grid.to(dtype=fine_field.dtype)
        s_fine = F.grid_sample(
            fine_field, grid_f, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(-1).transpose(1, 2)
        s_mid = F.grid_sample(
            mid_field, grid_f, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(-1).transpose(1, 2)
        s_coarse = F.grid_sample(
            coarse_field, grid_f, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(-1).transpose(1, 2)
        grad_u = F.grid_sample(
            grad_potential.float(), grid.float(), mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(-1).transpose(1, 2)
        sensed = torch.cat([s_fine, s_mid, s_coarse], dim=-1).contiguous()
        return sensed, grad_u.contiguous()

    @staticmethod
    def splat_particles(
        states: torch.Tensor,
        coords: torch.Tensor,
        masses: torch.Tensor,
        grid_hw: Tuple[int, int],
        sigma: float = 0.22,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiably scatter Lagrangian particles back onto a 2D Eulerian grid (for detection)."""
        b, _, d = states.shape
        h, w = grid_hw
        device = states.device
        ly = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
        lx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ly, lx, indexing="ij")
        grid_pts = torch.stack([gx, gy], dim=-1).view(1, h * w, 2)

        diff = grid_pts.unsqueeze(2) - coords.float().unsqueeze(1)
        dist2 = diff.pow(2).sum(dim=-1)
        inv_2s2 = 1.0 / (2.0 * sigma * sigma + 1e-6)
        weights = torch.exp(-dist2 * inv_2s2) * masses.float().unsqueeze(1)

        density = weights.sum(dim=-1, keepdim=True)
        norm_w = weights / (density + 1e-5)
        splat = torch.bmm(norm_w, states.float())

        splat_2d = splat.transpose(1, 2).contiguous().view(b, d, h, w).to(dtype=states.dtype)
        density_2d = density.transpose(1, 2).contiguous().view(b, 1, h, w).to(dtype=states.dtype)
        return splat_2d, density_2d
