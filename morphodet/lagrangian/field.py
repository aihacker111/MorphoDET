"""Continuous Multi-Scale Image Field Encoder for LagNet.

Runs ONCE per image to construct a sharp, continuous 2D visual environment I(x):
  - ``fine_field``   : [B, field_dim, H/8,  W/8 ]  (28x28 high-res texture & edge field)
  - ``coarse_field`` : [B, field_dim, H/16, W/16]  (14x14 mid-level semantic field)
  - ``potential``    : [B, 1,         H/16, W/16]  (scalar boundary/object potential U(x))
  - ``grad_potential``: [B, 2,        H/16, W/16]  (normalized spatial force grad_x U(x))

Strictly uses zero-padded Conv2d (cuDNN-fused, NHWC channels_last friendly) and
low-bandwidth depthwise-separable V1 stem to avoid 56x56 VRAM bottlenecks.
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

    def __init__(self, channels: int, expand: float = 1.5, kernel_size: int = 3) -> None:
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
    """1-Pass Continuous Multi-Scale Image Field I(x) for Lagrangian Particles.

    Produces a sharp dual-scale continuous field (fine @ H/8 and coarse @ H/16) plus
    a learned scalar potential field U(x) whose exact central-difference gradient
    grad_x U(x) supplies physical boundary forces to advecting particles.
    """

    def __init__(
        self,
        v1_dim: int = 36,
        v2_dim: int = 80,
        v4_dim: int = 160,
        field_dim: int = 128,
    ) -> None:
        super().__init__()
        self.v1_dim = v1_dim
        self.v2_dim = v2_dim
        self.v4_dim = v4_dim
        self.field_dim = field_dim
        c0 = max(20, v1_dim // 2)

        # Low-bandwidth 56x56 stem (H/4)
        self.v1_stage = nn.Sequential(
            _ConvBNAct(3, c0, kernel_size=3, stride=2),
            _ConvBNAct(c0, v1_dim, kernel_size=3, stride=2),
            _SepConvRes(v1_dim, kernel_size=3),
        )

        # Sharp 28x28 fine-detail field (H/8)
        self.v2_stage = nn.Sequential(
            _ConvBNAct(v1_dim, v2_dim, kernel_size=3, stride=2),
            _InvertedResSE(v2_dim, expand=1.5, kernel_size=3),
            _InvertedResSE(v2_dim, expand=1.5, kernel_size=5),
        )

        # Rich 14x14 mid-level semantic field (H/16)
        self.v4_stage = nn.Sequential(
            _ConvBNAct(v2_dim, v4_dim, kernel_size=3, stride=2),
            _InvertedResSE(v4_dim, expand=1.5, kernel_size=5),
            _InvertedResSE(v4_dim, expand=1.5, kernel_size=5),
        )

        # Dual-scale field projections -> shared field_dim
        self.proj_fine = nn.Sequential(
            nn.Conv2d(v2_dim, field_dim, kernel_size=1, bias=False),
            RMSNorm2d(field_dim),
        )
        self.proj_coarse = nn.Sequential(
            nn.Conv2d(v4_dim, field_dim, kernel_size=1, bias=False),
            RMSNorm2d(field_dim),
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
        """Encode image once into continuous multi-scale fields & boundary force field."""
        v1 = self.v1_stage(images)
        v2 = self.v2_stage(v1)
        v4 = self.v4_stage(v2)

        fine_field = self.proj_fine(v2)
        coarse_field = self.proj_coarse(v4)
        potential = self.potential_head(v4)
        grad_potential = self.compute_grad_potential(potential)

        return {
            "v1": v1,
            "v2": v2,
            "v4": v4,
            "fine_field": fine_field,
            "coarse_field": coarse_field,
            "potential": potential,
            "grad_potential": grad_potential,
        }

    @staticmethod
    def sample_fields(
        fine_field: torch.Tensor,
        coarse_field: torch.Tensor,
        grad_potential: torch.Tensor,
        coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bilinearly sample multi-scale features & boundary gradient at continuous particle coords.

        Args:
            fine_field: ``[B, C_f, H_f, W_f]`` (28x28 fine field).
            coarse_field: ``[B, C_f, H_c, W_c]`` (14x14 semantic field).
            grad_potential: ``[B, 2, H_c, W_c]`` FP32 normalized boundary force field.
            coords: ``[B, N, 2]`` continuous particle positions in ``[-1, 1]^2``.

        Returns:
            ``(sensed [B, N, 2 * C_f], grad_u [B, N, 2])`` where ``sensed`` keeps
            ``fine_field`` dtype and ``grad_u`` is FP32.
        """
        grid = coords.clamp(-0.98, 0.98).unsqueeze(2)  # [B, N, 1, 2]
        grid_f = grid.to(dtype=fine_field.dtype)
        s_fine = F.grid_sample(
            fine_field,
            grid_f,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(-1).transpose(1, 2)  # [B, N, C_f]
        s_coarse = F.grid_sample(
            coarse_field,
            grid_f,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(-1).transpose(1, 2)  # [B, N, C_f]
        grad_u = F.grid_sample(
            grad_potential.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(-1).transpose(1, 2)  # [B, N, 2]
        sensed = torch.cat([s_fine, s_coarse], dim=-1).contiguous()
        return sensed, grad_u.contiguous()

    @staticmethod
    def splat_particles(
        states: torch.Tensor,
        coords: torch.Tensor,
        masses: torch.Tensor,
        grid_hw: Tuple[int, int],
        sigma: float = 0.22,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiably scatter Lagrangian particles back onto a 2D Eulerian grid (for detection).

        Args:
            states: ``[B, N, D]`` particle feature states.
            coords: ``[B, N, 2]`` continuous particle positions in ``[-1, 1]^2``.
            masses: ``[B, N]`` positive particle masses.
            grid_hw: target spatial resolution ``(H, W)``.
            sigma: Gaussian splatting kernel width in normalized ``[-1, 1]`` units.

        Returns:
            ``(splat_feat [B, D, H, W], density_map [B, 1, H, W])``.
        """
        b, _, d = states.shape
        h, w = grid_hw
        device = states.device
        ly = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
        lx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ly, lx, indexing="ij")
        grid_pts = torch.stack([gx, gy], dim=-1).view(1, h * w, 2)  # [1, HW, 2]

        # [B, HW, N, 2] -> Gaussian weights [B, HW, N]
        diff = grid_pts.unsqueeze(2) - coords.float().unsqueeze(1)
        dist2 = diff.pow(2).sum(dim=-1)
        inv_2s2 = 1.0 / (2.0 * sigma * sigma + 1e-6)
        weights = torch.exp(-dist2 * inv_2s2) * masses.float().unsqueeze(1)  # [B, HW, N]

        density = weights.sum(dim=-1, keepdim=True)  # [B, HW, 1]
        norm_w = weights / (density + 1e-5)  # [B, HW, N]
        splat = torch.bmm(norm_w, states.float())  # [B, HW, D]

        splat_2d = splat.transpose(1, 2).contiguous().view(b, d, h, w).to(dtype=states.dtype)
        density_2d = density.transpose(1, 2).contiguous().view(b, 1, h, w).to(dtype=states.dtype)
        return splat_2d, density_2d
