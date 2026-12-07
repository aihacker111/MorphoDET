"""Biological Dual-Pathway Eye: Native-Res V1/V2 Retinal Stem + Exact Retinotopic Active Fovea.

  1. Whole-Field V1/V2 Retinal Pathway: Runs directly on the native input resolution
     (e.g. 224x224 -> 112 -> 56 -> 28 -> 14) with lightweight BatchNorm2d + residual
     depthwise V1/V2 blocks, providing crisp multi-scale edge/texture/shape features
     to initialize the 14x14 cortical sheet cleanly from Step 1.
  2. High-Acuity Active Fovea Pathway: Given a smooth continuous gaze action
     a_t = (cx, cy, scale), crops a sharp local high-resolution window directly from
     the raw input image via differentiable affine F.grid_sample, encodes fine-grained
     part details, and warps the 2D foveal grid onto its exact retinotopic window on
     the cortical sheet via p_f = (p_c - c) / s.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm2d(nn.Module):
    """FP32-safe channel-wise RMSNorm for recurrent 2D cortical fields (immune to BF16 GroupNorm bugs)."""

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


class _ConvBNBlock(nn.Module):
    """Fast stationary Conv2d + BatchNorm2d + SiLU block for retinal V1/V2 feature extraction."""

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


class _ResV1Block(nn.Module):
    """Lightweight depthwise-separable residual block with BatchNorm2d (V1/V2 simple-complex cells)."""

    def __init__(self, channels: int, expand: int = 2) -> None:
        super().__init__()
        hidden = channels * expand
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bn2(self.pw2(self.act(self.pw1(self.bn1(self.dw(x))))))


class _ConvRMSBlock(nn.Module):
    """Tick-invariant Conv2d + FP32-safe RMSNorm2d + SiLU block for recurrent fovea glimpses."""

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
        self.norm = RMSNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _ResRMSBlock(nn.Module):
    """Tick-invariant depthwise-separable residual block (zero BatchNorm drift across ticks)."""

    def __init__(self, channels: int, expand: int = 2) -> None:
        super().__init__()
        hidden = channels * expand
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.norm1 = RMSNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.norm2 = RMSNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.norm2(self.pw2(self.act(self.pw1(self.norm1(self.dw(x))))))


class FoveatedRetina(nn.Module):
    """Dual-pathway biological retina: Native-Res V1/V2 Whole-Field Stem + Active High-Res Fovea."""

    def __init__(
        self,
        cortical_dim: int = 128,
        peripheral_size: int = 56,
        fovea_size: int = 48,
        cortical_grid: int = 14,
        fovea_min_scale: float = 0.25,
        fovea_max_scale: float = 0.65,
    ) -> None:
        super().__init__()
        self.cortical_dim = cortical_dim
        self.peripheral_size = peripheral_size
        self.fovea_size = fovea_size
        self.cortical_grid = cortical_grid
        self.fovea_min_scale = fovea_min_scale
        self.fovea_max_scale = fovea_max_scale

        c1 = max(24, cortical_dim // 4)
        c2 = max(48, cortical_dim // 2)
        c3 = max(72, (cortical_dim * 3) // 4)

        # 1. Native-Resolution V1/V2 Retinal Stem: 224 -> 112 -> 56 -> 28 -> 14 cortical sheet
        self.periph_net = nn.Sequential(
            _ConvBNBlock(3, c1, kernel_size=3, stride=2),
            _ConvBNBlock(c1, c2, kernel_size=3, stride=2),
            _ResV1Block(c2, expand=2),
            _ConvBNBlock(c2, c3, kernel_size=3, stride=2),
            _ResV1Block(c3, expand=2),
            _ConvBNBlock(c3, cortical_dim, kernel_size=3, stride=2),
            _ResV1Block(cortical_dim, expand=2),
            RMSNorm2d(cortical_dim),
        )

        # 2. High-Acuity Active Fovea Encoder (called T times per image -> strictly RMSNorm2d,
        #    NEVER BatchNorm2d, eliminating cross-tick running-stat drift!)
        self.fovea_net = nn.Sequential(
            _ConvRMSBlock(3, c1, kernel_size=3, stride=2),
            _ConvRMSBlock(c1, c2, kernel_size=3, stride=2),
            _ResRMSBlock(c2, expand=2),
            _ConvRMSBlock(c2, cortical_dim, kernel_size=3, stride=2),
            _ResRMSBlock(cortical_dim, expand=2),
            RMSNorm2d(cortical_dim),
        )

        # Dual-pooled summary descriptor for IT concept & Predictive Coding expectation
        self.fovea_pool_proj = nn.Sequential(
            nn.Linear(cortical_dim * 2, cortical_dim, bias=False),
            nn.LayerNorm(cortical_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cortical_dim, cortical_dim),
        )

        # Allocentric reference-frame pose embedding for (cx, cy, scale)
        self.pose_embed = nn.Sequential(
            nn.Linear(3, cortical_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(cortical_dim // 2, cortical_dim),
        )

        # Precomputed base coordinates in [-1, 1] for differentiable foveal crops & exact inverse warp
        lin_f = torch.linspace(-1.0, 1.0, fovea_size)
        fy, fx = torch.meshgrid(lin_f, lin_f, indexing="ij")
        self.register_buffer("fovea_base_grid", torch.stack([fx, fy], dim=-1), persistent=False)

        lin_c = torch.linspace(-1.0 + 1.0 / cortical_grid, 1.0 - 1.0 / cortical_grid, cortical_grid)
        cy, cx = torch.meshgrid(lin_c, lin_c, indexing="ij")
        self.register_buffer("cortical_coords", torch.stack([cx, cy], dim=-1), persistent=False)

    def encode_peripheral(self, images: torch.Tensor) -> torch.Tensor:
        """Encode native-resolution multi-scale V1/V2 features onto the cortical sheet [B, D, G, G]."""
        feat = self.periph_net(images)
        if feat.shape[-2:] != (self.cortical_grid, self.cortical_grid):
            feat = F.interpolate(
                feat,
                size=(self.cortical_grid, self.cortical_grid),
                mode="bilinear",
                align_corners=False,
            )
        return feat

    def extract_fovea_crop(self, images: torch.Tensor, gaze: torch.Tensor) -> torch.Tensor:
        """Extract differentiable high-res foveal crop [B, 3, F, F] at gaze=(cx, cy, scale)."""
        b = images.shape[0]
        g = gaze.float()
        cx = g[:, 0].view(b, 1, 1)
        cy = g[:, 1].view(b, 1, 1)
        sc = g[:, 2].clamp(self.fovea_min_scale, self.fovea_max_scale).view(b, 1, 1)

        base = self.fovea_base_grid.float()  # [F, F, 2]
        gx = cx + sc * base[..., 0].unsqueeze(0)
        gy = cy + sc * base[..., 1].unsqueeze(0)
        sample_grid = torch.stack([gx, gy], dim=-1).clamp(-1.0, 1.0).to(dtype=images.dtype)

        return F.grid_sample(
            images,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

    def spatial_gaussian_mask(self, gaze: torch.Tensor, sigma_mult: float = 0.70) -> torch.Tensor:
        """Compute smooth retinotopic Gaussian footprint [B, 1, G, G] for gaze=(cx, cy, scale)."""
        b = gaze.shape[0]
        g = gaze.float()
        cx = g[:, 0].view(b, 1, 1)
        cy = g[:, 1].view(b, 1, 1)
        sigma = (g[:, 2].clamp(self.fovea_min_scale, self.fovea_max_scale) * sigma_mult).clamp(min=0.14).view(b, 1, 1)

        coords = self.cortical_coords.float()  # [G, G, 2]
        dx = coords[..., 0].unsqueeze(0) - cx
        dy = coords[..., 1].unsqueeze(0) - cy
        dist2 = dx * dx + dy * dy
        mask = torch.exp(-0.5 * dist2 / (sigma * sigma + 1e-6))
        return mask.unsqueeze(1)  # [B, 1, G, G] FP32

    def attend_fovea(
        self,
        images: torch.Tensor,
        gaze: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one active foveal glimpse and warp its full 2D spatial map onto the cortical sheet."""
        b = images.shape[0]
        crop = self.extract_fovea_crop(images, gaze)
        fmap = self.fovea_net(crop)  # [B, D, Hf, Wf]

        # Dual pooling (mean + spatial peak) for global IT & predictive-coding summary
        f_avg = fmap.float().mean(dim=(-2, -1))
        f_max = fmap.float().amax(dim=(-2, -1))
        f_vec = self.fovea_pool_proj(torch.cat([f_avg, f_max], dim=-1).to(dtype=fmap.dtype))

        # Exact inverse retinotopic warp from 2D fovea grid -> cortical sheet [B, D, G, G]
        g = gaze.float()
        cx = g[:, 0].view(b, 1, 1)
        cy = g[:, 1].view(b, 1, 1)
        sc = g[:, 2].clamp(self.fovea_min_scale, self.fovea_max_scale).view(b, 1, 1)

        coords = self.cortical_coords.float()  # [G, G, 2]
        inv_x = (coords[..., 0].unsqueeze(0) - cx) / sc
        inv_y = (coords[..., 1].unsqueeze(0) - cy) / sc
        inv_grid = torch.stack([inv_x, inv_y], dim=-1).to(dtype=fmap.dtype)

        warped_fmap = F.grid_sample(
            fmap,
            inv_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        # Smooth Gaussian boundary + allocentric pose signal
        mask_f = self.spatial_gaussian_mask(gaze)  # [B, 1, G, G] FP32
        mask = mask_f.to(dtype=fmap.dtype)
        pose_emb = self.pose_embed(gaze.to(dtype=fmap.dtype)).unsqueeze(-1).unsqueeze(-1)
        splat_field = mask * (warped_fmap + 0.25 * pose_emb)
        return f_vec, splat_field, mask_f
