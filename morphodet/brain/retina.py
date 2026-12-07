"""Biological Visual Buffer (V1/V2) & Active Retinotopic Foveal Zoom.

Instead of redundantly re-running raw RGB convs T times from scratch, models the
true primate Retino-Geniculo-Striate pathway:
  1. Whole-Field V1/V2 Pathway (runs ONCE on native 224x224 with BatchNorm2d + SE):
     Extracts crisp multi-scale buffers V1 (56x56), V2 (28x28), and initial V4 (14x14).
  2. Active Foveal Zoom (runs EVERY tick t=1..T with zero BatchNorm drift):
     Crops a sharp 7x7 high-resolution glimpse directly from the V1 (56x56) and
     V2 (28x28) visual buffers at gaze a_t = (cx, cy, scale) via differentiable
     F.grid_sample, fuses fine-grained multi-scale part features with RMSNorm2d,
     and warps them back onto the exact retinotopic window of the 14x14 V4 sheet.
"""

from __future__ import annotations

from typing import Dict, Tuple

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


class _SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention (biological gain control)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(12, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.float().mean(dim=(-2, -1), keepdim=True).to(dtype=x.dtype)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(s), inplace=True)))
        return x * w


class _ConvBNBlock(nn.Module):
    """Stationary 1-pass Conv2d + BatchNorm2d + SiLU block for V1/V2 visual buffer."""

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


class _InvertedResSE(nn.Module):
    """Compact MobileNetV4/ConvNeXt-style inverted residual block with SE & BatchNorm2d."""

    def __init__(self, channels: int, expand: float = 2.0, kernel_size: int = 3) -> None:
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


class FoveatedRetina(nn.Module):
    """Biological V1/V2 Multi-Scale Visual Buffer + Active Retinotopic Foveal Feature Zoom."""

    def __init__(
        self,
        v1_dim: int = 48,
        v2_dim: int = 96,
        cortical_dim: int = 192,
        cortical_grid: int = 14,
        fovea_grid: int = 7,
        fovea_min_scale: float = 0.25,
        fovea_max_scale: float = 0.65,
    ) -> None:
        super().__init__()
        self.v1_dim = v1_dim
        self.v2_dim = v2_dim
        self.cortical_dim = cortical_dim
        self.cortical_grid = cortical_grid
        self.fovea_grid = fovea_grid
        self.fovea_min_scale = fovea_min_scale
        self.fovea_max_scale = fovea_max_scale

        c0 = max(24, v1_dim // 2)

        # 1. Whole-Field V1/V2 Visual Buffer (runs ONCE on 224x224 -> V1@56, V2@28, V4@14)
        self.v1_stage = nn.Sequential(
            _ConvBNBlock(3, c0, kernel_size=3, stride=2),
            _ConvBNBlock(c0, v1_dim, kernel_size=3, stride=2),
            _InvertedResSE(v1_dim, expand=2.0, kernel_size=3),
            _InvertedResSE(v1_dim, expand=2.0, kernel_size=5),
        )
        self.v2_stage = nn.Sequential(
            _ConvBNBlock(v1_dim, v2_dim, kernel_size=3, stride=2),
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=3),
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=5),
        )
        self.v4_init_stage = nn.Sequential(
            _ConvBNBlock(v2_dim, cortical_dim, kernel_size=3, stride=2),
            _InvertedResSE(cortical_dim, expand=1.5, kernel_size=5),
            RMSNorm2d(cortical_dim),
        )

        # 2. Tick-Invariant Active Fovea Zoom Fusion (strictly RMSNorm2d -> ZERO BatchNorm drift!)
        #    Fuses high-res V1 (56x56) + V2 (28x28) glimpses at gaze a_t into V4 cortical space
        fovea_in = v1_dim + v2_dim
        self.fovea_fuse = nn.Sequential(
            nn.Conv2d(fovea_in, cortical_dim, kernel_size=1, bias=False),
            RMSNorm2d(cortical_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=3, padding=1, groups=cortical_dim, bias=False),
            nn.Conv2d(cortical_dim, cortical_dim, kernel_size=1, bias=False),
            RMSNorm2d(cortical_dim),
        )
        self.fovea_pool_proj = nn.Sequential(
            nn.Linear(cortical_dim * 2, cortical_dim, bias=False),
            nn.LayerNorm(cortical_dim),
            nn.SiLU(inplace=True),
        )

        # Allocentric reference-frame pose embedding for (cx, cy, scale)
        self.pose_embed = nn.Sequential(
            nn.Linear(3, max(32, cortical_dim // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(32, cortical_dim // 4), cortical_dim),
        )

        # Precomputed base coordinates in [-1, 1] for differentiable foveal zoom & exact inverse warp
        lin_f = torch.linspace(-1.0, 1.0, fovea_grid)
        fy, fx = torch.meshgrid(lin_f, lin_f, indexing="ij")
        self.register_buffer("fovea_base_grid", torch.stack([fx, fy], dim=-1), persistent=False)

        lin_c = torch.linspace(-1.0 + 1.0 / cortical_grid, 1.0 - 1.0 / cortical_grid, cortical_grid)
        cy, cx = torch.meshgrid(lin_c, lin_c, indexing="ij")
        self.register_buffer("cortical_coords", torch.stack([cx, cy], dim=-1), persistent=False)

    def encode_visual_buffer(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run whole-field V1/V2 extraction ONCE on native input images.

        Returns dict with ``v1 [B, C1, H/4, W/4]``, ``v2 [B, C2, H/8, W/8]``,
        and ``v4_init [B, D, G, G]``.
        """
        v1 = self.v1_stage(images)
        v2 = self.v2_stage(v1)
        v4 = self.v4_init_stage(v2)
        if v4.shape[-2:] != (self.cortical_grid, self.cortical_grid):
            v4 = F.interpolate(
                v4,
                size=(self.cortical_grid, self.cortical_grid),
                mode="bilinear",
                align_corners=False,
            )
        return {"v1": v1, "v2": v2, "v4_init": v4}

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
        v1: torch.Tensor,
        v2: torch.Tensor,
        gaze: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zoom into crisp V1 (56x56) + V2 (28x28) feature buffers at gaze=(cx, cy, scale)
        and warp the fused 2D foveal glimpse back onto its exact retinotopic window on V4.

        Returns:
            ``(fovea_vec [B, D], splat_field [B, D, G, G], gaze_mask [B, 1, G, G])``
        """
        b = v1.shape[0]
        g = gaze.float()
        cx = g[:, 0].view(b, 1, 1)
        cy = g[:, 1].view(b, 1, 1)
        sc = g[:, 2].clamp(self.fovea_min_scale, self.fovea_max_scale).view(b, 1, 1)

        # Differentiable foveal glimpse grid in [-1, 1]
        base = self.fovea_base_grid.float()  # [F, F, 2]
        gx = cx + sc * base[..., 0].unsqueeze(0)
        gy = cy + sc * base[..., 1].unsqueeze(0)
        sample_grid = torch.stack([gx, gy], dim=-1).clamp(-1.0, 1.0).to(dtype=v1.dtype)

        crop_v1 = F.grid_sample(v1, sample_grid, mode="bilinear", padding_mode="border", align_corners=False)
        crop_v2 = F.grid_sample(v2, sample_grid, mode="bilinear", padding_mode="border", align_corners=False)
        fmap = self.fovea_fuse(torch.cat([crop_v1, crop_v2], dim=1))  # [B, D, F, F]

        # Dual pooling (mean + spatial peak) for global IT & predictive-coding expectation
        f_avg = fmap.float().mean(dim=(-2, -1))
        f_max = fmap.float().amax(dim=(-2, -1))
        f_vec = self.fovea_pool_proj(torch.cat([f_avg, f_max], dim=-1).to(dtype=fmap.dtype))

        # Exact inverse retinotopic warp from 2D fovea grid -> 14x14 V4 cortical sheet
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

        mask_f = self.spatial_gaussian_mask(gaze)  # [B, 1, G, G] FP32
        mask = mask_f.to(dtype=fmap.dtype)
        pose_emb = self.pose_embed(gaze.to(dtype=fmap.dtype)).unsqueeze(-1).unsqueeze(-1)
        splat_field = mask * (warped_fmap + 0.20 * pose_emb)
        return f_vec, splat_field, mask_f
