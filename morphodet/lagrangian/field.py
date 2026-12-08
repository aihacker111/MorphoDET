"""Organ 1: Biological Retina & Free-Form Foveal Aperture (1-Pass).

Encodes raw visual input ONCE into:
  - Peripheral Visual Field : ``coarse_tokens [B, 49, D]`` @ 7x7 (100% pixel coverage)
  - High-Acuity Foveal Banks: ``v4_normed [B, 128, 14, 14]`` + ``v2_normed [B, 64, 28, 28]``

Supports:
  - **Free-Form Foveal Sampling** (non-box, non-polygon, multi-cluster Top-M cells)
    combining 14x14 V4 part features + 28x28 sub-pixel V2 detail ONLY at zoomed cells.
  - **Developmental Self-Learning Masking** (``mask_ratio > 0``): masks a fraction of
    spatial patches for Stage-1 Active Saccade-JEPA without altering architecture weights.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm2d(nn.Module):
    """BF16/FP32-safe channel-wise RMSNorm for 2D visual fields."""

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
    """Fast depthwise-separable stride-2 downsampler."""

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
    """Compact inverted residual block with SE & BatchNorm2d."""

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
    """1-Pass Biological Retina (V1@56 -> V2@28 -> V4@14 -> V5@7)."""

    def __init__(
        self,
        v1_dim: int = 32,
        v2_dim: int = 64,
        v4_dim: int = 128,
        v5_dim: int = 256,
        embed_dim: int = 256,
        v4_blocks: int = 3,
        v5_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.v1_dim = v1_dim
        self.v2_dim = v2_dim
        self.v4_dim = v4_dim
        self.v5_dim = v5_dim
        self.embed_dim = embed_dim
        self.fine_raw_dim = v4_dim + v2_dim
        c0 = max(16, v1_dim // 2)

        self.v1_stage = nn.Sequential(
            _ConvBNAct(3, c0, kernel_size=3, stride=2),
            _ConvBNAct(c0, v1_dim, kernel_size=3, stride=2),
            _SepConvRes(v1_dim, kernel_size=3),
        )
        self.v2_stage = nn.Sequential(
            _ConvBNAct(v1_dim, v2_dim, kernel_size=3, stride=2),
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=3),
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=5),
        )
        v4_layers = [_ConvBNAct(v2_dim, v4_dim, kernel_size=3, stride=2)]
        for i in range(max(1, v4_blocks)):
            v4_layers.append(_InvertedResSE(v4_dim, expand=1.75, kernel_size=(3 if i == 0 else 5)))
        self.v4_stage = nn.Sequential(*v4_layers)

        v5_layers = [_SepDownsample(v4_dim, v5_dim, kernel_size=3)]
        for _ in range(max(1, v5_blocks)):
            v5_layers.append(_InvertedResSE(v5_dim, expand=1.5, kernel_size=5))
        self.v5_stage = nn.Sequential(*v5_layers)

        if v5_dim == embed_dim:
            self.coarse_proj: nn.Module = RMSNorm2d(embed_dim)
        else:
            self.coarse_proj = nn.Sequential(
                nn.Conv2d(v5_dim, embed_dim, kernel_size=1, bias=False),
                RMSNorm2d(embed_dim),
            )

        self.v2_norm = RMSNorm2d(v2_dim)
        self.v4_norm = RMSNorm2d(v4_dim)
        self.fine_proj = nn.Sequential(
            nn.Linear(self.fine_raw_dim, embed_dim, bias=False),
            nn.LayerNorm(embed_dim),
        )

    @staticmethod
    def build_coords(h: int, w: int, device: torch.device) -> torch.Tensor:
        """Exact continuous 2D lattice coordinates [1, H*W, 2] in [-1, 1]^2."""
        ly = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
        lx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ly, lx, indexing="ij")
        return torch.stack([gx, gy], dim=-1).view(1, h * w, 2)

    def forward(
        self,
        images: torch.Tensor,
        coarse_keep_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode image ONCE into frozen peripheral (7x7) and foveal (14x14 + 28x28) banks.

        Args:
            images: ``[B, 3, H, W]`` input tensor.
            coarse_keep_mask: Optional ``[B, H_c*W_c]`` binary mask (1=visible, 0=masked)
                used during Stage-1 Active Saccade-JEPA self-learning.
        """
        v1 = self.v1_stage(images)
        v2 = self.v2_stage(v1)
        v4 = self.v4_stage(v2)
        v5 = self.v5_stage(v4)

        coarse_map = self.coarse_proj(v5)
        hc, wc = coarse_map.shape[-2:]
        hf, wf = v4.shape[-2:]

        coarse_tokens = coarse_map.flatten(2).transpose(1, 2).contiguous()  # [B, N_c, D]
        v4_normed = self.v4_norm(v4)
        v2_normed = self.v2_norm(v2)

        if coarse_keep_mask is not None:
            m_c = coarse_keep_mask.to(device=coarse_tokens.device, dtype=coarse_tokens.dtype)
            coarse_tokens = coarse_tokens * m_c.unsqueeze(-1)
            m_2d = m_c.view(images.shape[0], 1, hc, wc)
            m_v4 = F.interpolate(m_2d.float(), size=(hf, wf), mode="nearest").to(dtype=v4_normed.dtype)
            m_v2 = F.interpolate(m_2d.float(), size=v2_normed.shape[-2:], mode="nearest").to(dtype=v2_normed.dtype)
            v4_normed = v4_normed * m_v4
            v2_normed = v2_normed * m_v2

        return {
            "v1": v1,
            "v2": v2,
            "v4": v4,
            "v5": v5,
            "v2_normed": v2_normed,
            "v4_normed": v4_normed,
            "coarse_tokens": coarse_tokens,
            "coarse_coords": self.build_coords(hc, wc, images.device),
            "coarse_hw": (hc, wc),
            "fine_coords": self.build_coords(hf, wf, images.device),
            "fine_hw": (hf, wf),
        }

    def gather_foveal_zoom(
        self,
        v2_normed: torch.Tensor,
        v4_normed: torch.Tensor,
        fine_coords: torch.Tensor,
        zoom_scores: torch.Tensor,
        topk: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-M free-form (non-box, non-polygon, multi-cluster) foveal cells."""
        b, c4, hf, wf = v4_normed.shape
        n_fine = hf * wf
        m = min(int(topk), n_fine)

        top_vals, top_idx = torch.topk(zoom_scores.float(), k=m, dim=1, largest=True, sorted=False)
        gates = 0.5 + 0.5 * torch.sigmoid(top_vals)

        v4_flat = v4_normed.flatten(2).transpose(1, 2)
        idx_c4 = top_idx.unsqueeze(-1).expand(-1, -1, c4)
        f_v4 = torch.gather(v4_flat, dim=1, index=idx_c4)

        coords_exp = fine_coords.expand(b, -1, -1)
        idx_2 = top_idx.unsqueeze(-1).expand(-1, -1, 2)
        zoom_coords = torch.gather(coords_exp, dim=1, index=idx_2)

        grid = zoom_coords.unsqueeze(2).to(dtype=v2_normed.dtype)
        f_v2 = F.grid_sample(
            v2_normed, grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(-1).transpose(1, 2)

        raw_fine = torch.cat([f_v4, f_v2], dim=-1)
        zoom_tokens = self.fine_proj(raw_fine) * gates.unsqueeze(-1).to(dtype=raw_fine.dtype)
        return zoom_tokens, zoom_coords, top_idx

    @staticmethod
    def splat_particles(
        states: torch.Tensor,
        coords: torch.Tensor,
        weights: torch.Tensor,
        grid_hw: Tuple[int, int],
        sigma: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiably scatter C cortical column states back onto a 2D spatial canvas (for COCO)."""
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
        w_gauss = torch.exp(-dist2 * inv_2s2) * weights.float().unsqueeze(1)

        density = w_gauss.sum(dim=-1, keepdim=True)
        norm_w = w_gauss / (density + 1e-5)
        splat = torch.bmm(norm_w, states.float())

        splat_2d = splat.transpose(1, 2).contiguous().view(b, d, h, w).to(dtype=states.dtype)
        density_2d = density.transpose(1, 2).contiguous().view(b, 1, h, w).to(dtype=states.dtype)
        return splat_2d, density_2d
