"""Organ 1: 1-Pass Biological Retina with Lossless Sub-Pixel V2 Bank & Dual-Aperture Zoom (LagNet v8.0).

Encodes the input image ONCE into a multi-scale visual world:
  - V1 @ 56x56 (32 ch)  -> sharp edges
  - V2 @ 28x28 (64 ch)  -> high-res sub-pixel texture preserved LOSSLESSLY via ``PixelUnshuffle(2)``!
  - V4 @ 14x14 (128 ch) -> mid-level object part shapes
  - V5 @  7x7  (256 ch) -> 49 peripheral context tokens (100% pixel coverage)

During active sensorimotor ticks (t >= 1), ``gather_foveal_zoom`` selects Top-M free-form cells
using a Dual-Aperture policy (Anchor Lock + Baldwin-evolved IOR Explorer) and projects the
lossless sub-pixel V2 (4x64=256) + V4 (128) features ONLY on the M=32 selected foveal locations
(6x cheaper than dense projection, zero grid_sample, zero blur!).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm2d(nn.Module):
    """Channel-wise 2D RMSNorm (safe in FP16/BF16, batch-size independent)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + self.eps)
        w = self.weight.float().view(1, -1, 1, 1)
        return (xf * rms * w).to(dtype=orig_dtype)


class _SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(-2, -1), keepdim=True)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s), inplace=True)))
        return x * s


class _ConvBNAct(nn.Module):
    """Fast Conv2d + BatchNorm2d + SiLU stem/downsampler."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _SepDownsample(nn.Module):
    """Compact depthwise-separable stride-2 downsampler."""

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
    """1-Pass Biological Retina with Lossless Sub-Pixel V2 PixelUnshuffle Bank (v8.0)."""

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
        self.v2_subpixel_dim = v2_dim * 4  # Exact lossless 2x2 sub-pixel fold!
        self.fine_raw_dim = v4_dim + self.v2_subpixel_dim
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

        # Compact split projection executed ONLY on the M=32 selected foveal tokens (zero wasted background FLOPs!):
        #   V4 (128 -> D//2) + Lossless 2x2 V2 sub-pixels (256 -> D//2) -> LayerNorm(D)!
        half_d = embed_dim // 2
        self.v4_to_fov = nn.Linear(v4_dim, half_d, bias=False) if v4_dim != half_d else nn.Identity()
        self.v2_sub_to_fov = nn.Linear(self.v2_subpixel_dim, embed_dim - half_d, bias=False)
        self.fine_norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def build_coords(h: int, w: int, device: torch.device) -> torch.Tensor:
        """Exact continuous 2D lattice coordinates [1, H*W, 2] in [-1, 1]^2."""
        ly = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
        lx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ly, lx, indexing="ij")
        return torch.stack([gx, gy], dim=-1).view(1, h * w, 2)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode image ONCE into peripheral (7x7) and lossless sub-pixel fine foveal (14x14) banks."""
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

        # Exact lossless 2x2 sub-pixel folding of sharp V2 (28x28 -> 4*C2 @ 14x14, ZERO blur, ZERO FBGEMM!)
        if v2_normed.shape[-2] != hf * 2 or v2_normed.shape[-1] != wf * 2:
            v2_rs = F.interpolate(v2_normed, size=(hf * 2, wf * 2), mode="bilinear", align_corners=False)
        else:
            v2_rs = v2_normed
        b_sz, c2 = v2_rs.shape[0], v2_rs.shape[1]
        v2_sub = (
            v2_rs.reshape(b_sz, c2, hf, 2, wf, 2)
            .permute(0, 1, 3, 5, 2, 4)
            .reshape(b_sz, c2 * 4, hf, wf)
        )

        fine_raw = torch.cat([v4_normed, v2_sub], dim=1).flatten(2).transpose(1, 2).contiguous()  # [B, N_f, C4+4*C2]

        return {
            "v1": v1,
            "v2": v2,
            "v4": v4,
            "v5": v5,
            "fine_raw": fine_raw,
            "coarse_tokens": coarse_tokens,
            "coarse_coords": self.build_coords(hc, wc, images.device),
            "coarse_hw": (hc, wc),
            "fine_coords": self.build_coords(hf, wf, images.device),
            "fine_hw": (hf, wf),
        }

    def gather_foveal_zoom(
        self,
        fine_raw: torch.Tensor,
        fine_coords: torch.Tensor,
        zoom_scores: torch.Tensor,
        topk: int,
        visited: Optional[torch.Tensor] = None,
        ior_weight: torch.Tensor | float = 0.28,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-M Dual-Aperture free-form foveal cells & project lossless sub-pixel V2+V4."""
        b, n_fine, c_fine = fine_raw.shape
        m = min(int(topk), n_fine)
        scores_f = zoom_scores.float()

        if visited is not None and m >= 4:
            m_anchor = m // 2
            m_explore = m - m_anchor
            _, anchor_idx = torch.topk(scores_f, k=m_anchor, dim=1, largest=True, sorted=False)
            iw = ior_weight.float() if isinstance(ior_weight, torch.Tensor) else float(ior_weight)
            explore_scores = (scores_f - iw * visited.float()).scatter(1, anchor_idx, -1e4)
            _, explore_idx = torch.topk(explore_scores, k=m_explore, dim=1, largest=True, sorted=False)
            top_idx = torch.cat([anchor_idx, explore_idx], dim=1)
        else:
            _, top_idx = torch.topk(scores_f, k=m, dim=1, largest=True, sorted=False)
            explore_idx = top_idx

        # Relative per-sample salience gate from UN-PENALIZED base scores in [0.60, 1.0]
        sal_sel = torch.gather(scores_f, dim=1, index=top_idx)
        v_min = sal_sel.amin(dim=1, keepdim=True)
        v_span = (sal_sel.amax(dim=1, keepdim=True) - v_min).clamp(min=1e-5)
        gates = 0.60 + 0.40 * ((sal_sel - v_min) / v_span)

        idx_f = top_idx.unsqueeze(-1).expand(-1, -1, c_fine)
        raw_sel = torch.gather(fine_raw, dim=1, index=idx_f)  # [B, M, C4 + 4*C2]

        v4_sel = raw_sel[..., : self.v4_dim]
        v2_sub_sel = raw_sel[..., self.v4_dim :]
        fov_feat = torch.cat([self.v4_to_fov(v4_sel), self.v2_sub_to_fov(v2_sub_sel)], dim=-1)
        zoom_tokens = self.fine_norm(fov_feat) * gates.unsqueeze(-1).to(dtype=fov_feat.dtype)

        coords_exp = fine_coords.expand(b, -1, -1)
        idx_2 = top_idx.unsqueeze(-1).expand(-1, -1, 2)
        zoom_coords = torch.gather(coords_exp, dim=1, index=idx_2)
        return zoom_tokens, zoom_coords, top_idx, explore_idx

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
