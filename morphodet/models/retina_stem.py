"""Stage 0: Dual-Branch Retina Stem.

Biologically inspired by the vertebrate retina:
- ``fine_cache`` (stride-8): lightweight high-resolution photoreceptor cache that
  remains dormant until selectively awakened by Mitosis on surviving Top-K tiles.
- ``coarse_grid`` (stride-16): peripheral low-resolution representation fed into
  the initial Coarse Morphogenesis phase.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """Lightweight depthwise-separable convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.dw_bn(self.dw(x)))
        x = self.act(self.pw_bn(self.pw(x)))
        return x


class RetinaStem(nn.Module):
    """Stage 0 dual-resolution stem producing fine cache (stride 8) and coarse grid (stride 16)."""

    def __init__(
        self,
        in_channels: int = 3,
        fine_channels: int = 32,
        coarse_channels: int = 96,
    ) -> None:
        super().__init__()
        self.fine_channels = fine_channels
        self.coarse_channels = coarse_channels

        # Stride-2 photoreceptor entry
        self.entry = nn.Sequential(
            nn.Conv2d(in_channels, fine_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fine_channels),
            nn.SiLU(inplace=True),
        )
        # Stride-4 -> Stride-8 fine cache (dormant except on surviving Top-K tiles)
        self.to_stride4 = DepthwiseSeparableConv(fine_channels, fine_channels, stride=2)
        self.to_stride8 = DepthwiseSeparableConv(fine_channels, fine_channels, stride=2)

        # Stride-16 coarse peripheral canvas
        self.to_stride16 = DepthwiseSeparableConv(fine_channels, coarse_channels, stride=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract dual-resolution retina representations.

        Args:
            x: Input RGB image tensor of shape ``[B, 3, H, W]`` where ``H`` and ``W``
               are divisible by 32.

        Returns:
            Tuple of ``(coarse_grid, fine_cache)`` with shapes
            ``[B, coarse_channels, H/16, W/16]`` and ``[B, fine_channels, H/8, W/8]``.
        """
        _, _, h, w = x.shape
        if h % 32 != 0 or w % 32 != 0:
            raise ValueError(
                f"MorphoDet requires input height and width divisible by 32, got {(h, w)}"
            )
        s2 = self.entry(x)
        s4 = self.to_stride4(s2)
        fine_cache = self.to_stride8(s4)
        coarse_grid = self.to_stride16(fine_cache)
        return coarse_grid, fine_cache
