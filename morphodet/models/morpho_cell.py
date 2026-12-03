"""Stage 1 & Stage 3: Shared MorphoCell DNA.

A single weight-shared cellular update rule drives BOTH:
- Stage 1 (Coarse Peripheral Morphogenesis on the stride-16 grid)
- Stage 3 (Fine Foveated Morphogenesis on the surviving Top-K 4x4 mitosis patches)

Temporal Gene Expression (step-conditioned FiLM modulation) allows this single
ultra-compact genome to perform distinct developmental roles across steps ``t = 0..T-1``
while keeping its weights small enough to stay resident in edge L2/SRAM cache.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedSpatialFilter(nn.Module):
    """Zero-parameter biological spatial perception filter (Sobel or Laplacian)."""

    def __init__(self, channels: int, mode: str) -> None:
        super().__init__()
        self.channels = channels
        self.mode = mode

        if mode == "sobel_xy":
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
            ky = kx.t()
            self.register_buffer("kx", kx.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
            self.register_buffer("ky", ky.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
            self.mix_xy = nn.Parameter(torch.ones(2, channels, 1, 1) * 0.5)
        elif mode == "laplacian":
            kl = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
            self.register_buffer("kl", kl.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        else:
            raise ValueError(f"Unsupported FixedSpatialFilter mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "sobel_xy":
            gx = F.conv2d(x, self.kx.to(dtype=x.dtype), padding=1, groups=self.channels)
            gy = F.conv2d(x, self.ky.to(dtype=x.dtype), padding=1, groups=self.channels)
            return self.mix_xy[0].to(dtype=gx.dtype) * gx + self.mix_xy[1].to(dtype=gy.dtype) * gy
        return F.conv2d(x, self.kl.to(dtype=x.dtype), padding=1, groups=self.channels)


class MorphoPerception(nn.Module):
    """Multi-branch cellular neighborhood perception configured by the genome."""

    def __init__(self, channels: int, perception_ops: Sequence[str]) -> None:
        super().__init__()
        self.ops = nn.ModuleList()
        for op_name in perception_ops:
            if op_name == "local_3x3":
                self.ops.append(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
                )
            elif op_name == "dilated_3x3":
                self.ops.append(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        padding=2,
                        dilation=2,
                        groups=channels,
                        bias=False,
                    )
                )
            elif op_name == "local_5x5":
                self.ops.append(
                    nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
                )
            elif op_name in ("sobel_xy", "laplacian"):
                self.ops.append(FixedSpatialFilter(channels, mode=op_name))
            else:
                raise ValueError(f"Unknown perception op: {op_name}")

        # Learnable per-channel branch weighting + grouped self/neighbor fusion
        self.branch_scales = nn.Parameter(torch.ones(len(self.ops), 1, channels, 1, 1) / len(self.ops))
        groups = 4 if channels % 4 == 0 else 1
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, groups=groups, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        neighbor_msg = torch.zeros_like(x)
        for idx, op in enumerate(self.ops):
            neighbor_msg = neighbor_msg + self.branch_scales[idx] * op(x)
        return self.fuse(torch.cat([x, neighbor_msg], dim=1))


class EvolvedMixingBlock(nn.Module):
    """Cellular metabolism / channel mixing block selected by genome evolution."""

    def __init__(self, channels: int, mixing_op: str = "swiglu", expand_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = max(16, int(round(channels * expand_ratio / 8.0)) * 8)
        self.mixing_op = mixing_op

        if mixing_op in ("swiglu", "geglu"):
            self.in_proj = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=True)
            self.out_proj = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        elif mixing_op == "mlp_silu":
            self.in_proj = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
            self.out_proj = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        elif mixing_op == "gated_conv":
            self.in_proj = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=True)
            self.mid_dw = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
            self.out_proj = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        else:
            raise ValueError(f"Unknown mixing_op: {mixing_op}")

        # Zero-init residual output projection for stable iterative cellular dynamics
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mixing_op == "swiglu":
            a, b = self.in_proj(x).chunk(2, dim=1)
            return self.out_proj(F.silu(a) * b)
        if self.mixing_op == "geglu":
            a, b = self.in_proj(x).chunk(2, dim=1)
            return self.out_proj(F.gelu(a) * b)
        if self.mixing_op == "mlp_silu":
            return self.out_proj(F.silu(self.in_proj(x)))
        # gated_conv
        a, b = self.in_proj(x).chunk(2, dim=1)
        return self.out_proj(F.silu(self.mid_dw(a)) * b)


class EndocrineGlobalSignaling(nn.Module):
    """Biological hormonal broadcast providing full-image receptive field from Step 1.

    Pools global avg + max cellular statistics (``2C -> C/4 -> C``) and multiplicatively
    modulates every cell via ``x * (1 + 0.5 * tanh(hormone))``. Optionally fuses an
    external whole-image coarse hormone signal during sparse Fine Morphogenesis.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(16, channels // 4)
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
        )
        # Zero-init so initial step starts as pure identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def extract_hormone(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=(-2, -1), keepdim=True)
        max_p = x.amax(dim=(-2, -1), keepdim=True)
        return self.net(torch.cat([avg_p, max_p], dim=1))

    def forward(
        self,
        x: torch.Tensor,
        global_hormone: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hormone = self.extract_hormone(x)
        if global_hormone is not None:
            hormone = 0.5 * (hormone + global_hormone)
        return x * (1.0 + 0.5 * torch.tanh(hormone))


class MorphoCell(nn.Module):
    """Unified weight-shared Morphogenetic Cell DNA.

    Performs residual cellular morphogenesis:
        H(t+1) = H(t) + alpha_t * FiLM_t(Mixing(Hormone(Perception(Norm(H(t))))))

    Works identically on both full 2D coarse grids ``[B, C, H_c, W_c]`` and
    sparse fine mitosis patch batches ``[B * K, C, 4, 4]``.
    """

    def __init__(
        self,
        channels: int,
        total_steps: int,
        perception_ops: Sequence[str] = ("local_3x3", "dilated_3x3"),
        mixing_op: str = "swiglu",
        expand_ratio: float = 2.0,
        use_step_film: bool = True,
        use_hormonal_context: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.total_steps = total_steps
        self.use_step_film = use_step_film
        self.use_hormonal_context = use_hormonal_context

        num_groups = 8 if channels % 8 == 0 else 4
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.perception = MorphoPerception(channels, perception_ops)
        self.endocrine = EndocrineGlobalSignaling(channels) if use_hormonal_context else None
        self.mixing = EvolvedMixingBlock(channels, mixing_op=mixing_op, expand_ratio=expand_ratio)

        # Temporal Gene Expression (FiLM modulation per developmental step)
        if use_step_film:
            self.step_gamma = nn.Parameter(torch.ones(total_steps, 1, channels, 1, 1))
            self.step_beta = nn.Parameter(torch.zeros(total_steps, 1, channels, 1, 1))

        # Per-step residual metabolic gain
        self.step_alpha = nn.Parameter(torch.full((total_steps,), 0.5))

    def compute_global_hormone(self, coarse_state: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract whole-image hormone signal ``[B, C, 1, 1]`` for broadcasting to Fine patches."""
        if self.endocrine is None:
            return None
        return self.endocrine.extract_hormone(self.norm(coarse_state))

    def forward(
        self,
        state: torch.Tensor,
        step_idx: int,
        global_hormone: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Advance cellular state by one morphogenetic step.

        Args:
            state: Cellular state tensor ``[N, C, H, W]``.
            step_idx: Integer developmental step index in ``[0, total_steps - 1]``.
            global_hormone: Optional whole-image hormone broadcast ``[N, C, 1, 1]``.

        Returns:
            Updated cellular state tensor of identical shape ``[N, C, H, W]``.
        """
        idx = min(step_idx, self.total_steps - 1)
        h = self.norm(state)
        h = self.perception(h)
        if self.endocrine is not None:
            h = self.endocrine(h, global_hormone=global_hormone)
        delta = self.mixing(h)
        if self.use_step_film:
            delta = self.step_gamma[idx] * delta + self.step_beta[idx]
        return state + self.step_alpha[idx] * delta
