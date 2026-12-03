"""Stage 1, Stage 1b (Macro), & Stage 3: Shared MorphoCell v2 Bio-DNA.

A single weight-shared cellular update rule drives:
- Stage 1 (Coarse Peripheral Morphogenesis on stride-16 grid)
- Stage 1b (Optional Hierarchical Macro Morphogenesis on stride-32 grid + SHViT attention)
- Stage 3 (Fine Foveated Morphogenesis on surviving Top-K 4x4 mitosis patches)

Bio-DNA v2 Mechanisms (all evolvable via ``MorphoGenome`` & 100% v1.0 compatible):
1. Alternative RNA Splicing (KernelWarehouse, ICML 2024): Input- & step-dependent dynamic
   assembly of partitioned kernel tiles from a compact shared gene bank.
2. Epigenetic Low-Rank Gene Expression: Step-conditioned low-rank adapters
   ``W_t = W_base + U_t @ V_t`` specializing each developmental step ``t``.
3. Star-Morpho Mixing (StarNet, CVPR 2024): Polynomial element-wise multiplication
   creating implicit ``2^T`` high-dimensional width across recursive steps.
4. Structural Re-parameterization (RepViT, CVPR 2024): Multi-branch DWConv during
   training fused algebraically into a single conv at deployment (0 inference cost).
5. Multi-Compartment Hyper-Connections (ICLR 2025) & Soft Mixture-of-Recursions (2026).
6. Paracrine Macro-Diffusion & Single-Head Macro Attention (SHViT, CVPR 2024).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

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


class RepDepthwiseConv(nn.Module):
    """Structural Re-parameterized Depthwise Conv (RepViT/MobileOne style).

    During training: runs parallel ``k×k + (3×3 if k>=5) + 1×1 + identity`` with BN.
    Call ``reparameterize()`` for deployment to fuse into ONE single ``k×k`` DWConv
    (0 extra inference params, 0 extra FLOPs).
    """

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.deployed = False

        self.dw_k = nn.Conv2d(
            channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=channels, bias=False
        )
        self.bn_k = nn.BatchNorm2d(channels)

        self.has_dw3 = kernel_size >= 5
        if self.has_dw3:
            self.dw_3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
            self.bn_3 = nn.BatchNorm2d(channels)
        else:
            self.dw_3 = None
            self.bn_3 = None

        self.dw_1 = nn.Conv2d(channels, channels, kernel_size=1, padding=0, groups=channels, bias=False)
        self.bn_1 = nn.BatchNorm2d(channels)
        self.bn_id = nn.BatchNorm2d(channels)
        self.fused_conv: Optional[nn.Conv2d] = None

    @staticmethod
    def _fuse_bn_tensor(
        weight: torch.Tensor,
        bn: nn.BatchNorm2d,
        target_k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        std = (running_var + eps).sqrt()
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        w = weight * scale
        cur_k = w.shape[-1]
        if cur_k < target_k:
            pad = (target_k - cur_k) // 2
            w = F.pad(w, [pad, pad, pad, pad])
        b = beta - running_mean * gamma / std
        return w, b

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Algebraically fuse all training branches into one single ``k×k`` depthwise conv."""
        if self.deployed:
            return
        k = self.kernel_size
        w_tot, b_tot = self._fuse_bn_tensor(self.dw_k.weight, self.bn_k, k)
        if self.has_dw3 and self.dw_3 is not None and self.bn_3 is not None:
            w3, b3 = self._fuse_bn_tensor(self.dw_3.weight, self.bn_3, k)
            w_tot = w_tot + w3
            b_tot = b_tot + b3
        w1, b1 = self._fuse_bn_tensor(self.dw_1.weight, self.bn_1, k)
        w_tot = w_tot + w1
        b_tot = b_tot + b1

        id_w = torch.zeros_like(w_tot)
        id_w[:, 0, k // 2, k // 2] = 1.0
        wid, bid = self._fuse_bn_tensor(id_w, self.bn_id, k)
        w_tot = w_tot + wid
        b_tot = b_tot + bid

        fused = nn.Conv2d(
            self.channels, self.channels, kernel_size=k, padding=k // 2, groups=self.channels, bias=True
        ).to(device=w_tot.device, dtype=w_tot.dtype)
        fused.weight.copy_(w_tot)
        fused.bias.copy_(b_tot)
        self.fused_conv = fused
        self.deployed = True
        # Free training branches
        self.dw_k = None  # type: ignore[assignment]
        self.bn_k = None  # type: ignore[assignment]
        self.dw_3 = None
        self.bn_3 = None
        self.dw_1 = None  # type: ignore[assignment]
        self.bn_1 = None  # type: ignore[assignment]
        self.bn_id = None  # type: ignore[assignment]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed and self.fused_conv is not None:
            return self.fused_conv(x)
        out = self.bn_k(self.dw_k(x)) + self.bn_1(self.dw_1(x)) + self.bn_id(x)
        if self.has_dw3 and self.dw_3 is not None and self.bn_3 is not None:
            out = out + self.bn_3(self.dw_3(x))
        return out


class ParacrineMacroDiffusion(nn.Module):
    """Multi-scale paracrine diffusion branch (pool 2x -> DWConv 3x3 -> upsample)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        if h >= 4 and w >= 4:
            pooled = F.avg_pool2d(x, kernel_size=2, stride=2)
            diffused = self.bn(self.dw(pooled))
            return F.interpolate(diffused, size=(h, w), mode="bilinear", align_corners=False)
        return self.bn(self.dw(x))


class MorphoPerception(nn.Module):
    """Multi-branch cellular neighborhood perception configured by the genome."""

    def __init__(
        self,
        channels: int,
        perception_ops: Sequence[str],
        total_steps: int = 1,
        use_rep_perception: bool = False,
    ) -> None:
        super().__init__()
        self.total_steps = max(1, total_steps)
        self.ops = nn.ModuleList()
        for op_name in perception_ops:
            if op_name == "local_3x3":
                if use_rep_perception:
                    self.ops.append(RepDepthwiseConv(channels, kernel_size=3))
                else:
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
                if use_rep_perception:
                    self.ops.append(RepDepthwiseConv(channels, kernel_size=5))
                else:
                    self.ops.append(
                        nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
                    )
            elif op_name == "local_7x7":
                if use_rep_perception:
                    self.ops.append(RepDepthwiseConv(channels, kernel_size=7))
                else:
                    self.ops.append(
                        nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
                    )
            elif op_name == "macro_diffusion":
                self.ops.append(ParacrineMacroDiffusion(channels))
            elif op_name in ("sobel_xy", "laplacian"):
                self.ops.append(FixedSpatialFilter(channels, mode=op_name))
            else:
                raise ValueError(f"Unknown perception op: {op_name}")

        # Step-conditioned per-channel branch weighting + grouped self/neighbor fusion
        self.branch_scales = nn.Parameter(
            torch.ones(self.total_steps, len(self.ops), 1, channels, 1, 1) / len(self.ops)
        )
        groups = 4 if channels % 4 == 0 else 1
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, groups=groups, bias=False)

    def reparameterize(self) -> None:
        for op in self.ops:
            if isinstance(op, RepDepthwiseConv):
                op.reparameterize()

    def forward(self, x: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        s_idx = min(step_idx, self.total_steps - 1)
        neighbor_msg = torch.zeros_like(x)
        for idx, op in enumerate(self.ops):
            scale = self.branch_scales[s_idx, idx].to(dtype=x.dtype)
            neighbor_msg = neighbor_msg + scale * op(x).to(dtype=x.dtype)
        return self.fuse(torch.cat([x, neighbor_msg], dim=1))


class KernelWarehouseConv1x1(nn.Module):
    """Alternative RNA Splicing 1x1 Conv (KernelWarehouse, ICML 2024).

    When ``warehouse_cells == 1``: standard ``nn.Conv2d(1x1)`` (100% v1.0 parity).
    When ``warehouse_cells > 1``: partitions ``[out_ch, in_ch]`` into ``2×2 = 4`` tiles
    and dynamically splices each tile from a shared warehouse of ``M`` kernel cells
    conditioned on BOTH input global context and developmental step ``t``.
    With ``M = 4`` tiles, total core weight count equals 1.0x a static Conv2d while
    generating input- and step-specific full-rank matrices in a single cuBLAS ``bmm``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        warehouse_cells: int = 1,
        total_steps: int = 1,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.warehouse_cells = max(1, warehouse_cells)
        self.total_steps = max(1, total_steps)
        self.use_warehouse = (
            self.warehouse_cells > 1 and in_channels % 2 == 0 and out_channels % 2 == 0
        )

        if not self.use_warehouse:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
            if zero_init:
                nn.init.zeros_(self.conv.weight)
                nn.init.zeros_(self.conv.bias)
            # Expose .weight / .bias directly for consistent introspection
            self.weight = self.conv.weight
            self.bias = self.conv.bias
        else:
            self.conv = None
            self.tile_in = in_channels // 2
            self.tile_out = out_channels // 2
            self.num_partitions = 4  # 2x2 block partition of [out_channels, in_channels]
            m = self.warehouse_cells

            self.weight = nn.Parameter(torch.empty(m, self.tile_out, self.tile_in))
            self.bias = nn.Parameter(torch.zeros(out_channels))
            if zero_init:
                nn.init.zeros_(self.weight)
            else:
                nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

            # Ultra-lightweight RNA Splicing router: GAP(x) -> [B, 4, M]
            mid = max(16, in_channels // 4)
            self.router = nn.Sequential(
                nn.Linear(in_channels, mid, bias=False),
                nn.SiLU(inplace=True),
                nn.Linear(mid, self.num_partitions * m, bias=False),
            )
            nn.init.zeros_(self.router[-1].weight)
            # Step-specific splicing preference initialized distinctly per partition
            step_bias = torch.zeros(self.total_steps, self.num_partitions, m)
            for p in range(self.num_partitions):
                step_bias[:, p, p % m] = 1.0
            self.step_bias = nn.Parameter(step_bias)

    def forward(self, x: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        if not self.use_warehouse and self.conv is not None:
            return self.conv(x)

        b, c_in, h, w = x.shape
        s_idx = min(step_idx, self.total_steps - 1)
        m = self.warehouse_cells

        pooled = x.mean(dim=(-2, -1))  # [B, C_in]
        logits = self.router(pooled).view(b, self.num_partitions, m)
        logits = logits + self.step_bias[s_idx].unsqueeze(0).to(dtype=logits.dtype)
        # Temperature-scaled normalized mixing preserving gradient & negative weights
        alpha = F.softmax(logits.float(), dim=-1).to(dtype=x.dtype)  # [B, 4, M]

        bank = self.weight.to(dtype=x.dtype)  # [M, tile_out, tile_in]
        # Assemble [B, 4, tile_out, tile_in] -> [B, out_channels, in_channels]
        tiles = torch.einsum("bpm,moi->bpoi", alpha, bank)
        w_eff = (
            tiles.view(b, 2, 2, self.tile_out, self.tile_in)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b, self.out_channels, c_in)
        )
        out = torch.bmm(w_eff, x.flatten(2)).view(b, self.out_channels, h, w)
        return out + self.bias.to(dtype=out.dtype).view(1, -1, 1, 1)


class EpigeneticLoRA(nn.Module):
    """Step-Conditioned Low-Rank Gene Expression (``W_t = W_base + U_t @ V_t``)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rank: int,
        total_steps: int,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.total_steps = max(1, total_steps)
        self.v = nn.Parameter(torch.empty(self.total_steps, rank, in_channels))
        self.u = nn.Parameter(torch.zeros(self.total_steps, out_channels, rank))
        nn.init.kaiming_uniform_(self.v, a=math.sqrt(5))
        self.scale = 1.0 / math.sqrt(max(1, rank))

    def forward(self, x: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        idx = min(step_idx, self.total_steps - 1)
        vw = self.v[idx].to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        uw = self.u[idx].to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        return F.conv2d(F.conv2d(x, vw), uw) * self.scale


class EvolvedMixingBlock(nn.Module):
    """Cellular metabolism / channel mixing block selected by genome evolution."""

    def __init__(
        self,
        channels: int,
        mixing_op: str = "swiglu",
        expand_ratio: float = 2.0,
        total_steps: int = 1,
        warehouse_cells: int = 1,
        epigenetic_rank: int = 0,
    ) -> None:
        super().__init__()
        hidden = max(16, int(round(channels * expand_ratio / 8.0)) * 8)
        self.mixing_op = mixing_op
        self.hidden = hidden
        self.epigenetic_rank = epigenetic_rank

        if mixing_op in ("swiglu", "geglu"):
            self.in_proj = KernelWarehouseConv1x1(channels, hidden * 2, warehouse_cells, total_steps)
            self.out_proj = KernelWarehouseConv1x1(
                hidden, channels, warehouse_cells, total_steps, zero_init=True
            )
            in_out_ch = hidden * 2
        elif mixing_op == "mlp_silu":
            self.in_proj = KernelWarehouseConv1x1(channels, hidden, warehouse_cells, total_steps)
            self.out_proj = KernelWarehouseConv1x1(
                hidden, channels, warehouse_cells, total_steps, zero_init=True
            )
            in_out_ch = hidden
        elif mixing_op == "gated_conv":
            self.in_proj = KernelWarehouseConv1x1(channels, hidden * 2, warehouse_cells, total_steps)
            self.mid_dw = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
            self.out_proj = KernelWarehouseConv1x1(
                hidden, channels, warehouse_cells, total_steps, zero_init=True
            )
            in_out_ch = hidden * 2
        elif mixing_op == "star_dw":
            # StarNet (CVPR 2024) polynomial kernel trick: DW -> (f1(x) * SiLU(f2(x))) -> out_proj -> DW
            self.pre_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
            self.pre_bn = nn.BatchNorm2d(channels)
            self.in_proj = KernelWarehouseConv1x1(channels, hidden * 2, warehouse_cells, total_steps)
            self.out_proj = KernelWarehouseConv1x1(
                hidden, channels, warehouse_cells, total_steps, zero_init=True
            )
            self.post_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
            in_out_ch = hidden * 2
        else:
            raise ValueError(f"Unknown mixing_op: {mixing_op}")

        if epigenetic_rank > 0:
            self.epi_in = EpigeneticLoRA(channels, in_out_ch, epigenetic_rank, total_steps)
            self.epi_out = EpigeneticLoRA(hidden, channels, epigenetic_rank, total_steps)
        else:
            self.epi_in = None
            self.epi_out = None

    def _apply_in(self, x: torch.Tensor, step_idx: int) -> torch.Tensor:
        out = self.in_proj(x, step_idx=step_idx)
        if self.epi_in is not None:
            out = out + self.epi_in(x, step_idx=step_idx)
        return out

    def _apply_out(self, x: torch.Tensor, step_idx: int) -> torch.Tensor:
        out = self.out_proj(x, step_idx=step_idx)
        if self.epi_out is not None:
            out = out + self.epi_out(x, step_idx=step_idx)
        return out

    def forward(self, x: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        if self.mixing_op == "swiglu":
            a, b = self._apply_in(x, step_idx).chunk(2, dim=1)
            return self._apply_out(F.silu(a) * b, step_idx)
        if self.mixing_op == "geglu":
            a, b = self._apply_in(x, step_idx).chunk(2, dim=1)
            return self._apply_out(F.gelu(a) * b, step_idx)
        if self.mixing_op == "mlp_silu":
            return self._apply_out(F.silu(self._apply_in(x, step_idx)), step_idx)
        if self.mixing_op == "gated_conv":
            a, b = self._apply_in(x, step_idx).chunk(2, dim=1)
            return self._apply_out(F.silu(self.mid_dw(a)) * b, step_idx)
        # star_dw (StarNet polynomial multiplication)
        h = self.pre_bn(self.pre_dw(x))
        a, b = self._apply_in(h, step_idx).chunk(2, dim=1)
        star = F.relu6(a) * b
        out = self._apply_out(star, step_idx)
        return self.post_dw(out)


class EndocrineGlobalSignaling(nn.Module):
    """Biological hormonal broadcast providing full-image receptive field from Step 1."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(16, channels // 4)
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
        )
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
            hormone = 0.5 * (hormone + global_hormone.to(dtype=hormone.dtype))
        return x * (1.0 + 0.5 * torch.tanh(hormone))


class SingleHeadMacroAttention(nn.Module):
    """Memory-efficient Single-Head Self-Attention at Stride-32 (SHViT, CVPR 2024).

    At stride-32 (7×7 = 49 tokens for 224×224 ImageNet, 20×20 = 400 tokens for 640×640 COCO),
    a single attention head on a compact ``qk_dim`` subset of channels provides true global
    token-to-token reasoning with near-zero FLOPs and Tensor-Core SDPA fusion.
    """

    def __init__(self, channels: int, qk_ratio: float = 0.25) -> None:
        super().__init__()
        self.channels = channels
        self.qk_dim = max(16, int(round(channels * qk_ratio / 8.0)) * 8)
        self.norm = nn.GroupNorm(num_groups=8 if channels % 8 == 0 else 4, num_channels=channels)
        self.qkv = nn.Conv2d(channels, self.qk_dim * 2 + channels, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = torch.split(qkv, [self.qk_dim, self.qk_dim, c], dim=1)
        # [B, 1, HW, D] for PyTorch fused SDPA (FlashAttention / Math)
        q = q.flatten(2).transpose(1, 2).unsqueeze(1)
        k = k.flatten(2).transpose(1, 2).unsqueeze(1)
        v = v.flatten(2).transpose(1, 2).unsqueeze(1)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.squeeze(1).transpose(1, 2).contiguous().view(b, c, h, w)
        return x + self.proj(attn_out)


class MacroMorphoStage(nn.Module):
    """Stage 1b: Hierarchical Stride-32 Macro Stage reusing the EXACT SAME Shared MorphoCell DNA."""

    def __init__(
        self,
        channels: int,
        macro_steps: int = 2,
        use_sh_attn: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.macro_steps = macro_steps
        self.downsample = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.sh_attn = SingleHeadMacroAttention(channels) if use_sh_attn else None
        self.upsample_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.upsample_proj.weight)
        nn.init.zeros_(self.upsample_proj.bias)
        self.fuse_gate = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        coarse_state: torch.Tensor,
        morpho_cell: "MorphoCell",
        step_offset: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run stride-32 macro morphogenesis and diffuse context back to stride-16.

        Returns:
            ``(enriched_coarse_s16, macro_state_s32)``
        """
        macro = self.downsample(coarse_state)  # [B, C, H/32, W/32]
        for dt in range(self.macro_steps):
            macro = morpho_cell(macro, step_idx=step_offset + dt)
            if self.sh_attn is not None and dt == self.macro_steps - 1:
                macro = self.sh_attn(macro)

        up_macro = F.interpolate(
            self.upsample_proj(macro),
            size=coarse_state.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        enriched = coarse_state + self.fuse_gate.to(dtype=coarse_state.dtype) * up_macro.to(
            dtype=coarse_state.dtype
        )
        return enriched, macro


class MorphoCell(nn.Module):
    """Unified weight-shared Morphogenetic Cell Bio-DNA v2.

    Supports both single-stream Markov evolution (``hyper_streams=1``) and
    Multi-Compartment Hyper-Connections (``hyper_streams=2``, ICLR 2025) as well as
    Soft Mixture-of-Recursions (``use_soft_recursion=True``) via ``run_sequence()``.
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
        epigenetic_rank: int = 0,
        warehouse_cells: int = 1,
        hyper_streams: int = 1,
        use_rep_perception: bool = False,
        use_soft_recursion: bool = False,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.total_steps = max(1, total_steps)
        self.use_step_film = use_step_film
        self.use_hormonal_context = use_hormonal_context
        self.hyper_streams = max(1, hyper_streams)
        self.use_soft_recursion = use_soft_recursion

        num_groups = 8 if channels % 8 == 0 else 4
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.perception = MorphoPerception(
            channels=channels,
            perception_ops=perception_ops,
            total_steps=self.total_steps,
            use_rep_perception=use_rep_perception,
        )
        self.endocrine = EndocrineGlobalSignaling(channels) if use_hormonal_context else None
        self.mixing = EvolvedMixingBlock(
            channels=channels,
            mixing_op=mixing_op,
            expand_ratio=expand_ratio,
            total_steps=self.total_steps,
            warehouse_cells=warehouse_cells,
            epigenetic_rank=epigenetic_rank,
        )

        # Temporal Gene Expression (FiLM modulation per developmental step)
        if use_step_film:
            self.step_gamma = nn.Parameter(torch.ones(self.total_steps, 1, channels, 1, 1))
            self.step_beta = nn.Parameter(torch.zeros(self.total_steps, 1, channels, 1, 1))

        # Per-step residual metabolic gain
        self.step_alpha = nn.Parameter(torch.full((self.total_steps,), 0.5))

        # Multi-Compartment Hyper-Connections (ICLR 2025) when hyper_streams == 2
        if self.hyper_streams > 1:
            k = self.hyper_streams
            self.hc_read = nn.Parameter(torch.full((self.total_steps, k), 1.0 / k))
            self.hc_write = nn.Parameter(torch.full((self.total_steps, k), 1.0 / k))
            eye = torch.eye(k).unsqueeze(0).repeat(self.total_steps, 1, 1)
            self.hc_mix = nn.Parameter(eye)
            self.hc_merge = nn.Parameter(torch.full((k,), 1.0 / k))
        else:
            self.hc_read = None
            self.hc_write = None
            self.hc_mix = None
            self.hc_merge = None

        # Soft Mixture-of-Recursions (2026): learned weights over up to (total_steps + 1) states
        if use_soft_recursion:
            init_logits = torch.linspace(-1.0, 1.5, self.total_steps + 1)
            self.soft_rec_logits = nn.Parameter(init_logits)
        else:
            self.soft_rec_logits = None

    def reparameterize(self) -> None:
        """Fuse all RepDepthwiseConv training branches into single inference convs."""
        self.perception.reparameterize()

    def compute_global_hormone(self, coarse_state: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract whole-image hormone signal ``[B, C, 1, 1]`` for broadcasting to Fine patches."""
        if self.endocrine is None:
            return None
        return self.endocrine.extract_hormone(self.norm(coarse_state))

    def _compute_delta(
        self,
        state: torch.Tensor,
        step_idx: int,
        global_hormone: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        idx = min(step_idx, self.total_steps - 1)
        h = self.norm(state)
        h = self.perception(h, step_idx=idx)
        if self.endocrine is not None:
            h = self.endocrine(h, global_hormone=global_hormone)
        delta = self.mixing(h, step_idx=idx)
        if self.use_step_film:
            delta = (
                self.step_gamma[idx].to(dtype=delta.dtype) * delta
                + self.step_beta[idx].to(dtype=delta.dtype)
            )
        return self.step_alpha[idx].to(dtype=delta.dtype) * delta

    def forward(
        self,
        state: torch.Tensor,
        step_idx: int,
        global_hormone: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Advance cellular state by one morphogenetic step."""
        delta = self._compute_delta(state, step_idx=step_idx, global_hormone=global_hormone)
        return state + delta.to(dtype=state.dtype)

    def run_sequence(
        self,
        init_state: torch.Tensor,
        num_steps: int,
        step_offset: int = 0,
        global_hormone: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Run ``num_steps`` recursive steps with Hyper-Connections & SoftMoR fusion.

        Returns:
            ``(final_state, prev_state_for_eq, trajectory_list)``
        """
        traj: list[torch.Tensor] = []
        states_for_soft: list[torch.Tensor] = [init_state]

        if self.hyper_streams == 1 or self.hc_read is None or self.hc_mix is None or self.hc_write is None:
            state = init_state
            prev = init_state
            for dt in range(num_steps):
                prev = state
                state = self.forward(state, step_idx=step_offset + dt, global_hormone=global_hormone)
                if return_trajectory:
                    traj.append(state)
                if self.use_soft_recursion:
                    states_for_soft.append(state)
        else:
            # Multi-Compartment Hyper-Connections (ICLR 2025): maintain K parallel streams
            k = self.hyper_streams
            streams = [init_state for _ in range(k)]
            prev = init_state
            state = init_state
            for dt in range(num_steps):
                idx = min(step_offset + dt, self.total_steps - 1)
                prev = state
                r_w = F.softmax(self.hc_read[idx].float(), dim=0).to(dtype=init_state.dtype)
                x_in = sum(r_w[j] * streams[j] for j in range(k))
                delta = self._compute_delta(x_in, step_idx=idx, global_hormone=global_hormone).to(
                    dtype=init_state.dtype
                )
                mix_m = self.hc_mix[idx].to(dtype=init_state.dtype)
                w_out = self.hc_write[idx].to(dtype=init_state.dtype)
                new_streams = []
                for i in range(k):
                    mixed = sum(mix_m[i, j] * streams[j] for j in range(k))
                    new_streams.append(mixed + w_out[i] * delta)
                streams = new_streams
                m_w = F.softmax(self.hc_merge.float(), dim=0).to(dtype=init_state.dtype)
                state = sum(m_w[j] * streams[j] for j in range(k))
                if return_trajectory:
                    traj.append(state)
                if self.use_soft_recursion:
                    states_for_soft.append(state)

        if self.use_soft_recursion and self.soft_rec_logits is not None and len(states_for_soft) > 1:
            n_s = len(states_for_soft)
            weights = F.softmax(self.soft_rec_logits[:n_s].float(), dim=0).to(dtype=state.dtype)
            state = sum(weights[i] * states_for_soft[i] for i in range(n_s))

        return state, prev, traj
