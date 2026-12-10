"""Organ 1 & Organ 2: Fast Peripheral Overview Stream + Deep Reverse-Hierarchy Top-Down Dynamic Focus Cortex (LagNet v10.2).

Biologically grounded in Reverse Hierarchy Theory (Hochstein & Ahissar, 2002) & V4 Dynamic
Receptive Field Modulation (Moran & Desimone, 1985; Kar & DiCarlo, Science 2019):

  1. ``ImageFieldEncoder`` (Organ 1 — Fast 1-Pass Peripheral Overview Stream):
       V1 (56x56) -> V2 (28x28, lossless 2x2 sub-pixel fold) -> V4_base (14x14) -> V5_overview (7x7)
     Runs ONCE per image (cached across all ticks and across P=16 Baldwin genomes in <3s!).
     Provides Tick-0 global peripheral gist so easy images can halt immediately.

  2. ``TopDownFocusCortex`` (Organ 2 — Deep Reverse-Hierarchy Top-Down Dynamic 2D Cortex):
     Triggered ONCE on Tick 1 by the brain's Top-Down Overview belief ``td_percept`` and
     continuous 14x14 spatial attention map ``td_salience_2d``:
       - Continuous Top-Down Foveal Injection on the ENTIRE 14x14 grid (0% topk context loss!):
           F_14 = V4_base + (0.5 + 0.5 * A_TD) * W_{v2->v4}(V2_sub)
       - Shared Top-Down latent code ``td_code`` driving parallel-BN ``_TopDownDynamicConvBlock``
         stacks at 14x14 (V4_focus) and 7x7 (V5_focus) with scale-isolated BN before blending.
       - Top-Down Gated 2D-RoPE Global Mobile-MQA at 7x7 (49 tokens, ~0.006 GFLOPs) providing
         instant full-image lateral contextual integration across V5_focus!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_2d_rope_freqs(head_dim: int, base: float = 10000.0) -> torch.Tensor:
    """Create 2D Continuous RoPE angular frequencies for coordinates in [-1, 1]^2."""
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

    Satisfies exact Fovea-Centered Grid-Cell translation equivariance:
        ``<RoPE(q_c, g_c), RoPE(k_j, p_j)> = <q_c, R(p_j - g_c) k_j>``.
    """
    orig_dtype = x.dtype
    freqs = inv_freq.to(device=x.device, dtype=torch.float32)
    c = coords.float()
    ang_x = c[..., 0:1] * freqs
    ang_y = c[..., 1:2] * freqs
    angles = torch.cat([ang_x, ang_y], dim=-1)

    cos = torch.cos(angles).unsqueeze(1).to(dtype=orig_dtype)
    sin = torch.sin(angles).unsqueeze(1).to(dtype=orig_dtype)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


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
    """Battle-tested compact inverted residual block with SE & BatchNorm2d (full residual speed on Ep 1!)."""

    def __init__(self, channels: int, expand: float = 1.75, kernel_size: int = 3, se_reduction: int = 4) -> None:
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
        self.se = _SEBlock(hidden, reduction=se_reduction)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.pw1(x)))
        h = self.se(self.act(self.bn2(self.dw(h))))
        return x + self.bn3(self.pw2(h))


class _TopDownDynamicConvBlock(nn.Module):
    """Reverse-Hierarchy Top-Down Dynamic Multi-Scale 2D Cortical Block (V4/V5 Focus, LagNet v10.3).

    100% biologically unified V4/V5 Top-Down Dynamic Receptive Field Modulation (Moran & Desimone,
    1985) + Dendritic Gain Modulation:
      1. Top-Down belief code ``td_code`` dynamically blends fine (``k_fine=3``) and holistic
         (``k_wide=5/7``) 2D depthwise receptive fields directly on the ``C``-channel sheet (with
         scale-isolated BatchNorm BEFORE blending) and applies per-channel Top-Down gain!
      2. Eliminates redundant bottom-up SE and narrow InvertedRes bottlenecks, freeing capacity
         for 32-aligned wide cortical nonlinear expansion (``V4: 2.0x = 256``, ``V5: 1.625x = 416``)
         with full-strength residual initialization (``bn3 = 1.0``) for rapid Ep 1-2 convergence!
    """

    def __init__(
        self,
        channels: int,
        td_code_dim: int,
        expand: float = 2.0,
        k_fine: int = 3,
        k_wide: int = 7,
    ) -> None:
        super().__init__()
        # Align hidden width to multiple of 32 for peak BF16 Tensor Core utilization!
        raw_hidden = int(round(channels * expand))
        hidden = max(32, ((raw_hidden + 16) // 32) * 32)
        self.dw_fine = nn.Conv2d(
            channels,
            channels,
            kernel_size=k_fine,
            padding=k_fine // 2,
            groups=channels,
            bias=False,
        )
        self.bn_fine = nn.BatchNorm2d(channels)
        self.dw_wide = nn.Conv2d(
            channels,
            channels,
            kernel_size=k_wide,
            padding=k_wide // 2,
            groups=channels,
            bias=False,
        )
        self.bn_wide = nn.BatchNorm2d(channels)
        self.td_mod = nn.Linear(td_code_dim, channels * 2, bias=True)
        nn.init.normal_(self.td_mod.weight, std=1e-2)
        nn.init.zeros_(self.td_mod.bias)

        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor, td_code: torch.Tensor) -> torch.Tensor:
        b_f = self.bn_fine(self.dw_fine(x))
        b_w = self.bn_wide(self.dw_wide(x))
        r_pi, r_gain = self.td_mod(td_code.to(dtype=x.dtype)).chunk(2, dim=-1)
        pi = torch.sigmoid(r_pi).unsqueeze(-1).unsqueeze(-1)
        gain = (1.0 + 0.5 * torch.tanh(r_gain.float())).to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
        u = self.act((1.0 - pi) * b_f + pi * b_w) * gain
        h = self.act(self.bn1(self.pw1(u)))
        return x + self.bn3(self.pw2(h))


class _TopDownGlobalMQABlock(nn.Module):
    """Top-Down Gated 2D-RoPE Global Mobile-MQA on V5_focus (7x7 = 49 tokens, ~0.006 GFLOPs!).

    Gives every spatial patch in V5_focus instant full-image relational context (like MobileNetV4
    Mobile-MQA / MobileViT) while Top-Down belief ``td_code`` gates lateral V5/IT connections!
    Uses 4 Query/Value heads sharing 1 Key head + 2D continuous RoPE (resolution-agnostic for COCO!).
    """

    def __init__(self, channels: int, td_code_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        # Keep head_dim divisible by 4 for exact 2D RoPE (pico: 24 -> 87K, nano: 32 -> 141K, small: 36 -> 185K)
        raw_hd = max(16, int(round((channels * 0.375) / num_heads)))
        self.head_dim = max(16, (raw_hd // 4) * 4)
        self.attn_dim = self.num_heads * self.head_dim

        self.norm = nn.LayerNorm(channels)
        self.q_proj = nn.Linear(channels, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(channels, self.head_dim, bias=False)  # Shared MQA key head!
        self.v_proj = nn.Linear(channels, self.attn_dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.o_proj = nn.Linear(self.attn_dim, channels, bias=True)
        self.td_gate = nn.Linear(td_code_dim, channels, bias=True)
        nn.init.normal_(self.td_gate.weight, std=1e-2)
        nn.init.zeros_(self.td_gate.bias)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.75))
        self.register_buffer("rope_freqs", build_2d_rope_freqs(self.head_dim), persistent=False)

    def forward(self, x: torch.Tensor, td_code: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        tokens = self.norm(x.flatten(2).transpose(1, 2))  # [B, N, C]
        coords = ImageFieldEncoder.build_coords(h, w, x.device).expand(b, -1, -1)

        q = self.q_proj(tokens).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tokens).view(b, n, 1, self.head_dim).transpose(1, 2)
        v = self.v_proj(tokens).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        q = apply_2d_rope(self.q_norm(q), coords, self.rope_freqs)
        k = apply_2d_rope(self.k_norm(k), coords, self.rope_freqs).expand(-1, self.num_heads, -1, -1)

        attn_out = F.scaled_dot_product_attention(q, k, v)  # Flash SDPA on H200!
        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(b, n, self.attn_dim))
        gate = (1.0 + 0.5 * torch.tanh(self.td_gate(td_code.to(dtype=out.dtype)).float())).to(dtype=out.dtype)
        out_2d = (out * gate.unsqueeze(1)).transpose(1, 2).contiguous().view(b, c, h, w)
        return x + self.gamma.to(dtype=x.dtype) * out_2d


class TopDownFocusCortex(nn.Module):
    """Organ 2: Deep Reverse-Hierarchy Top-Down Dynamic Focus Cortex (V4_focus @ 14x14 -> V5_focus @ 7x7, v10.2).

    Triggered ONCE on Tick 1 by the brain's Overview belief ``td_percept`` and spatial
    salience map ``td_salience_2d``, upgrading BOTH the 14x14 fine visual world AND the 7x7
    high-level cortical map with shared-code Top-Down dynamic convs + Global Mobile-MQA!
    """

    def __init__(
        self,
        v2_dim: int,
        v4_dim: int,
        v5_dim: int,
        embed_dim: int,
        td_dim: int,
        focus_v4_blocks: int = 4,
        focus_v5_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.v2_subpixel_dim = v2_dim * 4
        self.v4_dim = v4_dim
        self.v5_dim = v5_dim
        self.embed_dim = embed_dim
        td_code_dim = 24

        # ONE shared Top-Down semantic compressor for the entire Focus Cortex (saves ~62K params!)
        self.td_compress = nn.Sequential(
            nn.Linear(td_dim, td_code_dim, bias=True),
            nn.SiLU(inplace=True),
        )

        # Continuous Top-Down Foveal Injection on the ENTIRE 14x14 2D grid (zero topk context loss!)
        self.v2_sub_to_v4 = nn.Sequential(
            nn.Conv2d(self.v2_subpixel_dim, v4_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(v4_dim),
        )
        self.v2_inject_gain = nn.Parameter(torch.full((1, v4_dim, 1, 1), 0.75))
        self.v4_in_norm = RMSNorm2d(v4_dim)

        # Deep UNIQUE Top-Down Dynamic Multi-Scale V4 cortical stack @ 14x14 (wide 2.0x = 256!)
        self.focus_v4 = nn.ModuleList(
            [
                _TopDownDynamicConvBlock(
                    v4_dim,
                    td_code_dim=td_code_dim,
                    expand=2.00,
                    k_fine=3,
                    k_wide=(5 if i == 0 else 7),
                )
                for i in range(max(1, focus_v4_blocks))
            ]
        )
        self.v4_focus_norm = RMSNorm2d(v4_dim)

        # Downsample refined V4_focus -> V5_focus @ 7x7 with learnable peripheral anchor (prioritizes V4_focus!)
        self.v5_ds = _SepDownsample(v4_dim, v5_dim, kernel_size=3)
        self.v5_overview_mix = nn.Parameter(torch.full((1, v5_dim, 1, 1), 0.25))
        self.v5_in_norm = RMSNorm2d(v5_dim)
        self.focus_v5 = nn.ModuleList(
            [
                _TopDownDynamicConvBlock(
                    v5_dim,
                    td_code_dim=td_code_dim,
                    expand=1.50,
                    k_fine=3,
                    k_wide=5,
                )
                for _ in range(max(1, focus_v5_blocks))
            ]
        )
        # Global 2D-RoPE Mobile-MQA across all 7x7 = 49 V5_focus patches (~0.006 GFLOPs!)
        self.v5_global_attn = _TopDownGlobalMQABlock(v5_dim, td_code_dim=td_code_dim, num_heads=4)

    def forward(
        self,
        v4_base: torch.Tensor,
        v2_sub: torch.Tensor,
        v5_overview: torch.Tensor,
        td_percept: torch.Tensor,
        td_salience_2d: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run ONE Top-Down Dynamic Cortical Focus sweep at 14x14 -> 7x7."""
        td_code = self.td_compress(td_percept.to(dtype=v4_base.dtype))

        # 1. Continuous Top-Down Foveal Magnification across the full 14x14 grid
        hf, wf = v4_base.shape[-2:]
        sal_up = F.interpolate(td_salience_2d.float(), size=(hf, wf), mode="bilinear", align_corners=False)
        sal_max = sal_up.flatten(2).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-5)
        fov_gain = (0.50 + 0.50 * (sal_up / sal_max)).to(dtype=v4_base.dtype)
        v4_f = self.v4_in_norm(v4_base + self.v2_inject_gain.to(dtype=v4_base.dtype) * fov_gain * self.v2_sub_to_v4(v2_sub))

        # 2. Deep UNIQUE Top-Down Dynamic V4 blocks @ 14x14
        for blk in self.focus_v4:
            v4_f = blk(v4_f, td_code)

        # 3. Deep UNIQUE Top-Down Dynamic V5 blocks + Global 2D-RoPE Mobile-MQA @ 7x7
        v5_f = self.v5_in_norm(self.v5_ds(v4_f) + self.v5_overview_mix.to(dtype=v4_base.dtype) * v5_overview)
        for blk in self.focus_v5:
            v5_f = blk(v5_f, td_code)
        v5_f = self.v5_global_attn(v5_f, td_code)

        fine_raw_focus = (
            torch.cat([self.v4_focus_norm(v4_f), v2_sub], dim=1)
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
        )
        return {
            "v4_focus": v4_f,
            "v5_focus": v5_f,
            "fine_raw_focus": fine_raw_focus,
        }


class ImageFieldEncoder(nn.Module):
    """Organ 1: 1-Pass Fast Peripheral Overview Stream + Dual-Aperture Foveal Gatherer (LagNet v10.2)."""

    def __init__(
        self,
        v1_dim: int = 32,
        v2_dim: int = 64,
        v4_dim: int = 128,
        v5_dim: int = 256,
        embed_dim: int = 160,
        v4_blocks: int = 2,
        v5_blocks: int = 1,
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
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=3, se_reduction=4),
            _InvertedResSE(v2_dim, expand=2.0, kernel_size=5, se_reduction=4),
        )
        v4_layers = [_ConvBNAct(v2_dim, v4_dim, kernel_size=3, stride=2)]
        for i in range(max(1, v4_blocks)):
            v4_layers.append(_InvertedResSE(v4_dim, expand=1.75, kernel_size=(3 if i == 0 else 5), se_reduction=8))
        self.v4_stage = nn.Sequential(*v4_layers)

        v5_layers = [_SepDownsample(v4_dim, v5_dim, kernel_size=3)]
        for _ in range(max(1, v5_blocks)):
            v5_layers.append(_InvertedResSE(v5_dim, expand=1.50, kernel_size=5, se_reduction=8))
        self.v5_stage = nn.Sequential(*v5_layers)

        if v5_dim == embed_dim:
            self.coarse_proj: nn.Module = RMSNorm2d(embed_dim)
        else:
            self.coarse_proj = nn.Sequential(
                nn.Conv2d(v5_dim, embed_dim, kernel_size=1, bias=False),
                RMSNorm2d(embed_dim),
            )

        self.v2_norm = RMSNorm2d(v2_dim)

        # Compact split foveal projection executed ONLY on the M=32 selected foveal cells (6x cheaper than dense!):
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
        """Encode image ONCE into cached Overview maps (V1, V2_sub, V4_base, V5_overview)."""
        v1 = self.v1_stage(images)
        v2 = self.v2_stage(v1)
        v4_base = self.v4_stage(v2)
        v5_overview = self.v5_stage(v4_base)

        coarse_map = self.coarse_proj(v5_overview)
        hc, wc = coarse_map.shape[-2:]
        hf, wf = v4_base.shape[-2:]
        coarse_tokens = coarse_map.flatten(2).transpose(1, 2).contiguous()  # [B, N_c, D_col]

        v2_normed = self.v2_norm(v2)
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

        return {
            "v1": v1,
            "v2": v2,
            "v2_sub": v2_sub,
            "v4_base": v4_base,
            "v5_overview": v5_overview,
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
        """Select Top-M Dual-Aperture free-form foveal cells & project refined V4_focus + lossless V2_sub."""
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
