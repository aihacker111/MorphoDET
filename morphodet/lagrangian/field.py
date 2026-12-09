"""Organ 1: 1-Pass Dendritic Star-Retina + Global V5 (7x7) Peripheral Context + Cross-Scale Gated Fovea (LagNet v9.0).

Encodes the input image ONCE into a multi-scale visual world:
  - V1 @ 56x56 (32 ch)  -> sharp edges
  - V2 @ 28x28 (64 ch)  -> high-res sub-pixel texture preserved LOSSLESSLY via pure 2x2 sub-pixel fold!
  - V4 @ 14x14 (128 ch) -> large-kernel (5x5/7x7) Dendritic Star object-part representations
  - V5 @  7x7  (256 ch) -> 7x7 Dendritic Star + 2D-RoPE Global Peripheral Transformer (49 tokens, 100% global gist!)

During active sensorimotor ticks (t >= 1), ``gather_foveal_zoom`` selects Top-M free-form cells
using a Dual-Aperture policy (Anchor Lock + Baldwin-evolved IOR Explorer) and applies Cross-Scale
Gated Foveal Injection ONLY on the M=32 selected foveal locations:
    fov = LN(W_v4(V4) + sigmoid(gate(V4)) * W_v2(V2_sub))
preserving full D-dim V4 semantics while selectively injecting lossless 2x2 sub-pixel V2 edges!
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


class _RMSNorm1dField(nn.Module):
    """Fast FP32-safe RMSNorm over last dimension for peripheral global tokens."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(dtype=orig_dtype)


class _SEBlock(nn.Module):
    """Lightweight RMS-Energy Squeeze-and-Excitation channel recalibration (safe for zero-mean Star products!)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = (x.float().pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6).sqrt().to(dtype=x.dtype)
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


class _DendriticStarBlock(nn.Module):
    """Large-Kernel Dendritic Star Block: DWConv(k) -> SiLU(W_1 h) * (W_2 h) -> SE -> W_out.

    The multiplicative Star interaction ``SiLU(W_1 h) * (W_2 h)`` induces an implicit
    quadratic O(C^2) Hilbert feature space (multiplicative dendritic gating!) while
    keeping depthwise spatial mixing fast on the compact input channel width C.
    """

    def __init__(
        self,
        channels: int,
        expand: float = 1.25,
        kernel_size: int = 7,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        hidden = max(channels, int(round(channels * expand)))
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw_gv = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden * 2)
        self.se = _SEBlock(hidden, reduction=se_reduction)
        self.pw_out = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.dw(x))
        g, v = self.bn2(self.pw_gv(h)).chunk(2, dim=1)
        z = self.se(F.silu(g) * v)
        return x + self.gamma.to(dtype=x.dtype) * self.bn3(self.pw_out(z))


class _GlobalPeripheralMixer(nn.Module):
    """Lightweight 2D-RoPE Global Peripheral Transformer on V5 (7x7 = 49 tokens, <0.01G).

    Gives every peripheral V5 token 100% global image context BEFORE Tick 0 so the
    initial salience map immediately locks the 32 foveal zoom cells onto the true foreground!
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        attn_dim: Optional[int] = None,
        ffn_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        a_dim = (dim // 2) if attn_dim is None else attn_dim
        self.attn_dim = a_dim
        self.head_dim = a_dim // num_heads
        f_dim = (dim // 2) if ffn_dim is None else ffn_dim

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, a_dim * 3, bias=True)
        self.q_norm = _RMSNorm1dField(self.head_dim)
        self.k_norm = _RMSNorm1dField(self.head_dim)
        self.proj = nn.Linear(a_dim, dim, bias=True)
        self.gamma1 = nn.Parameter(torch.full((dim,), 0.25))

        self.norm2 = nn.LayerNorm(dim)
        self.w_gate_up = nn.Linear(dim, f_dim * 2, bias=True)
        self.w_down = nn.Linear(f_dim, dim, bias=True)
        self.gamma2 = nn.Parameter(torch.full((dim,), 0.25))

        self.register_buffer("rope_freqs", build_2d_rope_freqs(self.head_dim), persistent=False)

    def forward(self, tokens: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        qkv = (
            self.qkv(self.norm1(tokens))
            .view(b, n, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q = apply_2d_rope(self.q_norm(q), coords, self.rope_freqs)
        k = apply_2d_rope(self.k_norm(k), coords, self.rope_freqs)
        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, n, self.attn_dim)
        x = tokens + self.gamma1.to(dtype=tokens.dtype) * self.proj(attn_out)

        gate, up = self.w_gate_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.gamma2.to(dtype=x.dtype) * self.w_down(F.silu(gate) * up)
        return x


class ImageFieldEncoder(nn.Module):
    """1-Pass Dendritic Star-Retina with Global V5 Context & Cross-Scale Gated Fovea (v9.0)."""

    def __init__(
        self,
        v1_dim: int = 32,
        v2_dim: int = 64,
        v4_dim: int = 128,
        v5_dim: int = 256,
        embed_dim: int = 256,
        num_heads: int = 4,
        v4_blocks: int = 3,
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
            _DendriticStarBlock(v2_dim, expand=1.5, kernel_size=5, se_reduction=8),
            _DendriticStarBlock(v2_dim, expand=1.5, kernel_size=5, se_reduction=8),
        )
        v4_layers = [_ConvBNAct(v2_dim, v4_dim, kernel_size=3, stride=2)]
        for i in range(max(1, v4_blocks)):
            v4_layers.append(
                _DendriticStarBlock(
                    v4_dim,
                    expand=1.25,
                    kernel_size=(5 if i == 0 else 7),
                    se_reduction=8,
                )
            )
        self.v4_stage = nn.Sequential(*v4_layers)

        v5_layers = [_SepDownsample(v4_dim, v5_dim, kernel_size=3)]
        for _ in range(max(1, v5_blocks)):
            v5_layers.append(_DendriticStarBlock(v5_dim, expand=1.0, kernel_size=7, se_reduction=8))
        self.v5_stage = nn.Sequential(*v5_layers)

        if v5_dim == embed_dim:
            self.coarse_proj: nn.Module = RMSNorm2d(embed_dim)
        else:
            self.coarse_proj = nn.Sequential(
                nn.Conv2d(v5_dim, embed_dim, kernel_size=1, bias=False),
                RMSNorm2d(embed_dim),
            )

        # Global 2D-RoPE Peripheral Context Mixer over the 7x7 = 49 coarse tokens (<0.01G!)
        self.v5_global = _GlobalPeripheralMixer(
            dim=embed_dim,
            num_heads=num_heads,
            attn_dim=embed_dim // 2,
            ffn_dim=embed_dim // 2,
        )

        self.v2_norm = RMSNorm2d(v2_dim)
        self.v4_norm = RMSNorm2d(v4_dim)

        # Cross-Scale Gated Fovea executed ONLY on the M=32 selected foveal cells (6x cheaper than dense!):
        #   fov = LN(W_v4(V4) + sigmoid(gate(V4)) * W_v2(V2_sub))
        # Preserves full D-dim V4 semantics while injecting lossless 2x2 sub-pixel V2 edges where needed!
        gate_hid = max(32, embed_dim // 4)
        self.v4_to_fov = nn.Linear(v4_dim, embed_dim, bias=False)
        self.v4_gate = nn.Sequential(
            nn.Linear(v4_dim, gate_hid, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(gate_hid, embed_dim, bias=True),
        )
        nn.init.normal_(self.v4_gate[-1].weight, std=1e-2)
        nn.init.constant_(self.v4_gate[-1].bias, -0.5)
        self.v2_sub_to_fov = nn.Linear(self.v2_subpixel_dim, embed_dim, bias=False)
        self.fine_norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def build_coords(h: int, w: int, device: torch.device) -> torch.Tensor:
        """Exact continuous 2D lattice coordinates [1, H*W, 2] in [-1, 1]^2."""
        ly = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
        lx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ly, lx, indexing="ij")
        return torch.stack([gx, gy], dim=-1).view(1, h * w, 2)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode image ONCE into global peripheral (7x7) and lossless sub-pixel fine (14x14) banks."""
        v1 = self.v1_stage(images)
        v2 = self.v2_stage(v1)
        v4 = self.v4_stage(v2)
        v5 = self.v5_stage(v4)

        coarse_map = self.coarse_proj(v5)
        hc, wc = coarse_map.shape[-2:]
        hf, wf = v4.shape[-2:]

        coarse_coords = self.build_coords(hc, wc, images.device)
        coarse_tokens = coarse_map.flatten(2).transpose(1, 2).contiguous()  # [B, N_c, D]
        coarse_tokens = self.v5_global(coarse_tokens, coarse_coords)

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
            "coarse_coords": coarse_coords,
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
        """Select Top-M Dual-Aperture free-form foveal cells & apply Cross-Scale Gated V4+V2 fusion."""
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
        v4_feat = self.v4_to_fov(v4_sel)
        v2_feat = self.v2_sub_to_fov(v2_sub_sel)
        v2_gate = torch.sigmoid(self.v4_gate(v4_sel))
        fov_feat = v4_feat + v2_gate * v2_feat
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
