"""Morpho-JEPA: Latent Visual World Model (Biological Cellular Regeneration).

Training-only module (**0 extra inference params, 0 extra inference FLOPs, no external teacher**).
Inspired by I-JEPA (Meta) and planarian cellular regeneration:
1. Target branch: EMA model (stop-gradient) computes clean stride-16 cellular features ``H_target``.
2. Context branch: Randomly masks ``~35-40%`` of 2×2 macro-tiles on ``coarse_0`` with a learnable
   ``mask_token`` and runs the **exact same Shared MorphoCell DNA** (+ optional MacroMorphoStage)
   to regenerate the cut-out latent tissue from surrounding cells, global hormones, and macro diffusion.
3. Computes normalized Cosine + Smooth-L1 loss strictly on masked tiles in FP32 (AMP-safe).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MorphoJEPARegenerator(nn.Module):
    """Training-only JEPA masked latent regeneration head for MorphoClassifier & MorphoDet."""

    def __init__(
        self,
        channels: int,
        mask_ratio: float = 0.40,
        subsample_ratio: float = 0.50,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.mask_ratio = float(mask_ratio)
        self.subsample_ratio = float(subsample_ratio)

        # Single learnable mask token injected on cut-out 2x2 macro-tiles
        self.mask_token = nn.Parameter(torch.zeros(1, channels, 1, 1))
        nn.init.normal_(self.mask_token, std=0.02)

        # Lightweight training-only latent predictor (discarded completely at deployment)
        mid = max(32, channels)
        self.predictor = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=8 if mid % 8 == 0 else 4, num_channels=mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
        )

    def _sample_macro_tile_mask(
        self,
        b: int,
        hc: int,
        wc: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample a binary ``[B, 1, H_c, W_c]`` mask aligned with 2x2 Apoptosis macro-tiles."""
        ht = max(1, hc // 2)
        wt = max(1, wc // 2)
        num_tiles = ht * wt
        num_mask = max(1, min(num_tiles - 1, int(round(num_tiles * self.mask_ratio))))

        noise = torch.rand(b, num_tiles, device=device)
        _, mask_idx = torch.topk(noise, k=num_mask, dim=1)
        tile_mask = torch.zeros(b, num_tiles, device=device, dtype=torch.float32)
        tile_mask.scatter_(1, mask_idx, 1.0)
        tile_mask = tile_mask.view(b, 1, ht, wt)

        if ht * 2 == hc and wt * 2 == wc:
            return tile_mask.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        return F.interpolate(tile_mask, size=(hc, wc), mode="nearest")

    @staticmethod
    def _run_coarse_and_macro(model: nn.Module, coarse_0: torch.Tensor) -> torch.Tensor:
        """Execute Stage 1 (Coarse MorphoCell) + Stage 1b (optional MacroMorphoStage)."""
        g = model.genome  # type: ignore[attr-defined]
        coarse, _, _ = model.morpho_cell.run_sequence(  # type: ignore[attr-defined]
            coarse_0, num_steps=g.coarse_steps, step_offset=0
        )
        macro_stage = getattr(model, "macro_stage", None)
        if macro_stage is not None:
            coarse, _ = macro_stage(coarse, model.morpho_cell, step_offset=g.coarse_steps)  # type: ignore[attr-defined]
        return coarse

    def forward(
        self,
        images: torch.Tensor,
        student_model: nn.Module,
        target_model: Optional[nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute masked latent regeneration loss in FP32 (AMP-safe).

        Args:
            images: Batch ``[B, 3, H, W]``.
            student_model: Active training ``MorphoClassifier`` or ``MorphoDet``.
            target_model: EMA model for stop-grad targets (defaults to ``student_model``).
        """
        b = images.shape[0]
        if self.subsample_ratio < 1.0 and b >= 2:
            sub_b = max(1, int(round(b * self.subsample_ratio)))
            imgs = images[:sub_b]
        else:
            imgs = images

        tgt_net = target_model if target_model is not None else student_model

        # 1. Stop-grad clean target representation from EMA / target encoder
        with torch.no_grad():
            t_coarse_0, _ = tgt_net.retina(imgs)  # type: ignore[attr-defined]
            t_coarse = self._run_coarse_and_macro(tgt_net, t_coarse_0)
            b_sub, c, hc, wc = t_coarse.shape
            # Per-cell LayerNorm prevents trivial norm collapse / scaling shortcuts
            t_norm = F.layer_norm(
                t_coarse.float().permute(0, 2, 3, 1), normalized_shape=(c,)
            ).permute(0, 3, 1, 2)

        # 2. Context pass: cut out 2x2 macro-tiles and regenerate using Shared MorphoCell DNA
        s_coarse_0, _ = student_model.retina(imgs)  # type: ignore[attr-defined]
        mask = self._sample_macro_tile_mask(b_sub, hc, wc, device=imgs.device)  # [B_sub, 1, H_c, W_c]
        mask_d = mask.to(dtype=s_coarse_0.dtype)
        masked_coarse_0 = s_coarse_0 * (1.0 - mask_d) + self.mask_token.to(dtype=s_coarse_0.dtype) * mask_d

        s_regen = self._run_coarse_and_macro(student_model, masked_coarse_0)
        s_pred = self.predictor(s_regen).float()

        # 3. Masked Cosine + Smooth-L1 regeneration loss strictly on cut-out tiles (FP32)
        p_unit = F.normalize(s_pred, dim=1)
        t_unit = F.normalize(t_norm, dim=1)
        cos_err = 1.0 - (p_unit * t_unit).sum(dim=1, keepdim=True)  # [B_sub, 1, H_c, W_c]
        l1_err = F.smooth_l1_loss(s_pred, t_norm, reduction="none").mean(dim=1, keepdim=True)
        err_map = cos_err + 0.5 * l1_err

        denom = mask.sum().clamp(min=1.0)
        loss_jepa = (err_map * mask).sum() / denom
        return {"loss_jepa": loss_jepa}
