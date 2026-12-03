"""Stage 2: Apoptosis Gate (Structured Top-K Sparsity) & Mitosis (1->4 Cell Division).

Implements the "Compute-as-Metabolism" principle:
1. A lightweight Vitality Head scores every coarse cell for objectness/saliency.
2. Cells are grouped into 2x2 macro-tiles; only the Top-K highest-vitality tiles
   survive (Apoptosis kills ~75-85% of empty background tiles).
3. Surviving 2x2 coarse tiles undergo Mitosis (1->4 division) into 4x4 fine patches
   at stride-8 and inject crisp edge details from the dormant Retina Cache.
4. Straight-Through Estimator (STE) preserves end-to-end differentiability into the
   Vitality Head while maintaining 100% static tensor shapes for edge NPU/ONNX speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ApoptosisOutput:
    """Structured state produced by Apoptosis + Mitosis for downstream stages."""

    fine_patches: torch.Tensor        # [B, K, C, 4, 4] ready for Fine MorphoCell
    top_indices: torch.Tensor         # [B, K] flattened macro-tile indices in [0, H_t*W_t)
    top_scores: torch.Tensor          # [B, K] survival probability of each kept tile
    vitality_logits: torch.Tensor     # [B, 1, H_c, W_c] full coarse vitality map (for loss/viz)
    tile_grid_hw: tuple[int, int]     # (H_t, W_t) macro-tile grid dimensions


class ApoptosisMitosisModule(nn.Module):
    """Structured Top-K Apoptosis, 1->4 Mitosis, Retina Injection, and Foveated Assembly."""

    def __init__(
        self,
        channels: int,
        fine_stem_channels: int,
        keep_ratio: float = 0.20,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.fine_stem_channels = fine_stem_channels
        self.keep_ratio = keep_ratio

        # Lightweight Vitality (Objectness) Head (~2.5K params)
        mid = max(16, channels // 4)
        self.vitality_head = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 1, kernel_size=1, bias=True),
        )
        # Initialize bias slightly negative so background naturally starts suppressed
        nn.init.constant_(self.vitality_head[-1].bias, -1.5)

        # Learned Mitosis refinement + Retina fine detail injection
        self.retina_proj = nn.Sequential(
            nn.Conv2d(fine_stem_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.mitosis_fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.retina_gate = nn.Parameter(torch.tensor(0.5))
        # Diversity-Aware Apoptosis penalty (D2Pruner-inspired): prevents large objects from hogging all Top-K tiles
        self.raw_diversity_beta = nn.Parameter(torch.tensor(-0.8))

    @staticmethod
    def _grid_to_tiles(x: torch.Tensor, tile_size: int) -> torch.Tensor:
        """Fold ``[B, C, H_t*s, W_t*s]`` into ``[B, H_t*W_t, C, s, s]``."""
        b, c, h, w = x.shape
        ht, wt = h // tile_size, w // tile_size
        x = x.view(b, c, ht, tile_size, wt, tile_size)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.view(b, ht * wt, c, tile_size, tile_size)

    @staticmethod
    def _tiles_to_grid(tiles: torch.Tensor, ht: int, wt: int) -> torch.Tensor:
        """Unfold ``[B, H_t*W_t, C, s, s]`` back into ``[B, C, H_t*s, W_t*s]``."""
        b, _, c, s, _ = tiles.shape
        x = tiles.view(b, ht, wt, c, s, s)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.view(b, c, ht * s, wt * s)

    def forward(
        self,
        coarse_state: torch.Tensor,
        fine_cache: torch.Tensor,
    ) -> ApoptosisOutput:
        """Select Top-K living macro-tiles and divide them into 4x4 fine patches.

        Args:
            coarse_state: Post-coarse MorphoCell tensor ``[B, C, H_c, W_c]`` (stride 16).
            fine_cache: Dormant Retina fine cache ``[B, C_f, 2*H_c, 2*W_c]`` (stride 8).

        Returns:
            ``ApoptosisOutput`` containing ``[B, K, C, 4, 4]`` fine patches and metadata.
        """
        b, c, hc, wc = coarse_state.shape
        ht, wt = hc // 2, wc // 2
        num_tiles = ht * wt
        k = max(1, min(num_tiles, int(round(num_tiles * self.keep_ratio))))

        # 1. Compute per-cell vitality and aggregate to 2x2 macro-tiles
        vitality_logits = self.vitality_head(coarse_state)  # [B, 1, H_c, W_c]
        tile_logits = (
            0.7 * F.max_pool2d(vitality_logits, kernel_size=2, stride=2)
            + 0.3 * F.avg_pool2d(vitality_logits, kernel_size=2, stride=2)
        )
        tile_probs = torch.sigmoid(tile_logits)  # [B, 1, H_t, W_t]

        # 1b. Diversity-Aware Selection Score (D2Pruner-inspired, 1 scalar param):
        # Penalize tiles whose feature matches their 3x3 neighborhood so small distant objects keep Top-K slots
        tile_emb = F.normalize(F.avg_pool2d(coarse_state.detach(), kernel_size=2, stride=2), dim=1)
        nbr_emb = F.normalize(F.avg_pool2d(tile_emb, kernel_size=3, stride=1, padding=1), dim=1)
        redundancy = (tile_emb * nbr_emb).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        div_beta = 0.25 * F.softplus(self.raw_diversity_beta)
        selection_scores = (tile_probs - div_beta * redundancy).view(b, num_tiles)

        # 2. Structured Top-K selection (static K for NPU/ONNX compatibility)
        _, top_indices = torch.topk(selection_scores, k=k, dim=1, sorted=True)  # [B, K]
        top_scores = torch.gather(tile_probs.view(b, num_tiles), dim=1, index=top_indices)  # [B, K]

        # 3. Gather surviving 2x2 coarse tiles
        coarse_tiles = self._grid_to_tiles(coarse_state, tile_size=2)  # [B, N_tiles, C, 2, 2]
        gather_idx_c = top_indices.view(b, k, 1, 1, 1).expand(-1, -1, c, 2, 2)
        kept_coarse = torch.gather(coarse_tiles, dim=1, index=gather_idx_c)  # [B, K, C, 2, 2]

        # Straight-Through Estimator (STE) gate: forward value == 1.0, backward flows to top_scores
        ste_gate = (1.0 - top_scores).detach() + top_scores
        kept_coarse = kept_coarse * ste_gate.view(b, k, 1, 1, 1).to(dtype=kept_coarse.dtype)

        # 4. Mitosis (1 -> 4 cell division): 2x2 -> 4x4 fine patches
        kept_flat = kept_coarse.view(b * k, c, 2, 2)
        divided = F.interpolate(kept_flat, size=(4, 4), mode="bilinear", align_corners=False)

        # 5. Retina Cache Injection (gather ONLY on the K surviving tiles!)
        cf = fine_cache.shape[1]
        fine_tiles = self._grid_to_tiles(fine_cache, tile_size=4)  # [B, N_tiles, C_f, 4, 4]
        gather_idx_f = top_indices.view(b, k, 1, 1, 1).expand(-1, -1, cf, 4, 4)
        kept_retina = torch.gather(fine_tiles, dim=1, index=gather_idx_f).view(b * k, cf, 4, 4)

        injected = divided + self.retina_gate * self.retina_proj(kept_retina)
        fine_patches = self.mitosis_fuse(injected).view(b, k, c, 4, 4)

        return ApoptosisOutput(
            fine_patches=fine_patches,
            top_indices=top_indices,
            top_scores=top_scores,
            vitality_logits=vitality_logits,
            tile_grid_hw=(ht, wt),
        )

    def assemble_foveated_canvas(
        self,
        coarse_state: torch.Tensor,
        refined_patches: torch.Tensor,
        apoptosis_out: ApoptosisOutput,
    ) -> torch.Tensor:
        """Assemble a biological foveated vision canvas at stride-8.

        Background regions retain peripheral (low-res upsampled coarse) vision,
        while the K surviving regions are overwritten with crisp high-res foveated
        representations from Fine Morphogenesis.

        Args:
            coarse_state: Coarse cellular state ``[B, C, H_c, W_c]``.
            refined_patches: Refined fine patches ``[B, K, C, 4, 4]``.
            apoptosis_out: Metadata from ``forward()``.

        Returns:
            Foveated stride-8 canvas ``[B, C, 2*H_c, 2*W_c]``.
        """
        b, k, c, _, _ = refined_patches.shape
        ht, wt = apoptosis_out.tile_grid_hw

        peripheral = F.interpolate(
            coarse_state, scale_factor=2, mode="bilinear", align_corners=False
        )
        canvas_tiles = self._grid_to_tiles(peripheral, tile_size=4)  # [B, H_t*W_t, C, 4, 4]
        scatter_idx = apoptosis_out.top_indices.view(b, k, 1, 1, 1).expand(-1, -1, c, 4, 4)
        foveated_tiles = canvas_tiles.scatter(
            dim=1, index=scatter_idx, src=refined_patches.to(dtype=canvas_tiles.dtype)
        )
        return self._tiles_to_grid(foveated_tiles, ht, wt)
