"""MorphoClassifier (MorphoNet v2): ImageNet-1K Pretraining & Evolution Organism.

Shares **100% identical** backbone modules and weight keys with ``MorphoDet``:
    - ``retina``      (Stage 0: Dual-Branch Retina Stem)
    - ``morpho_cell`` (Stage 1 / 1b / 3: Shared MorphoCell v2 Bio-DNA)
    - ``macro_stage`` (Stage 1b: Optional Stride-32 Macro Stage + SHViT Attention)
    - ``apoptosis``   (Stage 2: Top-K Apoptosis + 1->4 Mitosis + Foveated Assembly)

Adds an ImageNet-only classification neck (``1x1 -> neck_dim -> GAP -> FC(1000)``,
MobileNetV3 style) to eliminate rank bottlenecks on 1,000 classes; this head is
cleanly discarded when transferring ``backbone_state_dict()`` into ``MorphoDet``.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.genome import MorphoGenome
from morphodet.models.apoptosis import ApoptosisMitosisModule
from morphodet.models.morpho_cell import MacroMorphoStage, MorphoCell
from morphodet.models.retina_stem import RetinaStem


class MorphoClassifier(nn.Module):
    """ImageNet-1K classifier sharing exact Bio-DNA backbone weights with ``MorphoDet``."""

    BACKBONE_PREFIXES = ("retina.", "morpho_cell.", "macro_stage.", "apoptosis.")

    def __init__(
        self,
        genome: Optional[MorphoGenome] = None,
        num_classes: int = 1000,
        neck_dim: int = 768,
        drop_rate: float = 0.15,
        use_fovea_branch: bool = True,
    ) -> None:
        super().__init__()
        self.genome = genome if genome is not None else MorphoGenome.preset("pico")
        self.num_classes = num_classes
        self.use_fovea_branch = use_fovea_branch
        g = self.genome

        # Stage 0: Dual-Branch Retina Stem
        self.retina = RetinaStem(
            in_channels=3,
            fine_channels=g.fine_stem_channels,
            coarse_channels=g.channels,
        )

        # Stage 1 / 1b / 3: Single Weight-Shared MorphoCell v2 Bio-DNA
        self.morpho_cell = MorphoCell(
            channels=g.channels,
            total_steps=g.total_morpho_steps,
            perception_ops=g.perception_ops,
            mixing_op=g.mixing_op,
            expand_ratio=g.expand_ratio,
            use_step_film=g.use_step_film,
            use_hormonal_context=g.use_hormonal_context,
            epigenetic_rank=g.epigenetic_rank,
            warehouse_cells=g.warehouse_cells,
            hyper_streams=g.hyper_streams,
            use_rep_perception=g.use_rep_perception,
            use_soft_recursion=g.use_soft_recursion,
        )

        # Stage 1b: Optional Stride-32 Macro Stage + SHViT Single-Head Attention
        self.macro_stage: Optional[MacroMorphoStage] = (
            MacroMorphoStage(
                channels=g.channels,
                macro_steps=g.macro_steps,
                use_sh_attn=g.use_macro_sh_attn,
            )
            if g.macro_steps > 0
            else None
        )

        # Stage 2: Apoptosis + Mitosis (pretrained jointly so vitality & mitosis transfer to COCO!)
        self.apoptosis = ApoptosisMitosisModule(
            channels=g.channels,
            fine_stem_channels=g.fine_stem_channels,
            keep_ratio=g.keep_ratio,
        )

        # ImageNet-only classification expansion neck (MobileNetV3 style, discarded on COCO transfer)
        in_readout = g.channels * (2 if use_fovea_branch else 1)
        self.head_neck = nn.Sequential(
            nn.Linear(in_readout, neck_dim, bias=False),
            nn.BatchNorm1d(neck_dim),
            nn.SiLU(inplace=True),
        )
        self.head_drop = nn.Dropout(p=drop_rate)
        self.head_fc = nn.Linear(neck_dim, num_classes)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Run Stages 0 -> 1 -> 1b -> 2 -> 3 and return pooled multi-scale representation."""
        g = self.genome
        coarse_state, fine_cache = self.retina(images)

        # Stage 1: Coarse Morphogenesis (stride-16)
        coarse_state, _, _ = self.morpho_cell.run_sequence(
            coarse_state, num_steps=g.coarse_steps, step_offset=0
        )

        # Stage 1b: Optional Stride-32 Macro Morphogenesis + SHViT Attention
        macro_state = coarse_state
        if self.macro_stage is not None:
            coarse_state, macro_state = self.macro_stage(
                coarse_state, self.morpho_cell, step_offset=g.coarse_steps
            )

        macro_pool = macro_state.mean(dim=(-2, -1))  # [B, C]

        if not self.use_fovea_branch:
            return macro_pool

        # Stage 2 + 3: Apoptosis -> Mitosis -> Fine Morphogenesis (stride-8 foveated)
        apoptosis_out = self.apoptosis(coarse_state, fine_cache)
        coarse_hormone = self.morpho_cell.compute_global_hormone(coarse_state)
        b, k, c, ph, pw = apoptosis_out.fine_patches.shape
        patch_hormone = None
        if coarse_hormone is not None:
            patch_hormone = (
                coarse_hormone.unsqueeze(1).expand(b, k, c, 1, 1).reshape(b * k, c, 1, 1)
            )

        patch_state = apoptosis_out.fine_patches.view(b * k, c, ph, pw)
        fine_offset = g.coarse_steps + g.macro_steps
        patch_state, _, _ = self.morpho_cell.run_sequence(
            patch_state,
            num_steps=g.fine_steps,
            step_offset=fine_offset,
            global_hormone=patch_hormone,
        )
        refined_patches = patch_state.view(b, k, c, ph, pw)
        foveated_canvas = self.apoptosis.assemble_foveated_canvas(
            coarse_state=coarse_state,
            refined_patches=refined_patches,
            apoptosis_out=apoptosis_out,
        )
        fovea_pool = foveated_canvas.mean(dim=(-2, -1))  # [B, C]
        return torch.cat([macro_pool, fovea_pool], dim=1)  # [B, 2C]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw ImageNet class logits ``[B, num_classes]``."""
        feat = self.forward_features(images)
        feat = self.head_neck(feat)
        return self.head_fc(self.head_drop(feat))

    def deploy_reparameterize(self) -> None:
        """Fuse RepDepthwiseConv training branches into single inference convs."""
        self.morpho_cell.reparameterize()

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract ONLY the transferable backbone weights (1:1 keys with ``MorphoDet``)."""
        return {
            k: v
            for k, v in self.state_dict().items()
            if k.startswith(self.BACKBONE_PREFIXES)
        }

    def backbone_parameter_count(self) -> int:
        """Count parameters in the transferable Bio-DNA backbone (excluding ImageNet FC head)."""
        total = 0
        for name, p in self.named_parameters():
            if name.startswith(self.BACKBONE_PREFIXES):
                total += p.numel()
        return total

    def parameter_breakdown(self) -> Dict[str, int]:
        def _count(m: Optional[nn.Module]) -> int:
            return 0 if m is None else sum(p.numel() for p in m.parameters())

        bb = {
            "stage0_retina": _count(self.retina),
            "stage1_3_shared_morphocell": _count(self.morpho_cell),
            "stage1b_macro_stage": _count(self.macro_stage),
            "stage2_apoptosis_mitosis": _count(self.apoptosis),
        }
        bb["backbone_total"] = sum(bb.values())
        bb["imagenet_head"] = _count(self.head_neck) + _count(self.head_fc)
        bb["total_with_head"] = bb["backbone_total"] + bb["imagenet_head"]
        return bb
