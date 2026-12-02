"""Full MorphoDet Organism: Assembling Stages 0-4 from a MorphoGenome.

Pipeline:
    Stage 0: RetinaStem -> (coarse_grid [stride 16], fine_cache [stride 8])
    Stage 1: Shared MorphoCell DNA (T_coarse steps on coarse_grid)
    Stage 2: Apoptosis Gate (Top-K structured sparsity) + Mitosis (1->4) + Retina Injection
    Stage 3: Shared MorphoCell DNA (T_fine steps on surviving K 4x4 fine patches) -> Foveated Canvas
    Stage 4: Competitive Hunter Agents (Active Foraging + Lateral Inhibition) -> NMS-free Detections
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from morphodet.genome import MorphoGenome
from morphodet.models.agents import CompetitiveHunterAgents
from morphodet.models.apoptosis import ApoptosisMitosisModule
from morphodet.models.morpho_cell import MorphoCell
from morphodet.models.retina_stem import RetinaStem


class MorphoDet(nn.Module):
    """Ultra-Tiny Sparse Morphogenetic Object Detector built from a ``MorphoGenome``."""

    def __init__(
        self,
        genome: Optional[MorphoGenome] = None,
        num_classes: int = 80,
    ) -> None:
        super().__init__()
        self.genome = genome if genome is not None else MorphoGenome()
        self.num_classes = num_classes
        g = self.genome

        # Stage 0: Dual-Branch Retina Stem
        self.retina = RetinaStem(
            in_channels=3,
            fine_channels=g.fine_stem_channels,
            coarse_channels=g.channels,
        )

        # Stage 1 & Stage 3: Single Weight-Shared MorphoCell DNA
        self.morpho_cell = MorphoCell(
            channels=g.channels,
            total_steps=g.total_morpho_steps,
            perception_ops=g.perception_ops,
            mixing_op=g.mixing_op,
            expand_ratio=g.expand_ratio,
            use_step_film=g.use_step_film,
        )

        # Stage 2: Apoptosis Gate + Mitosis (1->4) + Foveated Assembly
        self.apoptosis = ApoptosisMitosisModule(
            channels=g.channels,
            fine_stem_channels=g.fine_stem_channels,
            keep_ratio=g.keep_ratio,
        )

        # Stage 4: Competitive Hunter Agents (NMS-free detection)
        self.agents = CompetitiveHunterAgents(
            channels=g.channels,
            num_classes=num_classes,
            num_agents=g.num_agents,
            agent_steps=g.agent_steps,
            forage_points=g.forage_points,
            lateral_inhibition=g.lateral_inhibition,
            num_heads=g.num_heads,
        )

    @classmethod
    def from_config(cls, model_cfg: Dict[str, Any]) -> "MorphoDet":
        """Instantiate ``MorphoDet`` from a parsed YAML model config dictionary."""
        genome_dict = model_cfg.get("genome", {})
        genome = MorphoGenome.from_dict(genome_dict) if genome_dict else MorphoGenome()
        num_classes = int(model_cfg.get("num_classes", 80))
        return cls(genome=genome, num_classes=num_classes)

    def forward(
        self,
        images: torch.Tensor,
        return_trajectory: bool = False,
    ) -> Dict[str, Any]:
        """Run full morphogenetic forward pass.

        Args:
            images: Normalized RGB batch ``[B, 3, H, W]`` (``H, W`` divisible by 32).
            return_trajectory: If True, returns intermediate coarse/foveated features
                for Frozen Teacher Feature Trajectory Distillation or visualization.

        Returns:
            Dictionary with keys:
            - ``pred_logits``: ``[B, N, num_classes]``
            - ``pred_boxes``: ``[B, N, 4]`` in normalized ``(cx, cy, w, h)``
            - ``vitality_logits``: ``[B, 1, H/16, W/16]``
            - ``top_indices``: ``[B, K]`` surviving macro-tile indices
            - ``top_scores``: ``[B, K]`` survival scores
            - ``aux_outputs``: intermediate agent step predictions
            - (optional) ``coarse_features``, ``foveated_features``, ``trajectory``
        """
        g = self.genome

        # Stage 0: Retina Stem
        coarse_state, fine_cache = self.retina(images)

        trajectory: List[torch.Tensor] = []

        # Stage 1: Coarse Peripheral Morphogenesis (Weight-Shared DNA, t = 0..T_coarse-1)
        for t in range(g.coarse_steps):
            coarse_state = self.morpho_cell(coarse_state, step_idx=t)
            if return_trajectory:
                trajectory.append(coarse_state)

        # Stage 2: Apoptosis Gate (Top-K) + Mitosis (1->4) + Retina Cache Injection
        apoptosis_out = self.apoptosis(coarse_state, fine_cache)

        # Stage 3: Fine Foveated Morphogenesis (SAME Weight-Shared DNA, t = T_coarse..T-1)
        b, k, c, ph, pw = apoptosis_out.fine_patches.shape
        patch_state = apoptosis_out.fine_patches.view(b * k, c, ph, pw)
        for dt in range(g.fine_steps):
            patch_state = self.morpho_cell(patch_state, step_idx=g.coarse_steps + dt)
        refined_patches = patch_state.view(b, k, c, ph, pw)

        # Assemble biological foveated canvas (high-res fovea + peripheral context)
        foveated_canvas = self.apoptosis.assemble_foveated_canvas(
            coarse_state=coarse_state,
            refined_patches=refined_patches,
            apoptosis_out=apoptosis_out,
        )

        # Stage 4: Competitive Hunter Agents (Active Foraging + Lateral Inhibition)
        pred_logits, pred_boxes, aux_outputs = self.agents(
            foveated_canvas=foveated_canvas,
            vitality_logits=apoptosis_out.vitality_logits,
        )

        outputs: Dict[str, Any] = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "vitality_logits": apoptosis_out.vitality_logits,
            "top_indices": apoptosis_out.top_indices,
            "top_scores": apoptosis_out.top_scores,
            "tile_grid_hw": apoptosis_out.tile_grid_hw,
            "aux_outputs": aux_outputs,
        }
        if return_trajectory:
            outputs["coarse_features"] = coarse_state
            outputs["foveated_features"] = foveated_canvas
            outputs["trajectory"] = trajectory
        return outputs

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        score_threshold: float = 0.25,
    ) -> List[Dict[str, torch.Tensor]]:
        """NMS-free edge inference returning filtered detections per image."""
        was_training = self.training
        self.eval()
        out = self.forward(images, return_trajectory=False)
        probs = torch.sigmoid(out["pred_logits"])  # [B, N, C]
        scores, labels = probs.max(dim=-1)         # [B, N]
        boxes = out["pred_boxes"]                  # [B, N, 4]

        results: List[Dict[str, torch.Tensor]] = []
        for i in range(images.shape[0]):
            keep = scores[i] >= score_threshold
            results.append(
                {
                    "boxes": boxes[i][keep],
                    "scores": scores[i][keep],
                    "labels": labels[i][keep],
                }
            )
        if was_training:
            self.train()
        return results

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return exact parameter counts per biological stage."""
        def _count(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        breakdown = {
            "stage0_retina": _count(self.retina),
            "stage1_3_shared_morphocell": _count(self.morpho_cell),
            "stage2_apoptosis_mitosis": _count(self.apoptosis),
            "stage4_competitive_agents": _count(self.agents),
        }
        breakdown["total"] = sum(breakdown.values())
        return breakdown
