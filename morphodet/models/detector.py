"""Full MorphoDet Organism: Assembling Stages 0-4 from a MorphoGenome (v1.0 & v2 Bio-DNA).

Pipeline:
    Stage 0:  RetinaStem -> (coarse_grid [stride 16], fine_cache [stride 8])
    Stage 1:  Shared MorphoCell DNA (T_coarse steps on coarse_grid + optional Hyper-Connections/SoftMoR)
    Stage 1b: Optional MacroMorphoStage (T_macro steps on stride-32 + SHViT Single-Head Attention)
    Stage 2:  Apoptosis Gate (Top-K structured sparsity) + Mitosis (1->4) + Retina Injection
    Stage 3:  Shared MorphoCell DNA (T_fine steps on surviving K 4x4 fine patches) -> Foveated Canvas
    Stage 4:  Competitive Hunter Agents (Active Foraging + Lateral Inhibition) -> NMS-free Detections
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from morphodet.genome import MorphoGenome
from morphodet.models.agents import CompetitiveHunterAgents
from morphodet.models.apoptosis import ApoptosisMitosisModule
from morphodet.models.morpho_cell import MacroMorphoStage, MorphoCell
from morphodet.models.retina_stem import RetinaStem


class MorphoDet(nn.Module):
    """Ultra-Tiny Sparse Morphogenetic Object Detector built from a ``MorphoGenome``."""

    BACKBONE_PREFIXES = ("retina.", "morpho_cell.", "macro_stage.", "apoptosis.")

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

        # Stage 1, 1b & Stage 3: Single Weight-Shared MorphoCell Bio-DNA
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

    def deploy_reparameterize(self) -> None:
        """Fuse RepDepthwiseConv training branches into single inference convs."""
        self.morpho_cell.reparameterize()

    def load_pretrained_backbone(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> Tuple[List[str], List[str]]:
        """Load ImageNet-1K pretrained Bio-DNA backbone weights (Stages 0-3) into MorphoDet.

        Accepts checkpoints saved by ``scripts/pretrain_imagenet.py`` (either
        ``backbone_state_dict``, ``ema_state_dict``, or ``model_state_dict``).

        Returns:
            ``(loaded_keys, skipped_keys)``
        """
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        if "backbone_state_dict" in ckpt:
            src_sd = ckpt["backbone_state_dict"]
        elif "ema_state_dict" in ckpt:
            src_sd = ckpt["ema_state_dict"]
        elif "model_state_dict" in ckpt:
            src_sd = ckpt["model_state_dict"]
        else:
            src_sd = ckpt

        dst_sd = self.state_dict()
        loaded: List[str] = []
        skipped: List[str] = []
        to_load: Dict[str, torch.Tensor] = {}

        for k, v in src_sd.items():
            if not k.startswith(self.BACKBONE_PREFIXES):
                continue
            if k in dst_sd and dst_sd[k].shape == v.shape:
                to_load[k] = v
                loaded.append(k)
            else:
                skipped.append(k)

        self.load_state_dict(to_load, strict=False)
        return loaded, skipped

    def backbone_and_head_parameters(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Split parameters into ``(backbone_params, head_params)`` for differential LR fine-tuning."""
        bb_params: List[nn.Parameter] = []
        head_params: List[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(self.BACKBONE_PREFIXES):
                bb_params.append(p)
            else:
                head_params.append(p)
        return bb_params, head_params

    def forward(
        self,
        images: torch.Tensor,
        return_trajectory: bool = False,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        use_cdn: bool = True,
        num_dn_groups: int = 3,
        extra_fine_steps: int = 0,
    ) -> Dict[str, Any]:
        """Run full morphogenetic forward pass."""
        g = self.genome

        # Stage 0: Retina Stem
        coarse_state, fine_cache = self.retina(images)

        # Stage 1: Coarse Peripheral Morphogenesis (Weight-Shared DNA, t = 0..T_coarse-1)
        coarse_state, coarse_prev, trajectory = self.morpho_cell.run_sequence(
            coarse_state,
            num_steps=g.coarse_steps,
            step_offset=0,
            return_trajectory=return_trajectory,
        )

        coarse_eq = (coarse_state.float() - coarse_prev.float()).pow(2).mean() / (
            coarse_prev.detach().float().pow(2).mean() + 1e-4
        )

        # Stage 1b: Optional Stride-32 Macro Morphogenesis + SHViT Single-Head Attention
        if self.macro_stage is not None:
            coarse_state, _ = self.macro_stage(
                coarse_state, self.morpho_cell, step_offset=g.coarse_steps
            )

        # Stage 2: Diversity-Aware Apoptosis Gate (Top-K) + Mitosis (1->4) + Retina Cache Injection
        apoptosis_out = self.apoptosis(coarse_state, fine_cache)

        # Broadcast whole-image coarse hormone to all K surviving fine patches
        coarse_hormone = self.morpho_cell.compute_global_hormone(coarse_state)
        b, k, c, ph, pw = apoptosis_out.fine_patches.shape
        patch_hormone = None
        if coarse_hormone is not None:
            patch_hormone = (
                coarse_hormone.unsqueeze(1).expand(b, k, c, 1, 1).reshape(b * k, c, 1, 1)
            )

        # Stage 3: Fine Foveated Morphogenesis (SAME Weight-Shared DNA + optional adaptive steps)
        patch_state = apoptosis_out.fine_patches.view(b * k, c, ph, pw)
        total_fine = g.fine_steps + max(0, int(extra_fine_steps))
        fine_offset = g.coarse_steps + g.macro_steps
        patch_state, patch_prev, _ = self.morpho_cell.run_sequence(
            patch_state,
            num_steps=total_fine,
            step_offset=fine_offset,
            global_hormone=patch_hormone,
            return_trajectory=False,
        )
        refined_patches = patch_state.view(b, k, c, ph, pw)

        fine_eq = (patch_state.float() - patch_prev.float()).pow(2).mean() / (
            patch_prev.detach().float().pow(2).mean() + 1e-4
        )
        equilibrium_residual = 0.5 * (coarse_eq + fine_eq)

        # Assemble biological foveated canvas (high-res fovea + peripheral context)
        foveated_canvas = self.apoptosis.assemble_foveated_canvas(
            coarse_state=coarse_state,
            refined_patches=refined_patches,
            apoptosis_out=apoptosis_out,
        )

        # Stage 4: Competitive Hunter Agents (CTM Sync + D-FINE FDR + WTA + optional CDN)
        pred_logits, pred_boxes, pred_dist_logits, aux_outputs, dn_outputs = self.agents(
            foveated_canvas=foveated_canvas,
            vitality_logits=apoptosis_out.vitality_logits,
            targets=targets,
            use_cdn=use_cdn,
            num_dn_groups=num_dn_groups,
        )

        outputs: Dict[str, Any] = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_dist_logits": pred_dist_logits,
            "vitality_logits": apoptosis_out.vitality_logits,
            "equilibrium_residual": equilibrium_residual,
            "top_indices": apoptosis_out.top_indices,
            "top_scores": apoptosis_out.top_scores,
            "tile_grid_hw": apoptosis_out.tile_grid_hw,
            "aux_outputs": aux_outputs,
            "dn_outputs": dn_outputs,
        }
        if return_trajectory:
            outputs["coarse_features"] = coarse_state
            outputs["foveated_features"] = foveated_canvas
            outputs["trajectory"] = trajectory
        return outputs

    @staticmethod
    @torch.no_grad()
    def decode_predictions(
        out: Dict[str, Any],
        score_threshold: float = 0.25,
        top_k: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        """Decode raw model outputs into COCO-style Top-K ranked detections per image."""
        probs = torch.sigmoid(out["pred_logits"].float())  # [B, N, C]
        boxes = out["pred_boxes"].float()                   # [B, N, 4]
        b, n, c = probs.shape

        results: List[Dict[str, torch.Tensor]] = []
        k = min(top_k, n * c)
        for i in range(b):
            flat_scores = probs[i].reshape(-1)
            top_scores, top_idx = torch.topk(flat_scores, k=k, sorted=True)
            agent_idx = top_idx // c
            labels = top_idx % c
            sel_boxes = boxes[i][agent_idx]

            if score_threshold > 0.0:
                keep = top_scores >= score_threshold
                sel_boxes = sel_boxes[keep]
                top_scores = top_scores[keep]
                labels = labels[keep]

            results.append(
                {
                    "boxes": sel_boxes,
                    "scores": top_scores,
                    "labels": labels,
                }
            )
        return results

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        score_threshold: float = 0.25,
        top_k: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        """NMS-free edge inference returning COCO-style Top-K ranked detections per image."""
        was_training = self.training
        self.eval()
        out = self.forward(images, return_trajectory=False)
        results = self.decode_predictions(out, score_threshold=score_threshold, top_k=top_k)
        if was_training:
            self.train()
        return results

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return exact parameter counts per biological stage."""
        def _count(m: Optional[nn.Module]) -> int:
            return 0 if m is None else sum(p.numel() for p in m.parameters())

        breakdown = {
            "stage0_retina": _count(self.retina),
            "stage1_3_shared_morphocell": _count(self.morpho_cell),
            "stage1b_macro_stage": _count(self.macro_stage),
            "stage2_apoptosis_mitosis": _count(self.apoptosis),
            "stage4_competitive_agents": _count(self.agents),
        }
        breakdown["total"] = sum(breakdown.values())
        return breakdown
