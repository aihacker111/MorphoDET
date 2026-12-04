"""Unified MorphoPDE Organisms: ``MorphoPDENet`` (ImageNet-1K) & ``MorphoPDEDetector`` (COCO2017).

Both organisms share **100% identical** field backbone modules & state_dict keys:
    - ``stem``      : RetinaStem (initial condition u_0 on Omega_16 + boundary cache on Omega_8)
    - ``pde``       : Single DampedWaveMorphoPDE operator shared across all scales & steps
    - ``multigrid`` : MultigridBridge (Omega_16 <-> Omega_32)
    - ``amr``       : AdaptiveMeshRefinement (Apoptosis + 1->4 Mitosis: Omega_16 -> Omega_8)

Built-in training-only **Planarian PDE Regeneration** consistency head (``regeneration_loss``,
0 inference params / 0 inference FLOPs) enforces self-healing spatial dynamics under occlusion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.models.agents import CompetitiveHunterAgents
from morphodet.models.retina_stem import RetinaStem
from morphodet.pde.config import MorphoPDEConfig
from morphodet.pde.operator import (
    AdaptiveMeshRefinement,
    AMROutput,
    DampedWaveMorphoPDE,
    MultigridBridge,
)


class _MorphoPDEFieldBase(nn.Module):
    """Shared Morphogenetic PDE Field core inherited by both Classifier and Detector."""

    FIELD_PREFIXES = ("stem.", "pde.", "multigrid.", "amr.")

    def __init__(self, config: MorphoPDEConfig) -> None:
        super().__init__()
        self.config = config
        c = config.channels

        self.stem = RetinaStem(
            in_channels=3,
            fine_channels=config.fine_stem_channels,
            coarse_channels=c,
        )
        self.pde = DampedWaveMorphoPDE(
            channels=c,
            expand_ratio=config.expand_ratio,
            diffusion_kernel=config.diffusion_kernel,
            step_ranks=config.resolved_step_ranks(),
        )
        self.multigrid: Optional[MultigridBridge] = (
            MultigridBridge(channels=c) if config.macro_steps > 0 else None
        )
        self.amr = AdaptiveMeshRefinement(
            channels=c,
            fine_stem_channels=config.fine_stem_channels,
            keep_ratio=config.keep_ratio,
        )

    def solve_field(
        self,
        images: torch.Tensor,
        return_trajectory: bool = False,
        collect_telemetry: bool = False,
        extra_fine_steps: int = 0,
    ) -> Dict[str, Any]:
        """Solve the Damped-Wave Morphogenetic PDE across Multigrid + AMR meshes."""
        cfg = self.config
        u0_16, fine_cache = self.stem(images)

        # 1. Coarse mesh Omega_16 integration
        u_16, eq_coarse, c_res, trajectory = self.pde.integrate(
            u0_16,
            num_steps=cfg.coarse_steps,
            step_offset=0,
            return_trajectory=return_trajectory,
            collect_telemetry=collect_telemetry,
        )

        # 2. Multigrid Omega_32 <-> Omega_16 coupling (SAME PDE operator!)
        u_32 = u_16
        eq_macro = eq_coarse
        m_res: List[float] = []
        if self.multigrid is not None and cfg.macro_steps > 0:
            u_16, u_32, eq_macro, m_res = self.multigrid(
                u_16,
                self.pde,
                macro_steps=cfg.macro_steps,
                step_offset=cfg.coarse_steps,
                collect_telemetry=collect_telemetry,
            )

        # 3. Adaptive Mesh Refinement (Apoptosis + 1->4 Mitosis: Omega_16 -> Omega_8)
        amr_out: AMROutput = self.amr.refine_mesh(
            u_16, fine_cache, collect_telemetry=collect_telemetry
        )

        # Broadcast compact mean-field coarse hormone h(u_bar) to refined fine cells
        coarse_hormone = self.pde.compute_global_hormone(
            u_16, step_idx=max(0, cfg.coarse_steps + cfg.macro_steps - 1)
        )
        b, k, c, ph, pw = amr_out.fine_patches.shape
        hm = coarse_hormone.shape[1]
        patch_hormone = coarse_hormone.unsqueeze(1).expand(b, k, hm, 1, 1).reshape(b * k, hm, 1, 1)

        # 4. Fine mesh Omega_8 integration (SAME PDE operator + optional homeostatic extra steps!)
        patch_state = amr_out.fine_patches.reshape(b * k, c, ph, pw)
        fine_offset = cfg.coarse_steps + cfg.macro_steps
        patch_state, eq_fine, _, _ = self.pde.integrate(
            patch_state,
            num_steps=cfg.fine_steps + max(0, int(extra_fine_steps)),
            step_offset=fine_offset,
            global_hormone=patch_hormone,
            collect_telemetry=collect_telemetry,
        )
        refined_patches = patch_state.reshape(b, k, c, ph, pw)

        foveated_field = self.amr.assemble_foveated_field(u_16, refined_patches, amr_out)
        eq_total = (eq_coarse + eq_macro + eq_fine) / 3.0

        telemetry: Dict[str, Any] = {}
        if collect_telemetry:
            if c_res:
                telemetry["coarse_residual"] = c_res[-1]
            if m_res:
                telemetry["macro_residual"] = m_res[-1]
            telemetry["amr_coverage"] = amr_out.energy_coverage

        return {
            "coarse_field": u_16,
            "macro_field": u_32,
            "foveated_field": foveated_field,
            "amr_out": amr_out,
            "equilibrium_residual": eq_total,
            "trajectory": trajectory,
            "telemetry": telemetry,
        }

    def solve_coarse_only(self, u0_16: torch.Tensor) -> torch.Tensor:
        """Fast Stage 1 + Multigrid solve used by Planarian PDE Regeneration."""
        cfg = self.config
        u_16, _, _, _ = self.pde.integrate(u0_16, num_steps=cfg.coarse_steps, step_offset=0)
        if self.multigrid is not None and cfg.macro_steps > 0:
            u_16, _, _, _ = self.multigrid(
                u_16, self.pde, macro_steps=cfg.macro_steps, step_offset=cfg.coarse_steps
            )
        return u_16

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return ONLY the transferable PDE field weights (1:1 between Net & Detector)."""
        return {k: v for k, v in self.state_dict().items() if k.startswith(self.FIELD_PREFIXES)}

    def backbone_parameter_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n.startswith(self.FIELD_PREFIXES))


class PDERegenerationHead(nn.Module):
    """Training-only Planarian PDE Regeneration head (0 extra inference params/FLOPs)."""

    def __init__(self, channels: int, mask_ratio: float = 0.40, subsample_ratio: float = 0.50) -> None:
        super().__init__()
        self.channels = channels
        self.mask_ratio = float(mask_ratio)
        self.subsample_ratio = float(subsample_ratio)
        self.mask_token = nn.Parameter(torch.zeros(1, channels, 1, 1))
        nn.init.normal_(self.mask_token, std=0.02)
        self.predictor = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=8 if channels % 8 == 0 else 4, num_channels=channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )

    def _sample_mask(self, b: int, hc: int, wc: int, device: torch.device) -> torch.Tensor:
        ht, wt = max(1, hc // 2), max(1, wc // 2)
        n_tiles = ht * wt
        n_mask = max(1, min(n_tiles - 1, int(round(n_tiles * self.mask_ratio))))
        _, idx = torch.topk(torch.rand(b, n_tiles, device=device), k=n_mask, dim=1)
        m = torch.zeros(b, n_tiles, device=device, dtype=torch.float32).scatter_(1, idx, 1.0)
        m = m.view(b, 1, ht, wt)
        if ht * 2 == hc and wt * 2 == wc:
            return m.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        return F.interpolate(m, size=(hc, wc), mode="nearest")

    def forward(
        self,
        images: torch.Tensor,
        student: _MorphoPDEFieldBase,
        target: Optional[_MorphoPDEFieldBase] = None,
    ) -> torch.Tensor:
        b = images.shape[0]
        imgs = images[: max(1, int(round(b * self.subsample_ratio)))] if (self.subsample_ratio < 1.0 and b >= 2) else images
        tgt = target if target is not None else student

        with torch.no_grad():
            t0, _ = tgt.stem(imgs)
            t_field = tgt.solve_coarse_only(t0)
            bs, c, hc, wc = t_field.shape
            t_norm = F.layer_norm(t_field.float().permute(0, 2, 3, 1), (c,)).permute(0, 3, 1, 2)

        s0, _ = student.stem(imgs)
        mask = self._sample_mask(bs, hc, wc, imgs.device)
        mask_d = mask.to(dtype=s0.dtype)
        s0_masked = s0 * (1.0 - mask_d) + self.mask_token.to(dtype=s0.dtype) * mask_d
        s_regen = student.solve_coarse_only(s0_masked)
        s_pred = self.predictor(s_regen).float()

        cos_err = 1.0 - (F.normalize(s_pred, dim=1) * F.normalize(t_norm, dim=1)).sum(dim=1, keepdim=True)
        l1_err = F.smooth_l1_loss(s_pred, t_norm, reduction="none").mean(dim=1, keepdim=True)
        return ((cos_err + 0.5 * l1_err) * mask).sum() / mask.sum().clamp(min=1.0)


class MorphoPDENet(_MorphoPDEFieldBase):
    """ImageNet-1K Classifier built on the unified MorphoPDE Field."""

    def __init__(
        self,
        config: Optional[MorphoPDEConfig] = None,
        num_classes: int = 1000,
        neck_dim: int = 768,
        drop_rate: float = 0.15,
    ) -> None:
        cfg = config if config is not None else MorphoPDEConfig.preset("micro")
        super().__init__(cfg)
        self.num_classes = num_classes
        self.head_neck = nn.Sequential(
            nn.Linear(cfg.channels * 3, neck_dim, bias=False),
            nn.BatchNorm1d(neck_dim),
            nn.SiLU(inplace=True),
        )
        self.head_drop = nn.Dropout(p=drop_rate)
        self.head_fc = nn.Linear(neck_dim, num_classes)
        self._cached_det_head_params: Optional[int] = None

    def estimated_detector_params(self) -> int:
        """Exact parameter footprint when this backbone is paired with COCO ``MorphoPDEDetector``."""
        if self._cached_det_head_params is None:
            tmp_agents = CompetitiveHunterAgents(
                channels=self.config.channels,
                num_classes=80,
                num_agents=self.config.num_agents,
                agent_steps=self.config.agent_steps,
                forage_points=self.config.forage_points,
                lateral_inhibition=True,
                num_heads=self.config.num_heads,
            )
            self._cached_det_head_params = sum(p.numel() for p in tmp_agents.parameters())
        return self.backbone_parameter_count() + self._cached_det_head_params

    def forward(
        self,
        images: torch.Tensor,
        collect_telemetry: bool = False,
        extra_fine_steps: int = 0,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, Any]]:
        solved = self.solve_field(
            images, collect_telemetry=collect_telemetry, extra_fine_steps=extra_fine_steps
        )
        # Multi-scale spatial integrals + Vitality-Weighted Foveated Integral (0 extra backbone params!)
        # Directly supervises amr.vitality_head to lock onto foreground objects even during ImageNet pretraining.
        macro_int = solved["macro_field"].mean(dim=(-2, -1))
        coarse_int = solved["coarse_field"].mean(dim=(-2, -1))
        fov = solved["foveated_field"]
        vit_16 = torch.sigmoid(solved["amr_out"].vitality_logits.float())
        vit_8 = F.interpolate(vit_16, size=fov.shape[-2:], mode="bilinear", align_corners=False)
        w_vit = (vit_8 + 0.05).to(dtype=fov.dtype)
        fovea_int = (fov * w_vit).sum(dim=(-2, -1)) / w_vit.sum(dim=(-2, -1)).clamp(min=1e-4)

        feat = self.head_neck(torch.cat([macro_int, coarse_int, fovea_int], dim=1))
        logits = self.head_fc(self.head_drop(feat))
        if collect_telemetry:
            return logits, solved["telemetry"]
        return logits


class MorphoPDEDetector(_MorphoPDEFieldBase):
    """NMS-Free COCO Object Detector pairing the MorphoPDE Field with Interacting Particle Probes."""

    def __init__(
        self,
        config: Optional[MorphoPDEConfig] = None,
        num_classes: int = 80,
    ) -> None:
        cfg = config if config is not None else MorphoPDEConfig.preset("micro")
        super().__init__(cfg)
        self.num_classes = num_classes
        self.agents = CompetitiveHunterAgents(
            channels=cfg.channels,
            num_classes=num_classes,
            num_agents=cfg.num_agents,
            agent_steps=cfg.agent_steps,
            forage_points=cfg.forage_points,
            lateral_inhibition=True,
            num_heads=cfg.num_heads,
        )

    def estimated_detector_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def backbone_and_head_parameters(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        bb, head = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(self.FIELD_PREFIXES):
                bb.append(p)
            else:
                head.append(p)
        return bb, head

    def load_pretrained_backbone(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> Tuple[List[str], List[str]]:
        """Load 1:1 pretrained MorphoPDENet backbone weights (including evolved per-step ranks!)."""
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        src_sd = ckpt.get("backbone_state_dict") or ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        dst_sd = self.state_dict()
        loaded, skipped, to_load = [], [], {}
        for k, v in src_sd.items():
            if not k.startswith(self.FIELD_PREFIXES):
                continue
            if k in dst_sd and dst_sd[k].shape == v.shape:
                to_load[k] = v
                loaded.append(k)
            else:
                skipped.append(k)
        self.load_state_dict(to_load, strict=False)
        return loaded, skipped

    def forward(
        self,
        images: torch.Tensor,
        return_trajectory: bool = False,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        use_cdn: bool = True,
        num_dn_groups: int = 3,
        extra_fine_steps: int = 0,
        collect_telemetry: bool = False,
    ) -> Dict[str, Any]:
        solved = self.solve_field(
            images,
            return_trajectory=return_trajectory,
            collect_telemetry=collect_telemetry,
            extra_fine_steps=extra_fine_steps,
        )
        amr_out: AMROutput = solved["amr_out"]
        foveated = solved["foveated_field"]

        pred_logits, pred_boxes, pred_dist_logits, aux_outputs, dn_outputs = self.agents(
            foveated_canvas=foveated,
            vitality_logits=amr_out.vitality_logits,
            targets=targets,
            use_cdn=use_cdn,
            num_dn_groups=num_dn_groups,
        )

        outputs: Dict[str, Any] = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_dist_logits": pred_dist_logits,
            "vitality_logits": amr_out.vitality_logits,
            "equilibrium_residual": solved["equilibrium_residual"],
            "top_indices": amr_out.top_indices,
            "top_scores": amr_out.top_scores,
            "tile_grid_hw": amr_out.tile_grid_hw,
            "aux_outputs": aux_outputs,
            "dn_outputs": dn_outputs,
        }
        if return_trajectory:
            outputs["coarse_features"] = solved["coarse_field"]
            outputs["foveated_features"] = foveated
            outputs["trajectory"] = solved["trajectory"]
        if collect_telemetry:
            outputs["telemetry"] = solved["telemetry"]
        return outputs

    @staticmethod
    @torch.no_grad()
    def decode_predictions(
        out: Dict[str, Any],
        score_threshold: float = 0.25,
        top_k: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        probs = torch.sigmoid(out["pred_logits"].float())
        boxes = out["pred_boxes"].float()
        b, n, c = probs.shape
        k = min(top_k, n * c)
        results: List[Dict[str, torch.Tensor]] = []
        for i in range(b):
            top_scores, top_idx = torch.topk(probs[i].reshape(-1), k=k, sorted=True)
            sel_boxes = boxes[i][top_idx // c]
            labels = top_idx % c
            if score_threshold > 0.0:
                keep = top_scores >= score_threshold
                sel_boxes, top_scores, labels = sel_boxes[keep], top_scores[keep], labels[keep]
            results.append({"boxes": sel_boxes, "scores": top_scores, "labels": labels})
        return results

    def parameter_breakdown(self) -> Dict[str, int]:
        def _cnt(m: Optional[nn.Module]) -> int:
            return 0 if m is None else sum(p.numel() for p in m.parameters())

        d = {
            "stem_initial_condition": _cnt(self.stem),
            "shared_damped_wave_pde": _cnt(self.pde),
            "multigrid_bridge": _cnt(self.multigrid),
            "adaptive_mesh_refinement": _cnt(self.amr),
            "particle_probe_agents": _cnt(self.agents),
        }
        d["total"] = sum(d.values())
        return d
