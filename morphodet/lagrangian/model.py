"""Complete LagNet (Lagrangian Vision) Models:
  - LagNet         : Continuous Multi-Scale Image Field + Unified Weight-Shared
                     Lagrangian Particle Block + Single Shared Mass-Weighted Readout
  - LagNetDetector : 1:1 ImageNet -> COCO Object Detector via Differentiable
                     Gaussian Particle Splatting into CompetitiveHunterAgents
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.field import ImageFieldEncoder, RMSNorm2d
from morphodet.lagrangian.particles import LagrangianBlock
from morphodet.models.agents import CompetitiveHunterAgents


class LagNet(nn.Module):
    """Lagrangian Vision Network (Moving Visual Particles).

    Paradigm shift from Eulerian fixed grids to Lagrangian continuous particles:
      1. ``ImageFieldEncoder`` runs ONCE per image to form a sharp continuous
         multi-scale field I(x) = (fine @ 28x28, coarse @ 14x14) and boundary
         potential gradient grad_x U(x).
      2. ``LagrangianBlock`` (ONE unified weight-shared module) evolves continuous
         particles P^(t) = {(x_i, h_i, m_i)} via:
           - Multi-scale bilinear sensing I(x_i)
           - 2D Continuous RoPE mass-weighted N-body interaction (Flash SDPA)
           - Physical-semantic advection, repulsion, flow prediction, mass update,
             and Adaptive Mitosis (spawning particles on high-surprise structures).
      3. Single shared mass-weighted global readout gives anytime predictions y^(0..T)
         and natural mechanical equilibrium halting (v_bar < eps) with ZERO extra
         halting network!
    """

    def __init__(
        self,
        config: Optional[LagNetConfig] = None,
        num_classes: int = 1000,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else LagNetConfig.preset("pico")
        self.num_classes = num_classes
        cfg = self.config

        self.field = ImageFieldEncoder(
            v1_dim=cfg.v1_dim,
            v2_dim=cfg.v2_dim,
            v4_dim=cfg.v4_dim,
            v5_dim=cfg.v5_dim,
            fine_field_dim=cfg.fine_field_dim,
            mid_field_dim=cfg.mid_field_dim,
            coarse_field_dim=cfg.coarse_field_dim,
        )
        self.core = LagrangianBlock(cfg)

        # Single shared high-rank expanded readout head (particle_dim -> head_dim -> num_classes)
        self.readout_norm = nn.LayerNorm(cfg.particle_dim)
        self.readout_expand = nn.Sequential(
            nn.Linear(cfg.particle_dim, cfg.head_dim, bias=False),
            nn.LayerNorm(cfg.head_dim),
            nn.SiLU(inplace=True),
        )
        self.head_drop = nn.Dropout(p=cfg.drop_rate) if cfg.drop_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(cfg.head_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def _pool_and_classify(
        self,
        states: torch.Tensor,
        masses: torch.Tensor,
        apply_drop: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mass-weighted global particle pooling -> (logits [B, K], pooled [B, D])."""
        w = masses.float().unsqueeze(-1)  # [B, N, 1]
        pooled = (states.float() * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-5)
        pooled = pooled.to(dtype=states.dtype)
        feat = self.readout_expand(self.readout_norm(pooled))
        if apply_drop:
            feat = self.head_drop(feat)
        return self.classifier(feat), pooled

    def forward_lagrangian(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        vel_halt_thresh: float = 0.0,
        min_halt_ticks: Optional[int] = None,
        mitosis_thresh: float = 0.0,
        max_particles: Optional[int] = None,
        disable_advection: bool = False,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
    ) -> Dict[str, Any]:
        """Run 1-pass ImageFieldEncoder + T Lagrangian particle advection & Mitosis ticks.

        Supports:
          - Arbitrary test-time compute scaling (``num_ticks = 1..32``)
          - Natural Mechanical Equilibrium Halting at inference (``vel_halt_thresh > 0``)
          - Unbounded Adaptive Mitosis at inference (``mitosis_thresh > 0``)
          - Exact Eulerian fixed-grid ablation (``disable_advection=True``)
          - Mid-flight particle occlusion / lesion stress testing (``lesion_tick``, ``lesion_frac``)
        """
        b = images.shape[0]
        device = images.device
        t_total = max(1, int(num_ticks) if num_ticks is not None else int(self.config.num_ticks))
        min_h = int(self.config.min_halt_ticks if min_halt_ticks is None else min_halt_ticks)

        # 1. Encode continuous 3-scale SPH image field ONCE
        fdict = self.field(images)
        fine_field = fdict["fine_field"]
        mid_field = fdict["mid_field"]
        coarse_field = fdict["coarse_field"]
        grad_potential = fdict["grad_potential"]

        # 2. Initialize N_0 particles on exact uniform lattice & sense initial 3-scale field
        coords, states, masses, sensed, grad_u = self.core.init_particles(
            fine_field, mid_field, coarse_field, grad_potential
        )
        # Tick-0 Eulerian lattice gist logits (exact same shared classifier -> 0 extra params!)
        logits_t0, _ = self._pool_and_classify(states, masses, apply_drop=False)

        coords_traj: List[torch.Tensor] = [coords]
        masses_traj: List[torch.Tensor] = [masses]
        logits_list: List[torch.Tensor] = []
        flow_err_list: List[torch.Tensor] = []
        speed_list: List[torch.Tensor] = []
        delta_list: List[torch.Tensor] = []
        particle_counts: List[int] = [int(coords.shape[1])]

        halted_mask = torch.zeros((b,), device=device, dtype=torch.bool)
        sample_ticks = torch.full((b,), float(t_total), device=device, dtype=torch.float32)
        frozen_logits: Optional[torch.Tensor] = None
        ticks_used = t_total

        final_states = states
        final_coords = coords
        final_masses = masses
        final_pooled = states.mean(dim=1)

        # 3. Unified Lagrangian Evolution Loop
        for t in range(t_total):
            if lesion_tick == t and lesion_frac > 0.0:
                keep_p = max(0.05, 1.0 - float(lesion_frac))
                mask = (torch.rand((b, states.shape[1], 1), device=device) < keep_p).to(dtype=states.dtype)
                states = states * mask

            # In default fixed-k mode, cap Mitosis splits to training horizon (config.num_ticks - 1)
            # so test-time scaling (T=4..32) refines cleanly without OOD particle-count drift;
            # when mitosis_thresh > 0, unbounded inference Mitosis splits freely up to max_particles!
            if mitosis_thresh > 0.0:
                do_mitosis = t < t_total - 1
            else:
                do_mitosis = (t < min(t_total, self.config.num_ticks) - 1) and (self.config.mitosis_add > 0)
            step_out = self.core(
                tick_idx=t,
                coords=coords,
                states=states,
                masses=masses,
                sensed=sensed,
                grad_u=grad_u,
                fine_field=fine_field,
                mid_field=mid_field,
                coarse_field=coarse_field,
                grad_potential=grad_potential,
                do_mitosis=do_mitosis,
                mitosis_thresh=mitosis_thresh,
                max_particles=max_particles,
                disable_advection=disable_advection,
            )

            # Readout on the evolved particles of tick t
            logits_t, pooled_t = self._pool_and_classify(
                step_out["states"], step_out["masses"], apply_drop=True
            )
            logits_list.append(logits_t)
            flow_err_list.append(step_out["flow_err"])
            speed_list.append(step_out["mean_speed"])
            delta_list.append(step_out["delta_norm"])

            final_coords = step_out["coords"]
            final_states = step_out["states"]
            final_masses = step_out["masses"]
            final_pooled = pooled_t

            # Advance to next tick (including newly spawned Mitosis children)
            coords = step_out["coords_next"]
            states = step_out["states_next"]
            masses = step_out["masses_next"]
            sensed = step_out["sensed_next"]
            grad_u = step_out["grad_u_next"]

            coords_traj.append(final_coords)
            masses_traj.append(final_masses)
            particle_counts.append(int(coords.shape[1]))

            # Natural Mechanical Equilibrium Halting (inference only, zero extra halting network!)
            if (not self.training) and vel_halt_thresh > 0.0 and (t + 1) >= min_h:
                with torch.no_grad():
                    if frozen_logits is None:
                        frozen_logits = logits_t.clone()
                    settled = (~halted_mask) & (step_out["mean_speed"] <= vel_halt_thresh)
                    if settled.any():
                        frozen_logits[settled] = logits_t[settled]
                        sample_ticks[settled] = float(t + 1)
                        halted_mask = halted_mask | settled
                    if bool(halted_mask.all().item()) and (t + 1) < t_total:
                        ticks_used = t + 1
                        break

        if frozen_logits is not None and not self.training:
            still_running = ~halted_mask
            if still_running.any():
                frozen_logits[still_running] = logits_list[-1][still_running]
                sample_ticks[still_running] = float(len(logits_list))
            final_logits = frozen_logits
        else:
            final_logits = logits_list[-1]

        return {
            "logits": final_logits,
            "logits_t0": logits_t0,
            "logits_seq": torch.stack(logits_list, dim=1),  # [B, T_exec, K]
            "flow_err_seq": torch.stack(flow_err_list, dim=1),  # [B, T_exec]
            "mean_speed_seq": torch.stack(speed_list, dim=1),  # [B, T_exec]
            "delta_norm_seq": torch.stack(delta_list, dim=1),  # [B, T_exec]
            "particle_coords": final_coords,  # [B, N_final, 2]
            "particle_states": final_states,  # [B, N_final, D]
            "particle_masses": final_masses,  # [B, N_final]
            "coords_traj": coords_traj,  # List of [B, N_t, 2] (variable N_t!)
            "masses_traj": masses_traj,  # List of [B, N_t]
            "particle_counts": particle_counts,
            "pooled_feat": final_pooled,  # [B, D]
            "sample_ticks": sample_ticks,  # [B]
            "ticks_used": ticks_used,
            "v1": fdict["v1"],
            "v2": fdict["v2"],
            "v4": fdict["v4"],
            "potential": fdict["potential"],
        }

    def forward(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        vel_halt_thresh: float = 0.0,
        disable_advection: bool = False,
        return_all: bool = False,
    ) -> torch.Tensor | Dict[str, Any]:
        out = self.forward_lagrangian(
            images,
            num_ticks=num_ticks,
            vel_halt_thresh=vel_halt_thresh,
            disable_advection=disable_advection,
        )
        return out if return_all else out["logits"]

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith(("classifier.", "readout_norm.", "readout_expand."))
        }

    def load_backbone_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        filtered = {
            k.replace("_orig_mod.", ""): v
            for k, v in state_dict.items()
            if not k.replace("_orig_mod.", "").startswith(("classifier.", "readout_norm.", "readout_expand."))
        }
        res = self.load_state_dict(filtered, strict=strict)
        return list(res.missing_keys), list(res.unexpected_keys)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def backbone_parameter_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if not n.startswith(("classifier.", "readout_norm.", "readout_expand."))
        )

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "image_field": sum(p.numel() for p in self.field.parameters()),
            "lagrangian_core": sum(p.numel() for p in self.core.parameters()),
            "readout_head": sum(p.numel() for p in self.classifier.parameters())
            + sum(p.numel() for p in self.readout_norm.parameters())
            + sum(p.numel() for p in self.readout_expand.parameters()),
            "total": self.total_parameter_count(),
        }

    def estimate_gflops(self, img_size: int = 224) -> float:
        from morphodet.utils.metrics import estimate_gflops as _est

        dev = next(self.parameters()).device
        return _est(self, img_size=img_size, device=dev)

    def reparameterize(self) -> None:
        return None


class LagNetDetector(nn.Module):
    """End-to-End NMS-Free Object Detector built 1:1 on LagNet Backbone.

    Differentiably splats the final Lagrangian visual particles (x_i, h_i, m_i) back
    onto a dense 2D canvas fused with sharp V2/V4 fields and feeds CompetitiveHunterAgents.
    """

    def __init__(
        self,
        config: Optional[LagNetConfig] = None,
        num_classes: int = 80,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else LagNetConfig.preset("pico")
        self.num_classes = num_classes
        cfg = self.config

        self.backbone = LagNet(config=cfg, num_classes=num_classes)
        det_c = cfg.det_channels

        # Fuse V2 (H/8) + upsampled V4 (H/16) + splatted Lagrangian particles (D) + density (1) + potential (1)
        fuse_in = cfg.v2_dim + cfg.v4_dim + cfg.particle_dim + 2
        self.field_fuse = nn.Sequential(
            nn.Conv2d(fuse_in, det_c, kernel_size=1, bias=False),
            RMSNorm2d(det_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(det_c, det_c, kernel_size=3, padding=1, groups=det_c, bias=False),
            nn.Conv2d(det_c, det_c, kernel_size=1, bias=False),
            RMSNorm2d(det_c),
            nn.SiLU(inplace=True),
        )
        self.vitality_head = nn.Conv2d(cfg.v4_dim + 2, 1, kernel_size=1)

        self.agents = CompetitiveHunterAgents(
            channels=det_c,
            num_classes=num_classes,
            num_agents=cfg.num_agents,
            agent_steps=cfg.agent_steps,
            forage_points=cfg.forage_points,
        )

    def load_pretrained_backbone(self, checkpoint_path: str) -> Tuple[List[str], List[str]]:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("backbone_state_dict") or ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        return self.backbone.load_backbone_state_dict(sd, strict=False)

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        return_trajectory: bool = False,
        use_cdn: bool = True,
        num_dn_groups: int = 3,
    ) -> Dict[str, Any]:
        lag = self.backbone.forward_lagrangian(images)
        v2 = lag["v2"]
        v4 = lag["v4"]
        potential = lag["potential"].to(dtype=v4.dtype)

        # Differentiably splat refined Lagrangian particles back onto V4's spatial grid
        v4_hw = (v4.shape[-2], v4.shape[-1])
        splat_feat, density_map = ImageFieldEncoder.splat_particles(
            states=lag["particle_states"],
            coords=lag["particle_coords"],
            masses=lag["particle_masses"],
            grid_hw=v4_hw,
        )
        splat_feat = splat_feat.to(dtype=v4.dtype)
        density_map = density_map.to(dtype=v4.dtype)

        v4_rich = torch.cat([v4, density_map, potential], dim=1)
        vitality_logits = self.vitality_head(v4_rich)

        target_hw = v2.shape[-2:]
        v4_up = F.interpolate(v4_rich, size=target_hw, mode="bilinear", align_corners=False)
        splat_up = F.interpolate(splat_feat, size=target_hw, mode="bilinear", align_corners=False)
        foveated_canvas = self.field_fuse(torch.cat([v2, v4_up, splat_up], dim=1))

        pred_logits, pred_boxes, pred_dist_logits, aux_outputs, dn_outputs = self.agents(
            foveated_canvas=foveated_canvas,
            vitality_logits=vitality_logits,
            targets=targets,
            use_cdn=use_cdn,
            num_dn_groups=num_dn_groups,
        )
        return {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_dist_logits": pred_dist_logits,
            "aux_outputs": aux_outputs,
            "dn_outputs": dn_outputs,
            "vitality_logits": vitality_logits,
            "foveated_features": foveated_canvas,
            "particle_coords": lag["particle_coords"],
            "particle_masses": lag["particle_masses"],
            "equilibrium_residual": lag["mean_speed_seq"][:, -1].mean(),
        }

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "lagnet_backbone": self.backbone.backbone_parameter_count(),
            "particle_splat_fuse": sum(p.numel() for p in self.field_fuse.parameters())
            + sum(p.numel() for p in self.vitality_head.parameters()),
            "hunter_agents": sum(p.numel() for p in self.agents.parameters()),
            "total": self.total_parameter_count(),
        }

    def reparameterize(self) -> None:
        return None
