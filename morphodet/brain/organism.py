"""Complete Active Living Cortex v5 Organisms (with Adaptive Subdivision NEM-Contours):
  - ActiveCortexNet      : System 1 Fast Peripheral + Exclusive High-Res Detail Cache F_fine +
                           System 2 Adaptive Subdivision Neural Elastic-Morpho Contours (NEM-Contours) +
                           Multi-Hypothesis 2D-RoPE Debate + PonderNet Non-Fixed Adaptive Halting
  - ActiveCortexDetector : Zero-duplicate 1:1 backbone transfer into CompetitiveHunterAgents (COCO)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.brain.config import LivingCortexConfig
from morphodet.brain.cortex import LivingCorticalCycle
from morphodet.brain.retina import FoveatedRetina, RMSNorm2d
from morphodet.models.agents import CompetitiveHunterAgents


class ActiveCortexNet(nn.Module):
    """Autonomous Dual-System Living Visual Brain (v5 + NEM-Contours):
    System 1: Ultra-Fast Peripheral Cortex (V1/V2/V4) + Exclusive High-Frequency Detail Cache F_fine.
    System 2: Adaptive Multi-Hypothesis Debate Workspace with NEM-Contours:
      - Continuous Fourier Closed-Curve Contours gamma_m(s) (no fixed vertex limit!)
      - Closed-Loop Physical Force-Guided Contour Evolution PDE (F_ext + F_int + F_sem)
      - Circular Ring Conv1D + Curvature Geometry + Curvature-Driven Adaptive Subdivision
      - Per-Vertex Predictive Falsification e_{m,j} & Vertex Vitality Gate v_{m,j}
      - 2D Continuous RoPE Grid-Cell Geometry across Contours, Hypotheses, and 49 IT Columns
      - Mexican-Hat Kuramoto Phase-Binding + Zero-Backprop Fast Memory M_t
      - Differentiable PonderNet Halting Gate (truly non-fixed adaptive T!)
    """

    def __init__(
        self,
        config: Optional[LivingCortexConfig] = None,
        num_classes: int = 1000,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else LivingCortexConfig.preset("pico")
        self.num_classes = num_classes
        cfg = self.config

        # 1. System 1: Fast Peripheral Visual Cortex + Exclusive High-Res Detail Cache F_fine
        self.retina = FoveatedRetina(
            v1_dim=cfg.v1_dim,
            v2_dim=cfg.v2_dim,
            cortical_dim=cfg.cortical_dim,
            it_dim=cfg.it_dim,
            cortical_grid=cfg.cortical_grid,
            fovea_topk=cfg.fovea_topk,
            fovea_grid=cfg.fovea_grid,
            fovea_min_scale=cfg.fovea_min_scale,
            fovea_max_scale=cfg.fovea_max_scale,
        )

        # System-1 fast intuitive readout (accelerates Ep 1-10 bootstrap convergence)
        self.s1_norm = nn.LayerNorm(cfg.cortical_dim)
        self.s1_classifier = nn.Linear(cfg.cortical_dim, num_classes)
        nn.init.trunc_normal_(self.s1_classifier.weight, std=0.02)
        nn.init.zeros_(self.s1_classifier.bias)

        # 2. System 2: NEM-Contours + Multi-Hypothesis 2D-RoPE Debate Cycle + PonderNet Halting
        self.cycle = LivingCorticalCycle(cfg, fine_dim=self.retina.fine_dim)

        # 3. Shared Multi-Area Anytime Readout: [h_consensus (it_dim) || SyncPool(V4)] -> num_classes
        readout_dim = cfg.it_dim + cfg.cortical_dim
        self.readout_norm = nn.LayerNorm(readout_dim)
        self.head_drop = nn.Dropout(p=cfg.drop_rate) if cfg.drop_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(readout_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def _readout_logits(self, h_sem: torch.Tensor, u_v4_pooled: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([h_sem.float(), u_v4_pooled.float()], dim=-1).to(dtype=h_sem.dtype)
        return self.classifier(self.head_drop(self.readout_norm(feat)))

    def _hypothesis_logits(self, hyps: torch.Tensor, u_v4_pooled: torch.Tensor) -> torch.Tensor:
        """Decode each individual competing hypothesis H_m through the shared readout head -> [B, M, K]."""
        m = hyps.shape[1]
        u_exp = u_v4_pooled.unsqueeze(1).expand(-1, m, -1)
        feat = torch.cat([hyps.float(), u_exp.float()], dim=-1).to(dtype=hyps.dtype)
        return self.classifier(self.readout_norm(feat))

    def forward_living(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        memory: Optional[torch.Tensor] = None,
        halt_thresh: float = 0.0,
        min_halt_ticks: Optional[int] = None,
        cert_halt_thresh: float = 0.0,
        subdivide_thresh: float = 0.0,
        max_verts: int = 64,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
        return_hyp_logits: bool = False,
        disable_fovea: bool = False,
    ) -> Dict[str, Any]:
        """Run System 1 (1-pass) + System 2 (adaptive NEM-Contours + Multi-Hypothesis Debate).

        Supports:
          - Unbounded curvature-driven polygon subdivision at inference (``subdivide_thresh > 0``)
          - Differentiable PonderNet halting distribution ``halt_probs_seq [B, T]`` & ``expected_ticks [B]``
          - Per-sample dynamic early halting at inference (``halt_thresh > 0`` or ``cert_halt_thresh > 0``)
          - Arbitrary test-time compute scaling (``num_ticks = 1..32``) with Continuous Sinusoidal Time FiLM
        """
        b = images.shape[0]
        device = images.device
        t_total = max(1, int(num_ticks) if num_ticks is not None else int(self.config.num_ticks))
        min_h = int(self.config.min_halt_ticks if min_halt_ticks is None else min_halt_ticks)

        # === SYSTEM 1: Fast Peripheral Visual Cortex + Exclusive High-Res Detail Cache (runs ONCE!) ===
        vbuf = self.retina.encode_visual_buffer(images)
        v1 = vbuf["v1"]
        v2 = vbuf["v2"]
        v4_base = vbuf["v4_init"]
        fine_map = torch.zeros_like(vbuf["fine_map"]) if disable_fovea else vbuf["fine_map"]
        s1_salience = vbuf["s1_salience"]

        # System-1 instant intuitive readout
        s1_pool = v4_base.float().mean(dim=(-2, -1)).to(dtype=v4_base.dtype)
        logits_s1 = self.s1_classifier(self.s1_norm(s1_pool))

        # Initialize System 2 living cortical states + continuous Fourier contours (P_0 initial verts)
        u = v4_base
        z_it, hyps, verts, s_params, hyp_pos, hyp_w = self.cycle.debate.init_state(u)
        phi = self.cycle.kuramoto.init_phase(u)
        mem = (
            memory.to(device=device, dtype=torch.float32)
            if memory is not None
            else self.cycle.memory.init_memory(b, device)
        )
        g_size = self.config.cortical_grid
        ior = torch.zeros((b, 1, g_size, g_size), device=device, dtype=torch.float32)
        boundary_potential = s1_salience.float()

        logits_list: List[torch.Tensor] = []
        hyp_logits_list: List[torch.Tensor] = []
        gaze_list: List[torch.Tensor] = []
        hyp_pos_list: List[torch.Tensor] = []
        hyp_w_list: List[torch.Tensor] = []
        hyp_e_list: List[torch.Tensor] = []
        contour_verts_list: List[torch.Tensor] = []
        contour_vit_list: List[torch.Tensor] = []
        contour_err_list: List[torch.Tensor] = []
        fe_list: List[torch.Tensor] = []
        pc_list: List[torch.Tensor] = []
        mem_err_list: List[torch.Tensor] = []
        da_list: List[torch.Tensor] = []
        order_list: List[torch.Tensor] = []
        delta_list: List[torch.Tensor] = []
        halt_p_list: List[torch.Tensor] = []

        survival = torch.ones((b,), device=device, dtype=torch.float32)
        cum_halt = torch.zeros((b,), device=device, dtype=torch.float32)
        halted_mask = torch.zeros((b,), device=device, dtype=torch.bool)
        sample_ticks = torch.full((b,), float(t_total), device=device, dtype=torch.float32)
        frozen_logits: Optional[torch.Tensor] = None

        log_k = math.log(max(2, self.num_classes))
        ticks_used = t_total
        last_step: Dict[str, torch.Tensor] = {}

        # === SYSTEM 2: Adaptive NEM-Contours + Multi-Hypothesis Debate Loop ===
        for t in range(t_total):
            # Sample exclusive high-res detail features F_fine & physical boundary force F_ext at polygon vertices!
            fine_vert_feats = self.retina.sample_contour_vertices(fine_map, verts)
            f_ext = self.retina.sample_external_force(boundary_potential, verts)

            lesion_mask = None
            if lesion_tick == t and lesion_frac > 0.0:
                keep_p = max(0.05, 1.0 - float(lesion_frac))
                lesion_mask = (torch.rand((b, 1, g_size, g_size), device=device) < keep_p).to(dtype=u.dtype)

            # Subdivide between ticks (on all ticks except the very last) so contours refine progressively!
            do_sub = (t < t_total - 1) and (self.config.contour_add_verts > 0 or subdivide_thresh > 0.0)
            step_out = self.cycle(
                tick_idx=t,
                u_prev=u,
                z_prev=z_it,
                hyps_prev=hyps,
                verts_prev=verts,
                s_prev=s_params,
                hyp_pos_prev=hyp_pos,
                hyp_w_prev=hyp_w,
                phi_prev=phi,
                mem_prev=mem,
                ior_prev=ior,
                v4_sensory_base=v4_base,
                s1_salience=s1_salience,
                fine_vert_feats=fine_vert_feats,
                f_ext_prev=f_ext,
                do_subdivide=do_sub,
                subdivide_thresh=subdivide_thresh,
                max_verts=max_verts,
                lesion_mask=lesion_mask,
            )

            u = step_out["u"]
            z_it = step_out["z_it"]
            hyps = step_out["hyps"]
            verts = step_out["verts_next"]
            s_params = step_out["s_next"]
            hyp_pos = step_out["hyp_pos"]
            hyp_w = step_out["hyp_weights"]
            phi = step_out["phi"]
            mem = step_out["memory"]
            boundary_potential = step_out["boundary_potential"]
            last_step = step_out

            ior_footprint = self.retina.splat_coords_to_ior(hyp_pos, hyp_w)
            ior = self.config.ior_decay * ior + ior_footprint

            logits_t = self._readout_logits(step_out["h"], step_out["u_pooled"])
            logits_list.append(logits_t)
            if return_hyp_logits:
                hyp_logits_list.append(self._hypothesis_logits(hyps, step_out["u_pooled"]))

            with torch.no_grad():
                probs_t = F.softmax(logits_t.float(), dim=-1)
                ent_t = -(probs_t * torch.log(probs_t.clamp(min=1e-7))).sum(dim=-1)
                cert_t = (1.0 - ent_t / log_k).clamp(0.0, 1.0)

            h_prob = self.cycle.halt_gate(
                h_consensus=step_out["h_win"],
                hyp_weights=hyp_w,
                hyp_energy=step_out["hyp_energy"],
                free_energy=step_out["free_energy"],
                certainty=cert_t,
                tick_idx=t,
            )
            if t < t_total - 1:
                p_halt_t = survival * h_prob
                survival = survival * (1.0 - h_prob)
            else:
                p_halt_t = survival
                survival = torch.zeros_like(survival)
            halt_p_list.append(p_halt_t)
            cum_halt = cum_halt + p_halt_t.detach()

            gaze_list.append(step_out["gaze_summary"])
            hyp_pos_list.append(hyp_pos)
            hyp_w_list.append(hyp_w)
            hyp_e_list.append(step_out["hyp_energy"])
            contour_verts_list.append(step_out["verts_evolved"])
            contour_vit_list.append(step_out["vitality"])
            contour_err_list.append(step_out["vert_error"])
            fe_list.append(step_out["free_energy"])
            pc_list.append(step_out["pc_fovea_loss"])
            mem_err_list.append(step_out["mem_error"])
            da_list.append(step_out["dopamine"])
            order_list.append(step_out["order_param"])
            delta_list.append(step_out["delta_norm"])

            if (not self.training) and (halt_thresh > 0.0 or cert_halt_thresh > 0.0) and (t + 1) >= min_h:
                with torch.no_grad():
                    if frozen_logits is None:
                        frozen_logits = logits_t.clone()
                    cond_ponder = (cum_halt >= halt_thresh) if halt_thresh > 0.0 else torch.zeros_like(halted_mask)
                    cond_cert = (cert_t >= cert_halt_thresh) if cert_halt_thresh > 0.0 else torch.zeros_like(halted_mask)
                    newly_halted = (~halted_mask) & (cond_ponder | cond_cert)
                    if newly_halted.any():
                        frozen_logits[newly_halted] = logits_t[newly_halted]
                        sample_ticks[newly_halted] = float(t + 1)
                        halted_mask = halted_mask | newly_halted
                    if bool(halted_mask.all().item()) and (t + 1) < t_total:
                        halt_p_list[-1] = halt_p_list[-1] + survival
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

        halt_probs_seq = torch.stack(halt_p_list, dim=1)
        t_exec = halt_probs_seq.shape[1]
        tick_indices = torch.arange(1, t_exec + 1, device=device, dtype=torch.float32).unsqueeze(0)
        expected_ticks = (halt_probs_seq * tick_indices).sum(dim=1)

        final_vit = contour_vit_list[-1]  # [B, M, P_final]
        active_verts_per_contour = final_vit.sum(dim=-1).mean(dim=-1)  # [B] expected alive verts per contour

        result: Dict[str, Any] = {
            "logits": final_logits,
            "logits_s1": logits_s1,
            "logits_seq": torch.stack(logits_list, dim=1),
            "gaze_seq": torch.stack(gaze_list, dim=1),
            "hyp_pos_seq": torch.stack(hyp_pos_list, dim=1),
            "hyp_weights_seq": torch.stack(hyp_w_list, dim=1),
            "hyp_energy_seq": torch.stack(hyp_e_list, dim=1),
            "contour_verts_list": contour_verts_list,  # variable P_t per tick!
            "contour_vitality_list": contour_vit_list,
            "contour_error_list": contour_err_list,
            "contour_verts": contour_verts_list[-1],  # [B, M, P_final, 2]
            "contour_vitality": final_vit,  # [B, M, P_final]
            "active_verts_per_contour": active_verts_per_contour,  # [B]
            "halt_probs_seq": halt_probs_seq,
            "expected_ticks": expected_ticks,
            "sample_ticks": sample_ticks,
            "free_energy_seq": torch.stack(fe_list, dim=1),
            "pc_fovea_seq": torch.stack(pc_list, dim=1),
            "mem_error_seq": torch.stack(mem_err_list, dim=1),
            "dopamine_seq": torch.stack(da_list, dim=1),
            "order_param_seq": torch.stack(order_list, dim=1),
            "delta_norm_seq": torch.stack(delta_list, dim=1),
            "v1": v1,
            "v2": v2,
            "u": u,
            "z_it": z_it,
            "hyps": hyps,
            "phi": phi,
            "h": last_step["h"],
            "memory": mem,
            "sync_map": last_step["sync_map"],
            "spatial_surprise": last_step["spatial_surprise"],
            "salience_map": last_step["salience_map"],
            "ticks_used": ticks_used,
        }
        if return_hyp_logits:
            result["hyp_logits_seq"] = torch.stack(hyp_logits_list, dim=1)
        return result

    def forward(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        memory: Optional[torch.Tensor] = None,
        halt_thresh: float = 0.0,
        return_all: bool = False,
    ) -> torch.Tensor | Dict[str, Any]:
        out = self.forward_living(
            images,
            num_ticks=num_ticks,
            memory=memory,
            halt_thresh=halt_thresh,
        )
        return out if return_all else out["logits"]

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith(("classifier.", "readout_norm.", "s1_classifier.", "s1_norm."))
        }

    def load_backbone_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        filtered = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith(("classifier.", "readout_norm.", "s1_classifier.", "s1_norm."))
        }
        res = self.load_state_dict(filtered, strict=strict)
        return list(res.missing_keys), list(res.unexpected_keys)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def backbone_parameter_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if not n.startswith(("classifier.", "readout_norm.", "s1_classifier.", "s1_norm."))
        )

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "s1_retina_and_fine_cache": sum(p.numel() for p in self.retina.parameters()),
            "s2_nem_contours_debate": sum(p.numel() for p in self.cycle.parameters()),
            "anytime_classifiers": (
                sum(p.numel() for p in self.classifier.parameters())
                + sum(p.numel() for p in self.readout_norm.parameters())
                + sum(p.numel() for p in self.s1_classifier.parameters())
                + sum(p.numel() for p in self.s1_norm.parameters())
            ),
            "total": self.total_parameter_count(),
        }

    def estimate_gflops(self, img_size: int = 224) -> float:
        from morphodet.utils.metrics import estimate_gflops as _est

        dev = next(self.parameters()).device
        return _est(self, img_size=img_size, device=dev)

    def reparameterize(self) -> None:
        return None


class ActiveCortexDetector(nn.Module):
    """End-to-End NMS-Free Object Detector built directly on Active Living Cortex v5 + NEM-Contours."""

    def __init__(
        self,
        config: Optional[LivingCortexConfig] = None,
        num_classes: int = 80,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else LivingCortexConfig.preset("pico")
        self.num_classes = num_classes
        cfg = self.config

        self.brain = ActiveCortexNet(config=cfg, num_classes=num_classes)
        det_c = cfg.det_channels

        fuse_in = cfg.v2_dim + cfg.cortical_dim + cfg.it_dim + 2
        self.cortical_fuse = nn.Sequential(
            nn.Conv2d(fuse_in, det_c, kernel_size=1, bias=False),
            RMSNorm2d(det_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(det_c, det_c, kernel_size=3, padding=1, groups=det_c, bias=False),
            nn.Conv2d(det_c, det_c, kernel_size=1, bias=False),
            RMSNorm2d(det_c),
            nn.SiLU(inplace=True),
        )
        self.vitality_head = nn.Conv2d(cfg.cortical_dim + 2, 1, kernel_size=1)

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
        return self.brain.load_backbone_state_dict(sd, strict=False)

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        return_trajectory: bool = False,
        use_cdn: bool = True,
        num_dn_groups: int = 3,
    ) -> Dict[str, Any]:
        living = self.brain.forward_living(images)
        v2 = living["v2"]
        u_v4 = living["u"]
        z_it = living["z_it"]
        sync_map = living["sync_map"].to(dtype=u_v4.dtype)
        surp_map = torch.log1p(living["spatial_surprise"].clamp(min=0.0)).to(dtype=u_v4.dtype)

        v4_rich = torch.cat([u_v4, sync_map, surp_map], dim=1)
        vitality_logits = self.vitality_head(v4_rich)

        target_hw = v2.shape[-2:]
        v4_up = F.interpolate(v4_rich, size=target_hw, mode="bilinear", align_corners=False)
        it_up = F.interpolate(z_it, size=target_hw, mode="bilinear", align_corners=False)
        foveated_canvas = self.cortical_fuse(torch.cat([v2, v4_up, it_up], dim=1))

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
            "contour_verts": living["contour_verts"],
            "equilibrium_residual": living["delta_norm_seq"].mean(),
            "order_param": living["order_param_seq"][:, -1].mean(),
        }

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "living_cortex_backbone": self.brain.backbone_parameter_count(),
            "cortical_fuse_vitality": sum(p.numel() for p in self.cortical_fuse.parameters())
            + sum(p.numel() for p in self.vitality_head.parameters()),
            "hunter_agents": sum(p.numel() for p in self.agents.parameters()),
            "total": self.total_parameter_count(),
        }

    def reparameterize(self) -> None:
        return None
