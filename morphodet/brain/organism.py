"""Complete Active Living Cortex Organisms:
  - ActiveCortexNet      : Autonomous living visual brain (ImageNet-1K & streaming vision)
  - ActiveCortexDetector : Living cortical backbone + CompetitiveHunterAgents (COCO detection)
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
    """Autonomous Living Visual Brain with Active Foveation, Bidirectional Predictive Coding,
    Generalized Kuramoto Phase-Binding, and Zero-Backprop Three-Factor Fast Memory.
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

        # 1. Dual-pathway biological eye (low-res Peripheral Gist + high-res Active Fovea)
        self.retina = FoveatedRetina(
            cortical_dim=cfg.cortical_dim,
            peripheral_size=cfg.peripheral_size,
            fovea_size=cfg.fovea_size,
            cortical_grid=cfg.cortical_grid,
            fovea_min_scale=cfg.fovea_min_scale,
            fovea_max_scale=cfg.fovea_max_scale,
        )

        # 2. Initial IT concept seed from peripheral gist
        self.init_concept = nn.Sequential(
            nn.Linear(cfg.cortical_dim * 2, cfg.concept_dim),
            nn.LayerNorm(cfg.concept_dim),
            nn.SiLU(inplace=True),
        )

        # 3. Weight-shared living cortical cycle executed for T internal thought ticks
        self.cycle = LivingCorticalCycle(cfg)

        # 4. Anytime multi-signal readout (IT Concept + Synchronized Cortex + Fast Memory)
        readout_dim = cfg.concept_dim + cfg.cortical_dim
        self.readout_norm = nn.LayerNorm(readout_dim)
        self.head_drop = nn.Dropout(p=cfg.drop_rate) if cfg.drop_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(readout_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def _readout_logits(self, h: torch.Tensor, u_pooled: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([h.float(), u_pooled.float()], dim=-1).to(dtype=h.dtype)
        return self.classifier(self.head_drop(self.readout_norm(feat)))

    def forward_living(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        memory: Optional[torch.Tensor] = None,
        halt_thresh: float = 0.0,
        min_halt_ticks: int = 2,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
    ) -> Dict[str, Any]:
        """Run T internal living thought ticks and return full brain state & telemetry.

        Args:
            images: Input RGB tensor ``[B, 3, H, W]``.
            num_ticks: Override number of living thought ticks (enables Test-Time Compute Scaling).
            memory: Optional persistent FP32 fast-weight memory ``[B, H_m, d_k, d_v]`` from
                a previous frame/image for zero-label online streaming adaptation.
            halt_thresh: Inference early-halting certainty threshold in ``(0, 1)`` (0 = disabled).
            min_halt_ticks: Minimum ticks before autonomous early halting may trigger.
            lesion_tick: Optional 0-based tick index at which to zero ``lesion_frac`` columns.
            lesion_frac: Fraction of spatial cortical columns to lesion in ``[0, 1)``.
        """
        b = images.shape[0]
        device = images.device
        t_total = int(num_ticks) if num_ticks is not None else int(self.config.num_ticks)
        t_total = max(1, t_total)

        # Peripheral wide-field low-resolution gist (t = 0)
        periph_feat = self.retina.encode_peripheral(images)  # [B, D, G, G]
        u = periph_feat
        phi = self.cycle.kuramoto.init_phase(u)  # [B, osc_ch, G, G] FP32

        p_avg = periph_feat.float().mean(dim=(-2, -1))
        p_max = periph_feat.float().amax(dim=(-2, -1))
        h = self.init_concept(torch.cat([p_avg, p_max], dim=-1).to(dtype=periph_feat.dtype))

        if memory is not None:
            mem = memory.to(device=device, dtype=torch.float32)
        else:
            mem = self.cycle.memory.init_memory(b, device)

        g_size = self.config.cortical_grid
        ior = torch.zeros((b, 1, g_size, g_size), device=device, dtype=torch.float32)
        gaze = self.cycle.thalamus.init_gaze(b, device)

        logits_list: List[torch.Tensor] = []
        gaze_list: List[torch.Tensor] = []
        fe_list: List[torch.Tensor] = []
        pc_list: List[torch.Tensor] = []
        mem_err_list: List[torch.Tensor] = []
        da_list: List[torch.Tensor] = []
        order_list: List[torch.Tensor] = []
        delta_list: List[torch.Tensor] = []

        log_k = math.log(max(2, self.num_classes))
        ticks_used = t_total
        last_step: Dict[str, torch.Tensor] = {}

        for t in range(t_total):
            gaze_list.append(gaze)
            fovea_vec, fovea_splat, gaze_mask = self.retina.attend_fovea(images, gaze)

            lesion_mask = None
            if lesion_tick == t and lesion_frac > 0.0:
                keep_p = max(0.05, 1.0 - float(lesion_frac))
                lesion_mask = (
                    torch.rand((b, 1, g_size, g_size), device=device) < keep_p
                ).to(dtype=u.dtype)

            step_out = self.cycle(
                u_prev=u,
                phi_prev=phi,
                h_prev=h,
                mem_prev=mem,
                ior_prev=ior,
                gaze_cur=gaze,
                periph_feat=periph_feat,
                fovea_vec=fovea_vec,
                fovea_splat=fovea_splat,
                gaze_mask=gaze_mask,
                lesion_mask=lesion_mask,
            )

            u = step_out["u"]
            phi = step_out["phi"]
            h = step_out["h"]
            mem = step_out["memory"]
            ior = step_out["ior"]
            gaze = step_out["gaze_next"]
            last_step = step_out

            logits_t = self._readout_logits(h, step_out["u_pooled"])
            logits_list.append(logits_t)
            fe_list.append(step_out["free_energy"])
            pc_list.append(step_out["pc_fovea_loss"])
            mem_err_list.append(step_out["mem_error"])
            da_list.append(step_out["dopamine"])
            order_list.append(step_out["order_param"])
            delta_list.append(step_out["delta_norm"])

            # Autonomous Early Halting at inference once certainty threshold is reached
            if (not self.training) and halt_thresh > 0.0 and (t + 1) >= min_halt_ticks and (t + 1) < t_total:
                with torch.no_grad():
                    probs = F.softmax(logits_t.float(), dim=-1)
                    ent = -(probs * torch.log(probs.clamp(min=1e-7))).sum(dim=-1)
                    certainty = (1.0 - ent / log_k).clamp(0.0, 1.0)
                    if bool((certainty >= halt_thresh).all().item()):
                        ticks_used = t + 1
                        break

        return {
            "logits": logits_list[-1],
            "logits_seq": torch.stack(logits_list, dim=1),  # [B, T, K]
            "gaze_seq": torch.stack(gaze_list, dim=1),  # [B, T, 3]
            "free_energy_seq": torch.stack(fe_list, dim=1),  # [B, T]
            "pc_fovea_seq": torch.stack(pc_list, dim=1),  # [B, T]
            "mem_error_seq": torch.stack(mem_err_list, dim=1),  # [B, T]
            "dopamine_seq": torch.stack(da_list, dim=1),  # [B, T]
            "order_param_seq": torch.stack(order_list, dim=1),  # [B, T]
            "delta_norm_seq": torch.stack(delta_list, dim=1),  # [B, T]
            "u": u,
            "phi": phi,
            "h": h,
            "memory": mem,
            "sync_map": last_step["sync_map"],
            "spatial_surprise": last_step["spatial_surprise"],
            "salience_map": last_step["salience_map"],
            "ticks_used": ticks_used,
        }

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
        """Return all living-brain weights excluding the ImageNet linear classifier head."""
        return {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith(("classifier.", "readout_norm."))
        }

    def load_backbone_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        filtered = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith(("classifier.", "readout_norm."))
        }
        res = self.load_state_dict(filtered, strict=strict)
        return list(res.missing_keys), list(res.unexpected_keys)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def backbone_parameter_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if not n.startswith(("classifier.", "readout_norm."))
        )

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "foveated_retina": sum(p.numel() for p in self.retina.parameters()),
            "living_cortical_cycle": sum(p.numel() for p in self.cycle.parameters())
            + sum(p.numel() for p in self.init_concept.parameters()),
            "anytime_classifier": sum(p.numel() for p in self.classifier.parameters())
            + sum(p.numel() for p in self.readout_norm.parameters()),
            "total": self.total_parameter_count(),
        }

    def estimate_gflops(self, img_size: int = 224) -> float:
        from morphodet.utils.metrics import estimate_gflops as _est

        dev = next(self.parameters()).device
        return _est(self, img_size=img_size, device=dev)

    def reparameterize(self) -> None:
        """Deployment hook (Living Cortex is natively fused with zero redundant deploy branches)."""
        return None


class ActiveCortexDetector(nn.Module):
    """End-to-End NMS-Free Object Detector built on Active Living Cortex + Hunter Agents.

    Fuses the final living cortical sheet u_T (carrying multi-tick Top-Down context,
    foveated detail, and Kuramoto object-binding phase) with a lightweight stride-8
    retinal spatial pathway to feed CompetitiveHunterAgents.
    """

    def __init__(
        self,
        config: Optional[LivingCortexConfig] = None,
        num_classes: int = 80,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else LivingCortexConfig.preset("pico")
        self.num_classes = num_classes
        cfg = self.config

        # Living Cortical Brain core (1-to-1 transfer from ImageNet ActiveCortexNet!)
        self.brain = ActiveCortexNet(config=cfg, num_classes=num_classes)

        # Lightweight stride-8 spatial detail pathway for crisp small-object localization
        det_c = cfg.det_channels
        c_s1 = max(24, det_c // 4)
        c_s2 = max(48, det_c // 2)
        self.detail_stem = nn.Sequential(
            nn.Conv2d(3, c_s1, kernel_size=3, stride=2, padding=1, bias=False),
            RMSNorm2d(c_s1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_s1, c_s2, kernel_size=3, stride=2, padding=1, bias=False),
            RMSNorm2d(c_s2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_s2, det_c, kernel_size=3, stride=2, padding=1, bias=False),
            RMSNorm2d(det_c),
            nn.SiLU(inplace=True),
        )

        # Fuse upsampled living cortical sheet (u_T + Kuramoto sync + surprise) with stride-8 detail
        self.cortical_fuse = nn.Sequential(
            nn.Conv2d(det_c + cfg.cortical_dim + 2, det_c, kernel_size=1, bias=False),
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
        u_field = living["u"]
        sync_map = living["sync_map"].to(dtype=u_field.dtype)
        surp_map = torch.log1p(living["spatial_surprise"].clamp(min=0.0)).to(dtype=u_field.dtype)
        cortex_rich = torch.cat([u_field, sync_map, surp_map], dim=1)

        vitality_logits = self.vitality_head(cortex_rich)  # [B, 1, G, G]

        detail = self.detail_stem(images)  # [B, det_c, H/8, W/8]
        cortex_up = F.interpolate(
            cortex_rich,
            size=detail.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        foveated_canvas = self.cortical_fuse(torch.cat([detail, cortex_up], dim=1))

        pred_logits, pred_boxes, pred_dist_logits, aux_outputs, dn_outputs = self.agents(
            foveated_canvas=foveated_canvas,
            vitality_logits=vitality_logits,
            targets=targets,
            use_cdn=use_cdn,
            num_dn_groups=num_dn_groups,
        )

        out: Dict[str, Any] = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_dist_logits": pred_dist_logits,
            "vitality_logits": vitality_logits,
            "foveated_canvas": foveated_canvas,
            "foveated_features": foveated_canvas,
            "equilibrium_residual": living["delta_norm_seq"][:, -1].mean(),
            "aux_outputs": aux_outputs,
            "dn_outputs": dn_outputs,
        }
        if return_trajectory:
            out["gaze_seq"] = living["gaze_seq"]
            out["free_energy_seq"] = living["free_energy_seq"]
            out["order_param_seq"] = living["order_param_seq"]
            out["sync_map"] = living["sync_map"]
            out["spatial_surprise"] = living["spatial_surprise"]
        return out

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "living_brain_backbone": self.brain.backbone_parameter_count(),
            "detail_and_cortical_fuse": sum(p.numel() for p in self.detail_stem.parameters())
            + sum(p.numel() for p in self.cortical_fuse.parameters())
            + sum(p.numel() for p in self.vitality_head.parameters()),
            "hunter_agents": sum(p.numel() for p in self.agents.parameters()),
            "total": self.total_parameter_count(),
        }

    def reparameterize(self) -> None:
        self.brain.reparameterize()
