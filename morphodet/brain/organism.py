"""Complete Active Living Cortex v4 Organisms:
  - ActiveCortexNet      : Hierarchical V1/V2 + Bidirectional V4 <-> IT Living Visual Brain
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
    """Autonomous Living Visual Brain (v4):
    Shared V1/V2 Retinal Buffer + Active Retinotopic V1/V2 Foveal Zoom +
    Bidirectional V4 (14x14) <-> IT (7x7) Thousand-Brains Lateral Voting +
    Mexican-Hat Kuramoto Phase-Binding + Zero-Backprop Three-Factor Fast Memory.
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

        # 1. Shared Biological V1/V2 Visual Buffer + Active V1/V2 Foveal Zoom
        self.retina = FoveatedRetina(
            v1_dim=cfg.v1_dim,
            v2_dim=cfg.v2_dim,
            cortical_dim=cfg.cortical_dim,
            cortical_grid=cfg.cortical_grid,
            fovea_grid=cfg.fovea_grid,
            fovea_min_scale=cfg.fovea_min_scale,
            fovea_max_scale=cfg.fovea_max_scale,
        )

        # 2. Bidirectional V4 <-> IT Living Cortical Cycle with Theta-Gamma temporal FiLM
        self.cycle = LivingCorticalCycle(cfg)

        # 3. Rich Multi-Area Anytime Readout: GAP(IT 320) + SyncPool(V4 192) = 512d -> num_classes
        readout_dim = cfg.it_dim + cfg.cortical_dim
        self.readout_norm = nn.LayerNorm(readout_dim)
        self.head_drop = nn.Dropout(p=cfg.drop_rate) if cfg.drop_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(readout_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def _readout_logits(self, h_it: torch.Tensor, u_v4_pooled: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([h_it.float(), u_v4_pooled.float()], dim=-1).to(dtype=h_it.dtype)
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
        """Run T bidirectional V4 <-> IT living thought ticks and return full brain state & telemetry."""
        b = images.shape[0]
        device = images.device
        t_total = max(1, int(num_ticks) if num_ticks is not None else int(self.config.num_ticks))

        # 1. Whole-field V1 (56x56), V2 (28x28), and initial V4 (14x14) visual buffers (runs ONCE!)
        vbuf = self.retina.encode_visual_buffer(images)
        v1 = vbuf["v1"]
        v2 = vbuf["v2"]
        v4_base = vbuf["v4_init"]

        u = v4_base
        z_it = self.cycle.it_cortex.init_from_v4(u)  # [B, it_dim, 7, 7]
        phi = self.cycle.kuramoto.init_phase(u)  # [B, osc_ch, 14, 14] FP32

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
            fovea_vec, fovea_splat, gaze_mask = self.retina.attend_fovea(v1, v2, gaze)

            lesion_mask = None
            if lesion_tick == t and lesion_frac > 0.0:
                keep_p = max(0.05, 1.0 - float(lesion_frac))
                lesion_mask = (torch.rand((b, 1, g_size, g_size), device=device) < keep_p).to(dtype=u.dtype)

            step_out = self.cycle(
                tick_idx=t,
                u_prev=u,
                z_prev=z_it,
                phi_prev=phi,
                mem_prev=mem,
                ior_prev=ior,
                gaze_cur=gaze,
                v4_sensory_base=v4_base,
                fovea_vec=fovea_vec,
                fovea_splat=fovea_splat,
                gaze_mask=gaze_mask,
                lesion_mask=lesion_mask,
            )

            u = step_out["u"]
            z_it = step_out["z_it"]
            phi = step_out["phi"]
            mem = step_out["memory"]
            ior = step_out["ior"]
            gaze = step_out["gaze_next"]
            last_step = step_out

            logits_t = self._readout_logits(step_out["h"], step_out["u_pooled"])
            logits_list.append(logits_t)
            fe_list.append(step_out["free_energy"])
            pc_list.append(step_out["pc_fovea_loss"])
            mem_err_list.append(step_out["mem_error"])
            da_list.append(step_out["dopamine"])
            order_list.append(step_out["order_param"])
            delta_list.append(step_out["delta_norm"])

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
            "logits_seq": torch.stack(logits_list, dim=1),
            "gaze_seq": torch.stack(gaze_list, dim=1),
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
            "phi": phi,
            "h": last_step["h"],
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
            "v1_v2_retina_and_fovea": sum(p.numel() for p in self.retina.parameters()),
            "v4_it_living_cycle": sum(p.numel() for p in self.cycle.parameters()),
            "anytime_classifier": sum(p.numel() for p in self.classifier.parameters())
            + sum(p.numel() for p in self.readout_norm.parameters()),
            "total": self.total_parameter_count(),
        }

    def estimate_gflops(self, img_size: int = 224) -> float:
        from morphodet.utils.metrics import estimate_gflops as _est

        dev = next(self.parameters()).device
        return _est(self, img_size=img_size, device=dev)

    def reparameterize(self) -> None:
        return None


class ActiveCortexDetector(nn.Module):
    """End-to-End NMS-Free Object Detector built directly on Active Living Cortex v4.

    Reuses the ImageNet-pretrained V2 (stride-8), V4 (14x14), and IT (7x7) living
    representations 1:1 with zero redundant detail stem!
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

        self.brain = ActiveCortexNet(config=cfg, num_classes=num_classes)
        det_c = cfg.det_channels

        # Fuse pretrained V2 (stride-8) + upsampled V4 (14x14) + upsampled IT (7x7) + sync/surprise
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
        v2 = living["v2"]  # [B, v2_dim, H/8, W/8]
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
            "cortical_fpn_fuse": sum(p.numel() for p in self.cortical_fuse.parameters())
            + sum(p.numel() for p in self.vitality_head.parameters()),
            "hunter_agents": sum(p.numel() for p in self.agents.parameters()),
            "total": self.total_parameter_count(),
        }

    def reparameterize(self) -> None:
        self.brain.reparameterize()
