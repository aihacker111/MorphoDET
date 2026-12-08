"""Complete 16-Column Synchronized Sensorimotor Organism (LagNet v7.0):
  - LagNet         : Organ 1 (1-Pass Biological Retina with Free-Form Foveal Aperture)
                     + Organ 2 (16 Living Cortical Columns + Superior Colliculus +
                     Neuron-Level Temporal Cells + Norepinephrine Hebbian Sync S^(t))
                     + Stage-1 Active Saccade-JEPA (forward_ssl)
                     + Stage-2 Certainty-Driven Classification & Early Halting
                     + Lifelong Streaming Continuity (sync_state carried across frames)
  - LagNetDetector : 1:1 ImageNet -> COCO Object Detector via Differentiable Cortical
                     Column Splatting into CompetitiveHunterAgents
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.field import ImageFieldEncoder, RMSNorm2d
from morphodet.lagrangian.particles import LagrangianBlock
from morphodet.models.agents import CompetitiveHunterAgents


def _sample_structured_mask(
    batch_size: int,
    grid_hw: Tuple[int, int],
    mask_ratio: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a combined block + scatter spatial mask with fixed masked count M per sample.

    Returns:
      - ``keep_mask`` : [B, N] bool (True = visible to student retina, False = masked)
      - ``masked_idx``: [B, M] int64 indices of masked coarse patches to predict
    """
    h, w = grid_hw
    n = h * w
    m = max(1, min(n - 1, int(round(n * float(mask_ratio)))))

    # Combine a smooth random 2D spatial blob (encourages multi-patch object completion)
    # with i.i.d. scatter noise so both coherent regions and fine gaps are masked.
    gy = torch.linspace(-1.0, 1.0, h, device=device).view(1, h, 1)
    gx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, w)
    cy = torch.empty((batch_size, 1, 1), device=device).uniform_(-0.75, 0.75)
    cx = torch.empty((batch_size, 1, 1), device=device).uniform_(-0.75, 0.75)
    dist2 = (gx - cx).pow(2) + (gy - cy).pow(2)
    blob_score = torch.exp(-dist2 / 0.45).view(batch_size, n)
    scores = 0.65 * blob_score + 0.35 * torch.rand((batch_size, n), device=device)

    masked_idx = torch.topk(scores, k=m, dim=-1, largest=True).indices  # [B, M]
    keep_mask = torch.ones((batch_size, n), device=device, dtype=torch.bool)
    keep_mask.scatter_(1, masked_idx, False)
    return keep_mask, masked_idx


class LagNet(nn.Module):
    """16-Column Synchronized Sensorimotor Visual Organism (LagNet v7.0).

    Two anatomical organs unified by one temporal binding representation S^(t):
      1. ``ImageFieldEncoder`` encodes the Retina ONCE (Peripheral 7x7 + Free-Form Foveal Zoom).
      2. ``LagrangianBlock`` runs T biological sensorimotor ticks:
           * Fovea-Centered Grid-Cell Cross-Attention (2D-RoPE on p_j - g_c)
           * Superior Colliculus trans-saccadic expectation o_hat(S, dg) & surprise e = o - o_hat
           * 16-Column Horizontal Voting + Private Neuron-Level Temporal Cells Cell_i(trace)
           * Norepinephrine-modulated Hebbian Temporal Synchronization S^(t) along Connectome
      3. Direct high-width Percept Readout (D -> K) enables Certainty-Driven Self-Paced
         Training and natural Certainty-Driven Halting at inference with 0 extra halting params.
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
            embed_dim=cfg.embed_dim,
            v4_blocks=cfg.v4_blocks,
            v5_blocks=cfg.v5_blocks,
        )
        self.core = LagrangianBlock(cfg)

        # Direct high-width shared Percept Readout (embed_dim -> num_classes)
        self.readout_norm = nn.LayerNorm(cfg.embed_dim)
        self.head_drop = nn.Dropout(p=cfg.drop_rate) if cfg.drop_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(cfg.embed_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def _classify_percept(self, percept: torch.Tensor, apply_drop: bool = True) -> torch.Tensor:
        """Decode unified percept [B, D] -> class logits [B, K]."""
        feat = self.readout_norm(percept)
        if apply_drop:
            feat = self.head_drop(feat)
        return self.classifier(feat)

    def forward_from_field(
        self,
        fdict: Dict[str, Any],
        num_ticks: Optional[int] = None,
        sync_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cert_halt_thresh: float = 0.0,
        min_halt_ticks: Optional[int] = None,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
        pair_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        decay_override: Optional[torch.Tensor] = None,
        alpha_ne_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run T sensorimotor ticks starting from cached Retina features ``fdict``.

        Reused directly by both ``forward_lagrangian`` and ``BaldwinConnectomeEvolver``
        so P=16 evolutionary genomes evaluate in <2s without re-running the Retina!
        """
        coarse_tokens = fdict["coarse_tokens"]
        b = coarse_tokens.shape[0]
        device = coarse_tokens.device
        t_total = max(1, int(num_ticks) if num_ticks is not None else int(self.config.num_ticks))
        min_h = int(self.config.min_halt_ticks if min_halt_ticks is None else min_halt_ticks)
        log_k = math.log(float(max(2, self.num_classes)))

        state = self.core.init_state(coarse_tokens, sync_state=sync_state)
        coarse_salience: Optional[torch.Tensor] = None

        logits_list: List[torch.Tensor] = []
        certainty_list: List[torch.Tensor] = []
        surprise_list: List[torch.Tensor] = []
        ts_err_list: List[torch.Tensor] = []
        gaze_traj: List[torch.Tensor] = [state["gaze"]]
        zoom_traj: List[torch.Tensor] = []

        halted_mask = torch.zeros((b,), device=device, dtype=torch.bool)
        sample_ticks = torch.full((b,), float(t_total), device=device, dtype=torch.float32)
        frozen_logits: Optional[torch.Tensor] = None
        ticks_used = t_total
        last_step: Dict[str, Any] = {}

        for t in range(t_total):
            if lesion_tick == t and lesion_frac > 0.0:
                cols = state["columns"]
                keep_p = max(0.05, 1.0 - float(lesion_frac))
                mask = (torch.rand((b, cols.shape[1], 1), device=device) < keep_p).to(dtype=cols.dtype)
                state = dict(state)
                state["columns"] = cols * mask

            step_out = self.core(
                tick_idx=t,
                state=state,
                coarse_salience_prev=coarse_salience,
                field_out=fdict,
                field_encoder=self.field,
                disable_zoom=disable_zoom,
                disable_sync=disable_sync,
                pair_override=pair_override,
                decay_override=decay_override,
                alpha_ne_override=alpha_ne_override,
            )

            state = step_out["state"]
            coarse_salience = step_out["coarse_salience"]
            last_step = step_out

            logits_t = self._classify_percept(step_out["percept"], apply_drop=True)
            logits_list.append(logits_t)
            surprise_list.append(step_out["surprise"])
            ts_err_list.append(step_out["ts_cos_err"])
            gaze_traj.append(step_out["gaze"])
            if step_out["zoom_coords"] is not None:
                zoom_traj.append(step_out["zoom_coords"])

            # Biological normalized certainty: C^(t) = 1 - H(p^(t)) / log(K) in [0, 1]
            with torch.no_grad():
                probs_t = F.softmax(logits_t.float(), dim=-1).clamp(min=1e-7)
                entropy_t = -(probs_t * probs_t.log()).sum(dim=-1)
                cert_t = (1.0 - entropy_t / log_k).clamp(0.0, 1.0)
            certainty_list.append(cert_t)

            # Natural Certainty-Driven Early Halting (inference only, 0 extra halting params!)
            if (not self.training) and cert_halt_thresh > 0.0 and (t + 1) >= min_h:
                with torch.no_grad():
                    if frozen_logits is None:
                        frozen_logits = logits_t.clone()
                    settled = (~halted_mask) & (cert_t >= cert_halt_thresh)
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
            "logits_seq": torch.stack(logits_list, dim=1),  # [B, T_exec, K]
            "certainty_seq": torch.stack(certainty_list, dim=1),  # [B, T_exec]
            "surprise_seq": torch.stack(surprise_list, dim=1),  # [B, T_exec]
            "ts_cos_err_seq": torch.stack(ts_err_list, dim=1),  # [B, T_exec]
            "percept": last_step["percept"],  # [B, D]
            "sync_vec": last_step["sync_vec"],  # [B, S]
            "sync_state": (state["sync_num"], state["sync_den"]),  # pass to next video frame!
            "columns": last_step["columns"],  # [B, C, D]
            "gaze": last_step["gaze"],  # [B, C, 2]
            "col_weights": last_step["col_weights"],  # [B, C]
            "coarse_salience": coarse_salience,  # [B, N_c]
            "gaze_traj": gaze_traj,
            "zoom_traj": zoom_traj,
            "sample_ticks": sample_ticks,
            "ticks_used": ticks_used,
            "v1": fdict["v1"],
            "v2": fdict["v2"],
            "v4": fdict["v4"],
            "v5": fdict["v5"],
            "coarse_tokens": fdict["coarse_tokens"],
            "coarse_coords": fdict["coarse_coords"],
            "coarse_hw": fdict["coarse_hw"],
        }

    def forward_lagrangian(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        sync_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        coarse_keep_mask: Optional[torch.Tensor] = None,
        cert_halt_thresh: float = 0.0,
        min_halt_ticks: Optional[int] = None,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
    ) -> Dict[str, Any]:
        """Run 1-pass Biological Retina encoding + T Synchronized Sensorimotor ticks.

        Supports:
          - Lifelong video streaming (pass ``sync_state=tuple(s.detach() for s in prev["sync_state"])``)
          - Stage-1 masked retina input (``coarse_keep_mask``)
          - Arbitrary test-time compute scaling (``num_ticks = 1..16``)
          - Certainty-Driven Early Halting at inference (``cert_halt_thresh > 0``)
          - Controlled ablations (``disable_zoom=True``, ``disable_sync=True``)
          - Mid-thought cortical column lesion stress testing (``lesion_tick``, ``lesion_frac``)
        """
        fdict = self.field(images, coarse_keep_mask=coarse_keep_mask)
        return self.forward_from_field(
            fdict=fdict,
            num_ticks=num_ticks,
            sync_state=sync_state,
            cert_halt_thresh=cert_halt_thresh,
            min_halt_ticks=min_halt_ticks,
            disable_zoom=disable_zoom,
            disable_sync=disable_sync,
            lesion_tick=lesion_tick,
            lesion_frac=lesion_frac,
        )

    def forward_ssl(
        self,
        images: torch.Tensor,
        ema_model: "LagNet",
        mask_ratio: float = 0.55,
        num_ticks: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Stage-1 Developmental Self-Learning (0 Labels): Masked Active Saccade-JEPA.

        1. EMA Target Organism observes the FULL unmasked image -> target retina features + S_EMA.
        2. Student Organism observes a masked retina (~55% blind) over T active saccades -> S^(T).
        3. Student predicts the masked target retina features from (S^(T), masked_coords).
        """
        b = images.shape[0]
        device = images.device

        # Unmasked EMA target (stop-gradient world model reference)
        with torch.no_grad():
            ema_out = ema_model.forward_lagrangian(images, num_ticks=num_ticks)
            target_tokens = ema_out["coarse_tokens"].detach()  # [B, N_c, D]
            coarse_coords = ema_out["coarse_coords"].expand(b, -1, -1)  # [B, N_c, 2]
            sync_target = ema_out["sync_vec"].detach()  # [B, S]
            coarse_hw = ema_out["coarse_hw"]

        # Mask coarse retina cells (combined block + scatter) & run student active saccades
        keep_mask, masked_idx = _sample_structured_mask(b, coarse_hw, mask_ratio=mask_ratio, device=device)
        student_out = self.forward_lagrangian(
            images,
            num_ticks=num_ticks,
            coarse_keep_mask=keep_mask,
        )

        # Gather coordinates & target latent representations for masked patches
        idx_c = masked_idx.unsqueeze(-1).expand(-1, -1, 2)
        idx_d = masked_idx.unsqueeze(-1).expand(-1, -1, target_tokens.shape[-1])
        masked_coords = torch.gather(coarse_coords, dim=1, index=idx_c)  # [B, M, 2]
        target_masked = torch.gather(target_tokens, dim=1, index=idx_d)  # [B, M, D]

        # Predict masked latent patches from temporal synchronization S^(T)
        pred_masked = self.core.predict_masked_targets(student_out["sync_vec"], masked_coords)  # [B, M, D]

        return {
            "pred_masked": pred_masked,
            "target_masked": target_masked,
            "sync_student": student_out["sync_vec"],
            "sync_target": sync_target,
            "percept_student": student_out["percept"],
            "ts_cos_err_seq": student_out["ts_cos_err_seq"],
            "surprise_seq": student_out["surprise_seq"],
        }

    def forward(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        sync_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cert_halt_thresh: float = 0.0,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        return_all: bool = False,
    ) -> torch.Tensor | Dict[str, Any]:
        out = self.forward_lagrangian(
            images,
            num_ticks=num_ticks,
            sync_state=sync_state,
            cert_halt_thresh=cert_halt_thresh,
            disable_zoom=disable_zoom,
            disable_sync=disable_sync,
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
            k.replace("_orig_mod.", ""): v
            for k, v in state_dict.items()
            if not k.replace("_orig_mod.", "").startswith(("classifier.", "readout_norm."))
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
        jepa_p = sum(p.numel() for p in self.core.jepa_predictor.parameters())
        core_p = sum(p.numel() for p in self.core.parameters()) - jepa_p
        return {
            "retina": sum(p.numel() for p in self.field.parameters()),
            "cortical_core": core_p,
            "jepa_predictor": jepa_p,
            "readout": sum(p.numel() for p in self.classifier.parameters())
            + sum(p.numel() for p in self.readout_norm.parameters()),
            "total": self.total_parameter_count(),
        }

    def estimate_gflops(self, img_size: int = 224) -> float:
        from morphodet.utils.metrics import estimate_gflops as _est

        dev = next(self.parameters()).device
        return _est(self, img_size=img_size, device=dev)

    def reparameterize(self) -> None:
        return None


class LagNetDetector(nn.Module):
    """End-to-End NMS-Free Object Detector built 1:1 on the 16-Column LagNet v7.0 Backbone.

    Differentiably splats the C=16 living cortical columns (gaze, state) onto the 14x14 map,
    fuses with sharp V2/V4 retinal fields and coarse foreground salience, and feeds
    CompetitiveHunterAgents.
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

        fuse_in = cfg.v2_dim + cfg.v4_dim + cfg.embed_dim + 2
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
        v5 = lag["v5"]

        v4_hw = (v4.shape[-2], v4.shape[-1])
        splat_feat, density_map = ImageFieldEncoder.splat_particles(
            states=lag["columns"],
            coords=lag["gaze"],
            weights=lag["col_weights"].clamp(min=0.05),
            grid_hw=v4_hw,
        )
        splat_feat = splat_feat.to(dtype=v4.dtype)
        density_map = density_map.to(dtype=v4.dtype)

        sal_2d = lag["coarse_salience"].view(v4.shape[0], 1, v5.shape[-2], v5.shape[-1])
        sal_up = F.interpolate(sal_2d, size=v4_hw, mode="bilinear", align_corners=False).to(dtype=v4.dtype)

        v4_rich = torch.cat([v4, density_map, sal_up], dim=1)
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
            "gaze_coords": lag["gaze"],
            "equilibrium_residual": lag["surprise_seq"][:, -1].mean(),
        }

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "lagnet_backbone": self.backbone.backbone_parameter_count(),
            "column_splat_fuse": sum(p.numel() for p in self.field_fuse.parameters())
            + sum(p.numel() for p in self.vitality_head.parameters()),
            "hunter_agents": sum(p.numel() for p in self.agents.parameters()),
            "total": self.total_parameter_count(),
        }

    def reparameterize(self) -> None:
        return None
