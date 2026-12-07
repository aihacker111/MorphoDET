"""Complete Living Active Bayesian Vision Models (LagNet v6.5):
  - LagNet         : Frozen Multi-Scale Visual World I + Unified Living Bayesian Core
                     (Active Probes + Top-Down Foveal Zoom & Precision Gain + Epistemic
                     Curiosity IOR + Surprise-Gated Living Memory M^(t) + Homeostatic KL
                     Halting + Darwinian Probe & Memory Selection)
  - LagNetDetector : 1:1 ImageNet -> COCO Object Detector via Differentiable Probe
                     Splatting into CompetitiveHunterAgents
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
    """Living Active Bayesian Visual Organism.

    Maintains coupled living state S^(t) = (belief y^(t), probes {(x_k, z_k)}, memory M^(t)):
      - ``ImageFieldEncoder`` encodes the frozen external visual world I ONCE.
      - ``LagrangianBlock`` runs T active Bayesian ticks:
          * Contrastive World+Memory Cross-Attention (cancels clutter + anchors raw V)
          * Top-Down Spatial Foveal Zoom (14x14 + 28x28) modulated by Epistemic Curiosity
          * Top-Down Feature Precision Gain from belief y^(t-1)
          * Continuous Probe Coordinates x_k = E_{A+}[p] + 2D-RoPE Belief Reconciliation
          * Contractive Surprise-Gated Living Memory Consolidation (persists across frames!)
      - Shared Belief Readout decodes y^(t) -> class logits at every tick t = 1..T,
        enabling Homeostatic KL Belief-Convergence Halting with ZERO extra halting network.
      - Optional Darwinian Probe & Innate-Memory Selection prevents slot collapse with 0 FLOPs.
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

        # Direct high-width shared Belief Readout (embed_dim -> num_classes)
        self.readout_norm = nn.LayerNorm(cfg.embed_dim)
        self.head_drop = nn.Dropout(p=cfg.drop_rate) if cfg.drop_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(cfg.embed_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

        # Running EMA fitness buffers for zero-FLOP Darwinian Probe & Memory evolution
        self.register_buffer("probe_fitness_ema", torch.ones(cfg.num_probes, dtype=torch.float32))
        self.register_buffer("mem_fitness_ema", torch.ones(cfg.num_memory, dtype=torch.float32))
        self.register_buffer("fitness_steps", torch.zeros((), dtype=torch.long))

    def _classify_belief(self, belief: torch.Tensor, apply_drop: bool = True) -> torch.Tensor:
        """Decode explicit Belief Token [B, 1, D] -> class logits [B, K]."""
        feat = self.readout_norm(belief.squeeze(1))
        if apply_drop:
            feat = self.head_drop(feat)
        return self.classifier(feat)

    def forward_lagrangian(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        memory: Optional[torch.Tensor] = None,
        kl_halt_thresh: float = 0.0,
        min_halt_ticks: Optional[int] = None,
        disable_zoom: bool = False,
        disable_memory: bool = False,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
    ) -> Dict[str, Any]:
        """Run 1-pass Visual World encoding + T Living Bayesian inference ticks.

        Supports:
          - Streaming lifelong memory across consecutive frames (pass ``memory=prev["memory"].detach()``)
          - Arbitrary test-time compute scaling (``num_ticks = 1..16``)
          - Homeostatic KL Belief-Convergence Halting at inference (``kl_halt_thresh > 0``)
          - Controlled ablations: ``disable_zoom=True`` (peripheral only), ``disable_memory=True``
          - Mid-thought probe lesion stress testing (``lesion_tick``, ``lesion_frac``)
        """
        b = images.shape[0]
        device = images.device
        t_total = max(1, int(num_ticks) if num_ticks is not None else int(self.config.num_ticks))
        min_h = int(self.config.min_halt_ticks if min_halt_ticks is None else min_halt_ticks)

        # 1. Encode frozen multi-scale visual world I ONCE
        fdict = self.field(images)
        hf, wf = fdict["fine_hw"]

        # 2. Initialize living organism state (belief, K probes, probe_coords, E living memory slots)
        belief, probes, probe_coords, mem = self.core.init_state(
            fdict["coarse_tokens"], memory=memory
        )
        visited = torch.zeros((b, hf * wf), device=device, dtype=torch.float32)
        surprise = torch.ones((b,), device=device, dtype=torch.float32)
        coarse_salience: Optional[torch.Tensor] = None

        logits_list: List[torch.Tensor] = []
        coords_traj: List[torch.Tensor] = [probe_coords]
        zoom_traj: List[torch.Tensor] = []
        surprise_list: List[torch.Tensor] = []
        kl_list: List[torch.Tensor] = []

        halted_mask = torch.zeros((b,), device=device, dtype=torch.bool)
        sample_ticks = torch.full((b,), float(t_total), device=device, dtype=torch.float32)
        frozen_logits: Optional[torch.Tensor] = None
        prev_probs: Optional[torch.Tensor] = None
        ticks_used = t_total

        probe_fit_accum = torch.zeros((self.config.num_probes,), device=device, dtype=torch.float32)
        mem_fit_accum = torch.zeros((self.config.num_memory,), device=device, dtype=torch.float32)
        last_step: Dict[str, torch.Tensor] = {}

        # 3. Unified Living Bayesian Perception-Memory-Curiosity Loop
        for t in range(t_total):
            if lesion_tick == t and lesion_frac > 0.0:
                keep_p = max(0.05, 1.0 - float(lesion_frac))
                mask = (torch.rand((b, probes.shape[1], 1), device=device) < keep_p).to(dtype=probes.dtype)
                probes = probes * mask

            step_out = self.core(
                tick_idx=t,
                belief_prev=belief,
                probes_prev=probes,
                probe_coords_prev=probe_coords,
                memory_prev=mem,
                visited_prev=visited,
                coarse_salience_prev=coarse_salience,
                surprise_prev=surprise,
                field_out=fdict,
                field_encoder=self.field,
                disable_zoom=disable_zoom,
                disable_memory=disable_memory,
            )

            belief = step_out["belief"]
            probes = step_out["probes"]
            probe_coords = step_out["probe_coords"]
            mem = step_out["memory"]
            visited = step_out["visited"]
            coarse_salience = step_out["coarse_salience"]
            surprise = step_out["surprise"]
            last_step = step_out

            logits_t = self._classify_belief(belief, apply_drop=True)
            logits_list.append(logits_t)
            coords_traj.append(probe_coords)
            surprise_list.append(surprise)
            if step_out["zoom_coords"] is not None:
                zoom_traj.append(step_out["zoom_coords"])

            with torch.no_grad():
                probe_fit_accum = probe_fit_accum + step_out["probe_fitness"].float().mean(dim=0)
                mem_fit_accum = mem_fit_accum + step_out["mem_fitness"].float().mean(dim=0)

                probs_t = F.softmax(logits_t.float(), dim=-1).clamp(min=1e-7)
                if prev_probs is None:
                    kl_t = torch.full((b,), 1.0, device=device, dtype=torch.float32)
                else:
                    kl_t = (probs_t * (probs_t.log() - prev_probs.log())).sum(dim=-1).clamp(min=0.0)
                kl_list.append(kl_t)
                prev_probs = probs_t

            # Natural Homeostatic Belief-Convergence Halting (inference only, 0 extra params!)
            if (not self.training) and kl_halt_thresh > 0.0 and (t + 1) >= min_h:
                with torch.no_grad():
                    if frozen_logits is None:
                        frozen_logits = logits_t.clone()
                    settled = (~halted_mask) & (kl_t <= kl_halt_thresh)
                    if settled.any():
                        frozen_logits[settled] = logits_t[settled]
                        sample_ticks[settled] = float(t + 1)
                        halted_mask = halted_mask | settled
                    if bool(halted_mask.all().item()) and (t + 1) < t_total:
                        ticks_used = t + 1
                        break

        # Update running Darwinian fitness buffers cleanly during training (zero autograd cost)
        if self.training:
            with torch.no_grad():
                inv_t = 1.0 / float(max(1, len(logits_list)))
                pf = probe_fit_accum * inv_t
                mf = mem_fit_accum * inv_t
                # Keep update strictly graph-break-free for torch.compile
                self.probe_fitness_ema.mul_(0.98).add_(pf, alpha=0.02)
                self.mem_fitness_ema.mul_(0.98).add_(mf, alpha=0.02)
                self.fitness_steps.add_(1)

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
            "surprise_seq": torch.stack(surprise_list, dim=1),  # [B, T_exec]
            "kl_seq": torch.stack(kl_list, dim=1),  # [B, T_exec]
            "belief": belief,  # [B, 1, D]
            "probes": probes,  # [B, K, D]
            "probe_coords": probe_coords,  # [B, K, 2]
            "probe_fitness": last_step["probe_fitness"],  # [B, K]
            "memory": mem,  # [B, E, D] (pass to next frame for streaming!)
            "visited": visited,  # [B, H_f*W_f]
            "coarse_salience": coarse_salience,  # [B, N_c]
            "coords_traj": coords_traj,
            "zoom_traj": zoom_traj,
            "sample_ticks": sample_ticks,
            "ticks_used": ticks_used,
            "v1": fdict["v1"],
            "v2": fdict["v2"],
            "v4": fdict["v4"],
            "v5": fdict["v5"],
        }

    @torch.no_grad()
    def evolve_probes_and_memory(
        self,
        optimizer: Optional[torch.optim.Optimizer] = None,
        mutation_std: float = 0.03,
        redundancy_thresh: float = 0.88,
    ) -> Dict[str, Any]:
        """Darwinian Natural Selection on Probes & Innate Memory slots (0% extra FLOPs!).

        Identifies the weakest or most redundant probe & innate memory slot based on
        accumulated EMA fitness + pairwise cosine redundancy, replaces it with an
        elite crossover + light Gaussian mutation, and resets its AdamW momentum slice.
        """
        events: Dict[str, Any] = {"probe_replaced": -1, "mem_replaced": -1}

        def _select_and_mutate(
            param: nn.Parameter,
            fitness: torch.Tensor,
            key_name: str,
        ) -> None:
            mat = param.data[0]  # [N, D]
            n = mat.shape[0]
            if n < 4:
                return
            fit = fitness.float()
            order = torch.argsort(fit, descending=True)
            elites = order[: max(2, n // 4)]

            # Check for redundant slot (cosine > redundancy_thresh with a stronger elite)
            normed = F.normalize(mat.float(), p=2, dim=-1, eps=1e-6)
            sim = torch.matmul(normed, normed.t())
            victim = int(order[-1].item())  # Default: weakest fitness slot
            for idx_t in order[len(elites) :]:
                i = int(idx_t.item())
                if float(sim[i, elites].max().item()) > redundancy_thresh:
                    victim = i
                    break

            p1, p2 = int(elites[0].item()), int(elites[1].item())
            alpha = 0.65
            child = alpha * mat[p1] + (1.0 - alpha) * mat[p2]
            noise = torch.randn_like(child) * (mutation_std * mat.float().std().clamp(min=0.02))
            mat[victim].copy_(child + noise.to(dtype=child.dtype))
            fitness[victim] = fit[elites].mean()
            events[key_name] = victim

            # Reset ONLY the victim row's AdamW momentum/variance so it adapts cleanly
            if optimizer is not None and param in optimizer.state:
                st = optimizer.state[param]
                for buf_key in ("exp_avg", "exp_avg_sq"):
                    if buf_key in st and st[buf_key].shape == param.shape:
                        st[buf_key][0, victim].zero_()

        _select_and_mutate(self.core.init_probes, self.probe_fitness_ema, "probe_replaced")
        _select_and_mutate(self.core.innate_memory, self.mem_fitness_ema, "mem_replaced")
        return events

    def forward(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        memory: Optional[torch.Tensor] = None,
        kl_halt_thresh: float = 0.0,
        disable_zoom: bool = False,
        disable_memory: bool = False,
        return_all: bool = False,
    ) -> torch.Tensor | Dict[str, Any]:
        out = self.forward_lagrangian(
            images,
            num_ticks=num_ticks,
            memory=memory,
            kl_halt_thresh=kl_halt_thresh,
            disable_zoom=disable_zoom,
            disable_memory=disable_memory,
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
        return {
            "visual_world": sum(p.numel() for p in self.field.parameters()),
            "living_bayesian_core": sum(p.numel() for p in self.core.parameters()),
            "belief_readout": sum(p.numel() for p in self.classifier.parameters())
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
    """End-to-End NMS-Free Object Detector built 1:1 on Living Bayesian LagNet Backbone.

    Differentiably splats the K active visual probes (x_k, z_k) onto the 14x14 map,
    fuses with sharp V2/V4 fields and coarse Bayesian evidence salience, and feeds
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
            states=lag["probes"],
            coords=lag["probe_coords"],
            weights=lag["probe_fitness"].clamp(min=0.05),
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
            "probe_coords": lag["probe_coords"],
            "equilibrium_residual": lag["surprise_seq"][:, -1].mean(),
        }

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "lagnet_backbone": self.backbone.backbone_parameter_count(),
            "probe_splat_fuse": sum(p.numel() for p in self.field_fuse.parameters())
            + sum(p.numel() for p in self.vitality_head.parameters()),
            "hunter_agents": sum(p.numel() for p in self.agents.parameters()),
            "total": self.total_parameter_count(),
        }

    def reparameterize(self) -> None:
        return None
