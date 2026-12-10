"""Complete LagNet v10.2 Organism
(Reverse-Hierarchy Top-Down Dynamic Cortex + Global Mobile-MQA x Time-Autonomous Equilibrium Brain):

  - LagNet         : Organ 1 (Fast 1-Pass Overview Stream: V1 -> V2_sub -> V4_base -> V5_overview)
                     + Organ 2 (Deep Reverse-Hierarchy Top-Down Focus Cortex @ 14x14 -> 7x7 +
                     Top-Down Gated 2D-RoPE Global Mobile-MQA across all 7x7 = 49 V5 patches)
                     + Organ 3 (Time-Autonomous Executive Brain: 16 Grid-Cell Columns + Cosine-Surprise
                     Foreground-Gershgorin Delta-Hebbian Matrix M^(t) + BF16 Temporal Cells)
                     + Nonlinear Cross-Stream Readout Bottleneck (512->256->1000) & T-Free Halting
                     + Lifelong Video Streaming & 0-Backprop Episodic Memory via M^(t)
  - LagNetDetector : 1:1 ImageNet -> COCO Object Detector via Differentiable Cortical
                     Column Splatting onto Top-Down-Refined V4_focus + CompetitiveHunterAgents
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.lagrangian.config import LagNetConfig
from morphodet.lagrangian.field import ImageFieldEncoder, RMSNorm2d, TopDownFocusCortex
from morphodet.lagrangian.particles import LagrangianBlock
from morphodet.models.agents import CompetitiveHunterAgents


class NormLinear(nn.Module):
    """RepNeXt-style BatchNorm1d + Linear readout head that algebraically fuses into 1 nn.Linear at deploy."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True, std: float = 0.02) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(in_channels)
        self.linear = nn.Linear(in_channels, out_channels, bias=bias)
        nn.init.trunc_normal_(self.linear.weight, std=std)
        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, update_bn: bool = True) -> torch.Tensor:
        if self.training:
            if x.shape[0] > 1:
                if update_bn:
                    x = self.norm(x)
                else:
                    # Early ticks use batch stats without contaminating Focus running_mean/running_var!
                    x = F.batch_norm(
                        x,
                        None,
                        None,
                        self.norm.weight,
                        self.norm.bias,
                        training=True,
                        momentum=0.0,
                        eps=self.norm.eps,
                    )
            else:
                x = F.batch_norm(
                    x,
                    self.norm.running_mean,
                    self.norm.running_var,
                    self.norm.weight,
                    self.norm.bias,
                    training=False,
                    momentum=0.0,
                    eps=self.norm.eps,
                )
        else:
            x = self.norm(x)
        return self.linear(x)

    @torch.no_grad()
    def fuse(self) -> nn.Linear:
        """Exact algebraic fusion of BatchNorm1d + Linear -> single nn.Linear (0 extra inference cost)."""
        norm = self.norm
        linear = self.linear
        w_bn = norm.weight.float() / torch.sqrt(norm.running_var.float() + norm.eps)
        b_bn = norm.bias.float() - norm.running_mean.float() * w_bn
        fused_w = linear.weight.float() * w_bn.unsqueeze(0)
        if linear.bias is None:
            fused_b = (linear.weight.float() @ b_bn.unsqueeze(1)).view(-1)
        else:
            fused_b = (linear.weight.float() @ b_bn.unsqueeze(1)).view(-1) + linear.bias.float()
        m = nn.Linear(
            fused_w.size(1),
            fused_w.size(0),
            bias=True,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        m.weight.data.copy_(fused_w.to(dtype=linear.weight.dtype))
        m.bias.data.copy_(fused_b.to(dtype=linear.weight.dtype))
        return m


class RepNeXtClassifier(nn.Module):
    """RepNeXt Dual-Head Distillation Classifier (``head`` + ``head_dist`` -> fuses into 1 Linear at deploy).

    During training with ``distillation=True``:
      - ``head`` learns supervised MixUp/CutMix soft targets (zero conflict with distillation!).
      - ``head_dist`` learns sharp Hard/Soft Teacher distillation.
    At eval (or after ``.fuse()``):
      - Returns exact ``0.5 * (head(x) + head_dist(x))``, collapsing to ONE single ``nn.Linear``!
    """

    def __init__(
        self,
        dim: int,
        num_classes: int,
        distillation: bool = False,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.head_drop = nn.Dropout(p=drop) if drop > 0.0 else nn.Identity()
        self.num_classes = int(num_classes)
        self.distillation = bool(distillation)
        self.head = NormLinear(dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = NormLinear(dim, num_classes) if (self.distillation and num_classes > 0) else None

    def forward(
        self,
        x: torch.Tensor,
        update_bn: bool = True,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        x = self.head_drop(x)
        x1 = self.head(x, update_bn=update_bn) if isinstance(self.head, NormLinear) else self.head(x)
        if self.head_dist is not None:
            x2 = self.head_dist(x, update_bn=update_bn)
            if self.training and self.distillation and not torch.jit.is_scripting():
                return x1, x2
            return 0.5 * (x1 + x2)
        return x1

    @torch.no_grad()
    def fuse(self) -> nn.Module:
        if self.num_classes <= 0:
            return nn.Identity()
        assert isinstance(self.head, NormLinear)
        head = self.head.fuse()
        if self.head_dist is not None:
            head_dist = self.head_dist.fuse()
            head.weight.data.add_(head_dist.weight.data).mul_(0.5)
            head.bias.data.add_(head_dist.bias.data).mul_(0.5)
        return head


class LagNet(nn.Module):
    """Reverse-Hierarchy Top-Down Dynamic Cortex + Mobile-MQA x Time-Autonomous Equilibrium Brain (LagNet v10.2)."""

    _READOUT_PREFIXES = ("classifier.", "readout_norm.")

    def __init__(
        self,
        config: Optional[LagNetConfig] = None,
        num_classes: int = 1000,
        distillation: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else LagNetConfig.preset("pico")
        self.num_classes = num_classes
        cfg = self.config
        self.distillation = bool(cfg.distillation if distillation is None else distillation)

        # Organ 1: Fast 1-Pass Peripheral Overview Stream (cached across ticks & Baldwin Evolution!)
        self.field = ImageFieldEncoder(
            v1_dim=cfg.v1_dim,
            v2_dim=cfg.v2_dim,
            v4_dim=cfg.v4_dim,
            v5_dim=cfg.v5_dim,
            embed_dim=cfg.embed_dim,
            v4_blocks=cfg.v4_blocks,
            v5_blocks=cfg.v5_blocks,
        )

        # Organ 2: Deep Reverse-Hierarchy Top-Down Dynamic Focus Cortex (V4_focus @ 14x14 -> V5_focus @ 7x7)
        self.focus_cortex = TopDownFocusCortex(
            v2_dim=cfg.v2_dim,
            v4_dim=cfg.v4_dim,
            v5_dim=cfg.v5_dim,
            embed_dim=cfg.embed_dim,
            td_dim=cfg.readout_dim,
            focus_v4_blocks=cfg.focus_v4_blocks,
            focus_v5_blocks=cfg.focus_v5_blocks,
        )

        # Organ 3: Lean Executive Brain (16 Grid-Cell Columns + Foreground-Gershgorin Delta-Hebb M^(t))
        self.core = LagrangianBlock(cfg)

        # RepNeXt Full-Rank Dual-Head Classifier (NormLinear head + optional head_dist -> fuses to 1 Linear!)
        readout_dim = cfg.readout_dim
        self.classifier: nn.Module = RepNeXtClassifier(
            dim=readout_dim,
            num_classes=num_classes,
            distillation=self.distillation,
            drop=cfg.drop_rate,
        )

    def _classify_percept(
        self,
        percept: torch.Tensor,
        update_bn: bool = True,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Decode full-rank wide dual-stream percept [B, v5_dim + D_col + S] -> class logits (or dual logits)."""
        if isinstance(self.classifier, RepNeXtClassifier):
            return self.classifier(percept, update_bn=update_bn)
        return self.classifier(percept)

    def forward_from_field(
        self,
        fdict: Dict[str, Any],
        num_ticks: Optional[int] = None,
        sync_state: Optional[Tuple[torch.Tensor, ...]] = None,
        cert_halt_thresh: float = 0.0,
        eq_tol: float = 0.0,
        surp_tol: float = 0.35,
        min_halt_ticks: Optional[int] = None,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
        morph_override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Run Time-Autonomous Reverse-Hierarchy cycles starting from cached Overview ``fdict``.

        Tick 0: Fast Overview glance over ``v5_overview`` -> instant belief P^(0) & spatial salience.
        Tick 1: Triggers ``focus_cortex`` ONCE using Top-Down P^(0) & salience -> deep refined
                ``v4_focus (14x14)`` & ``v5_focus (7x7)``, followed by Dual-Aperture foveal integration.
        Ticks >= 1: Time-Autonomous equilibrium loop (NO explicit clock t!). During inference,
                each sample halts naturally (independent of fixed T!) whenever EITHER
                certainty ``C^(t) >= cert_halt_thresh`` OR state equilibrium
                ``state_delta <= eq_tol and surprise <= surp_tol`` is satisfied!
        """
        coarse_overview = fdict["coarse_tokens"]
        b = coarse_overview.shape[0]
        device = coarse_overview.device
        hc, wc = fdict["coarse_hw"]
        hf, wf = fdict["fine_hw"]
        t_total = max(1, int(num_ticks) if num_ticks is not None else int(self.config.num_ticks))
        min_h = int(self.config.min_halt_ticks if min_halt_ticks is None else min_halt_ticks)
        log_k = math.log(float(max(2, self.num_classes)))

        state = self.core.init_state(coarse_overview, num_fine=hf * wf, sync_state=sync_state)
        coarse_salience: Optional[torch.Tensor] = None
        col_err_prev: Optional[torch.Tensor] = None
        percept_prev: Optional[torch.Tensor] = None

        # Active visual world starts at Overview (t=0) and upgrades to Top-Down Focus on t=1!
        v4_active = fdict["v4_base"]
        v5_active = fdict["v5_overview"]
        coarse_active = coarse_overview
        fine_raw_active: Optional[torch.Tensor] = None
        focus_ran = False

        logits_list: List[torch.Tensor] = []
        logits_dist_list: List[torch.Tensor] = []
        certainty_list: List[torch.Tensor] = []
        surprise_list: List[torch.Tensor] = []
        state_delta_list: List[torch.Tensor] = []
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

            # Reverse-Hierarchy Top-Down Dynamic Focus Sweep ONCE on Tick 1!
            if (t == 1) and (not focus_ran) and (percept_prev is not None) and (coarse_salience is not None):
                sal_2d = coarse_salience.view(b, 1, hc, wc)
                focus_out = self.focus_cortex(
                    v4_base=fdict["v4_base"],
                    v2_sub=fdict["v2_sub"],
                    v5_overview=fdict["v5_overview"],
                    td_percept=percept_prev,
                    td_salience_2d=sal_2d,
                )
                v4_active = focus_out["v4_focus"]
                v5_active = focus_out["v5_focus"]
                # Shared field.coarse_proj keeps Tick-0 Overview & Tick-1+ Focus in ONE aligned vector space!
                coarse_active = self.field.coarse_proj(v5_active).flatten(2).transpose(1, 2).contiguous()
                fine_raw_active = focus_out["fine_raw_focus"]
                focus_ran = True

            step_out = self.core(
                tick_idx=(0 if t == 0 else 1),
                state=state,
                coarse_salience_prev=coarse_salience,
                col_err_prev=col_err_prev,
                v5_active=v5_active,
                coarse_tokens=coarse_active,
                coarse_coords=fdict["coarse_coords"],
                coarse_hw=(hc, wc),
                fine_raw=fine_raw_active,
                fine_coords=fdict["fine_coords"],
                fine_hw=(hf, wf),
                field_encoder=self.field,
                disable_zoom=disable_zoom,
                disable_sync=disable_sync,
                morph_override=morph_override,
            )

            state = step_out["state"]
            coarse_salience = step_out["coarse_salience"]
            col_err_prev = step_out["col_err"]
            percept_prev = step_out["percept"]
            last_step = step_out

            cls_out = self._classify_percept(step_out["percept"], update_bn=(t == t_total - 1))
            if isinstance(cls_out, tuple):
                logits_t, logits_dist_t = cls_out
                logits_dist_list.append(logits_dist_t)
                cert_logits = 0.5 * (logits_t.detach() + logits_dist_t.detach())
            else:
                logits_t = cls_out
                cert_logits = logits_t.detach()
            logits_list.append(logits_t)
            surprise_list.append(step_out["surprise"])
            state_delta_list.append(step_out["state_delta"])
            ts_err_list.append(step_out["ts_cos_err"])
            gaze_traj.append(step_out["gaze"])
            if step_out["zoom_coords"] is not None:
                zoom_traj.append(step_out["zoom_coords"])

            # Biological normalized certainty: C^(t) = 1 - H(p^(t)) / log(K) in [0, 1]
            with torch.no_grad():
                probs_t = F.softmax(cert_logits.float(), dim=-1).clamp(min=1e-7)
                entropy_t = -(probs_t * probs_t.log()).sum(dim=-1)
                cert_t = (1.0 - entropy_t / log_k).clamp(0.0, 1.0)
            certainty_list.append(cert_t)

            # T-Free Dual Self-Termination: Certainty OR State-Equilibrium Halting (inference only, 0 extra params!)
            can_halt = (cert_halt_thresh > 0.0) or (eq_tol > 0.0)
            if (not self.training) and can_halt and (t + 1) >= min_h:
                with torch.no_grad():
                    if frozen_logits is None:
                        frozen_logits = logits_t.clone()
                    cond_cert = (cert_t >= cert_halt_thresh) if cert_halt_thresh > 0.0 else torch.zeros_like(halted_mask)
                    cond_eq = (
                        (step_out["state_delta"] <= eq_tol) & (step_out["surprise"] <= surp_tol)
                        if eq_tol > 0.0
                        else torch.zeros_like(halted_mask)
                    )
                    settled = (~halted_mask) & (cond_cert | cond_eq)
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
        elif logits_dist_list:
            final_logits = 0.5 * (logits_list[-1] + logits_dist_list[-1])
        else:
            final_logits = logits_list[-1]

        out_dict: Dict[str, Any] = {
            "logits": final_logits,
            "logits_seq": torch.stack(logits_list, dim=1),  # [B, T_exec, K]
            "certainty_seq": torch.stack(certainty_list, dim=1),  # [B, T_exec]
            "surprise_seq": torch.stack(surprise_list, dim=1),  # [B, T_exec]
            "state_delta_seq": torch.stack(state_delta_list, dim=1),  # [B, T_exec]
            "ts_cos_err_seq": torch.stack(ts_err_list, dim=1),  # [B, T_exec]
            "percept": last_step["percept"],  # [B, readout_dim]
            "sync_vec": last_step["sync_vec"],  # [B, S]
            "m_mem": last_step["m_mem"],  # [B, H, d_m, d_m]
            "sync_state": (state["m_mem"],),  # Carry live Delta-Hebbian matrix M^(t) across video frames!
            "columns": last_step["columns"],  # [B, C, D_col]
            "gaze": last_step["gaze"],  # [B, C, 2]
            "col_weights": last_step["col_weights"],  # [B, C]
            "visited": state["visited"],  # [B, N_f] IOR visitation map
            "coarse_salience": coarse_salience,  # [B, N_c]
            "gaze_traj": gaze_traj,
            "zoom_traj": zoom_traj,
            "sample_ticks": sample_ticks,
            "ticks_used": ticks_used,
            "v1": fdict["v1"],
            "v2": fdict["v2"],
            "v4": v4_active,  # Deep Top-Down-refined V4_focus!
            "v5": v5_active,  # Deep Top-Down-refined V5_focus!
            "coarse_tokens": coarse_active,
            "coarse_coords": fdict["coarse_coords"],
            "coarse_hw": fdict["coarse_hw"],
        }
        if logits_dist_list:
            out_dict["logits_dist_seq"] = torch.stack(logits_dist_list, dim=1)  # [B, T_exec, K]
        return out_dict

    def forward_lagrangian(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        sync_state: Optional[Tuple[torch.Tensor, ...]] = None,
        cert_halt_thresh: float = 0.0,
        eq_tol: float = 0.0,
        surp_tol: float = 0.35,
        min_halt_ticks: Optional[int] = None,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        lesion_tick: int = -1,
        lesion_frac: float = 0.0,
    ) -> Dict[str, Any]:
        """Run 1-pass Overview Stream + Top-Down Dynamic Focus Cortex + Time-Autonomous Executive cycles."""
        fdict = self.field(images)
        return self.forward_from_field(
            fdict=fdict,
            num_ticks=num_ticks,
            sync_state=sync_state,
            cert_halt_thresh=cert_halt_thresh,
            eq_tol=eq_tol,
            surp_tol=surp_tol,
            min_halt_ticks=min_halt_ticks,
            disable_zoom=disable_zoom,
            disable_sync=disable_sync,
            lesion_tick=lesion_tick,
            lesion_frac=lesion_frac,
        )

    @torch.no_grad()
    def infer_autonomous(
        self,
        images: torch.Tensor,
        cert_thresh: Optional[float] = None,
        eq_tol: float = 0.08,
        surp_tol: float = 0.35,
        max_ticks: int = 12,
        sync_state: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Dict[str, Any]:
        """T-independent autonomous inference: each image self-terminates upon certainty OR equilibrium!"""
        was_training = self.training
        self.eval()
        c_thr = float(self.config.cert_halt_thresh if cert_thresh is None else cert_thresh)
        out = self.forward_lagrangian(
            images,
            num_ticks=max_ticks,
            sync_state=sync_state,
            cert_halt_thresh=c_thr,
            eq_tol=eq_tol,
            surp_tol=surp_tol,
        )
        if was_training:
            self.train()
        return out

    def forward(
        self,
        images: torch.Tensor,
        num_ticks: Optional[int] = None,
        sync_state: Optional[Tuple[torch.Tensor, ...]] = None,
        cert_halt_thresh: float = 0.0,
        eq_tol: float = 0.0,
        surp_tol: float = 0.35,
        disable_zoom: bool = False,
        disable_sync: bool = False,
        return_all: bool = False,
    ) -> torch.Tensor | Dict[str, Any]:
        out = self.forward_lagrangian(
            images,
            num_ticks=num_ticks,
            sync_state=sync_state,
            cert_halt_thresh=cert_halt_thresh,
            eq_tol=eq_tol,
            surp_tol=surp_tol,
            disable_zoom=disable_zoom,
            disable_sync=disable_sync,
        )
        return out if return_all else out["logits"]

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith(self._READOUT_PREFIXES)
        }

    def load_backbone_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        filtered = {
            k.replace("_orig_mod.", ""): v
            for k, v in state_dict.items()
            if not k.replace("_orig_mod.", "").startswith(self._READOUT_PREFIXES)
        }
        res = self.load_state_dict(filtered, strict=strict)
        return list(res.missing_keys), list(res.unexpected_keys)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def inference_parameter_count(self) -> int:
        """Exact parameter count after algebraic fusion of RepNeXt NormLinear + Dual-Head -> 1 Linear."""
        if isinstance(self.classifier, RepNeXtClassifier) and self.num_classes > 0:
            return self.backbone_parameter_count() + self.config.readout_dim * self.num_classes + self.num_classes
        return self.total_parameter_count()

    def backbone_parameter_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if not n.startswith(self._READOUT_PREFIXES)
        )

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "overview_retina": sum(p.numel() for p in self.field.parameters()),
            "focus_cortex": sum(p.numel() for p in self.focus_cortex.parameters()),
            "executive_core": sum(p.numel() for p in self.core.parameters()),
            "readout": sum(p.numel() for p in self.classifier.parameters()),
            "total": self.total_parameter_count(),
            "inference_fused": self.inference_parameter_count(),
        }

    def estimate_gflops(self, img_size: int = 224) -> float:
        from morphodet.utils.metrics import estimate_gflops as _est

        dev = next(self.parameters()).device
        return _est(self, img_size=img_size, device=dev)

    def compile_organs(self, mode: str = "default") -> None:
        """Compile the 3 reusable biological organs independently (15-20x faster cold compile!).

        Avoids unrolling ``for t in range(T)`` into separate monolithic graphs per ``T``:
        ``field`` and ``focus_cortex`` compile ONCE, and ``core`` compiles only 2 compact
        1-tick graphs (Overview phase 0 + Focus phase 1) reused across ANY horizon T=2,3,4,...!
        In-place ``nn.Module.compile`` preserves ``state_dict`` keys 1:1 (zero ``_orig_mod``).
        """
        self.field.compile(mode=mode)
        self.focus_cortex.compile(mode=mode)
        self.core.compile(mode=mode)

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Algebraically fuse RepNeXt NormLinear + Dual-Head (head + head_dist) into ONE nn.Linear."""
        if isinstance(self.classifier, RepNeXtClassifier):
            self.classifier = self.classifier.fuse()
            self.distillation = False


class LagNetDetector(nn.Module):
    """End-to-End NMS-Free Object Detector built 1:1 on the LagNet v10.1 Backbone."""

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
            weights=lag["col_weights"].clamp(min=0.02),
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

    def compile_organs(self, mode: str = "default") -> None:
        """Compile the LagNet backbone's 3 biological organs independently (fast cold compile)."""
        self.backbone.compile_organs(mode=mode)

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Algebraically fuse RepNeXt NormLinear + Dual-Head (head + head_dist) into ONE nn.Linear."""
        if isinstance(self.classifier, RepNeXtClassifier):
            self.classifier = self.classifier.fuse()
            self.distillation = False
