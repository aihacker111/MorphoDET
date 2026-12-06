"""Unified RG-MorphoPDE Organisms: ``MorphoPDENet`` (ImageNet-1K) & ``MorphoPDEDetector`` (COCO2017).

Both organisms share **100% identical** 4-scale Renormalization-Group PDE backbone keys:
    - ``stem``    : RetinaStem (Center-Surround Re-param Photoreceptor Stem, Omega_1 -> Omega_4)
    - ``rg_down`` : 3 RGCoarseGrain transitions (Omega_4 -> Omega_8 -> Omega_16 -> Omega_32)
    - ``stages``  : 4 DampedWaveMorphoPDE operators (Strang Splitting + CFL Symplectic + Dynamic W_t(u_bar))

``MorphoPDENet`` uses a **direct, bloat-free** classifier head (``LayerNorm(C_32) -> Linear(C_32, 1000)``),
putting >75% of the ``<= 1.20M`` parameter budget directly into the 14-step visual PDE brain!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.models.agents import CompetitiveHunterAgents
from morphodet.pde.config import MorphoPDEConfig
from morphodet.pde.operator import (
    CenterSurroundConv,
    DampedWaveMorphoPDE,
    FoveaNeckOutput,
    MultiscaleFoveaNeck,
    RetinaStem,
    RGCoarseGrain,
)


class _MorphoPDEFieldBase(nn.Module):
    """Shared 4-Scale Renormalization-Group PDE Backbone inherited by Net & Detector."""

    FIELD_PREFIXES = ("stem.", "rg_down.", "stages.")

    def __init__(self, config: MorphoPDEConfig) -> None:
        super().__init__()
        self.config = config
        ch = config.stage_channels
        ranks = config.resolved_stage_step_ranks()

        self.stem = RetinaStem(in_channels=3, out_channels=ch[0])
        self.rg_down = nn.ModuleList(
            [RGCoarseGrain(ch[i], ch[i + 1]) for i in range(3)]
        )
        self.stages = nn.ModuleList(
            [
                DampedWaveMorphoPDE(
                    channels=ch[s],
                    expand_ratio=config.expand_ratio,
                    diffusion_kernel=config.diffusion_kernel,
                    step_ranks=ranks[s],
                    use_strang=config.stage_strang[s],
                    nonlocal_rank=config.nonlocal_ranks[s],
                    nonlocal_heads=config.nonlocal_heads,
                )
                for s in range(4)
            ]
        )

    def extract_omega16_input(self, images: torch.Tensor) -> torch.Tensor:
        """Compute initial condition ``u0_16`` entering Omega_16 (used by Planarian Regeneration)."""
        cfg = self.config
        u4 = self.stem(images)
        u4, _, _, _ = self.stages[0].integrate(u4, num_steps=cfg.stage_steps[0])
        u8 = self.rg_down[0](u4)
        u8, _, _, _ = self.stages[1].integrate(u8, num_steps=cfg.stage_steps[1])
        return self.rg_down[1](u8)

    def solve_omega16(self, u0_16: torch.Tensor) -> torch.Tensor:
        """Integrate the Omega_16 PDE stage (used by Planarian Regeneration)."""
        u16, _, _, _ = self.stages[2].integrate(u0_16, num_steps=self.config.stage_steps[2])
        return u16

    def solve_field(
        self,
        images: torch.Tensor,
        return_trajectory: bool = False,
        collect_telemetry: bool = False,
        extra_steps: int = 0,
        halt_thresh: float = 0.0,
    ) -> Dict[str, Any]:
        """Solve the 4-scale Renormalization-Group Damped-Wave Morphogenetic PDE."""
        cfg = self.config
        extra = max(0, int(extra_steps))
        need_traj = return_trajectory or (halt_thresh > 0.0 and collect_telemetry)

        # Scale 0: Omega_4 (stride 4)
        u4_0 = self.stem(images)
        u4, eq0, r0, t0 = self.stages[0].integrate(
            u4_0,
            num_steps=cfg.stage_steps[0],
            return_trajectory=need_traj,
            collect_telemetry=collect_telemetry,
            halt_thresh=halt_thresh,
        )

        # Scale 1: Omega_8 (stride 8)
        u8_0 = self.rg_down[0](u4)
        u8, eq1, r1, t1 = self.stages[1].integrate(
            u8_0,
            num_steps=cfg.stage_steps[1],
            return_trajectory=need_traj,
            collect_telemetry=collect_telemetry,
            halt_thresh=halt_thresh,
        )

        # Scale 2: Omega_16 (stride 16) — primary semantic/object scale
        u16_0 = self.rg_down[1](u8)
        u16, eq2, r2, t2 = self.stages[2].integrate(
            u16_0,
            num_steps=cfg.stage_steps[2] + extra,
            return_trajectory=need_traj,
            collect_telemetry=collect_telemetry,
            halt_thresh=halt_thresh,
        )

        # Scale 3: Omega_32 (stride 32) — macro semantic manifold
        u32_0 = self.rg_down[2](u16)
        u32, eq3, r3, t3 = self.stages[3].integrate(
            u32_0,
            num_steps=cfg.stage_steps[3] + extra,
            return_trajectory=need_traj,
            collect_telemetry=collect_telemetry,
            halt_thresh=halt_thresh,
        )

        eq_total = 0.25 * (eq0 + eq1 + eq2 + eq3)
        telemetry: Dict[str, Any] = {}
        if collect_telemetry:
            telemetry["stage_residuals"] = [
                r0[-1] if r0 else 0.0,
                r1[-1] if r1 else 0.0,
                r2[-1] if r2 else 0.0,
                r3[-1] if r3 else 0.0,
            ]
            telemetry["stage_step_residuals"] = [r0, r1, r2, r3]
            if need_traj:
                telemetry["steps_executed"] = [len(t0), len(t1), len(t2), len(t3)]

        return {
            "fields": (u4, u8, u16, u32),
            "u8": u8,
            "u0_16": u16_0,
            "u16": u16,
            "u32": u32,
            "equilibrium_residual": eq_total,
            "trajectory": t2 + t3 if return_trajectory else [],
            "telemetry": telemetry,
        }

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return ONLY transferable 4-scale RG-PDE weights (1:1 between Net & Detector)."""
        return {k: v for k, v in self.state_dict().items() if k.startswith(self.FIELD_PREFIXES)}

    def backbone_parameter_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n.startswith(self.FIELD_PREFIXES))

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimate_gflops(self, img_size: int = 224) -> float:
        """Analytical deployed GFLOPs (2 * MACs / 1e9) at ``img_size x img_size`` (0 runtime cost)."""
        macs = 0.0
        # 1. Reparameterized 3-layer RetinaStem
        c0 = self.config.stage_channels[0]
        mid_c = max(16, int(round(c0 * 0.75 / 8.0)) * 8)
        h2 = img_size / 2.0
        h4 = img_size / 4.0
        macs += (3 * mid_c * 9) * (h2 * h2)
        macs += (mid_c * c0 * 9) * (h4 * h4)
        macs += (c0 * c0 * 9) * (h4 * h4)

        # 2. 3 RGCoarseGrain transitions
        chs = self.config.stage_channels
        for s in range(3):
            hs = img_size / float(2 ** (s + 3))
            macs += (chs[s] * 9 + chs[s] * chs[s + 1]) * (hs * hs)

        # 3. 4 RG-MorphoPDE stages
        for s, pde in enumerate(self.stages):
            hs = img_size / float(2 ** (s + 2))
            hw = hs * hs
            c = pde.channels
            h_dim = pde.reaction.hidden
            k2 = pde.diffusion.kernel_size ** 2
            g = pde.diffusion.num_groups
            diff_calls = 2 if pde.use_strang else 1
            diff_macs = diff_calls * (c * k2 + g * 9) * hw
            nl_r = pde.nonlocal_op.rank
            nl_h = max(1, pde.nonlocal_op.num_heads)
            nl_rh = nl_r // nl_h if nl_r > 0 else 0
            nl_macs = (4 * c * nl_r * hw + 2 * nl_h * nl_rh * nl_rh * hw) if nl_r > 0 else 0.0
            base_react_macs = (c * (2 * h_dim) + h_dim * c) * hw
            for t in range(pde.num_steps):
                r_t = pde.reaction.epi_in[t].rank
                lora_macs = ((c * r_t + r_t * 2 * h_dim) + (h_dim * r_t + r_t * c)) * hw if r_t > 0 else 0.0
                macs += diff_macs + nl_macs + base_react_macs + lora_macs

        # 4. Classifier head if present
        if hasattr(self, "head_fc") and isinstance(self.head_fc, nn.Linear):
            macs += float(self.head_fc.in_features * self.head_fc.out_features)
        return float(2.0 * macs / 1e9)

    def reparameterize(self) -> "_MorphoPDEFieldBase":
        """Structurally re-parameterize RetinaStem, RGCoarseGrain, and assimilated PDE stages.

        Safe to call on an ``eval()`` model before inference, benchmarking, or ONNX export;
        algebraically identical to the multi-branch training graph (idempotent).
        """
        self.stem.reparameterize()
        for down in self.rg_down:
            down.reparameterize()
        for st in self.stages:
            st.reparameterize()
        for m in self.modules():
            if isinstance(m, CenterSurroundConv):
                m.reparameterize()
        return self


class PDERegenerationHead(nn.Module):
    """Training-only Planarian PDE Regeneration head on Omega_16 (0 inference params/FLOPs)."""

    def __init__(self, channels: int, mask_ratio: float = 0.40, subsample_ratio: float = 0.25) -> None:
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
        images: Optional[torch.Tensor],
        student: _MorphoPDEFieldBase,
        target: Optional[_MorphoPDEFieldBase] = None,
        u0_16: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tgt = target if target is not None else student

        if u0_16 is not None:
            # Zero-recompute fast path: reuse u0_16 directly from the main compiled forward pass!
            # Only solves the compact Omega_16 PDE (14x14), avoiding 2x recomputation of Stem + Stage0 + Stage1.
            b = u0_16.shape[0]
            s0_16 = (
                u0_16[: max(1, int(round(b * self.subsample_ratio)))]
                if (self.subsample_ratio < 1.0 and b >= 2)
                else u0_16
            )
            with torch.no_grad():
                t_field = tgt.solve_omega16(s0_16.detach())
                bs, c, hc, wc = t_field.shape
                t_norm = F.layer_norm(t_field.float().permute(0, 2, 3, 1), (c,)).permute(0, 3, 1, 2)
            mask = self._sample_mask(bs, hc, wc, s0_16.device)
        else:
            assert images is not None, "Either images or u0_16 must be provided to PDERegenerationHead."
            b = images.shape[0]
            imgs = (
                images[: max(1, int(round(b * self.subsample_ratio)))]
                if (self.subsample_ratio < 1.0 and b >= 2)
                else images
            )
            with torch.no_grad():
                t0_16 = tgt.extract_omega16_input(imgs)
                t_field = tgt.solve_omega16(t0_16)
                bs, c, hc, wc = t_field.shape
                t_norm = F.layer_norm(t_field.float().permute(0, 2, 3, 1), (c,)).permute(0, 3, 1, 2)
            s0_16 = student.extract_omega16_input(imgs)
            mask = self._sample_mask(bs, hc, wc, imgs.device)

        mask_d = mask.to(dtype=s0_16.dtype)
        s0_masked = s0_16 * (1.0 - mask_d) + self.mask_token.to(dtype=s0_16.dtype) * mask_d
        s_regen = student.solve_omega16(s0_masked)
        s_pred = self.predictor(s_regen).float()

        cos_err = 1.0 - (F.normalize(s_pred, dim=1) * F.normalize(t_norm, dim=1)).sum(dim=1, keepdim=True)
        l1_err = F.smooth_l1_loss(s_pred, t_norm, reduction="none").mean(dim=1, keepdim=True)
        return ((cos_err + 0.5 * l1_err) * mask).sum() / mask.sum().clamp(min=1.0)


class MorphoPDENet(_MorphoPDEFieldBase):
    """ImageNet-1K Classifier built on the 4-scale RG-MorphoPDE backbone with bloat-free direct head."""

    def __init__(
        self,
        config: Optional[MorphoPDEConfig] = None,
        num_classes: int = 1000,
        drop_rate: float = 0.05,
        neck_dim: int = 0,  # Ignored by default (direct head saves ~770K params for the PDE brain!)
    ) -> None:
        cfg = config if config is not None else MorphoPDEConfig.preset("pico")
        super().__init__(cfg)
        self.num_classes = num_classes
        self.multiscale_readout = bool(cfg.multiscale_readout)
        out_c = (cfg.stage_channels[2] + cfg.out_channels) if self.multiscale_readout else cfg.out_channels
        self.head_norm = nn.LayerNorm(out_c)
        self.head_drop = nn.Dropout(p=drop_rate)
        self.head_fc = nn.Linear(out_c, num_classes)
        nn.init.trunc_normal_(self.head_fc.weight, std=0.02)
        nn.init.zeros_(self.head_fc.bias)

    def forward(
        self,
        images: torch.Tensor,
        collect_telemetry: bool = False,
        extra_steps: int = 0,
        return_u0_16: bool = False,
        halt_thresh: float = 0.0,
    ) -> torch.Tensor | Tuple[Any, ...]:
        solved = self.solve_field(
            images,
            collect_telemetry=collect_telemetry,
            extra_steps=extra_steps,
            halt_thresh=halt_thresh,
        )
        # Multi-Scale Equilibrium Readout: GAP(Omega_16) + GAP(Omega_32) breaks 256->1000 bottleneck!
        if self.multiscale_readout:
            p16 = solved["u16"].float().mean(dim=(-2, -1))
            p32 = solved["u32"].float().mean(dim=(-2, -1))
            pooled = torch.cat([p16, p32], dim=1).to(dtype=solved["u32"].dtype)
        else:
            pooled = solved["u32"].mean(dim=(-2, -1))
        feat = self.head_norm(pooled)
        logits = self.head_fc(self.head_drop(feat))
        if collect_telemetry and return_u0_16:
            return logits, solved["telemetry"], solved["u0_16"]
        if collect_telemetry:
            return logits, solved["telemetry"]
        if return_u0_16:
            return logits, solved["u0_16"]
        return logits

    def parameter_breakdown(self) -> Dict[str, int]:
        def _cnt(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        d = {
            "stem_omega4": _cnt(self.stem),
            "rg_coarse_grain": _cnt(self.rg_down),
            "stage0_omega4_pde": _cnt(self.stages[0]),
            "stage1_omega8_pde": _cnt(self.stages[1]),
            "stage2_omega16_pde": _cnt(self.stages[2]),
            "stage3_omega32_pde": _cnt(self.stages[3]),
            "classifier_head": _cnt(self.head_norm) + _cnt(self.head_fc),
        }
        d["backbone"] = self.backbone_parameter_count()
        d["total"] = self.total_parameter_count()
        return d


class MorphoPDEDetector(_MorphoPDEFieldBase):
    """NMS-Free COCO Object Detector pairing the 4-scale RG-MorphoPDE backbone with Particle Probes."""

    def __init__(
        self,
        config: Optional[MorphoPDEConfig] = None,
        num_classes: int = 80,
    ) -> None:
        cfg = config if config is not None else MorphoPDEConfig.preset("pico")
        super().__init__(cfg)
        self.num_classes = num_classes
        det_c = cfg.channels  # Omega_16 width (e.g., 128 for pico)
        self.fovea_neck = MultiscaleFoveaNeck(
            stage_channels=cfg.stage_channels,
            out_channels=det_c,
            keep_ratio=cfg.keep_ratio,
        )
        self.agents = CompetitiveHunterAgents(
            channels=det_c,
            num_classes=num_classes,
            num_agents=cfg.num_agents,
            agent_steps=cfg.agent_steps,
            forage_points=cfg.forage_points,
            lateral_inhibition=True,
            num_heads=cfg.num_heads,
        )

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
        """Load 1:1 pretrained MorphoPDENet 4-scale backbone (including self-evolved ranks & depth!)."""
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        src_sd = (
            ckpt.get("backbone_state_dict")
            or ckpt.get("ema_state_dict")
            or ckpt.get("model_state_dict")
            or ckpt
        )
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
        extra_steps: int = 0,
        collect_telemetry: bool = False,
    ) -> Dict[str, Any]:
        solved = self.solve_field(
            images,
            return_trajectory=return_trajectory,
            collect_telemetry=collect_telemetry,
            extra_steps=extra_steps,
        )
        neck_out: FoveaNeckOutput = self.fovea_neck(solved["u8"], solved["u16"], solved["u32"])
        foveated = neck_out.foveated_field

        pred_logits, pred_boxes, pred_dist_logits, aux_outputs, dn_outputs = self.agents(
            foveated_canvas=foveated,
            vitality_logits=neck_out.vitality_logits,
            targets=targets,
            use_cdn=use_cdn,
            num_dn_groups=num_dn_groups,
        )

        outputs: Dict[str, Any] = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_dist_logits": pred_dist_logits,
            "vitality_logits": neck_out.vitality_logits,
            "equilibrium_residual": solved["equilibrium_residual"],
            "top_indices": neck_out.top_indices,
            "top_scores": neck_out.top_scores,
            "tile_grid_hw": neck_out.tile_grid_hw,
            "aux_outputs": aux_outputs,
            "dn_outputs": dn_outputs,
        }
        if return_trajectory:
            outputs["coarse_features"] = solved["u16"]
            outputs["foveated_features"] = foveated
            outputs["trajectory"] = solved["trajectory"]
        if self.training:
            outputs["u0_16"] = solved["u0_16"]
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
        def _cnt(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        d = {
            "stem_and_rg_bridges": _cnt(self.stem) + _cnt(self.rg_down),
            "rg_4scale_pde": _cnt(self.stages),
            "multiscale_fovea_neck": _cnt(self.fovea_neck),
            "particle_probe_agents": _cnt(self.agents),
        }
        d["total"] = sum(d.values())
        return d
