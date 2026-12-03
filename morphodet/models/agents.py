"""Stage 4: Competitive Hunter Agents (v0.2: Local-Peak Repulsion + CDN + Lateral Inhibition).

Replaces heavy multi-scale dense FPN detection heads + NMS with a small population
of N autonomous "Hunter Agents":
1. Biological Local-Peak Spawning: Applies soft 3x3 local-max repulsion before Top-N
   selection so agents spread across distinct objects instead of clumping on a single peak.
2. Active Foraging: Each agent continuously samples P local points around its
   current bounding box on the foveated canvas via bilinear ``grid_sample``.
3. Lateral Inhibition: Agents exchange pairwise geometric/IoU signals through a
   lightweight geometry-biased self-attention layer, suppressing duplicates natively.
4. Contrastive Denoising (CDN, training-only, 0 inference params): Injects perturbed
   positive & hard-negative GT boxes through the exact same weight-shared foraging &
   readout layers with strict block-diagonal attention isolation (zero GT leakage).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.losses.box_ops import box_cxcywh_to_xyxy, box_iou


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Numerically stable logit transform for iterative box refinement (AMP-safe)."""
    orig_dtype = x.dtype
    x_f = x.float().clamp(min=eps, max=1.0 - eps)
    return torch.log(x_f / (1.0 - x_f)).to(dtype=orig_dtype)


class LateralInhibitionLayer(nn.Module):
    """Geometry-aware multi-head self-attention implementing biological lateral inhibition."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim**-0.5

        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj = nn.Linear(channels, channels)

        # Pairwise spatial geometry + IoU -> per-head inhibition bias
        self.geo_bias = nn.Sequential(
            nn.Linear(5, num_heads * 2),
            nn.SiLU(inplace=True),
            nn.Linear(num_heads * 2, num_heads),
        )

    def _compute_geo_features(self, boxes: torch.Tensor) -> torch.Tensor:
        """Compute pairwise ``[dx, dy, log(wi/wj), log(hi/hj), IoU]`` for ``[B, N, 4]`` boxes."""
        b = boxes.shape[0]
        cx, cy, w, h = boxes.unbind(-1)
        w_safe = w.clamp(min=1e-4)
        h_safe = h.clamp(min=1e-4)

        dx = (cx.unsqueeze(2) - cx.unsqueeze(1)) / w_safe.unsqueeze(2)
        dy = (cy.unsqueeze(2) - cy.unsqueeze(1)) / h_safe.unsqueeze(2)
        dw = torch.log(w_safe.unsqueeze(2) / w_safe.unsqueeze(1))
        dh = torch.log(h_safe.unsqueeze(2) / h_safe.unsqueeze(1))

        xyxy = box_cxcywh_to_xyxy(boxes)  # [B, N, 4]
        ious = []
        for bi in range(b):
            iou_mat, _ = box_iou(xyxy[bi], xyxy[bi])
            ious.append(iou_mat)
        iou_tensor = torch.stack(ious, dim=0)  # [B, N, N]

        geo = torch.stack(
            [dx.clamp(-4, 4), dy.clamp(-4, 4), dw.clamp(-4, 4), dh.clamp(-4, 4), iou_tensor],
            dim=-1,
        )
        return geo.detach()

    def forward(
        self,
        z: torch.Tensor,
        boxes: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run lateral inhibition with optional boolean mask (True = blocked) for CDN isolation."""
        b, n, c = z.shape
        x = self.norm(z)
        qkv = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, N, D]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        geo = self._compute_geo_features(boxes)  # [B, N, N, 5]
        bias = self.geo_bias(geo).permute(0, 3, 1, 2)  # [B, H, N, N]
        logits = attn + bias
        if attn_mask is not None:
            # AMP-safe mask value (never overflows fp16 max=65504)
            mask_val = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), mask_val)
        attn_probs = F.softmax(logits.float(), dim=-1).to(dtype=v.dtype)

        out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(b, n, c)
        return z + self.proj(out)


class WTALateralInhibition(nn.Module):
    """Differentiable Class-Aware Winner-Take-All (WTA) Biological Lateral Inhibition.

    Only 3 learnable scalar parameters (``raw_thresh``, ``raw_temp``, ``raw_strength``).
    For every pair of overlapping agents ``(i, j)``:
    - The strongest agent on an object (``s_i >= s_j``) receives **zero** suppression.
    - Weaker overlapping agents (``IoU_{ij} > tau_iou`` and ``s_j > s_i``) receive smooth
      class-aware inhibition subtracted directly from their logits.
    - Respects ``attn_mask`` so CDN denoising agents and matching agents never interfere.
    """

    def __init__(
        self,
        init_iou_thresh: float = 0.45,
        init_temp: float = 0.15,
        init_strength: float = 4.5,
    ) -> None:
        super().__init__()
        # Bounded learnable threshold in (0.25, 0.75)
        p_t = max(1e-3, min(1.0 - 1e-3, (init_iou_thresh - 0.25) / 0.50))
        self.raw_thresh = nn.Parameter(torch.tensor(math.log(p_t / (1.0 - p_t))))
        # Positive temperature in (0.05, 0.55)
        p_temp = max(1e-3, min(1.0 - 1e-3, (init_temp - 0.05) / 0.50))
        self.raw_temp = nn.Parameter(torch.tensor(math.log(p_temp / (1.0 - p_temp))))
        # Positive inhibition strength via softplus
        self.raw_strength = nn.Parameter(torch.tensor(math.log(math.expm1(init_strength))))

    @property
    def iou_thresh(self) -> torch.Tensor:
        return 0.25 + 0.50 * torch.sigmoid(self.raw_thresh)

    @property
    def temp(self) -> torch.Tensor:
        return 0.05 + 0.50 * torch.sigmoid(self.raw_temp)

    @property
    def strength(self) -> torch.Tensor:
        return F.softplus(self.raw_strength)

    def forward(
        self,
        logits: torch.Tensor,
        boxes: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply differentiable Winner-Take-All inhibition to ``[B, N, C]`` logits (AMP-safe FP32)."""
        orig_dtype = logits.dtype
        logits_f = logits.float()
        b, n, _ = logits_f.shape
        tau = self.iou_thresh.float()
        temp = self.temp.float()
        lam = self.strength.float()
        xyxy = box_cxcywh_to_xyxy(boxes.detach().float())  # [B, N, 4]

        eye = torch.eye(n, device=logits.device, dtype=torch.bool)
        out_list: List[torch.Tensor] = []

        for bi in range(b):
            iou_mat, _ = box_iou(xyxy[bi], xyxy[bi])  # [N, N]
            iou_mat = iou_mat.masked_fill(eye, 0.0)
            if attn_mask is not None:
                iou_mat = iou_mat.masked_fill(attn_mask, 0.0)

            overlap = F.relu(iou_mat - tau) / (1.0 - tau + 1e-6)  # [N, N]
            max_deg = int((overlap > 0).sum(dim=1).max().item())

            s = logits_f[bi]  # [N, C]
            if max_deg == 0:
                out_list.append(s)
                continue

            # Sparse-neighbor dominance: O(N*K*C) memory instead of O(N^2*C)
            k_nbr = min(max_deg, 32)
            top_ov, top_j = torch.topk(overlap, k=k_nbr, dim=1)  # [N, K]
            s_nbr = s[top_j]  # [N, K, C]
            diff = s_nbr - s.unsqueeze(1)  # [N, K, C] = s[j, c] - s[i, c]
            dominance = F.relu(torch.tanh(diff / temp))

            inhib = (top_ov.unsqueeze(-1) * dominance).max(dim=1).values  # [N, C]
            out_list.append(s - lam * inhib)

        return torch.stack(out_list, dim=0).to(dtype=orig_dtype)


class ActiveForagingStep(nn.Module):
    """Single active foraging + lateral inhibition + refinement step (weight-shared across steps)."""

    def __init__(
        self,
        channels: int,
        forage_points: int = 4,
        lateral_inhibition: bool = True,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.forage_points = forage_points
        self.lateral_inhibition = lateral_inhibition

        self.offset_head = nn.Linear(channels, forage_points * 2)
        self.weight_head = nn.Linear(channels, forage_points)

        nn.init.zeros_(self.offset_head.weight)
        angles = torch.linspace(0, 2 * math.pi, forage_points + 1)[:-1]
        init_offsets = torch.stack([torch.cos(angles) * 0.35, torch.sin(angles) * 0.35], dim=-1)
        with torch.no_grad():
            self.offset_head.bias.copy_(init_offsets.reshape(-1))
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)

        self.evidence_norm = nn.LayerNorm(channels)
        self.evidence_gate = nn.Linear(channels * 2, channels)
        self.evidence_proj = nn.Linear(channels, channels)

        if lateral_inhibition:
            self.inhibition = LateralInhibitionLayer(channels, num_heads=num_heads)
        else:
            self.inhibition = None

        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.SiLU(inplace=True),
            nn.Linear(channels * 2, channels),
        )

    def forward(
        self,
        z: torch.Tensor,
        boxes: torch.Tensor,
        foveated_canvas: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, c = z.shape
        p = self.forage_points

        offsets = torch.tanh(self.offset_head(z).float()).view(b, n, p, 2)
        centers = boxes[..., :2].float().unsqueeze(2)
        sizes = boxes[..., 2:].float().unsqueeze(2).clamp(min=0.02)
        sample_xy = (centers + 0.5 * offsets * sizes).clamp(0.0, 1.0)
        grid = (sample_xy * 2.0 - 1.0).to(dtype=foveated_canvas.dtype)

        sampled = F.grid_sample(
            foveated_canvas,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        sampled = sampled.permute(0, 2, 3, 1).to(dtype=z.dtype)  # [B, N, P, C]

        weights = F.softmax(self.weight_head(z), dim=-1).unsqueeze(-1)
        evidence = (sampled * weights).sum(dim=2)
        evidence = self.evidence_norm(evidence)

        gate = torch.sigmoid(self.evidence_gate(torch.cat([z, evidence], dim=-1)))
        z = z + gate * self.evidence_proj(evidence)

        if self.inhibition is not None:
            z = self.inhibition(z, boxes, attn_mask=attn_mask)

        z = z + self.ffn(self.ffn_norm(z))
        return z


class CompetitiveHunterAgents(nn.Module):
    """Stage 4 (v1.0): Local-Peak Spawn, CTM Neural Synchronization, D-FINE FDR, WTA & CDN."""

    def __init__(
        self,
        channels: int,
        num_classes: int = 80,
        num_agents: int = 100,
        agent_steps: int = 2,
        forage_points: int = 4,
        lateral_inhibition: bool = True,
        num_heads: int = 4,
        repulsion_strength: float = 1.5,
        reg_max: int = 7,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_classes = num_classes
        self.num_agents = num_agents
        self.agent_steps = agent_steps
        self.repulsion_strength = repulsion_strength
        self.reg_max = reg_max
        self.num_bins = reg_max + 1

        self.spawn_score = nn.Conv2d(channels, 1, kernel_size=1)
        self.coord_embed = nn.Sequential(
            nn.Linear(2, channels // 2),
            nn.SiLU(inplace=True),
            nn.Linear(channels // 2, channels),
        )
        self.init_wh_head = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.SiLU(inplace=True),
            nn.Linear(channels // 2, 2),
        )
        nn.init.zeros_(self.init_wh_head[-1].weight)
        nn.init.constant_(self.init_wh_head[-1].bias, -1.0)  # sigmoid(-1.0) ~= 0.27 initial box scale

        self.forage_step = ActiveForagingStep(
            channels=channels,
            forage_points=forage_points,
            lateral_inhibition=lateral_inhibition,
            num_heads=num_heads,
        )

        # CTM-inspired Temporal Neural Synchronization readout (arXiv:2505.05522)
        self.sync_norm = nn.LayerNorm(channels)
        self.sync_proj = nn.Sequential(
            nn.Linear(channels, channels // 2, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(channels // 2, channels, bias=False),
        )
        nn.init.zeros_(self.sync_proj[-1].weight)
        self.sync_decay = nn.Parameter(torch.tensor(0.5))

        self.readout_norm = nn.LayerNorm(channels)
        self.cls_head = nn.Linear(channels, num_classes)
        self.wta_inhibition = WTALateralInhibition() if lateral_inhibition else None

        # D-FINE Fine-Grained Distribution Refinement (FDR, arXiv:2410.13842):
        # Predicts residual probability distribution over (reg_max + 1) bins for each of 4 box coords
        self.box_dist_head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(inplace=True),
            nn.Linear(channels, 4 * self.num_bins),
        )
        self.register_buffer("fdr_bins", torch.linspace(-2.0, 2.0, self.num_bins))

        prior_prob = 0.01
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_head.bias, bias_val)
        nn.init.zeros_(self.box_dist_head[-1].weight)
        nn.init.zeros_(self.box_dist_head[-1].bias)

    def _spawn_agents(
        self,
        foveated_canvas: torch.Tensor,
        vitality_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Spawn N spatially diverse agents using biological 3x3 local-peak repulsion."""
        b, c, hf, wf = foveated_canvas.shape
        device = foveated_canvas.device
        dtype = foveated_canvas.dtype
        total_cells = hf * wf
        n = min(self.num_agents, total_cells)

        coarse_prior = F.interpolate(
            vitality_logits, size=(hf, wf), mode="bilinear", align_corners=False
        )
        raw_logits = self.spawn_score(foveated_canvas) + 0.5 * coarse_prior  # [B, 1, H_f, W_f]

        # Biological local-peak repulsion: suppresses non-peak neighbors so agents spread across objects
        if self.repulsion_strength > 0.0:
            local_max = F.max_pool2d(raw_logits, kernel_size=3, stride=1, padding=1)
            spawn_map = raw_logits - self.repulsion_strength * F.relu(local_max - raw_logits)
        else:
            spawn_map = raw_logits

        _, top_idx = torch.topk(spawn_map.view(b, total_cells), k=n, dim=1, sorted=True)  # [B, N]

        flat_feat = foveated_canvas.view(b, c, total_cells).transpose(1, 2)  # [B, HW, C]
        z = torch.gather(flat_feat, dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, c))

        ys = ((top_idx // wf).to(dtype) + 0.5) / float(hf)
        xs = ((top_idx % wf).to(dtype) + 0.5) / float(wf)
        coords = torch.stack([xs, ys], dim=-1).to(device)  # [B, N, 2]

        z = z + self.coord_embed(coords)
        init_wh = torch.sigmoid(self.init_wh_head(z).float()).clamp(0.02, 0.95)
        boxes = torch.cat([coords.float(), init_wh], dim=-1)  # [B, N, 4] float32 for precision
        return z, boxes

    def _prepare_cdn_agents(
        self,
        foveated_canvas: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        num_dn_groups: int = 3,
        box_noise_scale: float = 0.4,
        max_dn_queries: int = 200,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]]:
        """Build training-only Contrastive Denoising (positive + hard-negative) agents (0 extra params)."""
        b, c, _, _ = foveated_canvas.shape
        device = foveated_canvas.device
        dtype = foveated_canvas.dtype

        raw_max_gt = max((int(t["boxes"].shape[0]) for t in targets), default=0)
        if raw_max_gt == 0:
            return None

        # Bound CDN agent count so crowd / Mosaic4 images never blow up attention VRAM
        max_gt = min(raw_max_gt, max(1, max_dn_queries // 2))
        eff_groups = max(1, min(num_dn_groups, max_dn_queries // max(1, max_gt * 2)))

        # Each group has max_gt positives + max_gt hard negatives
        single_pad = max_gt * 2
        total_dn = single_pad * eff_groups

        dn_boxes = torch.full((b, total_dn, 4), 0.5, device=device, dtype=torch.float32)
        dn_boxes[..., 2:] = 0.15
        dn_target_boxes = torch.zeros((b, total_dn, 4), device=device, dtype=torch.float32)
        dn_target_labels = torch.full((b, total_dn), -1, device=device, dtype=torch.int64)
        dn_pos_mask = torch.zeros((b, total_dn), device=device, dtype=torch.bool)
        dn_valid_mask = torch.zeros((b, total_dn), device=device, dtype=torch.bool)

        for bi, tgt in enumerate(targets):
            gt_boxes = tgt["boxes"][:max_gt].to(device=device, dtype=torch.float32)  # [M, 4]
            gt_labels = tgt["labels"][:max_gt].to(device=device, dtype=torch.int64)  # [M]
            m = gt_boxes.shape[0]
            if m == 0:
                continue

            for g_idx in range(eff_groups):
                base = g_idx * single_pad
                # Positive denoising agents: small perturbation around GT box
                pos_shift = (torch.rand((m, 2), device=device, dtype=torch.float32) * 2.0 - 1.0) * (
                    0.5 * box_noise_scale
                )
                pos_scale = 1.0 + (torch.rand((m, 2), device=device, dtype=torch.float32) * 2.0 - 1.0) * (
                    0.5 * box_noise_scale
                )
                pos_cxcy = (gt_boxes[:, :2] + pos_shift * gt_boxes[:, 2:]).clamp(0.01, 0.99)
                pos_wh = (gt_boxes[:, 2:] * pos_scale).clamp(0.02, 0.98)
                dn_boxes[bi, base : base + m] = torch.cat([pos_cxcy, pos_wh], dim=-1)
                dn_target_boxes[bi, base : base + m] = gt_boxes
                dn_target_labels[bi, base : base + m] = gt_labels
                dn_pos_mask[bi, base : base + m] = True
                dn_valid_mask[bi, base : base + m] = True

                # Negative denoising agents: large shift away from GT -> must predict background
                neg_sign = torch.randint(0, 2, (m, 2), device=device, dtype=torch.float32) * 2.0 - 1.0
                neg_mag = torch.empty((m, 2), device=device, dtype=torch.float32).uniform_(
                    box_noise_scale, box_noise_scale * 2.0
                )
                neg_cxcy = (gt_boxes[:, :2] + neg_sign * neg_mag * gt_boxes[:, 2:]).clamp(0.01, 0.99)
                neg_wh = (gt_boxes[:, 2:] * torch.empty((m, 2), device=device, dtype=torch.float32).uniform_(0.6, 1.4)).clamp(0.02, 0.98)
                neg_start = base + max_gt
                dn_boxes[bi, neg_start : neg_start + m] = torch.cat([neg_cxcy, neg_wh], dim=-1)
                dn_valid_mask[bi, neg_start : neg_start + m] = True

        # Initialize DN agent states identically to real spawned agents (sample foveated canvas + coord_embed)
        dn_centers = dn_boxes[..., :2]  # [B, total_dn, 2]
        sample_grid = (dn_centers * 2.0 - 1.0).unsqueeze(2).to(dtype=foveated_canvas.dtype)
        sampled = F.grid_sample(
            foveated_canvas, sample_grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        z_dn = sampled.squeeze(-1).transpose(1, 2).to(dtype=dtype) + self.coord_embed(dn_centers.to(dtype=dtype))

        # Build strict isolation mask [total_dn + N, total_dn + N] (True = blocked)
        # - Matching agents [total_dn:] cannot attend to DN agents [:total_dn]
        # - DN group i cannot attend to DN group j != i or to matching agents
        n_match = min(self.num_agents, foveated_canvas.shape[2] * foveated_canvas.shape[3])
        total_len = total_dn + n_match
        attn_mask = torch.zeros((total_len, total_len), device=device, dtype=torch.bool)
        # Matching agents cannot see DN agents
        attn_mask[total_dn:, :total_dn] = True
        # DN agents cannot see matching agents
        attn_mask[:total_dn, total_dn:] = True
        # Isolate DN groups from each other
        for g_idx in range(eff_groups):
            s = g_idx * single_pad
            e = (g_idx + 1) * single_pad
            attn_mask[s:e, :s] = True
            attn_mask[s:e, e:total_dn] = True

        dn_meta = {
            "total_dn": total_dn,
            "dn_target_boxes": dn_target_boxes,
            "dn_target_labels": dn_target_labels,
            "dn_pos_mask": dn_pos_mask,
            "dn_valid_mask": dn_valid_mask,
        }
        return z_dn, dn_boxes, attn_mask, dn_meta

    def forward(
        self,
        foveated_canvas: torch.Tensor,
        vitality_logits: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        use_cdn: bool = True,
        num_dn_groups: int = 3,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        List[Dict[str, torch.Tensor]],
        Optional[Dict[str, Any]],
    ]:
        """Run iterative active foraging, CTM synchronization, FDR refinement, and optional CDN.

        Returns:
            ``(pred_logits, pred_boxes, pred_dist_logits, aux_outputs, dn_outputs)``
        """
        z_match, boxes_match = self._spawn_agents(foveated_canvas, vitality_logits)

        dn_pack = None
        if self.training and use_cdn and targets is not None:
            dn_pack = self._prepare_cdn_agents(
                foveated_canvas, targets, num_dn_groups=num_dn_groups
            )

        if dn_pack is not None:
            z_dn, boxes_dn, attn_mask, dn_meta = dn_pack
            total_dn = dn_meta["total_dn"]
            z = torch.cat([z_dn, z_match], dim=1)
            pred_boxes = torch.cat([boxes_dn, boxes_match], dim=1)
        else:
            attn_mask = None
            total_dn = 0
            dn_meta = None
            z = z_match
            pred_boxes = boxes_match

        aux_outputs: List[Dict[str, torch.Tensor]] = []
        dn_aux_outputs: List[Dict[str, torch.Tensor]] = []

        # Direct encoder/spawn supervision (RT-DETR/DEIM style) so init_wh_head & MorphoCell learn scale immediately
        init_logits = self.cls_head(self.readout_norm(z_match))
        aux_outputs.append({"pred_logits": init_logits, "pred_boxes": boxes_match})

        b_sz, n_tot, _ = z.shape
        sync_acc = torch.zeros_like(z)
        dist_logits = torch.zeros(
            (b_sz, n_tot, 4, self.num_bins), device=z.device, dtype=z.dtype
        )
        decay = torch.sigmoid(self.sync_decay)

        pred_logits = init_logits
        for step in range(self.agent_steps):
            z_prev = z
            # Look-Forward-Twice (DINO/DEIM): keep box gradient flowing from final readout back to init_wh_head
            z = self.forage_step(z, pred_boxes.detach(), foveated_canvas, attn_mask=attn_mask)

            # CTM Temporal Neural Synchronization across consecutive reasoning steps
            sync_acc = decay * sync_acc + (1.0 - decay) * (z * z_prev)
            z_read = self.readout_norm(z + self.sync_proj(self.sync_norm(sync_acc)))

            # D-FINE Fine-Grained Distribution Refinement (FDR)
            delta_dist = self.box_dist_head(z_read).view(b_sz, n_tot, 4, self.num_bins)
            dist_logits = dist_logits + delta_dist.to(dtype=dist_logits.dtype)
            bins = self.fdr_bins.to(device=dist_logits.device, dtype=torch.float32)
            delta = (F.softmax(dist_logits.float(), dim=-1) * bins).sum(dim=-1).to(dtype=pred_boxes.dtype)

            pred_boxes = torch.sigmoid(inverse_sigmoid(pred_boxes) + delta)
            pred_logits = self.cls_head(z_read)
            if self.wta_inhibition is not None:
                pred_logits = self.wta_inhibition(pred_logits, pred_boxes, attn_mask=attn_mask)

            if step < self.agent_steps - 1:
                aux_outputs.append(
                    {
                        "pred_logits": pred_logits[:, total_dn:],
                        "pred_boxes": pred_boxes[:, total_dn:],
                        "pred_dist_logits": dist_logits[:, total_dn:],
                    }
                )
                if dn_meta is not None:
                    dn_aux_outputs.append(
                        {
                            "pred_logits": pred_logits[:, :total_dn],
                            "pred_boxes": pred_boxes[:, :total_dn],
                            "pred_dist_logits": dist_logits[:, :total_dn],
                        }
                    )

        match_logits = pred_logits[:, total_dn:]
        match_boxes = pred_boxes[:, total_dn:]
        match_dist_logits = dist_logits[:, total_dn:]

        dn_outputs: Optional[Dict[str, Any]] = None
        if dn_meta is not None:
            dn_outputs = {
                "pred_logits": pred_logits[:, :total_dn],
                "pred_boxes": pred_boxes[:, :total_dn],
                "pred_dist_logits": dist_logits[:, :total_dn],
                "aux_outputs": dn_aux_outputs,
                **dn_meta,
            }

        return match_logits, match_boxes, match_dist_logits, aux_outputs, dn_outputs
