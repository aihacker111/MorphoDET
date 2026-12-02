"""Stage 4: Competitive Hunter Agents (NMS-Free Detection Head).

Replaces heavy multi-scale dense FPN detection heads + NMS with a small population
of N autonomous "Hunter Agents":
1. Spawning: Agents spawn directly on the highest-vitality cells of the foveated
   canvas, inheriting both local cellular memory and spatial coordinates.
2. Active Foraging: Each agent continuously samples P local points around its
   current bounding box on the foveated canvas via bilinear ``grid_sample``.
3. Lateral Inhibition: Agents exchange pairwise geometric/IoU signals through a
   lightweight geometry-biased self-attention layer, allowing the strongest agent
   on an object to suppress overlapping duplicates natively (no NMS needed).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.losses.box_ops import box_cxcywh_to_xyxy, box_iou


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Numerically stable logit transform for iterative box refinement."""
    x = x.clamp(min=eps, max=1.0 - eps)
    return torch.log(x / (1.0 - x))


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
        b, n, _ = boxes.shape
        cx, cy, w, h = boxes.unbind(-1)
        w_safe = w.clamp(min=1e-4)
        h_safe = h.clamp(min=1e-4)

        dx = (cx.unsqueeze(2) - cx.unsqueeze(1)) / w_safe.unsqueeze(2)
        dy = (cy.unsqueeze(2) - cy.unsqueeze(1)) / h_safe.unsqueeze(2)
        dw = torch.log(w_safe.unsqueeze(2) / w_safe.unsqueeze(1))
        dh = torch.log(h_safe.unsqueeze(2) / h_safe.unsqueeze(1))

        # Vectorized pairwise IoU per batch item
        xyxy = box_cxcywh_to_xyxy(boxes)  # [B, N, 4]
        ious = []
        for bi in range(b):
            iou_mat, _ = box_iou(xyxy[bi], xyxy[bi])
            ious.append(iou_mat)
        iou_tensor = torch.stack(ious, dim=0)  # [B, N, N]

        geo = torch.stack([dx.clamp(-4, 4), dy.clamp(-4, 4), dw.clamp(-4, 4), dh.clamp(-4, 4), iou_tensor], dim=-1)
        return geo.detach()  # Geometry acts as structural spatial prior

    def forward(self, z: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        b, n, c = z.shape
        x = self.norm(z)
        qkv = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, N, D]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        geo = self._compute_geo_features(boxes)  # [B, N, N, 5]
        bias = self.geo_bias(geo).permute(0, 3, 1, 2)  # [B, H, N, N]
        attn = F.softmax(attn + bias, dim=-1)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, c)
        return z + self.proj(out)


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

        # Predict P local sampling offsets (dx, dy) and attention weights per agent
        self.offset_head = nn.Linear(channels, forage_points * 2)
        self.weight_head = nn.Linear(channels, forage_points)

        # Initialize foraging points evenly on a circle around the agent box
        nn.init.zeros_(self.offset_head.weight)
        angles = torch.linspace(0, 2 * math.pi, forage_points + 1)[:-1]
        init_offsets = torch.stack([torch.cos(angles) * 0.35, torch.sin(angles) * 0.35], dim=-1)
        with torch.no_grad():
            self.offset_head.bias.copy_(init_offsets.reshape(-1))
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)

        # Fuse visual evidence into agent memory
        self.evidence_norm = nn.LayerNorm(channels)
        self.evidence_gate = nn.Linear(channels * 2, channels)
        self.evidence_proj = nn.Linear(channels, channels)

        if lateral_inhibition:
            self.inhibition = LateralInhibitionLayer(channels, num_heads=num_heads)
        else:
            self.inhibition = None

        # Lightweight agent FFN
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
    ) -> torch.Tensor:
        """Forage on the foveated canvas and compete via lateral inhibition.

        Args:
            z: Agent states ``[B, N, C]``.
            boxes: Current agent boxes ``[B, N, 4]`` in normalized ``(cx, cy, w, h)``.
            foveated_canvas: Stride-8 foveated feature map ``[B, C, H_f, W_f]``.
        """
        b, n, c = z.shape
        p = self.forage_points

        # 1. Compute continuous sampling coordinates in [-1, 1] for grid_sample
        offsets = torch.tanh(self.offset_head(z)).view(b, n, p, 2)  # [-1, 1] relative to box
        centers = boxes[..., :2].unsqueeze(2)  # [B, N, 1, 2]
        sizes = boxes[..., 2:].unsqueeze(2).clamp(min=0.02)  # [B, N, 1, 2]
        sample_xy = (centers + 0.5 * offsets * sizes).clamp(0.0, 1.0)
        grid = sample_xy * 2.0 - 1.0  # Convert [0, 1] -> [-1, 1]

        # Sample foveated canvas: [B, C, N, P] -> [B, N, P, C]
        sampled = F.grid_sample(
            foveated_canvas,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        sampled = sampled.permute(0, 2, 3, 1)  # [B, N, P, C]

        # Attention-weighted pooling across P forage points
        weights = F.softmax(self.weight_head(z), dim=-1).unsqueeze(-1)  # [B, N, P, 1]
        evidence = (sampled * weights).sum(dim=2)  # [B, N, C]
        evidence = self.evidence_norm(evidence)

        # Gated residual memory integration
        gate = torch.sigmoid(self.evidence_gate(torch.cat([z, evidence], dim=-1)))
        z = z + gate * self.evidence_proj(evidence)

        # 2. Lateral Inhibition (NMS-free competition)
        if self.inhibition is not None:
            z = self.inhibition(z, boxes)

        # 3. Internal reasoning FFN
        z = z + self.ffn(self.ffn_norm(z))
        return z


class CompetitiveHunterAgents(nn.Module):
    """Stage 4: Spawning, Iterative Active Foraging, and NMS-free Box/Class Readout."""

    def __init__(
        self,
        channels: int,
        num_classes: int = 80,
        num_agents: int = 100,
        agent_steps: int = 2,
        forage_points: int = 4,
        lateral_inhibition: bool = True,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_classes = num_classes
        self.num_agents = num_agents
        self.agent_steps = agent_steps

        # Spawn scoring head on the foveated canvas
        self.spawn_score = nn.Conv2d(channels, 1, kernel_size=1)
        self.coord_embed = nn.Sequential(
            nn.Linear(2, channels // 2),
            nn.SiLU(inplace=True),
            nn.Linear(channels // 2, channels),
        )
        self.init_wh_head = nn.Linear(channels, 2)
        nn.init.zeros_(self.init_wh_head.weight)
        nn.init.constant_(self.init_wh_head.bias, -1.7)  # sigmoid(-1.7) ~= 0.15 initial box size

        # Weight-shared iterative foraging & competition rule
        self.forage_step = ActiveForagingStep(
            channels=channels,
            forage_points=forage_points,
            lateral_inhibition=lateral_inhibition,
            num_heads=num_heads,
        )

        # Shared readout heads (also weight-shared across steps for ultra-low params)
        self.readout_norm = nn.LayerNorm(channels)
        self.cls_head = nn.Linear(channels, num_classes)
        self.box_delta_head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(inplace=True),
            nn.Linear(channels, 4),
        )

        # Focal-loss friendly prior initialization for class head
        prior_prob = 0.01
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_head.bias, bias_val)
        nn.init.zeros_(self.box_delta_head[-1].weight)
        nn.init.zeros_(self.box_delta_head[-1].bias)

    def _spawn_agents(
        self,
        foveated_canvas: torch.Tensor,
        vitality_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Spawn N agents on the top-N highest-saliency foveated cells."""
        b, c, hf, wf = foveated_canvas.shape
        device = foveated_canvas.device
        dtype = foveated_canvas.dtype
        total_cells = hf * wf
        n = min(self.num_agents, total_cells)

        # Combine fine spawn score with upsampled coarse vitality prior
        coarse_prior = F.interpolate(vitality_logits, size=(hf, wf), mode="bilinear", align_corners=False)
        spawn_logits = (self.spawn_score(foveated_canvas) + 0.5 * coarse_prior).view(b, total_cells)
        _, top_idx = torch.topk(spawn_logits, k=n, dim=1, sorted=True)  # [B, N]

        # Gather cellular memory
        flat_feat = foveated_canvas.view(b, c, total_cells).transpose(1, 2)  # [B, HW, C]
        z = torch.gather(flat_feat, dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, c))

        # Normalized 2D coordinates (cx, cy) in (0, 1)
        ys = ((top_idx // wf).to(dtype) + 0.5) / float(hf)
        xs = ((top_idx % wf).to(dtype) + 0.5) / float(wf)
        coords = torch.stack([xs, ys], dim=-1).to(device)  # [B, N, 2]

        z = z + self.coord_embed(coords)
        init_wh = torch.sigmoid(self.init_wh_head(z)).clamp(0.02, 0.95)
        boxes = torch.cat([coords, init_wh], dim=-1)  # [B, N, 4]
        return z, boxes

    def forward(
        self,
        foveated_canvas: torch.Tensor,
        vitality_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        """Run iterative active foraging and competitive box refinement.

        Returns:
            Tuple ``(pred_logits, pred_boxes, aux_outputs)`` where:
            - ``pred_logits``: ``[B, N, num_classes]``
            - ``pred_boxes``: ``[B, N, 4]`` in normalized ``(cx, cy, w, h)``
            - ``aux_outputs``: list of intermediate step dicts for deep supervision
        """
        z, boxes = self._spawn_agents(foveated_canvas, vitality_logits)

        aux_outputs: List[Dict[str, torch.Tensor]] = []
        pred_logits = self.cls_head(self.readout_norm(z))
        pred_boxes = boxes

        for step in range(self.agent_steps):
            z = self.forage_step(z, pred_boxes.detach(), foveated_canvas)
            z_norm = self.readout_norm(z)
            delta = self.box_delta_head(z_norm)
            pred_boxes = torch.sigmoid(inverse_sigmoid(pred_boxes.detach()) + delta)
            pred_logits = self.cls_head(z_norm)

            if step < self.agent_steps - 1:
                aux_outputs.append({"pred_logits": pred_logits, "pred_boxes": pred_boxes})

        return pred_logits, pred_boxes, aux_outputs
