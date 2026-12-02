"""Zero-download synthetic multi-object detection dataset for rapid PoC & Evolution tests.

Generates colorful geometric objects (rectangles, circles, crosses) at varying scales
including small objects so MorphoDet's Apoptosis Gate, Mitosis, and Competitive
Hunter Agents can be verified end-to-end in seconds without downloading COCO.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.utils.data import Dataset


class SyntheticDetectionDataset(Dataset):
    """Deterministic on-the-fly synthetic object detection dataset."""

    def __init__(
        self,
        num_samples: int = 256,
        img_size: int = 320,
        num_classes: int = 5,
        min_objects: int = 1,
        max_objects: int = 5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.min_objects = min_objects
        self.max_objects = max_objects
        self.seed = seed

        # Deterministic per-class color palette
        g = torch.Generator().manual_seed(seed + 999)
        self.palette = torch.rand((num_classes, 3), generator=g) * 0.7 + 0.25

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        gen = torch.Generator().manual_seed(self.seed + idx * 1009)
        s = self.img_size

        # Low-intensity noisy background
        bg_color = torch.rand((3, 1, 1), generator=gen) * 0.15
        img = bg_color.expand(3, s, s) + torch.randn((3, s, s), generator=gen) * 0.03
        img = img.clamp(0.0, 1.0)

        n_obj = int(torch.randint(self.min_objects, self.max_objects + 1, (1,), generator=gen).item())
        boxes = []
        labels = []

        for _ in range(n_obj):
            cls_id = int(torch.randint(0, self.num_classes, (1,), generator=gen).item())
            bw = float(torch.empty(1).uniform_(0.08, 0.28, generator=gen).item())
            bh = float(torch.empty(1).uniform_(0.08, 0.28, generator=gen).item())
            cx = float(torch.empty(1).uniform_(bw * 0.6, 1.0 - bw * 0.6, generator=gen).item())
            cy = float(torch.empty(1).uniform_(bh * 0.6, 1.0 - bh * 0.6, generator=gen).item())

            x1 = max(0, int((cx - 0.5 * bw) * s))
            y1 = max(0, int((cy - 0.5 * bh) * s))
            x2 = min(s, int((cx + 0.5 * bw) * s))
            y2 = min(s, int((cy + 0.5 * bh) * s))
            if x2 <= x1 + 2 or y2 <= y1 + 2:
                continue

            color = self.palette[cls_id].view(3, 1, 1)
            shape_type = cls_id % 3
            if shape_type == 0:
                # Solid rectangle
                img[:, y1:y2, x1:x2] = color
            elif shape_type == 1:
                # Filled ellipse
                yy = torch.linspace(-1.0, 1.0, y2 - y1).view(-1, 1)
                xx = torch.linspace(-1.0, 1.0, x2 - x1).view(1, -1)
                mask = (xx**2 + yy**2) <= 1.0
                patch = img[:, y1:y2, x1:x2]
                img[:, y1:y2, x1:x2] = torch.where(mask.unsqueeze(0), color, patch)
            else:
                # Hollow frame / cross marker
                img[:, y1:y2, x1:x2] = color * 0.4 + 0.2
                cy_p = (y1 + y2) // 2
                cx_p = (x1 + x2) // 2
                thick = max(2, min(x2 - x1, y2 - y1) // 5)
                img[:, max(y1, cy_p - thick) : min(y2, cy_p + thick), x1:x2] = color
                img[:, y1:y2, max(x1, cx_p - thick) : min(x2, cx_p + thick)] = color

            boxes.append([cx, cy, bw, bh])
            labels.append(cls_id)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return img, target
