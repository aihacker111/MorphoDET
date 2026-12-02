"""Standard COCO-format Dataset Loader and Detection Collate Function."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def detection_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
    """Collate fixed-size images into ``[B, 3, H, W]`` and keep variable-length target dicts."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


class COCOFormatDataset(Dataset):
    """Lightweight dependency-free COCO JSON object detection dataset.

    Maps COCO's 80 non-contiguous category IDs cleanly to contiguous indices ``[0, C-1]``
    and outputs normalized ``(cx, cy, w, h)`` bounding boxes for MorphoDet.
    Requires ``Pillow`` when loading real image files.
    """

    def __init__(
        self,
        images_dir: str | Path,
        annotation_json: str | Path,
        img_size: int = 640,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.images_dir = Path(images_dir)
        self.img_size = img_size
        self.augment = augment

        with Path(annotation_json).open("r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
        self.cat_id_to_idx = {cat["id"]: i for i, cat in enumerate(categories)}
        self.num_classes = len(categories)

        self.images = coco.get("images", [])
        self.img_to_anns: Dict[int, List[dict]] = {img["id"]: [] for img in self.images}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            img_id = ann["image_id"]
            if img_id in self.img_to_anns and ann["category_id"] in self.cat_id_to_idx:
                self.img_to_anns[img_id].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        from PIL import Image

        info = self.images[idx]
        img_path = self.images_dir / info["file_name"]
        pil_img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = pil_img.size

        resized = pil_img.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        boxes = []
        labels = []
        for ann in self.img_to_anns[info["id"]]:
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            cx = (x + 0.5 * w) / float(orig_w)
            cy = (y + 0.5 * h) / float(orig_h)
            nw = w / float(orig_w)
            nh = h / float(orig_h)
            boxes.append([
                max(0.0, min(1.0, cx)),
                max(0.0, min(1.0, cy)),
                max(1e-4, min(1.0, nw)),
                max(1e-4, min(1.0, nh)),
            ])
            labels.append(self.cat_id_to_idx[ann["category_id"]])

        boxes_t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_t = torch.tensor(labels, dtype=torch.int64)

        if self.augment and torch.rand(1).item() < 0.5:
            img_tensor = torch.flip(img_tensor, dims=[2])
            if boxes_t.numel() > 0:
                boxes_t[:, 0] = 1.0 - boxes_t[:, 0]

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
        }
        return img_tensor, target
