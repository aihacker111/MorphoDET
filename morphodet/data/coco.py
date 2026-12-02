"""Standard COCO-format Dataset Loader with SOTA DEIM/D-FINE Augmentation Pipeline."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from morphodet.data.augmentations import AugmentConfig, DetectionAugmenter


def detection_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
    """Collate fixed-size images into ``[B, 3, H, W]`` and keep variable-length target dicts."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


class COCOFormatDataset(Dataset):
    """Lightweight dependency-free COCO JSON object detection dataset.

    Maps COCO's 80 non-contiguous category IDs cleanly to contiguous indices ``[0, C-1]``,
    supports full DEIM/D-FINE detection augmentations (Mosaic, MixUp, RandomZoomOut,
    RandomIoUCrop, Photometric Distortion, Horizontal Flip), and supports dynamic
    3-stage epoch switching via ``set_aug_stage('warmup' | 'dense' | 'finetune' | 'eval')``.
    """

    def __init__(
        self,
        images_dir: str | Path,
        annotation_json: str | Path,
        img_size: int = 640,
        augment: bool = False,
        aug_preset: str = "strong",
        aug_config: Optional[AugmentConfig] = None,
    ) -> None:
        super().__init__()
        self.images_dir = Path(images_dir)
        self.img_size = img_size

        with Path(annotation_json).open("r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
        self.cat_id_to_idx = {cat["id"]: i for i, cat in enumerate(categories)}
        self.idx_to_cat_id = {i: cat["id"] for i, cat in enumerate(categories)}
        self.class_names = [cat["name"] for cat in categories]
        self.num_classes = len(categories)

        self.images = coco.get("images", [])
        self.img_to_anns: Dict[int, List[dict]] = {img["id"]: [] for img in self.images}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            img_id = ann["image_id"]
            if img_id in self.img_to_anns and ann["category_id"] in self.cat_id_to_idx:
                self.img_to_anns[img_id].append(ann)

        if aug_config is not None:
            cfg = aug_config
        elif augment:
            cfg = AugmentConfig.from_preset(aug_preset)
        else:
            cfg = AugmentConfig.from_preset("none")

        self.augmenter = DetectionAugmenter(img_size=img_size, config=cfg)
        if not augment and aug_config is None:
            self.augmenter.set_stage("eval")

    def set_aug_stage(self, stage: str) -> None:
        """Dynamically switch augmentation regime across epochs (DEIM 3-stage schedule)."""
        self.augmenter.set_stage(stage)

    def __len__(self) -> int:
        return len(self.images)

    def _load_raw(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load raw HWC float32 [0, 1] image and absolute xyxy pixel boxes."""
        from PIL import Image

        info = self.images[idx]
        img_path = self.images_dir / info["file_name"]
        with Image.open(img_path) as im:
            pil_img = im.convert("RGB")
            orig_w, orig_h = pil_img.size
            arr = np.asarray(pil_img, dtype=np.float32) / 255.0

        boxes = []
        labels = []
        for ann in self.img_to_anns[info["id"]]:
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            x1 = max(0.0, min(float(orig_w), float(x)))
            y1 = max(0.0, min(float(orig_h), float(y)))
            x2 = max(0.0, min(float(orig_w), float(x + w)))
            y2 = max(0.0, min(float(orig_h), float(y + h)))
            if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_id_to_idx[ann["category_id"]])

        boxes_np = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        labels_np = np.asarray(labels, dtype=np.int64)
        return arr, boxes_np, labels_np

    def _sample_random_raw(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_idx = random.randrange(len(self.images))
        return self._load_raw(r_idx)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        info = self.images[idx]
        img, boxes_xyxy, labels = self._load_raw(idx)
        orig_h, orig_w = img.shape[0], img.shape[1]
        use_multi = self.augmenter.stage == "dense" and len(self.images) >= 4
        img_tensor, boxes_t, labels_t = self.augmenter(
            img,
            boxes_xyxy,
            labels,
            sample_fn=self._sample_random_raw if use_multi else None,
        )
        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor(info["id"], dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
        }
        return img_tensor, target
