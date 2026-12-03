"""SOTA Object Detection Augmentation Suite for MorphoDet (DEIM / D-FINE / RT-DETR Recipe).

Pure PIL + NumPy + PyTorch implementation (zero torchvision/OpenCV dependency issues).
Supports the 3-stage COCO2017 augmentation schedule (DEIM CVPR 2025, arXiv:2412.04234):
    1. Warmup stage: Light Flip + Photometric only (stabilizes Apoptosis Gate & Agents)
    2. Dense O2O stage: 4-Image Mosaic + MixUp + RandomZoomOut + RandomIoUCrop + Photometric + Flip
    3. Clean Fine-Tune stage (final epochs): Mosaic/MixUp/ZoomOut/IoUCrop turned OFF to lock in
       high-precision D-FINE FDR box boundaries on native scale distributions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

# Standard COCO gray border padding value
PAD_VALUE: int = 114


@dataclass
class AugmentConfig:
    """Configuration for detection augmentation probabilities and ranges."""

    mosaic_prob: float = 0.50
    mixup_prob: float = 0.20
    zoom_out_prob: float = 0.35
    zoom_out_max_scale: float = 2.0
    iou_crop_prob: float = 0.40
    photometric_prob: float = 0.80
    hflip_prob: float = 0.50
    brightness_delta: float = 0.25
    contrast_range: Tuple[float, float] = (0.75, 1.25)
    saturation_range: Tuple[float, float] = (0.70, 1.30)
    hue_delta: float = 0.04
    min_box_size_px: float = 2.0
    min_area_ratio: float = 0.10

    @classmethod
    def from_preset(cls, preset: str) -> "AugmentConfig":
        p = preset.lower()
        if p == "strong":
            return cls()
        if p == "medium":
            return cls(
                mosaic_prob=0.35,
                mixup_prob=0.10,
                zoom_out_prob=0.25,
                iou_crop_prob=0.30,
                photometric_prob=0.70,
                hflip_prob=0.50,
            )
        if p == "light":
            return cls(
                mosaic_prob=0.0,
                mixup_prob=0.0,
                zoom_out_prob=0.0,
                iou_crop_prob=0.0,
                photometric_prob=0.50,
                hflip_prob=0.50,
            )
        if p == "none":
            return cls(
                mosaic_prob=0.0,
                mixup_prob=0.0,
                zoom_out_prob=0.0,
                iou_crop_prob=0.0,
                photometric_prob=0.0,
                hflip_prob=0.0,
            )
        raise ValueError(f"Unknown augmentation preset '{preset}'. Use: strong | medium | light | none")


def _clip_and_filter_boxes(
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    img_w: int,
    img_h: int,
    min_size: float = 2.0,
    orig_areas: np.ndarray | None = None,
    min_area_ratio: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clip absolute xyxy boxes to image boundaries and drop degenerate / overly cropped boxes."""
    if boxes_xyxy.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    b = boxes_xyxy.copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, float(img_w))
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, float(img_h))

    bw = b[:, 2] - b[:, 0]
    bh = b[:, 3] - b[:, 1]
    keep = (bw >= min_size) & (bh >= min_size)

    if orig_areas is not None:
        new_areas = bw * bh
        keep = keep & (new_areas / np.maximum(orig_areas, 1e-6) >= min_area_ratio)

    return b[keep].astype(np.float32), labels[keep].astype(np.int64)


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """Vectorized RGB [0, 1] -> HSV [0, 1] conversion in pure NumPy."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc > 1e-6, deltac / np.maximum(maxc, 1e-6), 0.0)

    h = np.zeros_like(maxc)
    mask = deltac > 1e-6
    rc = np.where(mask, (maxc - r) / np.maximum(deltac, 1e-6), 0.0)
    gc = np.where(mask, (maxc - g) / np.maximum(deltac, 1e-6), 0.0)
    bc = np.where(mask, (maxc - b) / np.maximum(deltac, 1e-6), 0.0)

    h = np.where(mask & (r == maxc), bc - gc, h)
    h = np.where(mask & (g == maxc), 2.0 + rc - bc, h)
    h = np.where(mask & (b == maxc), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1)


def _hsv_to_rgb_np(hsv: np.ndarray) -> np.ndarray:
    """Vectorized HSV [0, 1] -> RGB [0, 1] conversion in pure NumPy."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i_mod = i % 6

    r = np.choose(i_mod, [v, q, p, p, t, v])
    g = np.choose(i_mod, [t, v, v, q, p, p])
    b = np.choose(i_mod, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def random_photometric_distort(
    img: np.ndarray,
    cfg: AugmentConfig,
    rng: random.Random,
) -> np.ndarray:
    """Apply random brightness, contrast, saturation, and hue distortion to HWC float32 [0, 1]."""
    out = img.copy()
    # Brightness
    if rng.random() < 0.5:
        delta = rng.uniform(-cfg.brightness_delta, cfg.brightness_delta)
        out = np.clip(out + delta, 0.0, 1.0)

    # Contrast
    if rng.random() < 0.5:
        alpha = rng.uniform(*cfg.contrast_range)
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = np.clip((out - mean) * alpha + mean, 0.0, 1.0)

    # Fast float32 3x3 RGB matrix Saturation + Hue rotation (~50x faster than NumPy HSV)
    if rng.random() < 0.5:
        sat = rng.uniform(*cfg.saturation_range)
        hue_rad = 2.0 * np.pi * rng.uniform(-cfg.hue_delta, cfg.hue_delta)
        cos_a = float(np.cos(hue_rad))
        sin_a = float(np.sin(hue_rad))
        # Rec.601 luminance-preserving saturation blend
        luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        sat_mat = sat * np.eye(3, dtype=np.float32) + (1.0 - sat) * np.tile(luma, (3, 1))
        # Rodrigues rotation around (1,1,1)/sqrt(3)
        inv_s3 = float(1.0 / np.sqrt(3.0))
        u_outer = np.full((3, 3), 1.0 / 3.0, dtype=np.float32)
        k_mat = np.array(
            [[0.0, -inv_s3, inv_s3], [inv_s3, 0.0, -inv_s3], [-inv_s3, inv_s3, 0.0]],
            dtype=np.float32,
        )
        hue_mat = cos_a * np.eye(3, dtype=np.float32) + sin_a * k_mat + (1.0 - cos_a) * u_outer
        color_mat = (hue_mat @ sat_mat).T  # [3, 3] float32
        out = np.clip(out @ color_mat, 0.0, 1.0)

    return out.astype(np.float32, copy=False)


def random_horizontal_flip(
    img: np.ndarray,
    boxes_xyxy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Horizontally mirror an HWC image and its absolute xyxy bounding boxes."""
    w = img.shape[1]
    flipped = np.ascontiguousarray(img[:, ::-1, :])
    if boxes_xyxy.shape[0] == 0:
        return flipped, boxes_xyxy
    b = boxes_xyxy.copy()
    x1 = w - b[:, 2]
    x2 = w - b[:, 0]
    b[:, 0] = x1
    b[:, 2] = x2
    return flipped, b


def random_zoom_out(
    img: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    max_scale: float,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place image onto a larger padded canvas to simulate small/distant objects (AP_small boost)."""
    h, w, c = img.shape
    scale = rng.uniform(1.05, max(1.1, max_scale))
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    canvas = np.full((new_h, new_w, c), PAD_VALUE / 255.0, dtype=np.float32)

    left = rng.randint(0, max(0, new_w - w))
    top = rng.randint(0, max(0, new_h - h))
    canvas[top : top + h, left : left + w] = img

    b = boxes_xyxy.copy()
    if b.shape[0] > 0:
        b[:, [0, 2]] += float(left)
        b[:, [1, 3]] += float(top)
    return canvas, b, labels


def random_iou_crop(
    img: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    rng: random.Random,
    min_box_px: float = 2.0,
    min_area_ratio: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SSD / RT-DETR / DEIM RandomIoUCrop sampling crops constrained by minimum box IoU."""
    if boxes_xyxy.shape[0] == 0:
        return img, boxes_xyxy, labels

    h, w, _ = img.shape
    orig_areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    min_iou = rng.choice([0.1, 0.3, 0.5, 0.7, 0.9])

    for _ in range(25):
        cw = int(round(rng.uniform(0.35, 1.0) * w))
        ch = int(round(rng.uniform(0.35, 1.0) * h))
        if cw < 16 or ch < 16:
            continue
        aspect = cw / float(ch)
        if aspect < 0.5 or aspect > 2.0:
            continue

        left = rng.randint(0, w - cw)
        top = rng.randint(0, h - ch)
        rect = np.array([left, top, left + cw, top + ch], dtype=np.float32)

        # Compute IoU between crop rect and all GT boxes
        ix1 = np.maximum(boxes_xyxy[:, 0], rect[0])
        iy1 = np.maximum(boxes_xyxy[:, 1], rect[1])
        ix2 = np.minimum(boxes_xyxy[:, 2], rect[2])
        iy2 = np.minimum(boxes_xyxy[:, 3], rect[3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        crop_area = float(cw * ch)
        ious = inter / np.maximum(orig_areas + crop_area - inter, 1e-6)

        if float(ious.max()) < min_iou:
            continue

        # Keep boxes whose centers lie inside the crop rectangle
        centers_x = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
        centers_y = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])
        center_in = (
            (centers_x >= rect[0])
            & (centers_x <= rect[2])
            & (centers_y >= rect[1])
            & (centers_y <= rect[3])
        )
        if not center_in.any():
            continue

        cropped_img = np.ascontiguousarray(img[top : top + ch, left : left + cw])
        new_boxes = boxes_xyxy[center_in].copy()
        new_boxes[:, [0, 2]] -= float(left)
        new_boxes[:, [1, 3]] -= float(top)
        new_labels = labels[center_in]
        new_boxes, new_labels = _clip_and_filter_boxes(
            new_boxes,
            new_labels,
            img_w=cw,
            img_h=ch,
            min_size=min_box_px,
            orig_areas=orig_areas[center_in],
            min_area_ratio=min_area_ratio,
        )
        if new_boxes.shape[0] > 0:
            return cropped_img, new_boxes, new_labels

    return img, boxes_xyxy, labels


def resize_image_and_boxes(
    img: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    out_size: int,
    min_box_px: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize HWC float32 [0, 1] image and scale absolute xyxy boxes to ``out_size x out_size``."""
    h, w, _ = img.shape
    if h == out_size and w == out_size:
        b, lbl = _clip_and_filter_boxes(boxes_xyxy, labels, out_size, out_size, min_size=min_box_px)
        return img, b, lbl

    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    resized = pil.resize((out_size, out_size), Image.BILINEAR)
    out_img = np.asarray(resized, dtype=np.float32) / 255.0

    b = boxes_xyxy.copy()
    if b.shape[0] > 0:
        b[:, [0, 2]] *= out_size / float(w)
        b[:, [1, 3]] *= out_size / float(h)
    b, lbl = _clip_and_filter_boxes(b, labels, out_size, out_size, min_size=min_box_px)
    return out_img, b, lbl


def mosaic4(
    samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    out_size: int,
    rng: random.Random,
    min_box_px: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4-Image Mosaic augmentation (DEIM Dense O2O / YOLOv8-v11 style).

    Stitches 4 resized images into a single ``out_size x out_size`` canvas split at a
    random center ``(xc, yc) in [0.25*S, 0.75*S]``, quadrupling positive object density.
    """
    s = out_size
    xc = rng.randint(int(0.25 * s), int(0.75 * s))
    yc = rng.randint(int(0.25 * s), int(0.75 * s))

    canvas = np.full((s, s, 3), PAD_VALUE / 255.0, dtype=np.float32)
    all_boxes: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    quadrants = [
        (0, 0, xc, yc),       # top-left
        (xc, 0, s, yc),       # top-right
        (0, yc, xc, s),       # bottom-left
        (xc, yc, s, s),       # bottom-right
    ]

    for (img, boxes, labels), (x1a, y1a, x2a, y2a) in zip(samples, quadrants):
        qw, qh = x2a - x1a, y2a - y1a
        if qw <= 0 or qh <= 0:
            continue
        # Resize source image proportionally to fill or fit quadrant
        h0, w0, _ = img.shape
        scale = min(s / float(max(h0, 1)), s / float(max(w0, 1)))
        nh, nw = max(1, int(round(h0 * scale))), max(1, int(round(w0 * scale)))
        pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
        r_img = np.asarray(pil, dtype=np.float32) / 255.0

        # Crop/place region inside quadrant
        cw = min(qw, nw)
        ch = min(qh, nh)
        sx = rng.randint(0, max(0, nw - cw))
        sy = rng.randint(0, max(0, nh - ch))
        dx = x1a + (qw - cw) // 2
        dy = y1a + (qh - ch) // 2
        canvas[dy : dy + ch, dx : dx + cw] = r_img[sy : sy + ch, sx : sx + cw]

        if boxes.shape[0] > 0:
            b = boxes.copy()
            b[:, [0, 2]] = b[:, [0, 2]] * (nw / float(w0)) - sx + dx
            b[:, [1, 3]] = b[:, [1, 3]] * (nh / float(h0)) - sy + dy
            orig_a = np.maximum(1e-6, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
            # Clip to quadrant bounds so boxes don't bleed into neighbor quadrants
            b[:, [0, 2]] = np.clip(b[:, [0, 2]], float(dx), float(dx + cw))
            b[:, [1, 3]] = np.clip(b[:, [1, 3]], float(dy), float(dy + ch))
            b, l_filt = _clip_and_filter_boxes(
                b, labels, s, s, min_size=min_box_px, orig_areas=orig_a, min_area_ratio=0.15
            )
            if b.shape[0] > 0:
                all_boxes.append(b)
                all_labels.append(l_filt)

    if all_boxes:
        merged_boxes = np.concatenate(all_boxes, axis=0)
        merged_labels = np.concatenate(all_labels, axis=0)
    else:
        merged_boxes = np.zeros((0, 4), dtype=np.float32)
        merged_labels = np.zeros((0,), dtype=np.int64)

    return canvas, merged_boxes, merged_labels


def mixup_pair(
    img1: np.ndarray,
    boxes1: np.ndarray,
    labels1: np.ndarray,
    img2: np.ndarray,
    boxes2: np.ndarray,
    labels2: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly blend two equal-sized images and merge their annotations (DEIM / YOLOX style)."""
    alpha = rng.uniform(0.35, 0.65)
    blended = np.clip(alpha * img1 + (1.0 - alpha) * img2, 0.0, 1.0).astype(np.float32)
    if boxes1.shape[0] > 0 and boxes2.shape[0] > 0:
        boxes = np.concatenate([boxes1, boxes2], axis=0)
        labels = np.concatenate([labels1, labels2], axis=0)
    elif boxes1.shape[0] > 0:
        boxes, labels = boxes1, labels1
    else:
        boxes, labels = boxes2, labels2
    return blended, boxes, labels


class DetectionAugmenter:
    """Full stage-aware detection augmentation pipeline supporting DEIM 3-stage schedule."""

    def __init__(
        self,
        img_size: int = 640,
        config: AugmentConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.img_size = img_size
        self.base_config = config if config is not None else AugmentConfig()
        self.active_config = self.base_config
        self.stage = "dense"
        self.rng = random.Random(seed)

    def set_stage(self, stage: str) -> None:
        """Switch augmentation regime dynamically during training:
        ``'warmup'`` | ``'dense'`` | ``'finetune'`` | ``'eval'``.
        """
        self.stage = stage
        if stage == "dense":
            self.active_config = self.base_config
        elif stage in ("warmup", "finetune"):
            # Turn off heavy geometric mixing (Mosaic/MixUp/ZoomOut/IoUCrop); keep clean flip + mild color
            self.active_config = AugmentConfig(
                mosaic_prob=0.0,
                mixup_prob=0.0,
                zoom_out_prob=0.0,
                iou_crop_prob=0.0,
                photometric_prob=min(0.50, self.base_config.photometric_prob),
                hflip_prob=self.base_config.hflip_prob,
            )
        elif stage == "eval":
            self.active_config = AugmentConfig.from_preset("none")
        else:
            raise ValueError(f"Unknown augmentation stage '{stage}'")

    def _single_geometric_pipeline(
        self,
        img: np.ndarray,
        boxes_xyxy: np.ndarray,
        labels: np.ndarray,
        cfg: AugmentConfig,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if cfg.zoom_out_prob > 0.0 and self.rng.random() < cfg.zoom_out_prob:
            img, boxes_xyxy, labels = random_zoom_out(
                img, boxes_xyxy, labels, max_scale=cfg.zoom_out_max_scale, rng=self.rng
            )
        if cfg.iou_crop_prob > 0.0 and self.rng.random() < cfg.iou_crop_prob:
            img, boxes_xyxy, labels = random_iou_crop(
                img,
                boxes_xyxy,
                labels,
                rng=self.rng,
                min_box_px=cfg.min_box_size_px,
                min_area_ratio=cfg.min_area_ratio,
            )
        return resize_image_and_boxes(
            img, boxes_xyxy, labels, out_size=self.img_size, min_box_px=cfg.min_box_size_px
        )

    def __call__(
        self,
        img: np.ndarray,
        boxes_xyxy: np.ndarray,
        labels: np.ndarray,
        sample_fn: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply full detection augmentation and convert to normalized ``(img_t, cxcywh_t, labels_t)``."""
        cfg = self.active_config

        # 1. Multi-image Mosaic (4-tile) OR single-image ZoomOut / IoUCrop
        if sample_fn is not None and cfg.mosaic_prob > 0.0 and self.rng.random() < cfg.mosaic_prob:
            others = [sample_fn() for _ in range(3)]
            img, boxes_xyxy, labels = mosaic4(
                [(img, boxes_xyxy, labels), *others],
                out_size=self.img_size,
                rng=self.rng,
                min_box_px=cfg.min_box_size_px,
            )
        else:
            img, boxes_xyxy, labels = self._single_geometric_pipeline(img, boxes_xyxy, labels, cfg)

        # 2. MixUp with a second augmented sample
        if sample_fn is not None and cfg.mixup_prob > 0.0 and self.rng.random() < cfg.mixup_prob:
            img2, b2, l2 = sample_fn()
            img2, b2, l2 = self._single_geometric_pipeline(img2, b2, l2, cfg)
            img, boxes_xyxy, labels = mixup_pair(img, boxes_xyxy, labels, img2, b2, l2, rng=self.rng)

        # 3. Photometric Distortion (Brightness / Contrast / HSV Saturation + Hue)
        if cfg.photometric_prob > 0.0 and self.rng.random() < cfg.photometric_prob:
            img = random_photometric_distort(img, cfg, rng=self.rng)

        # 4. Random Horizontal Flip
        if cfg.hflip_prob > 0.0 and self.rng.random() < cfg.hflip_prob:
            img, boxes_xyxy = random_horizontal_flip(img, boxes_xyxy)

        # 5. Convert HWC [0, 1] -> CHW tensor and absolute xyxy -> normalized cxcywh [0, 1]
        img_tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        if boxes_xyxy.shape[0] > 0:
            s = float(self.img_size)
            cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / s
            cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / s
            bw = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) / s
            bh = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]) / s
            cxcywh = np.stack(
                [
                    np.clip(cx, 0.0, 1.0),
                    np.clip(cy, 0.0, 1.0),
                    np.clip(bw, 1e-4, 1.0),
                    np.clip(bh, 1e-4, 1.0),
                ],
                axis=-1,
            ).astype(np.float32)
            boxes_t = torch.from_numpy(cxcywh)
            labels_t = torch.from_numpy(labels.astype(np.int64))
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        return img_tensor, boxes_t, labels_t
