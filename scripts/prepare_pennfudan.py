#!/usr/bin/env python3
"""Download and convert the official Penn-Fudan Pedestrian dataset to COCO JSON format.

Dataset:
    170 real-world street images with 345 labeled pedestrian instances (1 class: person).
    Ideal real-image benchmark for fast CPU/Edge from-scratch detection validation.

Creates:
    data/PennFudanPed/PNGImages/*.png
    data/PennFudanPed/annotations/instances_train.json  (136 images)
    data/PennFudanPed/annotations/instances_val.json    (34 images)
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

PENNFUDAN_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"


def download_and_extract(data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / "PennFudanPed.zip"
    extract_dir = data_root / "PennFudanPed"

    if not extract_dir.exists():
        if not zip_path.exists():
            print(f"Downloading Penn-Fudan Pedestrian from {PENNFUDAN_URL} ...", flush=True)
            urllib.request.urlretrieve(PENNFUDAN_URL, zip_path)
        print(f"Extracting {zip_path} -> {data_root} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_root)
    else:
        print(f"Found existing dataset directory: {extract_dir}")
    return extract_dir


def build_coco_from_masks(img_paths: List[Path], masks_dir: Path) -> Dict:
    categories = [{"id": 0, "name": "person"}]
    images = []
    annotations = []
    ann_id = 1

    for img_id, img_path in enumerate(img_paths, start=1):
        with Image.open(img_path) as im:
            w, h = im.size
        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": w,
                "height": h,
            }
        )
        mask_path = masks_dir / f"{img_path.stem}_mask.png"
        if not mask_path.exists():
            continue
        mask = np.asarray(Image.open(mask_path))
        obj_ids = np.unique(mask)
        obj_ids = obj_ids[obj_ids > 0]  # 0 is background
        for oid in obj_ids:
            pos = np.where(mask == oid)
            xmin = float(np.min(pos[1]))
            xmax = float(np.max(pos[1]))
            ymin = float(np.min(pos[0]))
            ymax = float(np.max(pos[0]))
            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 1.0 or bh <= 1.0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return {"images": images, "annotations": annotations, "categories": categories}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare Penn-Fudan Pedestrian dataset.")
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data"),
    )
    parser.add_argument("--val-count", type=int, default=34)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    pf_dir = download_and_extract(data_root)

    imgs_dir = pf_dir / "PNGImages"
    masks_dir = pf_dir / "PedMasks"
    ann_dir = pf_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    all_imgs = sorted(imgs_dir.glob("*.png"))
    if not all_imgs:
        raise RuntimeError(f"No PNG images found in {imgs_dir}")

    # Deterministic stride split (80% train / 20% unseen val)
    step = max(1, len(all_imgs) // args.val_count)
    val_imgs = [img for i, img in enumerate(all_imgs) if i % step == 0][: args.val_count]
    val_set = set(val_imgs)
    train_imgs = [img for img in all_imgs if img not in val_set]

    train_json = build_coco_from_masks(train_imgs, masks_dir)
    val_json = build_coco_from_masks(val_imgs, masks_dir)

    (ann_dir / "instances_train.json").write_text(json.dumps(train_json), encoding="utf-8")
    (ann_dir / "instances_val.json").write_text(json.dumps(val_json), encoding="utf-8")

    print(
        f"Prepared Penn-Fudan Pedestrian at {pf_dir}:\n"
        f"  Train: {len(train_json['images'])} images, {len(train_json['annotations'])} pedestrians\n"
        f"  Val:   {len(val_json['images'])} images, {len(val_json['annotations'])} pedestrians (1 class: person)"
    )


if __name__ == "__main__":
    main()
