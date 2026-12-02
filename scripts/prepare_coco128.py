#!/usr/bin/env python3
"""Download and convert the official COCO128 small detection dataset into COCO JSON format.

Creates:
    data/coco128/images/train2017/*.jpg
    data/coco128/annotations/instances_train.json  (100 images)
    data/coco128/annotations/instances_val.json    (28 images)
    data/coco128/annotations/instances_all.json    (128 images)
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

from PIL import Image

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"

COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def download_and_extract(data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / "coco128.zip"
    extract_dir = data_root / "coco128"

    if not extract_dir.exists():
        if not zip_path.exists():
            print(f"Downloading COCO128 from {COCO128_URL} ...")
            urllib.request.urlretrieve(COCO128_URL, zip_path)
        print(f"Extracting {zip_path} -> {data_root} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_root)
    else:
        print(f"Found existing dataset directory: {extract_dir}")
    return extract_dir


def build_coco_json(
    img_paths: List[Path],
    labels_dir: Path,
) -> Dict:
    categories = [{"id": i, "name": name} for i, name in enumerate(COCO_CLASSES)]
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
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = (float(x) for x in parts[1:])
            x1 = (cx - 0.5 * bw) * w
            y1 = (cy - 0.5 * bh) * h
            abs_w = bw * w
            abs_h = bh * h
            if abs_w <= 1.0 or abs_h <= 1.0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(abs_w, 2), round(abs_h, 2)],
                    "area": round(abs_w * abs_h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return {"images": images, "annotations": annotations, "categories": categories}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare COCO128 in COCO JSON format.")
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data"),
    )
    parser.add_argument("--val-count", type=int, default=28)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    coco128_dir = download_and_extract(data_root)

    images_dir = coco128_dir / "images" / "train2017"
    labels_dir = coco128_dir / "labels" / "train2017"
    ann_dir = coco128_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    all_imgs = sorted(images_dir.glob("*.jpg"))
    if not all_imgs:
        raise RuntimeError(f"No images found in {images_dir}")

    # Deterministic stride-based split so val spans diverse scenes
    val_indices = set(range(0, len(all_imgs), max(1, len(all_imgs) // args.val_count)))
    val_imgs = [img for i, img in enumerate(all_imgs) if i in val_indices][: args.val_count]
    val_set = set(val_imgs)
    train_imgs = [img for img in all_imgs if img not in val_set]

    train_json = build_coco_json(train_imgs, labels_dir)
    val_json = build_coco_json(val_imgs, labels_dir)
    all_json = build_coco_json(all_imgs, labels_dir)

    (ann_dir / "instances_train.json").write_text(json.dumps(train_json), encoding="utf-8")
    (ann_dir / "instances_val.json").write_text(json.dumps(val_json), encoding="utf-8")
    (ann_dir / "instances_all.json").write_text(json.dumps(all_json), encoding="utf-8")

    # Also emit class-agnostic 1-class ("object") annotations for fast from-scratch localization PoC
    def to_single_class(coco_dict: Dict) -> Dict:
        return {
            "images": coco_dict["images"],
            "categories": [{"id": 0, "name": "object"}],
            "annotations": [{**ann, "category_id": 0} for ann in coco_dict["annotations"]],
        }

    (ann_dir / "instances_object_train.json").write_text(json.dumps(to_single_class(train_json)), encoding="utf-8")
    (ann_dir / "instances_object_val.json").write_text(json.dumps(to_single_class(val_json)), encoding="utf-8")
    (ann_dir / "instances_object_all.json").write_text(json.dumps(to_single_class(all_json)), encoding="utf-8")

    print(
        f"Prepared COCO128 successfully at {coco128_dir}:\n"
        f"  Train: {len(train_json['images'])} images, {len(train_json['annotations'])} boxes\n"
        f"  Val:   {len(val_json['images'])} images, {len(val_json['annotations'])} boxes\n"
        f"  All:   {len(all_json['images'])} images, {len(all_json['annotations'])} boxes "
        f"(80 COCO classes)"
    )


if __name__ == "__main__":
    main()
