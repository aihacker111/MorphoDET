#!/usr/bin/env python3
"""Download, extract, and verify the official MS-COCO 2017 detection dataset.

Directory structure produced:
    <data-root>/
    ├── train2017/                         (118,287 JPEG images, ~18 GB)
    ├── val2017/                           (5,000 JPEG images, ~0.8 GB)
    └── annotations/
        ├── instances_train2017.json
        └── instances_val2017.json

Examples:
    # Full COCO2017 download (~19 GB total, resumable via curl)
    python scripts/prepare_coco2017.py --data-root data/coco2017

    # Download validation split + annotations only (~1 GB)
    python scripts/prepare_coco2017.py --data-root data/coco2017 --val-only

    # Verify an existing COCO2017 directory
    python scripts/prepare_coco2017.py --data-root data/coco2017 --verify-only
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

COCO2017_URLS: Dict[str, str] = {
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def download_file(url: str, dst: Path) -> None:
    """Download ``url`` to ``dst`` with resume support (prefers curl, falls back to urllib)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    curl_bin = shutil.which("curl")
    if curl_bin:
        print(f"[COCO2017] Downloading (resumable via curl): {url} -> {dst}", flush=True)
        cmd = [curl_bin, "-L", "-C", "-", "--progress-bar", "-o", str(dst), url]
        subprocess.run(cmd, check=True)
        return

    print(f"[COCO2017] Downloading (via urllib): {url} -> {dst}", flush=True)

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        mb_done = downloaded / (1024 * 1024)
        mb_tot = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  {pct:5.1f}% ({mb_done:.1f} / {mb_tot:.1f} MB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dst, reporthook=_progress)
    print("")


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    print(f"[COCO2017] Extracting {zip_path.name} -> {target_dir} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)


def verify_coco2017(root: Path, check_train: bool = True, check_val: bool = True) -> None:
    """Verify extracted COCO2017 images and JSON annotation integrity."""
    ann_dir = root / "annotations"
    print(f"\n[COCO2017] Verifying dataset at {root} ...", flush=True)

    checks = []
    if check_train:
        checks.append(("train2017", root / "train2017", ann_dir / "instances_train2017.json"))
    if check_val:
        checks.append(("val2017", root / "val2017", ann_dir / "instances_val2017.json"))

    all_ok = True
    for split, img_dir, ann_path in checks:
        if not img_dir.exists():
            print(f"  [MISSING] Images directory not found: {img_dir}")
            all_ok = False
            continue
        if not ann_path.exists():
            print(f"  [MISSING] Annotation file not found: {ann_path}")
            all_ok = False
            continue

        n_jpg = sum(1 for _ in img_dir.glob("*.jpg"))
        with ann_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        n_imgs = len(meta.get("images", []))
        n_anns = len(meta.get("annotations", []))
        n_cats = len(meta.get("categories", []))
        status = "OK" if n_jpg == n_imgs and n_cats == 80 else "WARN"
        print(
            f"  [{status}] {split:<9} | disk_jpg={n_jpg:,d} | json_imgs={n_imgs:,d} "
            f"| boxes={n_anns:,d} | classes={n_cats}"
        )
        if status != "OK":
            all_ok = False

    if not all_ok:
        raise SystemExit("COCO2017 verification failed — check missing/incomplete splits above.")
    print("[COCO2017] Verification PASSED.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify official MS-COCO 2017.")
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "coco2017"),
        help="Destination directory for COCO2017.",
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Download only val2017 (~0.8 GB) + annotations (~241 MB), skipping 18 GB train2017.",
    )
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="Keep downloaded .zip archives after extraction (deleted by default to save ~20 GB).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip download/extraction and only verify existing COCO2017 files.",
    )
    args = parser.parse_args()

    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        verify_coco2017(root, check_train=not args.val_only, check_val=True)
        return

    items = ["annotations", "val2017"] if args.val_only else ["annotations", "val2017", "train2017"]
    expected_dirs = {
        "annotations": root / "annotations" / "instances_val2017.json",
        "val2017": root / "val2017",
        "train2017": root / "train2017",
    }

    for key in items:
        if expected_dirs[key].exists():
            print(f"[COCO2017] Already present, skipping {key}: {expected_dirs[key]}")
            continue
        zip_path = root / f"{key}.zip"
        download_file(COCO2017_URLS[key], zip_path)
        extract_zip(zip_path, root)
        if not args.keep_zips and zip_path.exists():
            zip_path.unlink()
            print(f"[COCO2017] Removed archive {zip_path.name} to save disk space.")

    verify_coco2017(root, check_train=not args.val_only, check_val=True)


if __name__ == "__main__":
    main()
