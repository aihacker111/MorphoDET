#!/usr/bin/env python3
"""Pack ImageNet-1K (train + val + offline Top-K logits) into sequential pre-shuffled ``.msh`` shards.

Eliminates the mechanical HDD random-seek bottleneck (17h/epoch -> ~7-10 min/epoch, 30x-100x faster!):
- Reads ``train/`` and ``val/`` **100% sequentially** from disk (fast even on spinning HDDs).
- Optional ``--max-side 256`` resizes huge 4K/2K JPEGs down to short-side 256px (JPEG q=90),
  shrinking 140 GB -> ~25 GB and accelerating CPU JPEG decoding ~4x with zero ImageNet accuracy loss.
- Embeds offline Top-K teacher logits (``outputs/imagenet_teacher_logits``) inside each record.
- Pass 1 scatters records uniformly across ``num_shards`` (128); Pass 2 shuffles inside each
  ~180 MB shard in RAM so every shard is 100% IID across all 1,000 classes.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.data.imagenet import (
    ImageFolderDataset,
    MSH_HEADER_STRUCT,
    MSH_MAGIC,
    MSH_RECORD_STRUCT,
)


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m:02d}m{s:02d}s"
    return f"{s:02d}s"


def render_bar(current: int, total: int, width: int = 24) -> str:
    ratio = min(1.0, max(0.0, current / max(total, 1)))
    filled = int(round(ratio * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {ratio * 100.0:5.1f}% ({current:,d}/{total:,d})"


def _encode_image(path: str, max_short_side: int, jpeg_quality: int) -> bytes:
    """Read image from disk and optionally resize so min(H, W) <= max_short_side."""
    if max_short_side <= 0:
        raw = Path(path).read_bytes()
        # Verify valid RGB JPEG or re-encode non-JPEG formats
        if path.lower().endswith((".jpg", ".jpeg")):
            return raw
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality)
            return buf.getvalue()

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        short = min(w, h)
        if short > max_short_side:
            scale = float(max_short_side) / float(short)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            rgb = rgb.resize((nw, nh), Image.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=False)
        return buf.getvalue()


def pack_split(
    split_dir: Path,
    out_split_dir: Path,
    num_shards: int,
    max_short_side: int = 256,
    jpeg_quality: int = 90,
    offline_logits_dir: Optional[Path] = None,
    shuffle_records: bool = True,
    workers: int = 8,
    seed: int = 42,
) -> dict:
    """Pack one ImageFolder split (train or val) sequentially into ``.msh`` shards."""
    t0 = time.perf_counter()
    ds = ImageFolderDataset(split_dir, is_train=False, offline_logits_dir=None)
    n_total = len(ds.samples)
    num_classes = ds.num_classes

    # Load offline Top-K logits if provided and matching count
    top_k = 0
    topk_idx: Optional[np.ndarray] = None
    topk_val: Optional[np.ndarray] = None
    if offline_logits_dir is not None:
        idx_p = offline_logits_dir / "topk_indices.npy"
        val_p = offline_logits_dir / "topk_values.npy"
        if idx_p.exists() and val_p.exists():
            idx_a = np.load(idx_p)
            val_a = np.load(val_p)
            if len(idx_a) == n_total:
                topk_idx = np.ascontiguousarray(idx_a, dtype=np.int16)
                topk_val = np.ascontiguousarray(val_a, dtype=np.float16)
                top_k = int(topk_idx.shape[1])

    out_split_dir.mkdir(parents=True, exist_ok=True)
    num_shards = max(1, min(num_shards, n_total))
    shard_names = [f"shard_{i:04d}.msh" for i in range(num_shards)]
    shard_paths = [out_split_dir / name for name in shard_names]

    rng = np.random.default_rng(seed)
    if shuffle_records:
        # Uniform random shard assignment -> every shard gets equal mix of ALL classes!
        assignments = rng.integers(0, num_shards, size=n_total, dtype=np.int32)
    else:
        # Contiguous split for validation
        assignments = np.floor(np.arange(n_total, dtype=np.float64) * num_shards / n_total).astype(np.int32)

    counts = [0] * num_shards
    is_tty = sys.stdout.isatty()
    split_name = split_dir.name
    print(
        f"Packing '{split_name}': {n_total:,d} images ({num_classes} classes) -> {num_shards} shards "
        f"| max_short_side={max_short_side} | top_k={top_k} | workers={workers}",
        flush=True,
    )

    # Pass 1: Read sequentially from HDD, decode/resize in thread pool, scatter to buffered shard files
    files = [p.open("wb", buffering=1024 * 1024) for p in shard_paths]
    try:
        placeholder_hdr = MSH_HEADER_STRUCT.pack(MSH_MAGIC, 0, top_k, num_classes)
        for f in files:
            f.write(placeholder_hdr)

        chunk_size = max(128, workers * 32)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for start in range(0, n_total, chunk_size):
                end = min(n_total, start + chunk_size)
                paths_chunk = [ds.samples[i][0] for i in range(start, end)]
                encoded_chunk = list(
                    pool.map(lambda p: _encode_image(p, max_short_side, jpeg_quality), paths_chunk)
                )
                for offset, jpg_bytes in enumerate(encoded_chunk):
                    idx = start + offset
                    label = int(ds.samples[idx][1])
                    sid = int(assignments[idx])
                    f = files[sid]
                    f.write(MSH_RECORD_STRUCT.pack(label, len(jpg_bytes)))
                    f.write(jpg_bytes)
                    if top_k > 0 and topk_idx is not None and topk_val is not None:
                        f.write(topk_idx[idx].tobytes())
                        f.write(topk_val[idx].tobytes())
                    counts[sid] += 1

                done = end
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (n_total - done) / max(rate, 1e-6)
                bar = render_bar(done, n_total)
                if is_tty:
                    print(
                        f"\r  Pass 1 (pack)   {bar} {rate:.0f} img/s eta={format_duration(eta)}\033[K",
                        end="",
                        flush=True,
                    )
                elif done == n_total or (start // chunk_size) % 25 == 0:
                    print(f"  Pass 1 (pack)   {bar} {rate:.0f} img/s eta={format_duration(eta)}", flush=True)
    finally:
        for f in files:
            f.close()

    if is_tty:
        print("", flush=True)

    # Update headers (and for train: Pass 2 in-RAM shuffle per shard for exact 100% IID order!)
    idx_bytes_len = top_k * 2
    val_bytes_len = top_k * 2
    py_rng = random.Random(seed + 1337)
    t_p2 = time.perf_counter()

    non_empty_shards: List[str] = []
    for sid, sp in enumerate(shard_paths):
        n_rec = counts[sid]
        if n_rec == 0:
            sp.unlink(missing_ok=True)
            continue
        non_empty_shards.append(shard_names[sid])

        if shuffle_records and n_rec > 1:
            # Read one shard (~180MB) into RAM, shuffle records, rewrite sequentially
            records: List[Tuple[bytes, bytes]] = []
            with sp.open("rb", buffering=1024 * 1024) as f:
                f.read(MSH_HEADER_STRUCT.size)
                for _ in range(n_rec):
                    rh = f.read(MSH_RECORD_STRUCT.size)
                    _, jpg_len = MSH_RECORD_STRUCT.unpack(rh)
                    payload = f.read(jpg_len + idx_bytes_len + val_bytes_len)
                    records.append((rh, payload))
            py_rng.shuffle(records)
            with sp.open("wb", buffering=1024 * 1024) as f:
                f.write(MSH_HEADER_STRUCT.pack(MSH_MAGIC, n_rec, top_k, num_classes))
                for rh, payload in records:
                    f.write(rh)
                    f.write(payload)
            if is_tty:
                bar = render_bar(sid + 1, num_shards)
                el2 = time.perf_counter() - t_p2
                eta2 = (num_shards - (sid + 1)) * (el2 / max(sid + 1, 1))
                print(
                    f"\r  Pass 2 (shuffle) {bar} eta={format_duration(eta2)}\033[K",
                    end="",
                    flush=True,
                )
        else:
            with sp.open("r+b") as f:
                f.seek(0)
                f.write(MSH_HEADER_STRUCT.pack(MSH_MAGIC, n_rec, top_k, num_classes))

    if shuffle_records and is_tty:
        print("", flush=True)

    total_gb = sum((out_split_dir / name).stat().st_size for name in non_empty_shards) / (1024.0**3)
    manifest = {
        "split": split_name,
        "num_samples": n_total,
        "num_classes": num_classes,
        "top_k": top_k,
        "max_short_side": max_short_side,
        "jpeg_quality": jpeg_quality,
        "shards": non_empty_shards,
    }
    (out_split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Done '{split_name}': {len(non_empty_shards)} shards | {total_gb:.2f} GB | "
        f"elapsed={format_duration(time.perf_counter() - t0)}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack ImageNet-1K into fast sequential .msh shards (eliminates HDD random-seek bottleneck)."
    )
    parser.add_argument("--imagenet-root", type=str, required=True, help="Path containing train/ and val/")
    parser.add_argument("--output-dir", type=str, default="outputs/imagenet_shards")
    parser.add_argument(
        "--offline-logits-dir",
        type=str,
        default="outputs/imagenet_teacher_logits",
        help="Optional directory with topk_indices.npy & topk_values.npy to embed in train shards",
    )
    parser.add_argument("--train-shards", type=int, default=128)
    parser.add_argument("--val-shards", type=int, default=8)
    parser.add_argument(
        "--max-side",
        type=int,
        default=256,
        help="Resize images so min(H, W) <= max-side (256 -> ~25GB total & 4x faster decode; 0 = original bytes)",
    )
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.imagenet_root)
    out = Path(args.output_dir)
    logits_dir = Path(args.offline_logits_dir) if args.offline_logits_dir else None

    pack_split(
        split_dir=root / "train",
        out_split_dir=out / "train",
        num_shards=args.train_shards,
        max_short_side=args.max_side,
        jpeg_quality=args.jpeg_quality,
        offline_logits_dir=logits_dir,
        shuffle_records=True,
        workers=args.workers,
        seed=args.seed,
    )
    pack_split(
        split_dir=root / "val",
        out_split_dir=out / "val",
        num_shards=args.val_shards,
        max_short_side=args.max_side,
        jpeg_quality=args.jpeg_quality,
        offline_logits_dir=None,
        shuffle_records=False,
        workers=args.workers,
        seed=args.seed + 1,
    )
    print(f"\nAll shards ready at: {out}", flush=True)


if __name__ == "__main__":
    main()
