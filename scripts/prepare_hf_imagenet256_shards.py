#!/usr/bin/env python3
"""Download & Pack ``evanarlian/imagenet_1k_resized_256`` into HDD-Native Sequential ``.msh`` Shards.

Designed specifically for servers with **mechanical HDDs (no SSD)**:
1. Downloads ONLY ``train`` + ``validation`` Parquet files (~23 GB total, skips ``test``) from
   Hugging Face using ``huggingface_hub.snapshot_download`` (auto-resumes if interrupted).
2. Streams Parquet row-groups sequentially via ``pyarrow`` (low RAM, zero re-encoding of the
   pre-resized 256px JPEG bytes!) and scatters records uniformly across 128 ``.msh`` shards.
3. Optional on-the-fly GPU teacher Top-K logit extraction (e.g. ``convnext_base.fb_in22k_ft_in1k``)
   embedded directly inside each training record (0 extra disk seeks during training!).
4. Pass 2 shuffles records inside each ~180 MB shard in RAM for true 100% IID training across
   all 1,000 classes at full sequential HDD speed (~150-200 MB/s -> ~8-15 it/s!).

Requirements (install once on server):
    pip install huggingface_hub pyarrow timm
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.data.imagenet import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MSH_HEADER_STRUCT,
    MSH_MAGIC,
    MSH_RECORD_STRUCT,
    _eval_resize_center_crop_pil,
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


def _extract_image_bytes(val) -> bytes:
    """Extract raw image bytes from a Hugging Face Parquet image cell (dict or bytes)."""
    if isinstance(val, dict):
        b = val.get("bytes")
        if b is not None:
            return bytes(b)
        p = val.get("path")
        if p:
            return Path(p).read_bytes()
        raise ValueError(f"Parquet image dict has neither 'bytes' nor 'path': {val.keys()}")
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val)
    raise TypeError(f"Unsupported Parquet image cell type: {type(val)}")


def _decode_for_teacher(raw_bytes: bytes, img_size: int) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        img = _eval_resize_center_crop_pil(im.convert("RGB"), img_size)
    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def pack_parquet_split(
    parquet_files: List[Path],
    out_split_dir: Path,
    split_name: str,
    num_shards: int,
    num_classes: int = 1000,
    shuffle_records: bool = True,
    teacher_model: Optional[torch.nn.Module] = None,
    teacher_device: Optional[torch.device] = None,
    top_k: int = 0,
    teacher_img_size: int = 224,
    teacher_batch_size: int = 256,
    decode_workers: int = 8,
    seed: int = 42,
) -> dict:
    """Stream Hugging Face Parquet files sequentially into pre-shuffled ``.msh`` shards."""
    import pyarrow.parquet as pq

    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found for split '{split_name}'.")

    t0 = time.perf_counter()
    n_total = sum(pq.ParquetFile(p).metadata.num_rows for p in parquet_files)
    effective_k = top_k if (teacher_model is not None and top_k > 0) else 0

    out_split_dir.mkdir(parents=True, exist_ok=True)
    num_shards = max(1, min(num_shards, n_total))
    shard_names = [f"shard_{i:04d}.msh" for i in range(num_shards)]
    shard_paths = [out_split_dir / name for name in shard_names]

    rng = np.random.default_rng(seed)
    if shuffle_records:
        assignments = rng.integers(0, num_shards, size=n_total, dtype=np.int32)
    else:
        assignments = np.floor(np.arange(n_total, dtype=np.float64) * num_shards / n_total).astype(np.int32)

    counts = [0] * num_shards
    is_tty = sys.stdout.isatty()
    print(
        f"Packing HF Parquet '{split_name}': {n_total:,d} images ({len(parquet_files)} parquet files) "
        f"-> {num_shards} shards | teacher_top_k={effective_k}",
        flush=True,
    )

    files = [p.open("wb", buffering=1024 * 1024) for p in shard_paths]
    pool = ThreadPoolExecutor(max_workers=max(1, decode_workers)) if effective_k > 0 else None
    global_idx = 0
    pending_records: List[Tuple[int, int, bytes]] = []  # (shard_id, label, jpg_bytes)

    def _flush_pending() -> None:
        if not pending_records:
            return
        if effective_k > 0 and teacher_model is not None and teacher_device is not None and pool is not None:
            raw_list = [r[2] for r in pending_records]
            arrays = list(pool.map(lambda b: _decode_for_teacher(b, teacher_img_size), raw_list))
            batch_t = torch.from_numpy(np.stack(arrays, axis=0)).to(teacher_device, non_blocking=True)
            with torch.no_grad():
                with torch.amp.autocast(
                    device_type=teacher_device.type,
                    dtype=torch.bfloat16 if (teacher_device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16,
                    enabled=(teacher_device.type == "cuda"),
                ):
                    logits = teacher_model(batch_t)
                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]
                    vals, idxs = torch.topk(logits.float(), k=min(effective_k, logits.shape[1]), dim=1)
            idxs_np = idxs.cpu().numpy().astype(np.int16)
            vals_np = vals.cpu().numpy().astype(np.float16)
            for i, (sid, label, jpg_bytes) in enumerate(pending_records):
                f = files[sid]
                f.write(MSH_RECORD_STRUCT.pack(label, len(jpg_bytes)))
                f.write(jpg_bytes)
                f.write(idxs_np[i].tobytes())
                f.write(vals_np[i].tobytes())
                counts[sid] += 1
        else:
            for sid, label, jpg_bytes in pending_records:
                f = files[sid]
                f.write(MSH_RECORD_STRUCT.pack(label, len(jpg_bytes)))
                f.write(jpg_bytes)
                counts[sid] += 1
        pending_records.clear()

    try:
        placeholder_hdr = MSH_HEADER_STRUCT.pack(MSH_MAGIC, 0, effective_k, num_classes)
        for f in files:
            f.write(placeholder_hdr)

        flush_size = max(1, teacher_batch_size) if effective_k > 0 else 1024
        for pf_path in parquet_files:
            pf = pq.ParquetFile(pf_path)
            for batch in pf.iter_batches(batch_size=flush_size, columns=["image", "label"]):
                img_col = batch.column("image").to_pylist()
                lbl_col = batch.column("label").to_pylist()
                for img_cell, lbl in zip(img_col, lbl_col):
                    jpg_bytes = _extract_image_bytes(img_cell)
                    sid = int(assignments[global_idx])
                    pending_records.append((sid, int(lbl), jpg_bytes))
                    global_idx += 1
                    if len(pending_records) >= flush_size:
                        _flush_pending()
                        elapsed = time.perf_counter() - t0
                        rate = global_idx / max(elapsed, 1e-6)
                        eta = (n_total - global_idx) / max(rate, 1e-6)
                        bar = render_bar(global_idx, n_total)
                        if is_tty:
                            print(
                                f"\r  Pass 1 (pack)    {bar} {rate:.0f} img/s eta={format_duration(eta)}\033[K",
                                end="",
                                flush=True,
                            )
                        elif (global_idx // flush_size) % 25 == 0:
                            print(
                                f"  Pass 1 (pack)    {bar} {rate:.0f} img/s eta={format_duration(eta)}",
                                flush=True,
                            )
        _flush_pending()
        if is_tty:
            bar = render_bar(global_idx, n_total)
            rate = global_idx / max(time.perf_counter() - t0, 1e-6)
            print(f"\r  Pass 1 (pack)    {bar} {rate:.0f} img/s eta=00s\033[K", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        for f in files:
            f.close()

    # Pass 2: Shuffle inside each ~180MB shard in RAM for exact 100% IID order
    idx_bytes_len = effective_k * 2
    val_bytes_len = effective_k * 2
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
                f.write(MSH_HEADER_STRUCT.pack(MSH_MAGIC, n_rec, effective_k, num_classes))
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
                f.write(MSH_HEADER_STRUCT.pack(MSH_MAGIC, n_rec, effective_k, num_classes))

    if shuffle_records and is_tty:
        print("", flush=True)

    total_gb = sum((out_split_dir / name).stat().st_size for name in non_empty_shards) / (1024.0**3)
    manifest = {
        "split": split_name,
        "num_samples": global_idx,
        "num_classes": num_classes,
        "top_k": effective_k,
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
        description="Download evanarlian/imagenet_1k_resized_256 and pack into HDD-native .msh shards."
    )
    parser.add_argument("--repo-id", type=str, default="evanarlian/imagenet_1k_resized_256")
    parser.add_argument(
        "--download-dir",
        type=str,
        default="data/hf_imagenet256_parquet",
        help="Where to download train/val Parquet files (~23 GB)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/imagenet256_shards",
        help="Output sequential .msh shards directory for train_morphopde_imagenet.py --shards-dir",
    )
    parser.add_argument("--skip-download", action="store_true", help="Skip HF download if Parquet files already exist")
    parser.add_argument("--delete-parquet", action="store_true", help="Delete downloaded Parquet after packing to save HDD space")
    parser.add_argument(
        "--teacher",
        type=str,
        default="convnext_base.fb_in22k_ft_in1k",
        help="timm teacher for on-the-fly Top-K KD (pass empty '' to skip teacher distillation)",
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--teacher-img-size", type=int, default=224)
    parser.add_argument("--teacher-batch-size", type=int, default=256)
    parser.add_argument("--train-shards", type=int, default=128)
    parser.add_argument("--val-shards", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dl_dir = Path(args.download_dir)
    out_dir = Path(args.output_dir)

    if not args.skip_download:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError("Please install huggingface_hub: pip install huggingface_hub pyarrow") from exc

        dl_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {args.repo_id} (train + val Parquet only, ~23 GB) to {dl_dir}...", flush=True)
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(dl_dir),
            allow_patterns=["*train*.parquet", "*val*.parquet"],
        )

    train_parquets = sorted(dl_dir.rglob("*train*.parquet"))
    val_parquets = sorted(dl_dir.rglob("*val*.parquet"))
    if not train_parquets:
        raise FileNotFoundError(f"No *train*.parquet files found under {dl_dir}")
    if not val_parquets:
        raise FileNotFoundError(f"No *val*.parquet files found under {dl_dir}")
    print(f"Found {len(train_parquets)} train Parquet + {len(val_parquets)} val Parquet files.", flush=True)

    teacher_model = None
    teacher_device = None
    if args.teacher and args.top_k > 0:
        import timm

        teacher_device = torch.device(
            args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        )
        if teacher_device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
        print(f"Loading teacher '{args.teacher}' on {teacher_device} for on-the-fly Top-{args.top_k} KD...", flush=True)
        teacher_model = timm.create_model(args.teacher, pretrained=True).to(teacher_device).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    pack_parquet_split(
        parquet_files=train_parquets,
        out_split_dir=out_dir / "train",
        split_name="train",
        num_shards=args.train_shards,
        num_classes=1000,
        shuffle_records=True,
        teacher_model=teacher_model,
        teacher_device=teacher_device,
        top_k=args.top_k,
        teacher_img_size=args.teacher_img_size,
        teacher_batch_size=args.teacher_batch_size,
        decode_workers=args.workers,
        seed=args.seed,
    )
    pack_parquet_split(
        parquet_files=val_parquets,
        out_split_dir=out_dir / "val",
        split_name="val",
        num_shards=args.val_shards,
        num_classes=1000,
        shuffle_records=False,
        teacher_model=None,
        teacher_device=None,
        top_k=0,
        decode_workers=args.workers,
        seed=args.seed + 1,
    )

    if args.delete_parquet:
        print(f"Deleting temporary Parquet files in {dl_dir}...", flush=True)
        shutil.rmtree(dl_dir, ignore_errors=True)

    print(f"\nReady for fast HDD training! Use: --shards-dir {out_dir}", flush=True)


if __name__ == "__main__":
    main()
