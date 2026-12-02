#!/usr/bin/env python3
"""Run MorphoDet v1.0 Surrogate & Zero-Cost Accelerated MAP-Elites Evolution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.data import COCOFormatDataset, SyntheticDetectionDataset, detection_collate_fn
from morphodet.evolution import EvolutionaryEngine, FastLifeEvaluator, MAPElitesArchive
from morphodet.genome import MorphoGenome
from morphodet.losses import build_teacher
from morphodet.utils.config import load_config


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve MorphoDet v1.0 organisms with MAP-Elites.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "evolution_map_elites.yaml"),
    )
    parser.add_argument("--dataset", type=str, choices=["synthetic", "coco"], default="synthetic")
    parser.add_argument("--train-images", type=str, default="")
    parser.add_argument("--train-ann", type=str, default="")
    parser.add_argument("--val-images", type=str, default="")
    parser.add_argument("--val-ann", type=str, default="")
    parser.add_argument("--img-size", type=int, default=0, help="Override config img_size if > 0")
    parser.add_argument("--generations", type=int, default=0, help="Override generations if > 0")
    parser.add_argument("--init-pop", type=int, default=0, help="Override initial_population if > 0")
    parser.add_argument("--children", type=int, default=0, help="Override children_per_gen if > 0")
    parser.add_argument("--train-steps", type=int, default=0, help="Override proxy train_steps if > 0")
    parser.add_argument("--pool-mult", type=int, default=4, help="Zero-Cost + Surrogate candidate pool multiplier")
    parser.add_argument("--no-zero-cost", action="store_true", help="Disable Zero-Cost proxy pre-screening")
    parser.add_argument("--no-surrogate", action="store_true", help="Disable BOP-Elites GP surrogate")
    parser.add_argument(
        "--teacher",
        type=str,
        default="",
        help="Optional frozen pretrained teacher (e.g. dinov3_vits16, dinov2_vits14, hf:..., timm:...)",
    )
    parser.add_argument("--teacher-weights", type=str, default="", help="Optional local weights path for DINOv3")
    parser.add_argument("--teacher-repo", type=str, default="", help="Optional local DINOv3/DINOv2 hub repo")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / "outputs" / "evolution" / "map_elites_archive.json"),
    )
    args = parser.parse_args()

    cfg = load_config(args.config).get("evolution", {})
    arc_cfg = cfg.get("archive", {})
    eval_cfg = cfg.get("proxy_eval", {})
    fw = eval_cfg.get("fitness_weights", {})

    img_size = args.img_size if args.img_size > 0 else int(cfg.get("img_size", 320))
    batch_size = int(eval_cfg.get("batch_size", 4))
    seed = int(cfg.get("seed", 42))
    device = select_device(args.device)

    if args.dataset == "synthetic":
        num_classes = 5
        train_ds = SyntheticDetectionDataset(num_samples=96, img_size=img_size, num_classes=num_classes, seed=seed)
        val_ds = SyntheticDetectionDataset(num_samples=24, img_size=img_size, num_classes=num_classes, seed=seed + 100)
        default_teacher = "synthetic" if eval_cfg.get("use_distillation", True) else ""
    else:
        if not (args.train_images and args.train_ann and args.val_images and args.val_ann):
            raise ValueError("--train-images, --train-ann, --val-images, and --val-ann are required for coco")
        train_ds = COCOFormatDataset(args.train_images, args.train_ann, img_size=img_size, augment=True)
        val_ds = COCOFormatDataset(args.val_images, args.val_ann, img_size=img_size, augment=False)
        num_classes = train_ds.num_classes
        default_teacher = ""

    teacher_spec = args.teacher.strip() or default_teacher
    teacher = (
        build_teacher(
            teacher_spec,
            weights=args.teacher_weights or None,
            repo_dir=args.teacher_repo or None,
        )
        if teacher_spec
        else None
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=detection_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=detection_collate_fn)

    evaluator = FastLifeEvaluator(
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        img_size=img_size,
        device=device,
        train_steps=args.train_steps if args.train_steps > 0 else int(eval_cfg.get("train_steps", 10)),
        eval_batches=int(eval_cfg.get("eval_batches", 4)),
        lr=float(eval_cfg.get("lr", 3e-3)),
        benchmark_runs=int(eval_cfg.get("benchmark_runs", 8)),
        warmup_runs=int(eval_cfg.get("warmup_runs", 2)),
        teacher=teacher,
        accuracy_weight=float(fw.get("accuracy", 1.0)),
        param_penalty=float(fw.get("param_penalty", 0.15)),
        latency_penalty=float(fw.get("latency_penalty", 0.10)),
    )

    archive = MAPElitesArchive(
        param_bins=arc_cfg.get("param_bins", [120, 200, 300, 420, 600]),
        latency_bins_ms=arc_cfg.get("latency_bins_ms", [5.0, 10.0, 20.0, 40.0, 80.0]),
    )

    engine = EvolutionaryEngine(
        evaluator=evaluator,
        archive=archive,
        seed=seed,
        crossover_prob=float(cfg.get("crossover_prob", 0.40)),
        mutation_rate=float(cfg.get("mutation_rate", 0.35)),
        use_zero_cost_filter=not args.no_zero_cost,
        use_surrogate=not args.no_surrogate,
        pool_multiplier=args.pool_mult,
    )

    seed_genomes = [
        MorphoGenome(channels=64, fine_stem_channels=24, coarse_steps=2, fine_steps=2, keep_ratio=0.25, num_agents=64),
        MorphoGenome(channels=96, fine_stem_channels=32, coarse_steps=2, fine_steps=3, keep_ratio=0.20, num_agents=100),
    ]

    out_path = Path(args.output)
    engine.run(
        initial_population=args.init_pop if args.init_pop > 0 else int(cfg.get("initial_population", 6)),
        generations=args.generations if args.generations > 0 else int(cfg.get("generations", 5)),
        children_per_gen=args.children if args.children > 0 else int(cfg.get("children_per_gen", 3)),
        seed_genomes=seed_genomes,
        save_path=out_path,
        verbose=True,
    )

    best = archive.best()
    if best is not None:
        best_path = out_path.parent / "best_genome.json"
        best_path.write_text(best.genome.to_json(), encoding="utf-8")
        print(f"\nSaved archive to {out_path}")
        print(f"Saved best genome to {best_path}")


if __name__ == "__main__":
    main()
