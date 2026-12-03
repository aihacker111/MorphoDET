#!/usr/bin/env python3
"""Bio-DNA v2 MAP-Elites + BOP-Elites Evolution on ImageNet-1K / ImageNet-100.

Evolves the shared ``MorphoCell v2 Bio-DNA`` (KernelWarehouse RNA splicing, Epigenetic LoRA,
Star-Morpho mixing, Hyper-Connections, Rep-Perception, Stride-32 Macro Stage + SHViT attention,
SoftMoR) directly on ImageNet classification to discover Pareto-optimal architectures for:
    - Micro (<= 0.5M full MorphoDet params)
    - Pico  (<= 1.0M full MorphoDet params)
    - Nano  (<= 2.0M full MorphoDet params)

Usage:
    python scripts/evolve_imagenet.py --imagenet-root /path/to/imagenet --tier all --subset-classes 100
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphodet.data.imagenet import ImageFolderDataset, SyntheticImageNetDataset
from morphodet.evolution.archive import ArchiveEntry, MAPElitesArchive
from morphodet.evolution.surrogate import BOPElitesSurrogate
from morphodet.evolution.world_model import (
    ArchitecturalWorldModel,
    EvolutionTrajectory,
    compute_asymptotic_score,
)
from morphodet.genome import TIER_SEARCH_BOUNDS, MorphoGenome
from morphodet.models.classifier import MorphoClassifier
from morphodet.models.detector import MorphoDet
from morphodet.utils.metrics import count_parameters, estimate_gflops, measure_latency_ms


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def render_progress_bar(current: int, total: int, width: int = 16) -> str:
    ratio = min(1.0, max(0.0, current / max(total, 1)))
    filled = int(round(ratio * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {current:03d}/{total:03d}"


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m:02d}m{s:02d}s"
    return f"{s:02d}s"


def compute_classifier_zero_cost(
    genome: MorphoGenome,
    num_classes: int,
    img_size: int,
    device: torch.device,
) -> Tuple[float, int, int]:
    """Fast parameter-budget & gradient-flow zero-cost proxy (~20ms)."""
    det = MorphoDet(genome=genome, num_classes=80)
    det_params, _ = count_parameters(det)
    clf = MorphoClassifier(genome=genome, num_classes=num_classes, neck_dim=512).to(device)
    bb_params = clf.backbone_parameter_count()

    # Expressivity + SynFlow-inspired gradient signal proxy on 1 random forward/backward
    x = torch.randn(2, 3, img_size, img_size, device=device)
    clf.zero_grad(set_to_none=True)
    logits = clf(x)
    loss = logits.pow(2).mean()
    loss.backward()

    grad_score = 0.0
    for name, p in clf.named_parameters():
        if name.startswith(MorphoClassifier.BACKBONE_PREFIXES) and p.grad is not None:
            grad_score += float((p.detach() * p.grad.detach()).abs().mean().item())
    return grad_score, det_params, bb_params


def evaluate_imagenet_genome(
    genome: MorphoGenome,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    img_size: int,
    train_steps: int,
    val_batches: int,
    lr: float,
    max_det_params: int,
    device: torch.device,
    use_amp: bool,
    eval_label: str = "",
) -> Dict[str, float | int]:
    """Fast proxy training + Top-1 validation of a Bio-DNA genome on ImageNet."""
    det = MorphoDet(genome=genome, num_classes=80)
    det_params, _ = count_parameters(det)
    gflops = estimate_gflops(det, img_size=640)

    model = MorphoClassifier(genome=genome, num_classes=num_classes, neck_dim=512).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(train_steps, 1), eta_min=lr * 0.05)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    is_tty = sys.stdout.isatty()
    gid = genome.genome_id()
    t_eval = time.perf_counter()
    running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    early_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    late_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    q_steps = max(1, train_steps // 4)
    early_cnt = 0
    late_cnt = 0
    log_every = 10 if train_steps >= 20 else 1

    train_iter = iter(train_loader)
    for step in range(1, train_steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            loss = F.cross_entropy(logits.float(), labels, label_smoothing=0.1)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        loss_det = loss.detach().float()
        running_loss_t = running_loss_t + loss_det
        if step <= q_steps:
            early_loss_t = early_loss_t + loss_det
            early_cnt += 1
        if step > train_steps - q_steps:
            late_loss_t = late_loss_t + loss_det
            late_cnt += 1
        if is_tty and (step == 1 or step % log_every == 0 or step == train_steps):
            dt = time.perf_counter() - t_eval
            rate = step / max(dt, 1e-6)
            eta = (train_steps - step) / max(rate, 1e-6)
            bar = render_progress_bar(step, train_steps, width=16)
            avg_l = float(running_loss_t.item()) / step
            lbl = f"{eval_label} " if eval_label else ""
            print(
                f"\r  {lbl}{gid} {bar} {rate:.1f}it/s eta={format_duration(eta)} loss={avg_l:.3f}\033[K",
                end="",
                flush=True,
            )

    if is_tty:
        lbl = f"{eval_label} " if eval_label else ""
        print(f"\r  {lbl}{gid} validating...\033[K", end="", flush=True)

    # Validate Top-1 Accuracy & val loss
    model.eval()
    correct = 0
    total = 0
    val_loss_sum = 0.0
    with torch.no_grad():
        for b_idx, batch in enumerate(val_loader):
            if b_idx >= val_batches:
                break
            images = batch[0].to(device, non_blocking=True)
            labels = batch[1].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                vloss = F.cross_entropy(logits.float(), labels)
            val_loss_sum += float(vloss.item()) * images.shape[0]
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.numel())

    top1 = correct / max(total, 1)
    val_loss = val_loss_sum / max(total, 1)
    loss_early = float(early_loss_t.item()) / max(early_cnt, 1)
    loss_late = float(late_loss_t.item()) / max(late_cnt, 1)
    latency_ms = measure_latency_ms(model, img_size=img_size, device=device, warmup=2, runs=6)

    # Long-horizon asymptotic score (prevents shallow 200-step sprint bias)
    fitness = compute_asymptotic_score(
        val_top1=top1,
        loss_early=loss_early,
        loss_late=loss_late,
        genome=genome,
        params=det_params,
        max_params=max_det_params,
    )

    return {
        "accuracy_score": top1,
        "val_loss": val_loss,
        "loss_early": loss_early,
        "loss_late": loss_late,
        "params": det_params,
        "gflops": gflops,
        "latency_ms": latency_ms,
        "fitness": fitness,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve MorphoCell v2 Bio-DNA on ImageNet.")
    parser.add_argument("--dataset", type=str, choices=["imagenet", "synthetic"], default="imagenet")
    parser.add_argument("--imagenet-root", type=str, default="", help="Path containing train/ and val/")
    parser.add_argument(
        "--tier",
        type=str,
        choices=["micro", "pico", "nano", "all"],
        default="all",
        help="Target MorphoDet param tier: micro (<=0.5M) | pico (<=1.0M) | nano (<=2.0M) | all",
    )
    parser.add_argument("--subset-classes", type=int, default=100, help="Number of ImageNet classes for fast evolution (0 = all 1000)")
    parser.add_argument("--max-per-class", type=int, default=300, help="Max train images per class during evolution (0 = all)")
    parser.add_argument("--img-size", type=int, default=224, help="Image resolution divisible by 32 (224 recommended)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--cache-ram", action="store_true", help="Cache compressed JPEGs in RAM (~1.5GB for 30k imgs) to eliminate HDD seek bottleneck")
    parser.add_argument("--init-pop", type=int, default=12)
    parser.add_argument("--generations", type=int, default=16)
    parser.add_argument("--children", type=int, default=6)
    parser.add_argument("--pool-mult", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--no-world-model", action="store_true", help="Disable Architectural World Model imagination rollouts (ablation)")
    parser.add_argument("--imagination-horizon", type=int, default=3, help="Multi-step mutation rollout horizon in World Model")
    parser.add_argument("--imagination-beams", type=int, default=6, help="Beam width for World Model imagination")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs/evolve_imagenet")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    use_amp = device.type == "cuda"

    if args.dataset == "synthetic":
        num_classes = 10
        train_ds = SyntheticImageNetDataset(num_samples=512, img_size=args.img_size, num_classes=num_classes, seed=42)
        val_ds = SyntheticImageNetDataset(num_samples=128, img_size=args.img_size, num_classes=num_classes, seed=999)
    else:
        if not args.imagenet_root:
            raise ValueError("--imagenet-root is required when --dataset imagenet")
        root = Path(args.imagenet_root)
        t_scan = time.perf_counter()
        print(f"Indexing ImageNet dataset at {root} (subset_classes={args.subset_classes}, max_per_class={args.max_per_class})...", flush=True)
        train_ds = ImageFolderDataset(
            root / "train",
            img_size=args.img_size,
            is_train=True,
            subset_classes=args.subset_classes,
            max_samples_per_class=args.max_per_class,
            cache_in_ram=args.cache_ram,
        )
        val_ds = ImageFolderDataset(
            root / "val",
            img_size=args.img_size,
            is_train=False,
            subset_classes=args.subset_classes,
            cache_in_ram=args.cache_ram,
        )
        num_classes = train_ds.num_classes
        print(
            f"Loaded {len(train_ds):,d} train + {len(val_ds):,d} val images ({num_classes} classes) "
            f"in {time.perf_counter() - t_scan:.1f}s (cache_ram={'ON' if args.cache_ram else 'OFF'})",
            flush=True,
        )

    nw = args.num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    loader_kw = {"persistent_workers": True, "prefetch_factor": 4} if nw > 0 else {}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=pin, **loader_kw)

    tier_budgets = {"micro": 500_000, "pico": 1_000_000, "nano": 2_000_000}
    max_det_params = tier_budgets.get(args.tier, 2_000_000)

    # Niche bins covering 0.2M -> 2.1M full MorphoDet params (in thousands) & latency (ms)
    param_bins = (350.0, 500.0, 750.0, 1000.0, 1400.0, 1800.0, 2100.0)
    latency_bins = (3.0, 6.0, 12.0, 25.0, 50.0)
    archive = MAPElitesArchive(param_bins=param_bins, latency_bins_ms=latency_bins)
    surrogate = BOPElitesSurrogate(ucb_beta=1.5)
    use_wm = not args.no_world_model
    world_model = ArchitecturalWorldModel(seed=args.seed) if use_wm else None
    obs_genomes: List[MorphoGenome] = []
    obs_fitnesses: List[float] = []

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / "archive.json"

    print(
        f"Evolving MorphoCell v2 Bio-DNA on {args.dataset} (classes={num_classes}, img={args.img_size}) "
        f"| tier={args.tier} (max_det_params={max_det_params:,d}) "
        f"| WorldModel={'ON(h=' + str(args.imagination_horizon) + ')' if use_wm else 'OFF'} | device={device}",
        flush=True,
    )

    # Seed initial population with calibrated presets + random tier genomes
    seed_genomes: List[MorphoGenome] = []
    tiers_to_seed = ["micro", "pico", "nano"] if args.tier == "all" else [args.tier]
    for t in tiers_to_seed:
        seed_genomes.append(MorphoGenome.preset(t))

    while len(seed_genomes) < args.init_pop:
        t_choice = rng.choice(tiers_to_seed)
        seed_genomes.append(MorphoGenome.random(rng, tier=t_choice, v2_dna=True))

    seen_ids: set[str] = set()
    t_start = time.perf_counter()
    is_tty = sys.stdout.isatty()
    prefix = "\r" if is_tty else ""
    eol = "\033[K" if is_tty else ""
    total_planned_evals = len(seed_genomes) + args.generations * args.children
    eval_done = 0

    # Generation 0: evaluate seed population
    print(f"\n[Gen 00/{args.generations:02d}] Evaluating {len(seed_genomes)} initial Bio-DNA organisms...", flush=True)
    for g in seed_genomes:
        gid = g.genome_id()
        if gid in seen_ids:
            continue
        seen_ids.add(gid)
        eval_lbl = f"[{eval_done + 1:03d}/{total_planned_evals:03d}]"
        res = evaluate_imagenet_genome(
            g, train_loader, val_loader, num_classes, args.img_size,
            args.train_steps, args.val_batches, args.lr, max_det_params, device, use_amp,
            eval_label=eval_lbl,
        )
        eval_done += 1
        rem_sec = ((time.perf_counter() - t_start) / max(eval_done, 1)) * max(0, total_planned_evals - eval_done)
        added = archive.try_add(
            genome=g,
            fitness=float(res["fitness"]),
            accuracy_score=float(res["accuracy_score"]),
            val_loss=float(res["val_loss"]),
            params=int(res["params"]),
            gflops=float(res["gflops"]),
            latency_ms=float(res["latency_ms"]),
            generation=0,
        )
        obs_genomes.append(g)
        obs_fitnesses.append(float(res["fitness"]))
        if world_model is not None:
            world_model.observe(
                EvolutionTrajectory(
                    genome=g,
                    parent_genome=None,
                    params=int(res["params"]),
                    gflops=float(res["gflops"]),
                    loss_early=float(res["loss_early"]),
                    loss_late=float(res["loss_late"]),
                    val_top1=float(res["accuracy_score"]),
                    asymptotic_score=float(res["fitness"]),
                )
            )
        mark = "★" if added else "·"
        print(
            f"{prefix}  {mark} [{eval_done:03d}/{total_planned_evals:03d} rem={format_duration(rem_sec)}] {gid} "
            f"| det_params={int(res['params']):>9,d} | GFLOPs={float(res['gflops']):.2f} "
            f"| Top1={float(res['accuracy_score'])*100:5.2f}% | Fit={float(res['fitness']):.4f} | {g.summary()}{eol}",
            flush=True,
        )
    archive.save(archive_path)

    # Generations 1..G: Architectural World Model Imagination Rollouts + BOP-Elites Surrogate
    for gen in range(1, args.generations + 1):
        surrogate.fit(obs_genomes, obs_fitnesses)
        if world_model is not None:
            world_model.fit(epochs=50)

        selected_with_parent: List[Tuple[MorphoGenome, Optional[MorphoGenome]]] = []
        pool_count = 0

        if world_model is not None and world_model.is_fitted and len(archive.grid) > 0:
            # Dream multi-step mutation trajectories starting from top Pareto elites
            elites = sorted(archive.grid.values(), key=lambda e: e.fitness, reverse=True)
            seeds = [(e.genome, e.params, e.gflops) for e in elites[: args.imagination_beams]]
            imagined = world_model.imagine_rollouts(
                seeds=seeds,
                seen_ids=seen_ids,
                rng=rng,
                horizon=args.imagination_horizon,
                beam_width=args.imagination_beams,
                branch_factor=max(4, args.pool_mult),
                tier=args.tier if args.tier != "all" else None,
            )
            pool_count = len(imagined)
            for cand_g, root_p, _ in imagined:
                if len(selected_with_parent) >= args.children:
                    break
                _, det_p, _ = compute_classifier_zero_cost(cand_g, num_classes, args.img_size, device)
                if det_p > int(max_det_params * 1.15):
                    continue
                selected_with_parent.append((cand_g, root_p))

        # Top up with standard BOP-Elites mutation/crossover if needed (or when --no-world-model)
        if len(selected_with_parent) < args.children:
            pool_size = max(args.children, args.children * args.pool_mult)
            candidates: List[Tuple[MorphoGenome, Optional[MorphoGenome]]] = []
            attempts = 0
            local_seen = set(seen_ids) | {g.genome_id() for g, _ in selected_with_parent}
            while len(candidates) < pool_size and attempts < pool_size * 8:
                attempts += 1
                t_choice = rng.choice(tiers_to_seed) if args.tier == "all" else args.tier
                parent_ref: Optional[MorphoGenome] = None
                if rng.random() < 0.70 and len(archive.grid) > 0:
                    parent_ref = archive.sample_parent(rng)
                    child = parent_ref.mutate(mutation_rate=0.30, rng=rng, tier=t_choice if args.tier != "all" else None)
                elif len(archive.grid) >= 2:
                    pa = archive.sample_parent(rng)
                    pb = archive.sample_parent(rng)
                    parent_ref = pa
                    child = MorphoGenome.crossover(pa, pb, rng=rng).mutate(mutation_rate=0.20, rng=rng)
                else:
                    child = MorphoGenome.random(rng, tier=t_choice, v2_dna=True)
                if child.genome_id() not in local_seen:
                    local_seen.add(child.genome_id())
                    candidates.append((child, parent_ref))

            pool_count += len(candidates)
            scored: List[Tuple[float, MorphoGenome, Optional[MorphoGenome]]] = []
            for c, p_ref in candidates:
                _, det_p, _ = compute_classifier_zero_cost(c, num_classes, args.img_size, device)
                if det_p > int(max_det_params * 1.15):
                    continue
                _, _, ucb = surrogate.predict(c)
                scored.append((ucb, c, p_ref))
            scored.sort(key=lambda item: item[0], reverse=True)
            need = args.children - len(selected_with_parent)
            selected_with_parent.extend([(c, p_ref) for _, c, p_ref in scored[:need]])

        gen_bar = render_progress_bar(gen, args.generations, width=16)
        mode_tag = "WorldModel-Dream" if (world_model is not None and world_model.is_fitted) else "BOP-Elites"
        print(
            f"\n[Gen {gen:02d}/{args.generations:02d}] {gen_bar} Evaluating top {len(selected_with_parent)}/{pool_count} {mode_tag} offspring...",
            flush=True,
        )
        for child, parent_ref in selected_with_parent:
            gid = child.genome_id()
            if gid in seen_ids:
                continue
            seen_ids.add(gid)
            eval_lbl = f"[{eval_done + 1:03d}/{total_planned_evals:03d}]"
            res = evaluate_imagenet_genome(
                child, train_loader, val_loader, num_classes, args.img_size,
                args.train_steps, args.val_batches, args.lr, max_det_params, device, use_amp,
                eval_label=eval_lbl,
            )
            eval_done += 1
            rem_sec = ((time.perf_counter() - t_start) / max(eval_done, 1)) * max(0, total_planned_evals - eval_done)
            added = archive.try_add(
                genome=child,
                fitness=float(res["fitness"]),
                accuracy_score=float(res["accuracy_score"]),
                val_loss=float(res["val_loss"]),
                params=int(res["params"]),
                gflops=float(res["gflops"]),
                latency_ms=float(res["latency_ms"]),
                generation=gen,
            )
            obs_genomes.append(child)
            obs_fitnesses.append(float(res["fitness"]))
            if world_model is not None:
                world_model.observe(
                    EvolutionTrajectory(
                        genome=child,
                        parent_genome=parent_ref,
                        params=int(res["params"]),
                        gflops=float(res["gflops"]),
                        loss_early=float(res["loss_early"]),
                        loss_late=float(res["loss_late"]),
                        val_top1=float(res["accuracy_score"]),
                        asymptotic_score=float(res["fitness"]),
                    )
                )
            mark = "★" if added else "·"
            print(
                f"{prefix}  {mark} [{eval_done:03d}/{total_planned_evals:03d} rem={format_duration(rem_sec)}] {gid} "
                f"| det_params={int(res['params']):>9,d} | GFLOPs={float(res['gflops']):.2f} "
                f"| Top1={float(res['accuracy_score'])*100:5.2f}% | Fit={float(res['fitness']):.4f} | {child.summary()}{eol}",
                flush=True,
            )
        archive.save(archive_path)

    # Export best overall + per-tier best genomes (Micro <= 0.5M, Pico <= 1.0M, Nano <= 2.0M)
    print("\n" + archive.summary_table(), flush=True)
    best = archive.best()
    if best is not None:
        (out_dir / "best_genome.json").write_text(best.genome.to_json(), encoding="utf-8")

    all_entries = list(archive.grid.values())
    tier_ranges = {
        "micro": (0, 500_000),
        "pico": (500_000, 1_000_000),
        "nano": (1_000_000, 2_000_000),
    }
    for t_name, (lo, hi) in tier_ranges.items():
        in_tier = [e for e in all_entries if lo < e.params <= hi]
        if not in_tier:
            in_tier = [e for e in all_entries if e.params <= hi]
        if in_tier:
            t_best = max(in_tier, key=lambda e: e.accuracy_score)
            p_out = out_dir / f"best_{t_name}.json"
            p_out.write_text(t_best.genome.to_json(), encoding="utf-8")
            print(
                f"Saved best {t_name.upper():5s} ({lo/1e6:.1f}M-{hi/1e6:.1f}M): {p_out} "
                f"| det_params={t_best.params:,d} | proxy Top1={t_best.accuracy_score*100:.2f}% | {t_best.genome.summary()}",
                flush=True,
            )

    print(f"Evolution complete in {(time.perf_counter() - t_start)/60.0:.1f} min. Archive: {archive_path}", flush=True)


if __name__ == "__main__":
    main()
