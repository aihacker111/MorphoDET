"""Fast Life Inner-Loop Proxy Evaluator (Baldwin Effect + Teacher Distillation).

Each candidate ``MorphoGenome`` undergoes a short "lifetime":
1. Builds the ``MorphoDet`` organism from its DNA.
2. Trains briefly with AdamW + SetCriterion (+ optional Frozen Teacher Distillation).
3. Measures real validation quality, exact parameter count, GFLOPs, and device latency.
4. Returns a multi-objective fitness score balancing detection accuracy against
   metabolic cost (params & latency).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader

from morphodet.genome import MorphoGenome
from morphodet.losses.criterion import MorphoDetCriterion
from morphodet.losses.distillation import BaseFrozenTeacher, FrozenTeacherDistiller
from morphodet.models.detector import MorphoDet
from morphodet.utils.metrics import (
    compute_simple_map50,
    count_parameters,
    estimate_gflops,
    measure_latency_ms,
)


@dataclass
class EvaluationResult:
    """Measured phenotype performance of a single genome after Fast Life evaluation."""

    genome: MorphoGenome
    fitness: float
    accuracy_score: float
    val_loss: float
    params: int
    gflops: float
    latency_ms: float


class FastLifeEvaluator:
    """Evaluates candidate genomes via fast proxy training + hardware benchmarking."""

    def __init__(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_classes: int,
        img_size: int = 320,
        device: torch.device | str = "cpu",
        train_steps: int = 12,
        eval_batches: int = 4,
        lr: float = 2e-3,
        benchmark_runs: int = 8,
        warmup_runs: int = 2,
        teacher: Optional[BaseFrozenTeacher] = None,
        accuracy_weight: float = 1.0,
        param_penalty: float = 0.15,
        latency_penalty: float = 0.10,
        target_params: float = 300_000.0,
        target_latency_ms: float = 15.0,
    ) -> None:
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.img_size = img_size
        self.device = torch.device(device)
        self.train_steps = train_steps
        self.eval_batches = eval_batches
        self.lr = lr
        self.benchmark_runs = benchmark_runs
        self.warmup_runs = warmup_runs
        self.teacher = teacher.to(self.device) if teacher is not None else None
        self.accuracy_weight = accuracy_weight
        self.param_penalty = param_penalty
        self.latency_penalty = latency_penalty
        self.target_params = target_params
        self.target_latency_ms = target_latency_ms

    def evaluate(self, genome: MorphoGenome) -> EvaluationResult:
        """Instantiate, train briefly, and profile a candidate genome."""
        model = MorphoDet(genome=genome, num_classes=self.num_classes).to(self.device)
        criterion = MorphoDetCriterion(num_classes=self.num_classes)

        distiller: Optional[FrozenTeacherDistiller] = None
        params_to_opt = list(model.parameters())
        if self.teacher is not None:
            distiller = FrozenTeacherDistiller(
                teacher=self.teacher,
                student_channels=genome.channels,
                weight_feature=0.5,
                weight_vitality=0.25,
            ).to(self.device)
            params_to_opt += [p for p in distiller.parameters() if p.requires_grad]

        optimizer = torch.optim.AdamW(params_to_opt, lr=self.lr, weight_decay=1e-4)

        # 1. Fast Life Inner-Loop Training
        model.train()
        data_iter = iter(self.train_loader)
        for _ in range(self.train_steps):
            try:
                images, targets = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                images, targets = next(data_iter)

            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images, return_trajectory=(distiller is not None), targets=targets)
            losses = criterion(outputs, targets)
            loss = losses["loss_total"]
            if distiller is not None:
                d_losses = distiller(images, outputs)
                loss = loss + d_losses["loss_distill"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_to_opt, max_norm=1.0)
            optimizer.step()

        # 2. Proxy Validation (val loss + simple mAP@50)
        model.eval()
        val_losses = []
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for b_idx, (images, targets) in enumerate(self.val_loader):
                if b_idx >= self.eval_batches:
                    break
                images = images.to(self.device)
                targets_dev = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                outputs = model(images, return_trajectory=False)
                losses = criterion(outputs, targets_dev)
                val_losses.append(float(losses["loss_total"].item()))

                preds = model.predict(images, score_threshold=0.0, top_k=100)
                all_preds.extend(preds)
                all_targets.extend(targets_dev)

        mean_val_loss = sum(val_losses) / max(len(val_losses), 1)
        map50 = compute_simple_map50(all_preds, all_targets)
        # Smooth proxy score combining mAP@50 with loss-derived progress (prevents flat 0 fitness early)
        loss_quality = 1.0 / (1.0 + max(mean_val_loss, 0.0) * 0.25)
        accuracy_score = 0.65 * map50 + 0.35 * loss_quality

        # 3. Exact Edge Profiling (Params, GFLOPs, Real Latency)
        total_params, _ = count_parameters(model)
        gflops = estimate_gflops(model, img_size=self.img_size, device=self.device)
        latency_ms = measure_latency_ms(
            model,
            img_size=self.img_size,
            device=self.device,
            warmup=self.warmup_runs,
            runs=self.benchmark_runs,
        )

        # 4. Multi-objective metabolic fitness
        param_ratio = total_params / self.target_params
        latency_ratio = latency_ms / self.target_latency_ms
        fitness = (
            self.accuracy_weight * accuracy_score
            - self.param_penalty * max(0.0, param_ratio - 1.0)
            - self.latency_penalty * max(0.0, latency_ratio - 1.0)
        )

        return EvaluationResult(
            genome=genome,
            fitness=fitness,
            accuracy_score=accuracy_score,
            val_loss=mean_val_loss,
            params=total_params,
            gflops=gflops,
            latency_ms=latency_ms,
        )
