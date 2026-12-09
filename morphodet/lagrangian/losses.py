"""Calibrated Certainty-Driven Self-Paced Objective for LagNet v9.0 (CE + Optional Top-K KD).

Key v7.1 upgrades over v7.0:
  1. Calibrated for short biological horizons (T = 4):
       L_task = 0.50*L(T) + 0.20*L(t_best) + 0.20*L(t_cert) + 0.10*L_anytime
     - Guarantees strong direct supervision on the final inference tick T (>= 50% weight,
       up to 90% when t_best = t_cert = T!), eliminating early-epoch convergence drag!
     - Preserves exact Certainty-Driven Self-Paced calibration (t_best + t_cert) AND
       guarantees every intermediate tick t = 1..T receives non-zero gradient via L_anytime.
  2. Computes Superior Colliculus trans-saccadic expectation loss ``L_ts`` STRICTLY on
     true saccades (ticks ``t >= 1``), never penalizing tick 0 when S^(0) = 0!
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_cross_entropy(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    """Numerically stable FP32 cross-entropy for soft/MixUp targets [B, K] -> [B]."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs.float() * log_p).sum(dim=-1)


def sparse_kd_loss_per_sample(
    student_logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_val: torch.Tensor,
    temp: float = 1.0,
) -> torch.Tensor:
    """Exact per-sample Top-K offline Knowledge Distillation KL divergence in FP32 -> [B].

    Computes ``log_softmax`` over ALL classes before gathering Top-K so non-Top-K
    classes receive exact negative-suppression gradients.
    """
    t = max(float(temp), 1e-3)
    log_p_s_full = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_s = torch.gather(log_p_s_full, dim=1, index=teacher_idx.long())
    p_t = F.softmax(teacher_val.float() / t, dim=-1)
    log_p_t = torch.log(p_t.clamp(min=1e-8))
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1) * (t * t)
    return kl.clamp(min=0.0)


def sparse_kd_loss(
    student_logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_val: torch.Tensor,
    temp: float = 1.0,
) -> torch.Tensor:
    """Batch-mean Top-K offline Knowledge Distillation KL divergence in FP32 -> scalar."""
    return sparse_kd_loss_per_sample(student_logits, teacher_idx, teacher_val, temp=temp).mean()


class LagNetLoss(nn.Module):
    """Calibrated Certainty-Driven Self-Paced Loss (CE + Optional Offline Top-K KD)."""

    def __init__(
        self,
        ts_weight: float = 0.10,
        label_smoothing: float = 0.1,
        distill_alpha: float = 0.0,
        distill_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.ts_weight = float(ts_weight)
        self.label_smoothing = float(label_smoothing)
        self.distill_alpha = float(distill_alpha)
        self.distill_temp = float(distill_temp)

    def _per_sample_ce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 2:
            return soft_cross_entropy(logits, targets)
        return F.cross_entropy(
            logits.float(),
            targets.long(),
            label_smoothing=self.label_smoothing,
            reduction="none",
        )

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        teacher_idx: Optional[torch.Tensor] = None,
        teacher_val: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits_seq = outputs["logits_seq"]  # [B, T, K]
        certainty_seq = outputs["certainty_seq"].float()  # [B, T]
        b, t_steps, _ = logits_seq.shape
        device = logits_seq.device

        ce_mat = torch.stack(
            [self._per_sample_ce(logits_seq[:, t, :], targets) for t in range(t_steps)],
            dim=1,
        )  # [B, T]

        use_kd = self.distill_alpha > 0.0 and teacher_idx is not None and teacher_val is not None
        if use_kd:
            kd_mat = torch.stack(
                [
                    sparse_kd_loss_per_sample(
                        logits_seq[:, t, :],
                        teacher_idx,
                        teacher_val,
                        temp=self.distill_temp,
                    )
                    for t in range(t_steps)
                ],
                dim=1,
            )  # [B, T]
            task_mat = (1.0 - self.distill_alpha) * ce_mat + self.distill_alpha * kd_mat
        else:
            kd_mat = torch.zeros_like(ce_mat)
            task_mat = ce_mat

        # Calibrated Certainty-Driven Self-Paced selection per sample b:
        #   t1 = tick of lowest loss (encourages fast easy-sample mastery)
        #   t2 = tick of peak biological certainty (calibrates certainty to true accuracy!)
        #   T  = final tick (strong 0.50 backbone anchor for top-1 convergence!)
        #   anytime = ramped weighted mean across ALL ticks so no tick is ever starved
        batch_idx = torch.arange(b, device=device)
        t_best = torch.argmin(task_mat.detach(), dim=1)  # [B]
        t_cert = torch.argmax(certainty_seq.detach(), dim=1)  # [B]
        ramp = torch.linspace(0.30, 1.0, t_steps, device=device, dtype=torch.float32)
        ramp = ramp / ramp.sum()

        def _combine(mat: torch.Tensor) -> torch.Tensor:
            l_last = mat[:, -1].mean()
            l_best = mat[batch_idx, t_best].mean()
            l_cert = mat[batch_idx, t_cert].mean()
            l_any = (mat * ramp.unsqueeze(0)).sum(dim=1).mean()
            return 0.50 * l_last + 0.20 * l_best + 0.20 * l_cert + 0.10 * l_any

        loss_task = _combine(task_mat)
        loss_cls = _combine(ce_mat)
        loss_kd = _combine(kd_mat) if use_kd else torch.zeros((), device=device, dtype=torch.float32)

        # Superior Colliculus trans-saccadic expectation sharpness ONLY on true saccades (t >= 1)!
        ts_seq = outputs.get("ts_cos_err_seq")
        if ts_seq is not None and self.ts_weight > 0.0:
            loss_ts = ts_seq[:, 1:].float().mean() if ts_seq.shape[1] >= 2 else ts_seq.float().mean()
            total = loss_task + self.ts_weight * loss_ts
        else:
            loss_ts = torch.zeros((), device=device, dtype=torch.float32)
            total = loss_task

        return total, {
            "loss_total": total.detach(),
            "loss_task": loss_task.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_kd": loss_kd.detach(),
            "loss_ts": loss_ts.detach(),
            "ce_t1": ce_mat[:, 0].mean().detach(),
            "ce_tlast": ce_mat[:, -1].mean().detach(),
            "certainty_last": certainty_seq[:, -1].mean().detach(),
            "surprise_last": outputs["surprise_seq"][:, -1].float().mean().detach(),
        }
