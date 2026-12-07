"""Ultra-Clean Single-Focus Objective for Living Active Bayesian Vision (LagNet v6.5).

Zero conflicting auxiliary losses (no flow loss, no Kuramoto, no PonderNet):
  - Final + Anytime Belief Supervision (CE + optional Offline Top-K KD) across ticks t = 1..T
  - Tiny monotonic belief-sharpening margin (0.02 * ReLU(CE_t - sg(CE_{t-1}) + 0.01))
    encouraging each active zoom & memory consolidation step to improve posterior accuracy.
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


def sparse_kd_loss(
    student_logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_val: torch.Tensor,
    temp: float = 1.0,
) -> torch.Tensor:
    """Fast Top-K offline Knowledge Distillation KL divergence in FP32 -> scalar.

    Computes ``log_softmax`` over ALL classes before gathering Top-K so non-Top-K
    classes receive exact negative-suppression gradients.
    """
    t = max(temp, 1e-3)
    log_p_s_full = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_s = torch.gather(log_p_s_full, dim=1, index=teacher_idx.long())
    p_t = F.softmax(teacher_val.float() / t, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)


class LagNetLoss(nn.Module):
    """Single-focus posterior belief loss for Living Bayesian LagNet."""

    def __init__(
        self,
        mono_weight: float = 0.02,
        label_smoothing: float = 0.1,
        distill_alpha: float = 0.0,
        distill_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.mono_weight = mono_weight
        self.label_smoothing = label_smoothing
        self.distill_alpha = distill_alpha
        self.distill_temp = distill_temp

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
        _, t_steps, _ = logits_seq.shape
        device = logits_seq.device

        ce_mat = torch.stack(
            [self._per_sample_ce(logits_seq[:, t, :], targets) for t in range(t_steps)],
            dim=1,
        )  # [B, T]
        ramp = torch.linspace(0.30, 1.0, t_steps, device=device, dtype=torch.float32)
        ramp = ramp / ramp.sum()

        loss_final = ce_mat[:, -1].mean()
        loss_anytime = (ce_mat * ramp.unsqueeze(0)).sum(dim=1).mean()
        loss_cls = 0.70 * loss_final + 0.30 * loss_anytime

        if self.distill_alpha > 0.0 and teacher_idx is not None and teacher_val is not None:
            kd_ticks = torch.stack(
                [
                    sparse_kd_loss(logits_seq[:, t, :], teacher_idx, teacher_val, temp=self.distill_temp)
                    for t in range(t_steps)
                ]
            )
            loss_kd = 0.70 * kd_ticks[-1] + 0.30 * (kd_ticks * ramp).sum()
            loss_task = (1.0 - self.distill_alpha) * loss_cls + self.distill_alpha * loss_kd
        else:
            loss_kd = torch.zeros((), device=device, dtype=torch.float32)
            loss_task = loss_cls

        if t_steps >= 2 and self.mono_weight > 0.0:
            loss_mono = F.relu(ce_mat[:, 1:] - ce_mat[:, :-1].detach() + 0.01).mean()
            total = loss_task + self.mono_weight * loss_mono
        else:
            loss_mono = torch.zeros((), device=device, dtype=torch.float32)
            total = loss_task

        return total, {
            "loss_total": total.detach(),
            "loss_task": loss_task.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_kd": loss_kd.detach(),
            "loss_mono": loss_mono.detach(),
            "ce_t1": ce_mat[:, 0].mean().detach(),
            "ce_tlast": ce_mat[:, -1].mean().detach(),
            "surprise_last": outputs["surprise_seq"][:, -1].float().mean().detach(),
        }
