"""Clean 2-Term Training Objective for LagNet (Lagrangian Vision).

  1. Task Supervision (L_task):
     Anytime + Final Cross-Entropy (and Offline Top-K KD when teacher logits are provided)
     across ticks t = 0..T, plus a gentle monotonic refinement margin encouraging each
     advection + Mitosis tick to sharpen predictions.
  2. Lagrangian Flow Consistency & Equilibrium Damping (lambda_flow * L_flow):
     Scale-invariant cosine prediction error of I(x_i + dx_i) from (h_i, dx_i), giving
     particles a genuine internal geometric world model + gentle final-tick settling
     encouraging natural mechanical equilibrium (v_bar -> 0).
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
    temp: float = 1.5,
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
    """Unified 2-term loss for training LagNet on ImageNet-1K."""

    def __init__(
        self,
        flow_weight: float = 0.04,
        eq_weight: float = 0.015,
        mono_weight: float = 0.02,
        t0_aux_weight: float = 0.05,
        label_smoothing: float = 0.1,
        distill_alpha: float = 0.0,
        distill_temp: float = 1.5,
    ) -> None:
        super().__init__()
        self.flow_weight = flow_weight
        self.eq_weight = eq_weight
        self.mono_weight = mono_weight
        self.t0_aux_weight = t0_aux_weight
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
        flow_weight_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits_seq = outputs["logits_seq"]  # [B, T, K]
        _, t_steps, _ = logits_seq.shape
        device = logits_seq.device

        # --- Term 1: Anytime + Final Task Supervision (CE + optional Offline Top-K KD) ---
        ce_mat = torch.stack(
            [self._per_sample_ce(logits_seq[:, t, :], targets) for t in range(t_steps)],
            dim=1,
        )  # [B, T]
        ramp = torch.linspace(0.35, 1.0, t_steps, device=device, dtype=torch.float32)
        ramp = ramp / ramp.sum()

        loss_final = ce_mat[:, -1].mean()
        loss_anytime = (ce_mat * ramp.unsqueeze(0)).sum(dim=1).mean()
        loss_cls = 0.70 * loss_final + 0.30 * loss_anytime

        if "logits_t0" in outputs and self.t0_aux_weight > 0.0:
            loss_t0 = self._per_sample_ce(outputs["logits_t0"], targets).mean()
            loss_cls = loss_cls + self.t0_aux_weight * loss_t0
        else:
            loss_t0 = torch.zeros((), device=device, dtype=torch.float32)

        if self.distill_alpha > 0.0 and teacher_idx is not None and teacher_val is not None:
            kd_ticks = torch.stack(
                [
                    sparse_kd_loss(logits_seq[:, t, :], teacher_idx, teacher_val, temp=self.distill_temp)
                    for t in range(t_steps)
                ]
            )  # [T]
            loss_kd = 0.70 * kd_ticks[-1] + 0.30 * (kd_ticks * ramp).sum()
            if "logits_t0" in outputs and self.t0_aux_weight > 0.0:
                loss_kd = loss_kd + self.t0_aux_weight * sparse_kd_loss(
                    outputs["logits_t0"], teacher_idx, teacher_val, temp=self.distill_temp
                )
            loss_task = (1.0 - self.distill_alpha) * loss_cls + self.distill_alpha * loss_kd
        else:
            loss_kd = torch.zeros((), device=device, dtype=torch.float32)
            loss_task = loss_cls

        # Gentle monotonic refinement margin across Lagrangian ticks
        if t_steps >= 2 and self.mono_weight > 0.0:
            loss_mono = F.relu(ce_mat[:, 1:] - ce_mat[:, :-1].detach() + 0.01).mean()
            loss_task = loss_task + self.mono_weight * loss_mono
        else:
            loss_mono = torch.zeros((), device=device, dtype=torch.float32)

        # --- Term 2: Lagrangian Flow Consistency & Mechanical Equilibrium Settling ---
        loss_flow = outputs["flow_err_seq"].float().mean()
        final_speed = outputs["mean_speed_seq"][:, -1].float()
        loss_eq = final_speed.pow(2).mean()

        w_flow = self.flow_weight if flow_weight_override is None else flow_weight_override
        total = loss_task + w_flow * loss_flow + self.eq_weight * loss_eq

        return total, {
            "loss_total": total.detach(),
            "loss_task": loss_task.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_t0": loss_t0.detach(),
            "loss_kd": loss_kd.detach(),
            "loss_flow": loss_flow.detach(),
            "loss_eq": loss_eq.detach(),
            "loss_mono": loss_mono.detach(),
            "ce_t1": ce_mat[:, 0].mean().detach(),
            "ce_tlast": ce_mat[:, -1].mean().detach(),
            "mean_speed_last": final_speed.mean().detach(),
        }
