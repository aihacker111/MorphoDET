"""Two-Stage Biological Learning Objectives for LagNet v7.0:

  Stage 1 — ``SelfSupervisedSaccadeLoss`` (Developmental Self-Learning, ZERO Labels):
    * L_pred   : Masked Active Saccade-JEPA cosine prediction error predicting masked
                 EMA target retina features from temporal synchronization S^(T).
    * L_sync   : Global synchronization consistency between masked student S^(T) and
                 full-view EMA target S_EMA^(T).
    * L_VICReg : Anti-collapse homeostasis (std >= 1 variance floor + off-diagonal
                 covariance decorrelation across sync dimensions).
    * L_ts     : Trans-saccadic Superior Colliculus expectation sharpness.

  Stage 2 — ``LagNetLoss`` (Certainty-Driven Self-Paced Maturation, CE + Optional Top-K KD):
    * Per sample b, computes task loss L(b, t) = (1-alpha)*CE(b, t) + alpha*KD(b, t)
      across all biological ticks t = 1..T, and picks:
        - t_1(b) = argmin_t L(b, t)             (tick of lowest error — fast mastery)
        - t_2(b) = argmax_t Certainty(b, t)     (tick of peak certainty — exact calibration)
        - t_T    = T - 1                        (final convergence stability)
    * L_total = 0.45*L(t_1) + 0.35*L(t_2) + 0.20*L(T) + w_ts * E[ts_cos_err]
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
    """Stage-2 Exact Certainty-Driven Self-Paced Loss (CE + Optional Offline Top-K KD)."""

    def __init__(
        self,
        ts_weight: float = 0.02,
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

        # Certainty-Driven Self-Paced selection per sample b:
        #   t1 = tick of lowest loss (encourages fast easy-sample mastery)
        #   t2 = tick of peak biological certainty (calibrates certainty to true accuracy!)
        batch_idx = torch.arange(b, device=device)
        t_best = torch.argmin(task_mat.detach(), dim=1)  # [B]
        t_cert = torch.argmax(certainty_seq.detach(), dim=1)  # [B]

        def _combine(mat: torch.Tensor) -> torch.Tensor:
            l_best = mat[batch_idx, t_best].mean()
            l_cert = mat[batch_idx, t_cert].mean()
            l_last = mat[:, -1].mean()
            return 0.45 * l_best + 0.35 * l_cert + 0.20 * l_last

        loss_task = _combine(task_mat)
        loss_cls = _combine(ce_mat)
        loss_kd = _combine(kd_mat) if use_kd else torch.zeros((), device=device, dtype=torch.float32)

        # Superior Colliculus trans-saccadic expectation sharpness (keeps surprise calibrated!)
        ts_seq = outputs.get("ts_cos_err_seq")
        if ts_seq is not None and self.ts_weight > 0.0:
            loss_ts = ts_seq.float().mean()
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


def _vicreg_homeostasis(z: torch.Tensor, target_std: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact VICReg anti-collapse homeostasis: variance floor + off-diagonal covariance penalty."""
    zf = z.float()
    b, d = zf.shape
    if b < 2:
        zero = torch.zeros((), device=z.device, dtype=torch.float32)
        return zero, zero, zero

    zc = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(float(target_std) - std).mean()

    cov = torch.matmul(zc.t(), zc) / float(b - 1)
    # Off-diagonal Frobenius energy normalized by D
    diag = torch.diagonal(cov)
    off_diag_sq = cov.pow(2).sum() - diag.pow(2).sum()
    loss_cov = off_diag_sq / float(max(1, d))
    return loss_var + 0.04 * loss_cov, std.mean(), loss_cov


class SelfSupervisedSaccadeLoss(nn.Module):
    """Stage-1 Developmental Self-Learning Objective (ZERO Labels):
      L_SSL = L_pred (Active Saccade-JEPA) + 0.5*L_sync + 0.05*L_VICReg + 0.05*L_ts
    """

    def __init__(
        self,
        sync_weight: float = 0.50,
        reg_weight: float = 0.05,
        ts_weight: float = 0.05,
        target_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.sync_weight = float(sync_weight)
        self.reg_weight = float(reg_weight)
        self.ts_weight = float(ts_weight)
        self.target_std = float(target_std)

    def forward(self, ssl_out: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred = ssl_out["pred_masked"].float()  # [B, M, D]
        target = ssl_out["target_masked"].detach().float()  # [B, M, D]
        sync_s = ssl_out["sync_student"].float()  # [B, S]
        sync_t = ssl_out["sync_target"].detach().float()  # [B, S]

        # 1. Masked Active Saccade-JEPA prediction loss (normalized cosine error)
        loss_pred = (1.0 - F.cosine_similarity(pred, target, dim=-1, eps=1e-6)).mean()

        # 2. Global temporal synchronization consistency (masked student vs full-view EMA)
        loss_sync = (1.0 - F.cosine_similarity(sync_s, sync_t, dim=-1, eps=1e-6)).mean()

        # 3. VICReg anti-collapse homeostasis on S^(T) and percept
        reg_sync, sync_std, _ = _vicreg_homeostasis(sync_s, target_std=self.target_std)
        reg_percept, _, _ = _vicreg_homeostasis(ssl_out["percept_student"], target_std=self.target_std)
        loss_reg = 0.5 * (reg_sync + reg_percept)

        # 4. Superior Colliculus trans-saccadic prediction error
        ts_seq = ssl_out.get("ts_cos_err_seq")
        loss_ts = ts_seq.float().mean() if ts_seq is not None else torch.zeros((), device=pred.device)

        total = (
            loss_pred
            + self.sync_weight * loss_sync
            + self.reg_weight * loss_reg
            + self.ts_weight * loss_ts
        )
        return total, {
            "loss_total": total.detach(),
            "loss_pred": loss_pred.detach(),
            "loss_sync": loss_sync.detach(),
            "loss_reg": loss_reg.detach(),
            "loss_ts": loss_ts.detach(),
            "sync_std": sync_std.detach(),
            "surprise_last": ssl_out["surprise_seq"][:, -1].float().mean().detach(),
        }
