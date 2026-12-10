"""Calibrated Certainty-Driven Self-Paced Objective with RepNeXt Dual-Head Hard/Soft Distillation (LagNet v10.2).

Key mathematical properties:
  1. Final-Focused Certainty-Driven Self-Paced Loss across biological ticks:
       L_task = 0.55*L(T) + 0.18*L(t_best) + 0.18*L(t_cert) + 0.09*L_anytime
  2. RepNeXt / DeiT Dual-Head Distillation (``head`` + ``head_dist`` -> fuses into 1 Linear at deploy):
       - ``head`` learns supervised MixUp/CutMix SoftTargetCE (or LabelSmoothingCE).
       - ``head_dist`` learns teacher supervision via EITHER:
           * Online teacher (e.g. ``regnety_160``): exact RepNeXt ``hard`` CE(argmax) or ``soft`` KL.
           * Fast Offline Top-K Shards (0% GPU teacher compute, 100% MixUp/CutMix compatible!):
             - ``hard``: ``lam * CE(head_dist, idx_a[:, 0]) + (1 - lam) * CE(head_dist, idx_b[:, 0])``
             - ``soft``: exact linear-blended Truncation-Free Sparse DKD (Top-K KL + Non-Target NCKD)
       - Combined: ``(1 - alpha) * L_base(head) + alpha * L_dist(head_dist)`` (RepNeXt default ``alpha=0.5``).
  3. Trans-Saccadic Delta-Hebbian expectation loss ``L_ts`` strictly on true saccades (t >= 1).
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


def sparse_nckd_loss_per_sample(
    student_logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_val: torch.Tensor,
    temp: float = 2.0,
) -> torch.Tensor:
    """Truncation-Free Non-Target Dark Knowledge KL strictly inside Top-2..K [B].

    Because both teacher and student softmax are restricted strictly to the exact same
    non-target sibling subset ``teacher_idx[:, 1:]``:
      1. Truncated bottom classes (e.g., 900 tail classes) induce ZERO distortion even at T=2.0.
      2. Zero probability mass or gradient is stolen from the Top-1 target class ``idx[:, 0]``!
    """
    if teacher_idx.shape[1] < 3:
        return torch.zeros(student_logits.shape[0], device=student_logits.device, dtype=torch.float32)
    t = max(float(temp), 1e-3)
    nc_idx = teacher_idx[:, 1:].long()
    s_nc = torch.gather(student_logits.float(), dim=1, index=nc_idx) / t
    t_nc = teacher_val[:, 1:].float() / t
    p_t_nc = F.softmax(t_nc, dim=-1)
    log_p_t_nc = torch.log(p_t_nc.clamp(min=1e-8))
    log_p_s_nc = F.log_softmax(s_nc, dim=-1)
    kl = (p_t_nc * (log_p_t_nc - log_p_s_nc)).sum(dim=-1) * (t * t)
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
    """Calibrated Certainty-Driven Self-Paced Loss with RepNeXt Dual-Head Hard/Soft Distillation."""

    def __init__(
        self,
        ts_weight: float = 0.05,
        label_smoothing: float = 0.1,
        distill_alpha: float = 0.0,
        distill_temp: float = 1.0,
        distillation_type: str = "soft",
        nckd_weight: float = 0.15,
        nckd_temp: float = 2.0,
    ) -> None:
        super().__init__()
        dtype_clean = str(distillation_type).lower().strip()
        if dtype_clean not in ("none", "hard", "soft"):
            raise ValueError(f"distillation_type must be one of ('none', 'hard', 'soft'), got {distillation_type!r}")
        self.ts_weight = float(ts_weight)
        self.label_smoothing = float(label_smoothing)
        self.distill_alpha = float(distill_alpha)
        self.distill_temp = float(distill_temp)
        self.distillation_type = dtype_clean
        self.nckd_weight = float(nckd_weight)
        self.nckd_temp = float(nckd_temp)

    def _per_sample_ce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 2:
            return soft_cross_entropy(logits, targets)
        return F.cross_entropy(
            logits.float(),
            targets.long(),
            label_smoothing=self.label_smoothing,
            reduction="none",
        )

    def _sparse_dkd_mat(
        self,
        log_p_s_full: torch.Tensor,
        kd_logits_seq_f: torch.Tensor,
        t_idx_l: torch.Tensor,
        t_val_f: torch.Tensor,
        t_kd: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute [B, T] Sparse Top-K KL and optional Truncation-Free NCKD."""
        t_steps = log_p_s_full.shape[1]
        p_t = F.softmax(t_val_f / t_kd, dim=-1)
        log_p_t = torch.log(p_t.clamp(min=1e-8))
        idx_exp = t_idx_l.unsqueeze(1).expand(-1, t_steps, -1)  # [B, T, K_t]
        log_p_s = torch.gather(log_p_s_full, dim=-1, index=idx_exp)
        kd_mat = ((p_t.unsqueeze(1) * (log_p_t.unsqueeze(1) - log_p_s)).sum(dim=-1) * (t_kd * t_kd)).clamp(min=0.0)

        if self.nckd_weight > 0.0 and t_idx_l.shape[1] >= 3:
            t_nc = max(float(self.nckd_temp), 1e-3)
            p_t_nc = F.softmax(t_val_f[:, 1:] / t_nc, dim=-1)
            log_p_t_nc = torch.log(p_t_nc.clamp(min=1e-8))
            s_nc = torch.gather(kd_logits_seq_f, dim=-1, index=idx_exp[:, :, 1:]) / t_nc
            log_p_s_nc = F.log_softmax(s_nc, dim=-1)
            nckd_mat = (
                (p_t_nc.unsqueeze(1) * (log_p_t_nc.unsqueeze(1) - log_p_s_nc)).sum(dim=-1) * (t_nc * t_nc)
            ).clamp(min=0.0)
            kd_eff = kd_mat + self.nckd_weight * nckd_mat
        else:
            kd_eff = kd_mat
        return kd_mat, kd_eff

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        teacher_idx: Optional[torch.Tensor] = None,
        teacher_val: Optional[torch.Tensor] = None,
        teacher_logits: Optional[torch.Tensor] = None,
        mix_lam: Optional[float | torch.Tensor] = None,
        mix_perm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits_seq = outputs["logits_seq"]  # [B, T, K] (from head)
        logits_dist_seq = outputs.get("logits_dist_seq")  # Optional [B, T, K] (from head_dist)
        certainty_seq = outputs["certainty_seq"].float()  # [B, T]
        b, t_steps, k_cls = logits_seq.shape
        device = logits_seq.device

        # Vectorized batched CE over all T ticks in ONE fused GPU pass (3x fewer kernel launches!)
        logits_bt = logits_seq.reshape(b * t_steps, k_cls).float()
        if targets.ndim == 2:
            tgt_bt = targets.unsqueeze(1).expand(-1, t_steps, -1).reshape(b * t_steps, -1)
        else:
            tgt_bt = targets.unsqueeze(1).expand(-1, t_steps).reshape(b * t_steps)
        ce_mat = self._per_sample_ce(logits_bt, tgt_bt).view(b, t_steps)

        has_online = teacher_logits is not None
        has_offline = (teacher_idx is not None) and (teacher_val is not None)
        use_kd = (self.distillation_type != "none") and (self.distill_alpha > 0.0) and (has_online or has_offline)

        if use_kd:
            kd_logits_seq_f = (logits_dist_seq if logits_dist_seq is not None else logits_seq).float()
            kd_logits_bt = kd_logits_seq_f.reshape(b * t_steps, k_cls)

            if has_online:
                assert teacher_logits is not None
                if self.distillation_type == "hard":
                    # Exact RepNeXt / DeiT hard distillation on online teacher argmax!
                    t_top1 = teacher_logits.argmax(dim=-1)
                    t_top1_bt = t_top1.unsqueeze(1).expand(-1, t_steps).reshape(b * t_steps)
                    kd_mat = F.cross_entropy(kd_logits_bt, t_top1_bt, reduction="none").view(b, t_steps)
                    kd_eff = kd_mat
                else:
                    t_kd = max(float(self.distill_temp), 1e-3)
                    log_p_s_full = F.log_softmax(kd_logits_bt / t_kd, dim=-1).view(b, t_steps, k_cls)
                    log_p_t = F.log_softmax(teacher_logits.float() / t_kd, dim=-1).unsqueeze(1)
                    p_t = log_p_t.exp()
                    kd_mat = ((p_t * (log_p_t - log_p_s_full)).sum(dim=-1) * (t_kd * t_kd)).clamp(min=0.0)
                    kd_eff = kd_mat
            else:
                assert teacher_idx is not None and teacher_val is not None
                is_mixed = (mix_perm is not None) and (mix_lam is not None)
                t_idx_l = teacher_idx.long()  # [B, K_t] (accepts compact int16 directly on GPU!)
                t_val_f = teacher_val.float()  # [B, K_t] (accepts compact fp16 directly on GPU!)

                if self.distillation_type == "hard":
                    # Exact RepNeXt hard distillation over offline shards (100% MixUp/CutMix compatible!)
                    t_top1_a = t_idx_l[:, 0]
                    t_a_bt = t_top1_a.unsqueeze(1).expand(-1, t_steps).reshape(b * t_steps)
                    kd_a = F.cross_entropy(kd_logits_bt, t_a_bt, reduction="none").view(b, t_steps)
                    if is_mixed:
                        assert mix_perm is not None and mix_lam is not None
                        lam_w = mix_lam.float().view(b, 1) if isinstance(mix_lam, torch.Tensor) else float(mix_lam)
                        t_top1_b = t_top1_a[mix_perm]
                        t_b_bt = t_top1_b.unsqueeze(1).expand(-1, t_steps).reshape(b * t_steps)
                        kd_b = F.cross_entropy(kd_logits_bt, t_b_bt, reduction="none").view(b, t_steps)
                        kd_mat = lam_w * kd_a + (1.0 - lam_w) * kd_b
                    else:
                        kd_mat = kd_a
                    kd_eff = kd_mat
                else:
                    t_kd = max(float(self.distill_temp), 1e-3)
                    log_p_s_full = F.log_softmax(kd_logits_bt / t_kd, dim=-1).view(b, t_steps, k_cls)
                    kd_a, eff_a = self._sparse_dkd_mat(log_p_s_full, kd_logits_seq_f, t_idx_l, t_val_f, t_kd)
                    if is_mixed:
                        assert mix_perm is not None and mix_lam is not None
                        lam_w = mix_lam.float().view(b, 1) if isinstance(mix_lam, torch.Tensor) else float(mix_lam)
                        kd_b, eff_b = self._sparse_dkd_mat(
                            log_p_s_full, kd_logits_seq_f, t_idx_l[mix_perm], t_val_f[mix_perm], t_kd
                        )
                        kd_mat = lam_w * kd_a + (1.0 - lam_w) * kd_b
                        kd_eff = lam_w * eff_a + (1.0 - lam_w) * eff_b
                    else:
                        kd_mat, kd_eff = kd_a, eff_a

            task_mat = (1.0 - self.distill_alpha) * ce_mat + self.distill_alpha * kd_eff
        else:
            if logits_dist_seq is not None:
                # Fallback if dual-head model is trained without teacher: train both heads equally (0 dead params!)
                ce_dist = self._per_sample_ce(logits_dist_seq.reshape(b * t_steps, k_cls).float(), tgt_bt).view(b, t_steps)
                ce_mat = 0.5 * (ce_mat + ce_dist)
            kd_mat = torch.zeros_like(ce_mat)
            task_mat = ce_mat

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
            return 0.55 * l_last + 0.18 * l_best + 0.18 * l_cert + 0.09 * l_any

        loss_task = _combine(task_mat)
        loss_cls = _combine(ce_mat)
        loss_kd = _combine(kd_mat) if use_kd else torch.zeros((), device=device, dtype=torch.float32)

        # Delta-Hebbian trans-saccadic expectation sharpness ONLY on true saccades (t >= 1)!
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
