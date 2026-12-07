"""Unified Living-Brain Training Objective (Anytime + Ramped KD + Predictive Coding + Active Gaze + Criticality).

Combines four complementary biological & information-theoretic objectives:
  1. Anytime Certainty-Weighted Classification & Ramped Offline KD: supervises EVERY
     internal thought tick t=1..T with progressive ramp (heaviest on the final tick T)
     so early gist is sharp while deeper ticks strictly improve accuracy.
  2. Self-Supervised Predictive Coding (Exact Bayesian VFE + JEPA Cosine): minimizes
     top-down foveal expectation error + Gaussian VFE with -log(Pi) barrier.
  3. Active Gaze Diversity & Monotonic Gain: rewards non-redundant multi-part saccades
     and monotonic cross-entropy reduction across ticks.
  4. Edge-of-Chaos Criticality Homeostasis: keeps per-tick cortical update norms in a
     healthy critical band for test-time compute scaling.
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
    """Fast top-K offline Knowledge Distillation KL divergence in FP32 -> scalar.

    Computes ``log_softmax`` over ALL classes before gathering Top-K so non-Top-K
    classes receive exact negative-suppression gradients.
    """
    t = max(temp, 1e-3)
    log_p_s_full = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_s = torch.gather(log_p_s_full, dim=1, index=teacher_idx.long())
    p_t = F.softmax(teacher_val.float() / t, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)


class LivingCortexLoss(nn.Module):
    """Multi-objective loss for training Active Living Cortex v4 on ImageNet-1K."""

    def __init__(
        self,
        pc_weight: float = 0.08,
        gaze_weight: float = 0.04,
        crit_weight: float = 0.02,
        label_smoothing: float = 0.1,
        distill_alpha: float = 0.0,
        distill_temp: float = 1.5,
    ) -> None:
        super().__init__()
        self.pc_weight = pc_weight
        self.gaze_weight = gaze_weight
        self.crit_weight = crit_weight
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
        pc_weight_override: Optional[float] = None,
        gaze_weight_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits_seq = outputs["logits_seq"]  # [B, T, K]
        _, t_steps, num_classes = logits_seq.shape
        device = logits_seq.device

        # 1. Anytime Multi-Tick Classification Loss (progressive + most-certain + final tick)
        per_tick_ce = []
        per_tick_cert = []
        log_k = float(torch.log(torch.tensor(float(num_classes), device=device)))
        for t in range(t_steps):
            lt = logits_seq[:, t, :]
            ce_t = self._per_sample_ce(lt, targets)
            probs_t = F.softmax(lt.float(), dim=-1)
            ent_t = -(probs_t * torch.log(probs_t.clamp(min=1e-7))).sum(dim=-1)
            cert_t = (1.0 - ent_t / max(log_k, 1e-6)).clamp(0.0, 1.0)
            per_tick_ce.append(ce_t)
            per_tick_cert.append(cert_t)

        ce_mat = torch.stack(per_tick_ce, dim=1)  # [B, T]
        cert_mat = torch.stack(per_tick_cert, dim=1)  # [B, T]

        ramp = torch.linspace(0.30, 1.0, t_steps, device=device, dtype=torch.float32)
        ramp = ramp / ramp.sum()
        loss_anytime = (ce_mat * ramp.unsqueeze(0)).sum(dim=1).mean()

        best_cert_idx = cert_mat.detach().argmax(dim=1, keepdim=True)
        loss_certain = ce_mat.gather(dim=1, index=best_cert_idx).mean()
        loss_final = ce_mat[:, -1].mean()
        loss_cls = 0.50 * loss_final + 0.35 * loss_anytime + 0.15 * loss_certain

        # Progressively ramped Offline Top-K Knowledge Distillation across ALL ticks (heaviest on final!)
        if self.distill_alpha > 0.0 and teacher_idx is not None and teacher_val is not None:
            kd_ticks = torch.stack(
                [sparse_kd_loss(logits_seq[:, t, :], teacher_idx, teacher_val, temp=self.distill_temp) for t in range(t_steps)]
            )
            loss_kd = 0.50 * kd_ticks[-1] + 0.50 * (kd_ticks * ramp).sum()
            loss_sup = (1.0 - self.distill_alpha) * loss_cls + self.distill_alpha * loss_kd
        else:
            loss_kd = torch.zeros((), device=device, dtype=torch.float32)
            loss_sup = loss_cls

        # 2. Self-Supervised Predictive Coding Free Energy (JEPA foveal expectation + Bayesian VFE)
        pc_fovea = outputs["pc_fovea_seq"].float().mean()
        spatial_fe = outputs["free_energy_seq"].float().mean()
        loss_pc = pc_fovea + 0.20 * spatial_fe

        # 3. Active Gaze Diversity & Monotonic Information Gain
        gaze_seq = outputs["gaze_seq"].float()  # [B, T, 3]
        if t_steps >= 2:
            diffs = gaze_seq[:, 1:, :2] - gaze_seq[:, :-1, :2]
            dist = (diffs.pow(2).sum(dim=-1) + 1e-6).sqrt()
            loss_div = F.relu(0.20 - dist).mean()
            loss_mono = F.relu(ce_mat[:, 1:] - ce_mat[:, :-1].detach() + 0.02).mean()
            loss_gaze = loss_div + 0.35 * loss_mono
        else:
            loss_gaze = torch.zeros((), device=device, dtype=torch.float32)

        # 4. Edge-of-Chaos Criticality Homeostasis
        delta_seq = outputs["delta_norm_seq"].float()
        loss_crit = (F.relu(0.15 - delta_seq).pow(2) + F.relu(delta_seq - 0.75).pow(2)).mean()

        w_pc = self.pc_weight if pc_weight_override is None else pc_weight_override
        w_gaze = self.gaze_weight if gaze_weight_override is None else gaze_weight_override

        total = loss_sup + w_pc * loss_pc + w_gaze * loss_gaze + self.crit_weight * loss_crit
        return total, {
            "loss_total": total.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_kd": loss_kd.detach(),
            "loss_pc": loss_pc.detach(),
            "loss_gaze": loss_gaze.detach(),
            "loss_crit": loss_crit.detach(),
            "ce_t1": ce_mat[:, 0].mean().detach(),
            "ce_tlast": ce_mat[:, -1].mean().detach(),
            "free_energy": spatial_fe.detach(),
            "order_param": outputs["order_param_seq"][:, -1].float().mean().detach(),
        }
