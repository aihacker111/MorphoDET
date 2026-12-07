"""Unified Living-Brain v5 Training Objective:
  1. PonderNet Adaptive Classification + System-1 Bootstrap + Offline Top-K KD:
     Combines final-tick accuracy, PonderNet expected loss sum_t p_halt(t)*L_t,
     anytime supervision, and System-1 auxiliary supervision for rapid Ep 1-10 convergence.
  2. Safe Metabolic Compute Cost (beta * E[T | x]):
     Learns genuine input-dependent non-fixed stopping depth without forcing a fixed target T;
     kept at zero during early epochs so deep reasoning matures before early halting activates.
  3. Self-Supervised Predictive Coding & Saccade-Conditioned Falsification:
     Minimizes winning hypothesis JEPA falsification energy E_m + exact Bayesian Gaussian VFE.
  4. Multi-Hypothesis Diversity, Spatial Spread & Monotonic Thinking Gain:
     Prevents hypothesis collapse (cosine orthogonality + spatial separation across H_1..H_M)
     and rewards monotonic cross-entropy reduction across ticks.
  5. Edge-of-Chaos Criticality Homeostasis:
     Keeps per-tick cortical update norms in a healthy critical band for test-time scaling.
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


def sparse_kd_loss_per_sample(
    student_logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_val: torch.Tensor,
    temp: float = 1.5,
) -> torch.Tensor:
    """Per-sample top-K offline KD KL divergence [B] in FP32 for PonderNet expectation."""
    t = max(temp, 1e-3)
    log_p_s_full = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_s = torch.gather(log_p_s_full, dim=1, index=teacher_idx.long())
    p_t = F.softmax(teacher_val.float() / t, dim=-1)
    kl = (p_t * (torch.log(p_t.clamp(min=1e-7)) - log_p_s)).sum(dim=-1)
    return kl * (t * t)


class LivingCortexLoss(nn.Module):
    """Multi-objective loss for training Active Living Cortex v5 on ImageNet-1K."""

    def __init__(
        self,
        pc_weight: float = 0.06,
        gaze_weight: float = 0.04,
        crit_weight: float = 0.02,
        metabolic_weight: float = 0.008,
        s1_aux_weight: float = 0.12,
        label_smoothing: float = 0.1,
        distill_alpha: float = 0.0,
        distill_temp: float = 1.5,
    ) -> None:
        super().__init__()
        self.pc_weight = pc_weight
        self.gaze_weight = gaze_weight
        self.crit_weight = crit_weight
        self.metabolic_weight = metabolic_weight
        self.s1_aux_weight = s1_aux_weight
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
        metabolic_weight_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits_seq = outputs["logits_seq"]  # [B, T, K]
        _, t_steps, _ = logits_seq.shape
        device = logits_seq.device

        # 1. Per-tick CE + PonderNet Expected Loss + System-1 Bootstrap
        ce_ticks = [self._per_sample_ce(logits_seq[:, t, :], targets) for t in range(t_steps)]
        ce_mat = torch.stack(ce_ticks, dim=1)  # [B, T]

        halt_probs = outputs.get("halt_probs_seq")
        if halt_probs is None:
            halt_probs = torch.full_like(ce_mat, 1.0 / max(t_steps, 1))
        else:
            halt_probs = halt_probs.float()

        ramp = torch.linspace(0.35, 1.0, t_steps, device=device, dtype=torch.float32)
        ramp = ramp / ramp.sum()

        loss_final = ce_mat[:, -1].mean()
        loss_ponder = (ce_mat * halt_probs).sum(dim=1).mean()
        loss_anytime = (ce_mat * ramp.unsqueeze(0)).sum(dim=1).mean()
        loss_cls = 0.45 * loss_final + 0.35 * loss_ponder + 0.20 * loss_anytime

        if "logits_s1" in outputs:
            loss_s1 = self._per_sample_ce(outputs["logits_s1"], targets).mean()
            loss_cls = loss_cls + self.s1_aux_weight * loss_s1
        else:
            loss_s1 = torch.zeros((), device=device, dtype=torch.float32)

        # Offline Top-K Knowledge Distillation (final + PonderNet-weighted + System-1!)
        if self.distill_alpha > 0.0 and teacher_idx is not None and teacher_val is not None:
            kd_mat = torch.stack(
                [
                    sparse_kd_loss_per_sample(logits_seq[:, t, :], teacher_idx, teacher_val, temp=self.distill_temp)
                    for t in range(t_steps)
                ],
                dim=1,
            )  # [B, T]
            loss_kd = 0.45 * kd_mat[:, -1].mean() + 0.35 * (kd_mat * halt_probs).sum(dim=1).mean() + 0.20 * (
                kd_mat * ramp.unsqueeze(0)
            ).sum(dim=1).mean()
            if "logits_s1" in outputs:
                loss_kd = loss_kd + self.s1_aux_weight * sparse_kd_loss(
                    outputs["logits_s1"], teacher_idx, teacher_val, temp=self.distill_temp
                )
            loss_sup = (1.0 - self.distill_alpha) * loss_cls + self.distill_alpha * loss_kd
        else:
            loss_kd = torch.zeros((), device=device, dtype=torch.float32)
            loss_sup = loss_cls

        # 2. Safe Metabolic Compute Cost: beta * (E[T | x] + 0.15 * mean_vertex_vitality)
        exp_ticks = outputs.get("expected_ticks")
        if exp_ticks is not None:
            loss_metabolic = exp_ticks.float().mean()
        else:
            loss_metabolic = torch.tensor(float(t_steps), device=device, dtype=torch.float32)

        if "contour_vitality" in outputs:
            # Gentle vertex sparsity encourages pruning occluded/redundant vertices while keeping alive contours rich
            loss_metabolic = loss_metabolic + 0.25 * outputs["contour_vitality"].float().mean()

        # 3. Self-Supervised Predictive Coding & Saccade-Conditioned Falsification
        pc_fovea = outputs["pc_fovea_seq"].float().mean()
        spatial_fe = outputs["free_energy_seq"].float().mean()
        loss_pc = pc_fovea + 0.20 * spatial_fe

        # 4. Multi-Hypothesis Diversity + Spatial Spread + Monotonic Thinking Gain
        loss_debate = torch.zeros((), device=device, dtype=torch.float32)
        if "hyps" in outputs and outputs["hyps"].shape[1] >= 2:
            hyps_n = F.normalize(outputs["hyps"].float(), p=2, dim=-1, eps=1e-5)  # [B, M, D]
            m = hyps_n.shape[1]
            sim = torch.bmm(hyps_n, hyps_n.transpose(1, 2))  # [B, M, M]
            eye = torch.eye(m, device=device, dtype=torch.bool).unsqueeze(0)
            off_diag = sim.masked_select(~eye)
            # Soft orthogonality margin: keep distinct hypotheses (< 0.35 cosine overlap)
            loss_orth = F.relu(off_diag - 0.35).pow(2).mean()
            loss_debate = loss_debate + loss_orth

        if "hyp_pos_seq" in outputs and outputs["hyp_pos_seq"].shape[2] >= 2:
            # Encourage hypotheses to inspect distinct spatial regions (non-redundant glances)
            pos_last = outputs["hyp_pos_seq"][:, -1].float()  # [B, M, 2]
            m = pos_last.shape[1]
            diff = pos_last.unsqueeze(2) - pos_last.unsqueeze(1)  # [B, M, M, 2]
            pdist = (diff.pow(2).sum(dim=-1) + 1e-6).sqrt()
            eye = torch.eye(m, device=device, dtype=torch.bool).unsqueeze(0)
            off_d = pdist.masked_select(~eye)
            loss_spread = F.relu(0.22 - off_d).mean()
            loss_debate = loss_debate + 0.50 * loss_spread

        if t_steps >= 2:
            loss_mono = F.relu(ce_mat[:, 1:] - ce_mat[:, :-1].detach() + 0.015).mean()
            loss_debate = loss_debate + 0.40 * loss_mono

        # 5. Edge-of-Chaos Criticality Homeostasis
        delta_seq = outputs["delta_norm_seq"].float()
        loss_crit = (F.relu(0.12 - delta_seq).pow(2) + F.relu(delta_seq - 0.80).pow(2)).mean()

        w_pc = self.pc_weight if pc_weight_override is None else pc_weight_override
        w_gaze = self.gaze_weight if gaze_weight_override is None else gaze_weight_override
        w_meta = self.metabolic_weight if metabolic_weight_override is None else metabolic_weight_override

        total = (
            loss_sup
            + w_pc * loss_pc
            + w_gaze * loss_debate
            + self.crit_weight * loss_crit
            + w_meta * loss_metabolic
        )
        return total, {
            "loss_total": total.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_s1": loss_s1.detach(),
            "loss_kd": loss_kd.detach(),
            "loss_pc": loss_pc.detach(),
            "loss_gaze": loss_debate.detach(),
            "loss_crit": loss_crit.detach(),
            "loss_metabolic": loss_metabolic.detach(),
            "expected_ticks": loss_metabolic.detach(),
            "ce_t1": ce_mat[:, 0].mean().detach(),
            "ce_tlast": ce_mat[:, -1].mean().detach(),
            "free_energy": spatial_fe.detach(),
            "order_param": outputs["order_param_seq"][:, -1].float().mean().detach(),
        }
