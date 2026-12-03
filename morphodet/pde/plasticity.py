"""Ontogenetic Structural Plasticity Controller (Online Self-Evolution During Training).

Enables a MorphoPDE organism to **self-optimize its own architecture inside ONE single
training lifetime** using purely intrinsic mathematical/physical PDE telemetry — zero offline
NAS restarts and strict Conservation of Metabolic Budget (``max_detector_params``):

1. **Synaptic Pruning (Rank Contraction):** Prunes low-energy epigenetic rank columns
   ``e_i = ||u_i|| * ||v_i||`` from over-parameterized steps, freeing parameter budget.
2. **Neurogenesis (Rank Expansion):** Measures normalized Shannon entropy (Effective Rank
   Utilization) of each step's ``U_t V_t`` and allocates freed/spare budget to saturated steps
   with **exact machine-precision function preservation** (``U_new = 0`` + ``sqrt(r_new/r_old)``).
3. **Equilibrium-Driven Depth Growth:** Monitors per-stage PDE convergence residual
   ``epsilon_T = ||u_T - u_{T-1}||^2 / ||u_{T-1}||^2`` and inserts a smooth developmental step
   when a stage has not yet reached equilibrium.
4. **Metabolic AMR Homeostasis:** Adapts Apoptosis ``keep_ratio K`` to maintain healthy
   vitality energy coverage inside the refined Top-K mesh.
5. **Exact AdamW Optimizer-State & ModelEMA Lockstep Surgery:** Preserves momentum/variance
   buffers on all surviving weights and applies identical structural edits to ``ModelEMA``.
6. **Biological Critical Period -> Maturation:** Active only during the first 60% of epochs;
   architecture crystallizes cleanly during the final 40% for peak Cosine LR convergence.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from morphodet.pde.operator import DampedWaveMorphoPDE, StepEpigeneticLoRA


@dataclass
class PlasticityEvent:
    """Single logged ontogenetic developmental checkpoint (ready for CVPR plots)."""

    epoch: int
    phase: str  # "plastic" | "crystallized"
    actions: List[str]
    step_ranks: List[int]
    steps_tuple: Tuple[int, int, int]
    keep_ratio: float
    backbone_params: int
    est_detector_params: int
    mean_coarse_residual: float
    mean_macro_residual: float
    mean_amr_coverage: float
    step_utilizations: List[float]


def _replace_param_in_optimizer(
    optimizer: torch.optim.Optimizer,
    old_param: nn.Parameter,
    new_param: nn.Parameter,
    keep_indices: Optional[torch.Tensor] = None,
    dim_to_resize: int = 0,
) -> None:
    """Replace ``old_param`` with ``new_param`` in AdamW while preserving momentum/variance state."""
    replaced = False
    for group in optimizer.param_groups:
        for i, p in enumerate(group["params"]):
            if p is old_param:
                group["params"][i] = new_param
                replaced = True
                break
        if replaced:
            break

    old_state = optimizer.state.pop(old_param, None)
    if not old_state:
        return

    new_state: Dict[str, Any] = {}
    for k, val in old_state.items():
        if not isinstance(val, torch.Tensor) or val.ndim == 0:
            new_state[k] = val.clone() if isinstance(val, torch.Tensor) else val
            continue
        if val.shape == new_param.shape:
            new_state[k] = val.clone()
            continue

        buf = torch.zeros_like(new_param, dtype=val.dtype)
        if keep_indices is not None:
            idx = keep_indices.to(device=val.device)
            if dim_to_resize == 0:
                buf.copy_(val.index_select(0, idx))
            else:
                buf.copy_(val.index_select(1, idx))
        else:
            slices = tuple(slice(0, min(s, d)) for s, d in zip(val.shape, buf.shape))
            buf[slices] = val[slices]
        new_state[k] = buf

    optimizer.state[new_param] = new_state


def _register_new_params_in_optimizer(
    optimizer: torch.optim.Optimizer,
    new_params: Sequence[nn.Parameter],
) -> None:
    """Add newly grown developmental step parameters into matching decay / no-decay groups."""
    if not new_params or not optimizer.param_groups:
        return
    # Prefer weight_decay > 0 group for >=2D params, weight_decay == 0 group for 1D/scalar params
    decay_group = optimizer.param_groups[0]
    no_decay_group = optimizer.param_groups[-1]
    for g in optimizer.param_groups:
        if float(g.get("weight_decay", 0.0)) > 0.0:
            decay_group = g
        elif float(g.get("weight_decay", 0.0)) == 0.0:
            no_decay_group = g

    for p in new_params:
        if not p.requires_grad:
            continue
        target_group = decay_group if p.ndim >= 2 else no_decay_group
        target_group["params"].append(p)


@torch.no_grad()
def _resize_lora_module(
    lora: StepEpigeneticLoRA,
    new_rank: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    keep_indices: Optional[torch.Tensor] = None,
) -> None:
    """Function-preserving grow or energy-preserving prune of one ``StepEpigeneticLoRA``."""
    old_rank = lora.rank
    if new_rank == old_rank or new_rank < 0:
        return

    old_v = lora.v
    old_u = lora.u
    device = old_v.device if old_v is not None else torch.device("cpu")
    dtype = old_v.dtype if old_v is not None else torch.float32

    if new_rank == 0:
        lora.rank = 0
        lora.register_parameter("v", None)
        lora.register_parameter("u", None)
        return

    new_v_data = torch.empty((new_rank, lora.in_channels), device=device, dtype=dtype)
    new_u_data = torch.zeros((lora.out_channels, new_rank), device=device, dtype=dtype)
    nn.init.kaiming_uniform_(new_v_data, a=math.sqrt(5))

    if old_rank > 0 and old_v is not None and old_u is not None:
        # Compensate 1/sqrt(r) scaling so (U_new @ V_new)/sqrt(r_new) == (U_old @ V_old)/sqrt(r_old)!
        scale_comp = math.sqrt(float(new_rank) / float(old_rank))
        if new_rank > old_rank:
            # Neurogenesis: exact function preservation (new U columns == 0)
            new_v_data[:old_rank].copy_(old_v)
            new_u_data[:, :old_rank].copy_(old_u * scale_comp)
            sel_idx = None
        else:
            # Synaptic Pruning: keep top-energy columns
            if keep_indices is None:
                energies = lora.column_energies()
                sel_idx = torch.topk(energies, k=new_rank, largest=True).indices.sort().values
            else:
                sel_idx = keep_indices.to(device=device)
            new_v_data.copy_(old_v.index_select(0, sel_idx))
            new_u_data.copy_(old_u.index_select(1, sel_idx) * scale_comp)
    else:
        sel_idx = None

    new_v = nn.Parameter(new_v_data)
    new_u = nn.Parameter(new_u_data)
    lora.rank = new_rank
    lora.v = new_v
    lora.u = new_u

    if optimizer is not None and old_v is not None and old_u is not None:
        _replace_param_in_optimizer(optimizer, old_v, new_v, keep_indices=sel_idx, dim_to_resize=0)
        _replace_param_in_optimizer(optimizer, old_u, new_u, keep_indices=sel_idx, dim_to_resize=1)
    elif optimizer is not None:
        _register_new_params_in_optimizer(optimizer, [new_v, new_u])


class OntogeneticPlasticityController:
    """ALife Online Self-Evolution Controller operating inside a single training run."""

    def __init__(
        self,
        total_epochs: int,
        max_detector_params: int,
        min_rank: int = 4,
        max_rank: int = 36,
        rank_delta: int = 4,
        max_coarse_steps: int = 6,
        max_macro_steps: int = 4,
        prune_energy_ratio: float = 0.20,
        grow_util_thresh: float = 0.80,
        residual_grow_thresh: float = 0.18,
        milestones: Optional[Sequence[int]] = None,
    ) -> None:
        self.total_epochs = max(1, int(total_epochs))
        self.max_detector_params = int(max_detector_params)
        self.min_rank = int(min_rank)
        self.max_rank = int(max_rank)
        self.rank_delta = int(rank_delta)
        self.max_coarse_steps = int(max_coarse_steps)
        self.max_macro_steps = int(max_macro_steps)
        self.prune_energy_ratio = float(prune_energy_ratio)
        self.grow_util_thresh = float(grow_util_thresh)
        self.residual_grow_thresh = float(residual_grow_thresh)

        if milestones is not None:
            self.milestones = sorted(set(int(m) for m in milestones if 1 <= m < total_epochs))
        else:
            # Critical developmental period = 10%..60% of training; final 40% = Maturation/Crystallization
            fracs = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
            self.milestones = sorted(
                set(max(1, int(round(total_epochs * f))) for f in fracs if int(round(total_epochs * f)) < total_epochs)
            )

        self.crystallize_epoch = max(self.milestones) if self.milestones else 0
        self.history: List[PlasticityEvent] = []

        # Running telemetry buffers reset each epoch
        self._coarse_res: List[float] = []
        self._macro_res: List[float] = []
        self._amr_cov: List[float] = []

    def reset_epoch_telemetry(self) -> None:
        self._coarse_res.clear()
        self._macro_res.clear()
        self._amr_cov.clear()

    def record_telemetry(self, telemetry: Dict[str, Any]) -> None:
        if "coarse_residual" in telemetry:
            self._coarse_res.append(float(telemetry["coarse_residual"]))
        if "macro_residual" in telemetry:
            self._macro_res.append(float(telemetry["macro_residual"]))
        if "amr_coverage" in telemetry:
            self._amr_cov.append(float(telemetry["amr_coverage"]))

    def _estimate_rank_delta_params(self, pde: DampedWaveMorphoPDE, delta_r: int) -> int:
        c = pde.channels
        h = pde.reaction.hidden
        # epi_in: delta_r * (c + 2h); epi_out: delta_r * (h + c)
        return delta_r * (2 * c + 3 * h)

    def _estimate_step_params(self, pde: DampedWaveMorphoPDE, rank: int) -> int:
        # diff_scale (C) + epi_in + epi_out + 2 scalar integrator params
        # diff_scale (C) + AdaGN gamma/beta (2C) + epi_in/out + damping + dt
        return 3 * pde.channels + self._estimate_rank_delta_params(pde, rank) + 2

    def maybe_evolve(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ema: Optional[Any] = None,
    ) -> Optional[PlasticityEvent]:
        """Run one ontogenetic self-evolution checkpoint if ``epoch`` is a developmental milestone."""
        if epoch not in self.milestones:
            return None

        pde: DampedWaveMorphoPDE = model.pde  # type: ignore[attr-defined]
        ema_model = ema.ema if ema is not None else None
        ema_pde: Optional[DampedWaveMorphoPDE] = getattr(ema_model, "pde", None) if ema_model is not None else None

        mean_c_res = sum(self._coarse_res) / max(len(self._coarse_res), 1)
        mean_m_res = sum(self._macro_res) / max(len(self._macro_res), 1)
        mean_cov = sum(self._amr_cov) / max(len(self._amr_cov), 1)

        actions: List[str] = []
        utils_before = [
            0.5 * (m_in.effective_rank_utilization() + m_out.effective_rank_utilization())
            for m_in, m_out in zip(pde.reaction.epi_in, pde.reaction.epi_out)
        ]

        # Current detector-equivalent parameter footprint (keeps Micro/Pico/Nano strictly on budget!)
        cur_det_params = model.estimated_detector_params()  # type: ignore[attr-defined]

        # ------------------------------------------------------------------
        # 1. SYNAPTIC PRUNING: Reclaim dead rank columns from under-utilized steps
        # ------------------------------------------------------------------
        for t_idx in range(pde.num_steps):
            lo_in = pde.reaction.epi_in[t_idx]
            lo_out = pde.reaction.epi_out[t_idx]
            r_cur = lo_in.rank
            if r_cur - self.rank_delta < self.min_rank:
                continue
            e_in = lo_in.column_energies()
            e_out = lo_out.column_energies()
            if e_in.numel() != r_cur or e_out.numel() != r_cur:
                continue
            # Combined rank-slot importance
            e_comb = (e_in / (e_in.mean() + 1e-6)) + (e_out / (e_out.mean() + 1e-6))
            weak_cnt = int((e_comb < (2.0 * self.prune_energy_ratio)).sum().item())
            if weak_cnt >= self.rank_delta:
                r_new = max(self.min_rank, r_cur - self.rank_delta)
                keep_idx = torch.topk(e_comb, k=r_new, largest=True).indices.sort().values
                _resize_lora_module(lo_in, r_new, optimizer=optimizer, keep_indices=keep_idx)
                _resize_lora_module(lo_out, r_new, optimizer=optimizer, keep_indices=keep_idx)
                if ema_pde is not None:
                    _resize_lora_module(ema_pde.reaction.epi_in[t_idx], r_new, optimizer=None, keep_indices=keep_idx)
                    _resize_lora_module(ema_pde.reaction.epi_out[t_idx], r_new, optimizer=None, keep_indices=keep_idx)
                cur_det_params -= self._estimate_rank_delta_params(pde, r_cur - r_new)
                actions.append(f"prune_rank(t={t_idx}: {r_cur}->{r_new})")

        # ------------------------------------------------------------------
        # 2. NEUROGENESIS: Allocate spare/reclaimed budget to most saturated steps
        # ------------------------------------------------------------------
        ranked_steps = sorted(range(pde.num_steps), key=lambda i: utils_before[i], reverse=True)
        grew_count = 0
        for t_idx in ranked_steps:
            if grew_count >= 2:  # Gentle plasticity: at most 2 rank growths per milestone
                break
            if utils_before[t_idx] < self.grow_util_thresh:
                continue
            r_cur = pde.reaction.epi_in[t_idx].rank
            if r_cur + self.rank_delta > self.max_rank:
                continue
            cost = self._estimate_rank_delta_params(pde, self.rank_delta)
            if cur_det_params + cost > self.max_detector_params:
                continue

            r_new = r_cur + self.rank_delta
            _resize_lora_module(pde.reaction.epi_in[t_idx], r_new, optimizer=optimizer)
            _resize_lora_module(pde.reaction.epi_out[t_idx], r_new, optimizer=optimizer)
            if ema_pde is not None:
                _resize_lora_module(ema_pde.reaction.epi_in[t_idx], r_new, optimizer=None)
                _resize_lora_module(ema_pde.reaction.epi_out[t_idx], r_new, optimizer=None)
            cur_det_params += cost
            grew_count += 1
            actions.append(f"grow_rank(t={t_idx}: {r_cur}->{r_new}, util={utils_before[t_idx]:.2f})")

        # ------------------------------------------------------------------
        # 3. EQUILIBRIUM-DRIVEN DEPTH GROWTH: Insert 1 step if PDE residual is still high
        # ------------------------------------------------------------------
        cfg = model.config  # type: ignore[attr-defined]
        step_rank_init = max(self.min_rank, cfg.base_rank // 2)
        step_cost = self._estimate_step_params(pde, step_rank_init)

        if (
            mean_c_res > self.residual_grow_thresh
            and cfg.coarse_steps < self.max_coarse_steps
            and cur_det_params + step_cost <= self.max_detector_params
        ):
            ins_idx = cfg.coarse_steps
            new_p = pde.insert_developmental_step(ins_idx, rank=step_rank_init)
            _register_new_params_in_optimizer(optimizer, new_p)
            cfg.coarse_steps += 1
            if ema_pde is not None and ema_model is not None:
                ema_pde.insert_developmental_step(ins_idx, rank=step_rank_init)
                ema_model.config.coarse_steps = cfg.coarse_steps
            cur_det_params += step_cost
            actions.append(f"grow_coarse_depth({cfg.coarse_steps-1}->{cfg.coarse_steps}, res={mean_c_res:.3f})")
        elif (
            cfg.macro_steps > 0
            and mean_m_res > self.residual_grow_thresh
            and cfg.macro_steps < self.max_macro_steps
            and cur_det_params + step_cost <= self.max_detector_params
        ):
            ins_idx = cfg.coarse_steps + cfg.macro_steps
            new_p = pde.insert_developmental_step(ins_idx, rank=step_rank_init)
            _register_new_params_in_optimizer(optimizer, new_p)
            cfg.macro_steps += 1
            if ema_pde is not None and ema_model is not None:
                ema_pde.insert_developmental_step(ins_idx, rank=step_rank_init)
                ema_model.config.macro_steps = cfg.macro_steps
            cur_det_params += step_cost
            actions.append(f"grow_macro_depth({cfg.macro_steps-1}->{cfg.macro_steps}, res={mean_m_res:.3f})")

        # ------------------------------------------------------------------
        # 4. METABOLIC AMR HOMEOSTASIS: Adapt Apoptosis keep_ratio K to energy coverage
        # ------------------------------------------------------------------
        if self._amr_cov:
            old_k = float(model.amr.keep_ratio)  # type: ignore[attr-defined]
            new_k = old_k
            if mean_cov < 0.72 and old_k < 0.40:
                new_k = round(min(0.40, old_k + 0.04), 2)
            elif mean_cov > 0.92 and old_k > 0.16:
                new_k = round(max(0.16, old_k - 0.03), 2)
            if new_k != old_k:
                model.amr.keep_ratio = new_k  # type: ignore[attr-defined]
                cfg.keep_ratio = new_k
                if ema_model is not None:
                    ema_model.amr.keep_ratio = new_k
                    ema_model.config.keep_ratio = new_k
                actions.append(f"adapt_amr_K({old_k:.2f}->{new_k:.2f}, cov={mean_cov:.2f})")

        # Keep config.step_ranks synchronized with live PDE module
        cfg.step_ranks = pde.current_step_ranks()
        if ema_model is not None:
            ema_model.config.step_ranks = list(cfg.step_ranks)

        if not actions:
            actions.append("homeostasis_stable")

        event = PlasticityEvent(
            epoch=epoch,
            phase="crystallized" if epoch >= self.crystallize_epoch else "plastic",
            actions=actions,
            step_ranks=list(cfg.step_ranks),
            steps_tuple=(cfg.coarse_steps, cfg.macro_steps, cfg.fine_steps),
            keep_ratio=float(cfg.keep_ratio),
            backbone_params=model.backbone_parameter_count(),  # type: ignore[attr-defined]
            est_detector_params=model.estimated_detector_params(),  # type: ignore[attr-defined]
            mean_coarse_residual=mean_c_res,
            mean_macro_residual=mean_m_res,
            mean_amr_coverage=mean_cov,
            step_utilizations=[round(u, 3) for u in utils_before],
        )
        self.history.append(event)
        return event

    def save_history(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([asdict(e) for e in self.history], indent=2), encoding="utf-8")
