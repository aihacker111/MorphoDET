"""Continuous Intra-Epoch Ontogenetic Plasticity: Autonomous ALife Self-Evolution During Training.

Unlike offline NAS or fixed-epoch schedules, the MorphoPDE organism **continuously senses and
self-evolves its own architecture in real time inside training epochs** under three biological
stability laws:

1. **Dual-Timescale EMA Stress Trigger**:
   Tracks ``loss_fast`` (~200 steps) vs ``loss_slow`` (~1000 steps) to detect true learning
   plateaus cleanly without batch noise, alongside epigenetic spectral saturation.
2. **Refractory Window & Newborn Grace Period**:
   Enforces a biological refractory period between structural surgeries and protects newborn
   dynamic gene columns from premature pruning until they have matured.
3. **Metabolic Growth Envelope & Continuous Re-wiring**:
   Unlocks parameter headroom smoothly along a biological growth curve up to the strict tier
   ceiling (``<= 0.5M / 1.0M / 2.0M``), while continuously recycling weak genes from redundant
   steps into new state-dependent dynamic gene experts at bottleneck steps.

Every rank growth preserves the forward function to machine precision (``U_new = 0``,
``G_new = 0``, ``scale_comp = sqrt(r_new / r_old)`` -> **zero loss spike**) and transfers
exact ``AdamW`` moments and ``ModelEMA`` shadow tensors in lockstep.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from morphodet.pde.operator import DampedWaveMorphoPDE, StepEpigeneticLoRA


@dataclass
class PlasticityEvent:
    """Structured record of one autonomous self-evolution event (for paper plots & analysis)."""

    epoch: int
    global_step: int
    phase: str  # "plastic" | "crystallized"
    trigger: str
    actions: List[str]
    step_ranks: List[int]
    steps_tuple: tuple[int, int, int]
    keep_ratio: float
    backbone_params: int
    est_detector_params: int
    envelope_budget: int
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
            if val.ndim == 1 or dim_to_resize == 0:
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
    """Function-preserving grow or energy-preserving prune of one ``StepEpigeneticLoRA``.

    Resizes ``v`` ([r, C_in]), ``u`` ([C_out, r]), and dynamic ``gene_gate`` ([r, hormone_dim], [r])
    simultaneously with exact zero-spike function preservation and AdamW moment transfer.
    """
    old_rank = lora.rank
    if new_rank == old_rank or new_rank < 0:
        return

    old_v = lora.v
    old_u = lora.u
    old_gate = lora.gene_gate
    device = old_v.device if old_v is not None else torch.device("cpu")
    dtype = old_v.dtype if old_v is not None else torch.float32

    if new_rank == 0:
        lora.rank = 0
        lora.register_parameter("v", None)
        lora.register_parameter("u", None)
        lora.gene_gate = None
        return

    new_v_data = torch.empty((new_rank, lora.in_channels), device=device, dtype=dtype)
    new_u_data = torch.zeros((lora.out_channels, new_rank), device=device, dtype=dtype)
    nn.init.kaiming_uniform_(new_v_data, a=math.sqrt(5))

    new_gate = nn.Linear(lora.hormone_dim, new_rank, bias=True, device=device, dtype=dtype)
    nn.init.zeros_(new_gate.weight)
    nn.init.zeros_(new_gate.bias)

    sel_idx: Optional[torch.Tensor] = None
    if old_rank > 0 and old_v is not None and old_u is not None:
        # Compensate 1/sqrt(r) scaling so (U_new diag(alpha) V_new)/sqrt(r_new) == old EXACTLY!
        scale_comp = math.sqrt(float(new_rank) / float(old_rank))
        if new_rank > old_rank:
            # Neurogenesis: exact function preservation (new U cols == 0, new gene_gate rows == 0 -> alpha=1)
            new_v_data[:old_rank].copy_(old_v)
            new_u_data[:, :old_rank].copy_(old_u * scale_comp)
            if old_gate is not None:
                new_gate.weight[:old_rank].copy_(old_gate.weight)
                new_gate.bias[:old_rank].copy_(old_gate.bias)
        else:
            # Synaptic Pruning: keep top-energy dynamic gene pathways
            if keep_indices is None:
                energies = lora.column_energies()
                sel_idx = torch.topk(energies, k=new_rank, largest=True).indices.sort().values
            else:
                sel_idx = keep_indices.to(device=device)
            new_v_data.copy_(old_v.index_select(0, sel_idx))
            new_u_data.copy_(old_u.index_select(1, sel_idx) * scale_comp)
            if old_gate is not None:
                new_gate.weight.copy_(old_gate.weight.index_select(0, sel_idx))
                new_gate.bias.copy_(old_gate.bias.index_select(0, sel_idx))

    new_v = nn.Parameter(new_v_data)
    new_u = nn.Parameter(new_u_data)
    lora.rank = new_rank
    lora.v = new_v
    lora.u = new_u
    lora.gene_gate = new_gate

    if optimizer is not None:
        if old_v is not None and old_u is not None:
            _replace_param_in_optimizer(optimizer, old_v, new_v, keep_indices=sel_idx, dim_to_resize=0)
            _replace_param_in_optimizer(optimizer, old_u, new_u, keep_indices=sel_idx, dim_to_resize=1)
        else:
            _register_new_params_in_optimizer(optimizer, [new_v, new_u])
        if old_gate is not None:
            _replace_param_in_optimizer(
                optimizer, old_gate.weight, new_gate.weight, keep_indices=sel_idx, dim_to_resize=0
            )
            _replace_param_in_optimizer(
                optimizer, old_gate.bias, new_gate.bias, keep_indices=sel_idx, dim_to_resize=0
            )
        else:
            _register_new_params_in_optimizer(optimizer, [new_gate.weight, new_gate.bias])


class OntogeneticPlasticityController:
    """Autonomous Continuous Intra-Epoch ALife Self-Evolution Controller."""

    def __init__(
        self,
        total_epochs: int,
        max_detector_params: int,
        total_steps: int = 0,
        warmup_steps: int = 0,
        refractory_steps: int = 0,
        grace_steps: int = 0,
        plateau_rel_thresh: float = 0.008,
        min_rank: int = 4,
        max_rank: int = 36,
        rank_delta: int = 4,
        max_coarse_steps: int = 6,
        max_macro_steps: int = 4,
        prune_energy_ratio: float = 0.20,
        grow_util_thresh: float = 0.80,
        sat_trigger_thresh: float = 0.96,
        residual_grow_thresh: float = 0.18,
        milestones: Optional[Sequence[int]] = None,
    ) -> None:
        self.total_epochs = max(1, int(total_epochs))
        self.max_detector_params = int(max_detector_params)
        self.total_steps = max(0, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.plateau_rel_thresh = float(plateau_rel_thresh)

        # Continuous intra-epoch mode when total_steps > 0 and milestones is not forced
        self.continuous_mode = (self.total_steps > 0) and (milestones is None)
        if self.total_steps > 0:
            self.crystallize_step = max(self.warmup_steps + 1, int(round(self.total_steps * 0.60)))
            self.refractory_steps = (
                int(refractory_steps)
                if refractory_steps > 0
                else max(1, min(2000, max(1, self.total_steps // 20)))
            )
            self.grace_steps = (
                int(grace_steps) if grace_steps > 0 else max(self.refractory_steps, int(round(self.refractory_steps * 1.5)))
            )
            # Dual-timescale EMA windows auto-scaled for both real ImageNet & tiny unit tests
            self._fast_window = max(4.0, min(200.0, self.total_steps / 80.0))
            self._slow_window = max(12.0, min(1000.0, self.total_steps / 16.0))
        else:
            self.crystallize_step = 0
            self.refractory_steps = max(1, int(refractory_steps)) if refractory_steps > 0 else 1
            self.grace_steps = max(1, int(grace_steps)) if grace_steps > 0 else 1
            self._fast_window = 20.0
            self._slow_window = 100.0

        self.min_rank = int(min_rank)
        self.max_rank = int(max_rank)
        self.rank_delta = int(rank_delta)
        self.max_coarse_steps = int(max_coarse_steps)
        self.max_macro_steps = int(max_macro_steps)
        self.prune_energy_ratio = float(prune_energy_ratio)
        self.grow_util_thresh = float(grow_util_thresh)
        self.sat_trigger_thresh = float(sat_trigger_thresh)
        self.residual_grow_thresh = float(residual_grow_thresh)

        # Optional fixed-epoch fallback (for CVPR ablation: Fixed Milestones vs Continuous Intra-Epoch)
        if milestones is not None:
            self.milestones = sorted(set(int(m) for m in milestones if 1 <= m <= total_epochs))
        elif not self.continuous_mode:
            fracs = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
            self.milestones = sorted(
                set(max(1, int(round(total_epochs * f))) for f in fracs if int(round(total_epochs * f)) < total_epochs)
            )
        else:
            self.milestones = []

        self.crystallize_epoch = max(self.milestones) if self.milestones else int(round(total_epochs * 0.60))
        self.history: List[PlasticityEvent] = []

        # Continuous homeostatic state
        self._initial_det_params: Optional[int] = None
        self._last_evolve_step: int = -10**9
        self._step_last_grown: Dict[int, int] = {}
        self._loss_fast: Optional[float] = None
        self._loss_slow: Optional[float] = None
        self._loss_obs_count: int = 0
        self._crystallized: bool = False

        # Telemetry ring buffers
        self._coarse_res: List[float] = []
        self._macro_res: List[float] = []
        self._amr_cov: List[float] = []

    def state_dict(self) -> Dict[str, Any]:
        return {
            "initial_det_params": self._initial_det_params,
            "last_evolve_step": self._last_evolve_step,
            "step_last_grown": {str(k): int(v) for k, v in self._step_last_grown.items()},
            "loss_fast": self._loss_fast,
            "loss_slow": self._loss_slow,
            "loss_obs_count": self._loss_obs_count,
            "crystallized": self._crystallized,
            "history": [asdict(ev) for ev in self.history],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._initial_det_params = state.get("initial_det_params")
        self._last_evolve_step = int(state.get("last_evolve_step", -10**9))
        self._step_last_grown = {int(k): int(v) for k, v in state.get("step_last_grown", {}).items()}
        self._loss_fast = state.get("loss_fast")
        self._loss_slow = state.get("loss_slow")
        self._loss_obs_count = int(state.get("loss_obs_count", 0))
        self._crystallized = bool(state.get("crystallized", False))
        self.history = [
            PlasticityEvent(
                **{
                    **ev,
                    "steps_tuple": tuple(ev["steps_tuple"]),
                }
            )
            for ev in state.get("history", [])
        ]

    def reset_epoch_telemetry(self) -> None:
        self._coarse_res.clear()
        self._macro_res.clear()
        self._amr_cov.clear()

    def record_telemetry(self, telemetry: Dict[str, float]) -> None:
        if "coarse_residual" in telemetry:
            self._coarse_res.append(float(telemetry["coarse_residual"]))
            if len(self._coarse_res) > 32:
                self._coarse_res.pop(0)
        if "macro_residual" in telemetry:
            self._macro_res.append(float(telemetry["macro_residual"]))
            if len(self._macro_res) > 32:
                self._macro_res.pop(0)
        if "amr_coverage" in telemetry:
            self._amr_cov.append(float(telemetry["amr_coverage"]))
            if len(self._amr_cov) > 32:
                self._amr_cov.pop(0)

    def record_step_loss(self, loss_value: float, num_steps: int = 1) -> None:
        """Update dual-timescale EMA loss sensors (pure Python float arithmetic, 0 GPU sync)."""
        if not math.isfinite(loss_value):
            return
        self._loss_obs_count += max(1, int(num_steps))
        if self._loss_fast is None or self._loss_slow is None:
            self._loss_fast = float(loss_value)
            self._loss_slow = float(loss_value)
            return
        dt = float(max(1, int(num_steps)))
        af = 1.0 - math.exp(-dt / self._fast_window)
        as_ = 1.0 - math.exp(-dt / self._slow_window)
        self._loss_fast = (1.0 - af) * self._loss_fast + af * float(loss_value)
        self._loss_slow = (1.0 - as_) * self._loss_slow + as_ * float(loss_value)

    def should_collect_telemetry(self, global_step: int) -> bool:
        """Sample telemetry only right before a refractory check opens (<0.5% overhead!)."""
        if not self.continuous_mode or self._crystallized:
            return False
        if global_step < self.warmup_steps or global_step > self.crystallize_step:
            return False
        steps_since = global_step - self._last_evolve_step
        if self._last_evolve_step < 0:
            # Collect right before first eligible check after warmup
            return global_step >= max(self.warmup_steps, self.warmup_steps + self.refractory_steps - 12)
        return steps_since >= max(0, self.refractory_steps - 12)

    def _current_envelope_budget(self, global_step: int, initial_params: int) -> int:
        """Law 3: Concave biological growth envelope unlocking headroom smoothly across Critical Period."""
        if not self.continuous_mode or self.crystallize_step <= self.warmup_steps:
            return self.max_detector_params
        progress = float(global_step - self.warmup_steps) / float(max(1, self.crystallize_step - self.warmup_steps))
        progress = min(1.0, max(0.0, progress))
        headroom = max(0, self.max_detector_params - initial_params)
        return min(self.max_detector_params, int(initial_params + headroom * (progress**0.75)))

    @staticmethod
    def _estimate_rank_delta_params(pde: DampedWaveMorphoPDE, delta_rank: int) -> int:
        """Exact parameter cost of adding ``delta_rank`` dynamic gene slots (v + u + gene_gate)."""
        c = pde.channels
        h = pde.reaction.hidden
        hm = pde.reaction.hormone_dim
        per_rank_in = c + (2 * h) + hm + 1
        per_rank_out = h + c + hm + 1
        return delta_rank * (per_rank_in + per_rank_out)

    def _estimate_step_params(self, pde: DampedWaveMorphoPDE, rank: int) -> int:
        # diff_scale (C) + AdaGN gamma/beta (2C) + dynamic epi_in/out + damping + dt
        return 3 * pde.channels + self._estimate_rank_delta_params(pde, rank) + 2

    def _run_surgery(
        self,
        epoch: int,
        global_step: int,
        trigger: str,
        budget_cap: int,
        is_crystallizing: bool,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ema: Optional[Any],
    ) -> PlasticityEvent:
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

        cur_det_params = model.estimated_detector_params()  # type: ignore[attr-defined]

        # ------------------------------------------------------------------
        # 1. SYNAPTIC PRUNING (respects newborn grace period -> no infanticide!)
        # ------------------------------------------------------------------
        for t_idx in range(pde.num_steps):
            last_grown = self._step_last_grown.get(t_idx, -10**9)
            if self.continuous_mode and (global_step - last_grown) < self.grace_steps:
                continue
            lo_in = pde.reaction.epi_in[t_idx]
            lo_out = pde.reaction.epi_out[t_idx]
            r_cur = lo_in.rank
            if r_cur - self.rank_delta < self.min_rank:
                continue
            e_in = lo_in.column_energies()
            e_out = lo_out.column_energies()
            if e_in.numel() != r_cur or e_out.numel() != r_cur:
                continue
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
                actions.append(f"prune_gene(t={t_idx}: {r_cur}->{r_new})")

        # ------------------------------------------------------------------
        # 2. NEUROGENESIS (spawn new dynamic gene experts at bottleneck steps!)
        # ------------------------------------------------------------------
        ranked_steps = sorted(range(pde.num_steps), key=lambda i: utils_before[i], reverse=True)
        grew_count = 0
        for t_idx in ranked_steps:
            if grew_count >= 2:
                break
            if utils_before[t_idx] < self.grow_util_thresh:
                continue
            r_cur = pde.reaction.epi_in[t_idx].rank
            if r_cur + self.rank_delta > self.max_rank:
                continue
            cost = self._estimate_rank_delta_params(pde, self.rank_delta)
            if cur_det_params + cost > budget_cap:
                continue

            r_new = r_cur + self.rank_delta
            _resize_lora_module(pde.reaction.epi_in[t_idx], r_new, optimizer=optimizer)
            _resize_lora_module(pde.reaction.epi_out[t_idx], r_new, optimizer=optimizer)
            if ema_pde is not None:
                _resize_lora_module(ema_pde.reaction.epi_in[t_idx], r_new, optimizer=None)
                _resize_lora_module(ema_pde.reaction.epi_out[t_idx], r_new, optimizer=None)
            cur_det_params += cost
            grew_count += 1
            self._step_last_grown[t_idx] = global_step
            actions.append(f"grow_gene(t={t_idx}: {r_cur}->{r_new}, util={utils_before[t_idx]:.2f})")

        # ------------------------------------------------------------------
        # 3. EQUILIBRIUM-DRIVEN DEPTH GROWTH (insert 1 step if PDE residual high)
        # ------------------------------------------------------------------
        cfg = model.config  # type: ignore[attr-defined]
        step_rank_init = max(self.min_rank, cfg.base_rank // 2)
        step_cost = self._estimate_step_params(pde, step_rank_init)

        if (
            mean_c_res > self.residual_grow_thresh
            and cfg.coarse_steps < self.max_coarse_steps
            and cur_det_params + step_cost <= budget_cap
        ):
            ins_idx = cfg.coarse_steps
            new_p = pde.insert_developmental_step(ins_idx, rank=step_rank_init)
            _register_new_params_in_optimizer(optimizer, new_p)
            cfg.coarse_steps += 1
            if ema_pde is not None and ema_model is not None:
                ema_pde.insert_developmental_step(ins_idx, rank=step_rank_init)
                ema_model.config.coarse_steps = cfg.coarse_steps
            cur_det_params += step_cost
            # Shift recorded growth timestamps for steps after ins_idx and protect newborn step
            self._step_last_grown = {
                (k + 1 if k >= ins_idx else k): v for k, v in self._step_last_grown.items()
            }
            self._step_last_grown[ins_idx] = global_step
            actions.append(f"grow_coarse_depth({cfg.coarse_steps-1}->{cfg.coarse_steps}, res={mean_c_res:.3f})")
        elif (
            cfg.macro_steps > 0
            and mean_m_res > self.residual_grow_thresh
            and cfg.macro_steps < self.max_macro_steps
            and cur_det_params + step_cost <= budget_cap
        ):
            ins_idx = cfg.coarse_steps + cfg.macro_steps
            new_p = pde.insert_developmental_step(ins_idx, rank=step_rank_init)
            _register_new_params_in_optimizer(optimizer, new_p)
            cfg.macro_steps += 1
            if ema_pde is not None and ema_model is not None:
                ema_pde.insert_developmental_step(ins_idx, rank=step_rank_init)
                ema_model.config.macro_steps = cfg.macro_steps
            cur_det_params += step_cost
            self._step_last_grown = {
                (k + 1 if k >= ins_idx else k): v for k, v in self._step_last_grown.items()
            }
            self._step_last_grown[ins_idx] = global_step
            actions.append(f"grow_macro_depth({cfg.macro_steps-1}->{cfg.macro_steps}, res={mean_m_res:.3f})")

        # ------------------------------------------------------------------
        # 4. METABOLIC AMR HOMEOSTASIS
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

        cfg.step_ranks = pde.current_step_ranks()
        if ema_model is not None:
            ema_model.config.step_ranks = list(cfg.step_ranks)

        if not actions:
            actions.append("homeostasis_stable")

        self._last_evolve_step = global_step
        self.reset_epoch_telemetry()
        if is_crystallizing:
            self._crystallized = True

        event = PlasticityEvent(
            epoch=epoch,
            global_step=global_step,
            phase="crystallized" if is_crystallizing else "plastic",
            trigger=trigger,
            actions=actions,
            step_ranks=list(cfg.step_ranks),
            steps_tuple=(cfg.coarse_steps, cfg.macro_steps, cfg.fine_steps),
            keep_ratio=float(cfg.keep_ratio),
            backbone_params=model.backbone_parameter_count(),  # type: ignore[attr-defined]
            est_detector_params=model.estimated_detector_params(),  # type: ignore[attr-defined]
            envelope_budget=budget_cap,
            mean_coarse_residual=mean_c_res,
            mean_macro_residual=mean_m_res,
            mean_amr_coverage=mean_cov,
            step_utilizations=[round(u, 3) for u in utils_before],
        )
        self.history.append(event)
        return event

    def maybe_evolve_step(
        self,
        global_step: int,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ema: Optional[Any] = None,
    ) -> Optional[PlasticityEvent]:
        """Autonomous intra-epoch self-evolution check driven by Dual-EMA loss & spectral stress."""
        if not self.continuous_mode or self._crystallized:
            return None
        if self._initial_det_params is None:
            self._initial_det_params = int(model.estimated_detector_params())  # type: ignore[attr-defined]
        if global_step < self.warmup_steps:
            return None

        # Final crystallization when entering Maturation phase (final 40% of training)
        if global_step >= self.crystallize_step:
            return self._run_surgery(
                epoch=epoch,
                global_step=global_step,
                trigger="maturation_crystallization",
                budget_cap=self.max_detector_params,
                is_crystallizing=True,
                model=model,
                optimizer=optimizer,
                ema=ema,
            )

        # Law 1: Enforce biological refractory window between intra-epoch surgeries
        min_first = self.warmup_steps + self.refractory_steps
        if self._last_evolve_step < 0:
            if global_step < min_first:
                return None
        elif (global_step - self._last_evolve_step) < self.refractory_steps:
            return None

        # Law 2: Sense Dual-EMA loss plateau OR high spectral saturation
        trigger: Optional[str] = None
        if self._loss_fast is not None and self._loss_slow is not None and self._loss_obs_count >= self._fast_window:
            rel_improve = (self._loss_slow - self._loss_fast) / max(abs(self._loss_slow), 1e-6)
            if rel_improve < self.plateau_rel_thresh:
                trigger = f"dual_ema_plateau(rel={rel_improve:.4f})"

        if trigger is None:
            pde: DampedWaveMorphoPDE = model.pde  # type: ignore[attr-defined]
            max_util = max(
                (
                    0.5 * (m_in.effective_rank_utilization() + m_out.effective_rank_utilization())
                    for m_in, m_out in zip(pde.reaction.epi_in, pde.reaction.epi_out)
                ),
                default=0.0,
            )
            env_budget = self._current_envelope_budget(global_step, self._initial_det_params)
            cur_p = int(model.estimated_detector_params())  # type: ignore[attr-defined]
            rank_cost = self._estimate_rank_delta_params(pde, self.rank_delta)
            if max_util >= self.sat_trigger_thresh and (cur_p + rank_cost <= env_budget):
                trigger = f"spectral_saturation(util={max_util:.2f})"

        if trigger is None:
            return None

        env_budget = self._current_envelope_budget(global_step, self._initial_det_params)
        return self._run_surgery(
            epoch=epoch,
            global_step=global_step,
            trigger=trigger,
            budget_cap=env_budget,
            is_crystallizing=False,
            model=model,
            optimizer=optimizer,
            ema=ema,
        )

    def maybe_evolve(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ema: Optional[Any] = None,
    ) -> Optional[PlasticityEvent]:
        """Epoch-milestone fallback (used only when explicit ``milestones`` are passed for ablation)."""
        if epoch not in self.milestones:
            return None
        return self._run_surgery(
            epoch=epoch,
            global_step=epoch,
            trigger=f"fixed_milestone(ep={epoch})",
            budget_cap=self.max_detector_params,
            is_crystallizing=(epoch >= self.crystallize_epoch),
            model=model,
            optimizer=optimizer,
            ema=ema,
        )

    def save_history(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([asdict(ev) for ev in self.history], indent=2),
            encoding="utf-8",
        )
