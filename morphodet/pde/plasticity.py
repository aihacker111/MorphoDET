"""Continuous Multi-Scale Ontogenetic Plasticity with Exact SVD & Orthogonal Neurogenesis.

Operates continuously inside training epochs across ALL 4 Renormalization-Group PDE scales
(Omega_4, Omega_8, Omega_16, Omega_32) under four formal mathematical/biological laws:

1. **Eckart-Young-Mirsky Exact SVD Spectrum**:
   Measures true Roy-Vetterli effective rank ``exp(H(sigma)) / r`` via exact QR-SVD on each
   ``StepEpigeneticLoRA`` (never fooled by collinear duplicate columns!).
2. **Orthogonal Neurogenesis (Stiefel Complement Growth)**:
   Projects newborn dynamic gene rows ``V_new`` onto the exact orthogonal complement
   ``(I - Q_V Q_V^T)`` of existing ``V_old``, with ``U_new = 0``, ``G_new = 0``, and
   ``scale_comp = sqrt(r_new / r_old)`` -> **zero loss spike (<1e-5)** AND **strictly
   orthogonal newborn genes** from step 0!
3. **Dual-Timescale EMA Stress Trigger + Refractory & Grace Windows**:
   Senses true learning plateaus (``loss_fast`` vs ``loss_slow``) or SVD saturation without
   batch noise, while protecting newborn genes during their maturation grace period.
4. **Metabolic Growth Envelope & Strict Total-Parameter Conservation**:
   Smoothly unlocks parameter headroom up to ``max_total_params`` (e.g. ``<= 1.20M`` total
   ImageNet params including the 1000-class head!), continuously recycling pruned genes from
   any scale into bottleneck scales while transferring exact ``AdamW`` & ``ModelEMA`` state.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from morphodet.pde.operator import DampedWaveMorphoPDE, NonLocalChemotaxis, StepEpigeneticLoRA


@dataclass
class PlasticityEvent:
    """Structured record of one autonomous multi-scale self-evolution event."""

    epoch: int
    global_step: int
    phase: str  # "plastic" | "crystallized"
    trigger: str
    actions: List[str]
    stage_step_ranks: List[List[int]]
    stage_steps: List[int]
    backbone_params: int
    total_params: int
    envelope_budget: int
    stage_residuals: List[float]
    max_svd_util: float
    nonlocal_ranks: List[int] = field(default_factory=list)
    gflops: float = 0.0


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


def _remove_params_from_optimizer(
    optimizer: torch.optim.Optimizer,
    removed_params: Sequence[nn.Parameter],
) -> None:
    """Safely detach pruned developmental step parameters from optimizer & state."""
    if not removed_params:
        return
    rem_ids = {id(p) for p in removed_params}
    for group in optimizer.param_groups:
        group["params"] = [p for p in group["params"] if id(p) not in rem_ids]
    for p in removed_params:
        optimizer.state.pop(p, None)


@torch.no_grad()
def _orthogonal_complement_rows(
    old_v: torch.Tensor,
    num_new: int,
) -> torch.Tensor:
    """Sample ``num_new`` fresh rows strictly orthogonal to existing rows of ``old_v``.

    Uses thin QR of ``old_v^T = Q_v R_v`` and projects candidates via ``(I - Q_v Q_v^T)``,
    rescaling each newborn row to match Kaiming uniform norm.
    """
    r_old, c_in = old_v.shape
    cand = torch.empty((num_new, c_in), device=old_v.device, dtype=torch.float32)
    nn.init.kaiming_uniform_(cand, a=math.sqrt(5))
    target_norm = cand.norm(dim=1, keepdim=True).clamp(min=1e-4)

    if r_old > 0 and r_old < c_in:
        q_v, _ = torch.linalg.qr(old_v.float().t(), mode="reduced")  # [c_in, r_old]
        # Project out existing subspace twice (modified Gram-Schmidt accuracy)
        proj = cand - (cand @ q_v) @ q_v.t()
        proj = proj - (proj @ q_v) @ q_v.t()
        # Orthonormalize newborn rows among themselves if num_new <= c_in - r_old
        if num_new <= c_in - r_old:
            q_new, _ = torch.linalg.qr(proj.t(), mode="reduced")  # [c_in, num_new]
            proj = q_new.t()
        proj_norm = proj.norm(dim=1, keepdim=True)
        valid = proj_norm > 1e-5
        cand = torch.where(valid, proj / proj_norm.clamp(min=1e-5) * target_norm, cand)

    return cand.to(dtype=old_v.dtype)


@torch.no_grad()
def _resize_lora_module(
    lora: StepEpigeneticLoRA,
    new_rank: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    keep_indices: Optional[torch.Tensor] = None,
) -> None:
    """Orthogonal zero-spike Neurogenesis or energy-preserving Pruning of ``StepEpigeneticLoRA``."""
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
        # Exact 1/sqrt(r) compensation -> (U_new diag(alpha) V_new)/sqrt(r_new) == old to <1e-5!
        scale_comp = math.sqrt(float(new_rank) / float(old_rank))
        if new_rank > old_rank:
            # Orthogonal Neurogenesis: copy old genes, initialize newborn V strictly orthogonal!
            new_v_data[:old_rank].copy_(old_v)
            new_v_data[old_rank:].copy_(_orthogonal_complement_rows(old_v, new_rank - old_rank))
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


@torch.no_grad()
def _resize_nonlocal_module(
    nl_op: NonLocalChemotaxis,
    new_rank: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    keep_indices: Optional[torch.Tensor] = None,
) -> None:
    """Zero-shock Orthogonal Neurogenesis or energy-preserving Pruning for ``NonLocalChemotaxis``."""
    old_rank = nl_op.rank
    if new_rank == old_rank or new_rank < 0:
        return

    old_q, old_k, old_v, old_g, old_o = (
        nl_op.q_proj,
        nl_op.k_proj,
        nl_op.v_proj,
        nl_op.mode_gate,
        nl_op.out_proj,
    )
    device = old_v.device if old_v is not None else nl_op.log_temp.device
    dtype = old_v.dtype if old_v is not None else nl_op.log_temp.dtype

    if new_rank == 0:
        nl_op.rank = 0
        for name, old_p in (
            ("q_proj", old_q),
            ("k_proj", old_k),
            ("v_proj", old_v),
            ("mode_gate", old_g),
            ("out_proj", old_o),
        ):
            nl_op.register_parameter(name, None)
            if optimizer is not None and old_p is not None:
                _remove_params_from_optimizer(optimizer, [old_p])
        return

    nh = max(1, nl_op.num_heads)
    if new_rank % nh != 0:
        new_rank = max(nh, int(round(new_rank / nh)) * nh)
    if new_rank == old_rank:
        return

    new_q_d = torch.empty((new_rank, nl_op.channels), device=device, dtype=dtype)
    new_k_d = torch.empty((new_rank, nl_op.channels), device=device, dtype=dtype)
    new_v_d = torch.empty((new_rank, nl_op.channels), device=device, dtype=dtype)
    new_g_d = torch.zeros((new_rank,), device=device, dtype=dtype)
    new_o_d = torch.zeros((nl_op.channels, new_rank), device=device, dtype=dtype)
    nn.init.kaiming_uniform_(new_q_d, a=math.sqrt(5))
    nn.init.kaiming_uniform_(new_k_d, a=math.sqrt(5))
    nn.init.kaiming_uniform_(new_v_d, a=math.sqrt(5))

    sel_idx: Optional[torch.Tensor] = None
    grow_dst_idx: Optional[torch.Tensor] = None
    if old_rank > 0 and old_q is not None and old_k is not None and old_v is not None and old_o is not None:
        old_rh = old_rank // nh
        new_rh = new_rank // nh
        # Exact 1/r_h scale compensation per head -> <1e-6 zero-shock function preservation!
        scale_comp = float(new_rh) / float(old_rh)
        if new_rank > old_rank:
            dn_h = new_rh - old_rh
            dst_parts = []
            for h in range(nh):
                o0, o1 = h * old_rh, (h + 1) * old_rh
                n0, n1, n2 = h * new_rh, h * new_rh + old_rh, (h + 1) * new_rh
                dst_parts.append(torch.arange(n0, n1, device=device))
                new_q_d[n0:n1].copy_(old_q[o0:o1])
                new_q_d[n1:n2].copy_(_orthogonal_complement_rows(old_q[o0:o1], dn_h))
                new_k_d[n0:n1].copy_(old_k[o0:o1])
                new_k_d[n1:n2].copy_(_orthogonal_complement_rows(old_k[o0:o1], dn_h))
                new_v_d[n0:n1].copy_(old_v[o0:o1])
                new_v_d[n1:n2].copy_(_orthogonal_complement_rows(old_v[o0:o1], dn_h))
                if old_g is not None:
                    new_g_d[n0:n1].copy_(old_g[o0:o1])
                else:
                    new_g_d[n0:n1].fill_(1.0)
                new_o_d[:, n0:n1].copy_(old_o[:, o0:o1] * scale_comp)
            grow_dst_idx = torch.cat(dst_parts, dim=0)
        else:
            if keep_indices is not None and keep_indices.numel() == new_rank:
                sel_idx = keep_indices.to(device=device)
            else:
                energies = nl_op.column_energies()
                kept = []
                for h in range(nh):
                    o0, o1 = h * old_rh, (h + 1) * old_rh
                    top_h = torch.topk(energies[o0:o1], k=new_rh, largest=True).indices.sort().values + o0
                    kept.append(top_h)
                sel_idx = torch.cat(kept, dim=0).to(device=device)
            new_q_d.copy_(old_q.index_select(0, sel_idx))
            new_k_d.copy_(old_k.index_select(0, sel_idx))
            new_v_d.copy_(old_v.index_select(0, sel_idx))
            if old_g is not None:
                new_g_d.copy_(old_g.index_select(0, sel_idx))
            else:
                new_g_d.fill_(1.0)
            new_o_d.copy_(old_o.index_select(1, sel_idx) * scale_comp)
    else:
        new_g_d.fill_(1.0)

    new_q = nn.Parameter(new_q_d)
    new_k = nn.Parameter(new_k_d)
    new_v = nn.Parameter(new_v_d)
    new_g = nn.Parameter(new_g_d)
    new_o = nn.Parameter(new_o_d)
    nl_op.rank = new_rank
    nl_op.q_proj = new_q
    nl_op.k_proj = new_k
    nl_op.v_proj = new_v
    nl_op.mode_gate = new_g
    nl_op.out_proj = new_o

    def _replace_with_head_map(old_p: nn.Parameter, new_p: nn.Parameter, dim_resize: int) -> None:
        assert optimizer is not None
        if grow_dst_idx is None:
            _replace_param_in_optimizer(optimizer, old_p, new_p, keep_indices=sel_idx, dim_to_resize=dim_resize)
            return
        # Remap AdamW momentum/variance cleanly per head when growing multi-head rank
        old_state = optimizer.state.pop(old_p, None)
        for group in optimizer.param_groups:
            for i, p in enumerate(group["params"]):
                if p is old_p:
                    group["params"][i] = new_p
                    break
        if not old_state:
            return
        new_state: Dict[str, Any] = {}
        for k, val in old_state.items():
            if not isinstance(val, torch.Tensor) or val.ndim == 0:
                new_state[k] = val.clone() if isinstance(val, torch.Tensor) else val
                continue
            buf = torch.zeros_like(new_p, dtype=val.dtype)
            idx_d = grow_dst_idx.to(device=val.device)
            if val.ndim == 1 or dim_resize == 0:
                buf.index_copy_(0, idx_d, val)
            else:
                buf.index_copy_(1, idx_d, val)
            new_state[k] = buf
        optimizer.state[new_p] = new_state

    if optimizer is not None:
        if old_q is not None and old_k is not None and old_v is not None and old_o is not None:
            _replace_with_head_map(old_q, new_q, 0)
            _replace_with_head_map(old_k, new_k, 0)
            _replace_with_head_map(old_v, new_v, 0)
            if old_g is not None:
                _replace_with_head_map(old_g, new_g, 0)
            else:
                _register_new_params_in_optimizer(optimizer, [new_g])
            _replace_with_head_map(old_o, new_o, 1)
        else:
            _register_new_params_in_optimizer(optimizer, [new_q, new_k, new_v, new_g, new_o])


class OntogeneticPlasticityController:
    """Autonomous Multi-Scale Continuous Intra-Epoch Self-Evolution Controller."""

    def __init__(
        self,
        total_epochs: int,
        max_total_params: int,
        total_steps: int = 0,
        warmup_steps: int = 0,
        refractory_steps: int = 0,
        grace_steps: int = 0,
        plateau_rel_thresh: float = 0.008,
        min_rank: int = 4,
        max_rank: int = 28,
        rank_delta: int = 4,
        min_stage_steps: Tuple[int, int, int, int] = (1, 1, 3, 3),
        max_stage_steps: Tuple[int, int, int, int] = (2, 3, 7, 6),
        min_nonlocal_rank: int = 8,
        max_nonlocal_ranks: Tuple[int, int, int, int] = (0, 0, 48, 64),
        nonlocal_delta: int = 8,
        max_gflops: float = 0.0,
        flops_penalty: float = 0.35,
        kleiber_lambda: float = 2.2,
        kleiber_gamma: float = 3.0,
        kleiber_flops_weight: float = 2.5,
        prune_energy_ratio: float = 0.08,
        grow_util_thresh: float = 0.80,
        sat_trigger_thresh: float = 0.88,
        residual_grow_thresh: float = 0.22,
        residual_prune_thresh: float = 0.008,
        baldwin_gate_thresh: float = 0.05,
        milestones: Optional[Sequence[int]] = None,
    ) -> None:
        self.total_epochs = max(1, int(total_epochs))
        self.max_total_params = int(max_total_params)
        self.max_gflops = float(max_gflops)
        self.flops_penalty = float(flops_penalty)
        self.kleiber_lambda = float(kleiber_lambda)
        self.kleiber_gamma = float(kleiber_gamma)
        self.kleiber_flops_weight = float(kleiber_flops_weight)
        self.total_steps = max(0, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.plateau_rel_thresh = float(plateau_rel_thresh)

        self.continuous_mode = (self.total_steps > 0) and (milestones is None)
        if self.total_steps > 0:
            self.crystallize_step = max(self.warmup_steps + 1, int(round(self.total_steps * 0.60)))
            self.refractory_steps = (
                int(refractory_steps)
                if refractory_steps > 0
                else max(1, min(12500, max(1, self.total_steps // 60)))
            )
            self.grace_steps = (
                int(grace_steps)
                if grace_steps > 0
                else max(self.refractory_steps * 2, 1)
            )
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
        self.min_stage_steps = tuple(int(x) for x in min_stage_steps)
        self.max_stage_steps = tuple(int(x) for x in max_stage_steps)
        self.min_nonlocal_rank = int(min_nonlocal_rank)
        self.max_nonlocal_ranks = tuple(int(x) for x in max_nonlocal_ranks)
        self.nonlocal_delta = int(nonlocal_delta)
        self.prune_energy_ratio = float(prune_energy_ratio)
        self.grow_util_thresh = float(grow_util_thresh)
        self.sat_trigger_thresh = float(sat_trigger_thresh)
        self.residual_grow_thresh = float(residual_grow_thresh)
        self.residual_prune_thresh = float(residual_prune_thresh)
        self.baldwin_gate_thresh = float(baldwin_gate_thresh)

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
        self._initial_total_params: Optional[int] = None
        self._initial_gflops: Optional[float] = None
        self._last_evolve_step: int = -10**9
        self._step_last_grown: Dict[Tuple[int, int], int] = {}
        self._step_last_pruned: Dict[Tuple[int, int], int] = {}
        self._nl_last_grown: Dict[int, int] = {}
        self._nl_last_pruned: Dict[int, int] = {}
        self._stage_last_depth_change: Dict[int, int] = {}
        self._loss_fast: Optional[float] = None
        self._loss_slow: Optional[float] = None
        self._loss_obs_count: int = 0
        self._crystallized: bool = False

        # Per-stage residual telemetry buffers (4 scales)
        self._stage_res: List[List[float]] = [[] for _ in range(4)]

    @property
    def max_detector_params(self) -> int:
        return self.max_total_params

    def state_dict(self) -> Dict[str, Any]:
        return {
            "initial_total_params": self._initial_total_params,
            "initial_gflops": self._initial_gflops,
            "last_evolve_step": self._last_evolve_step,
            "step_last_grown": {f"{s}:{t}": int(v) for (s, t), v in self._step_last_grown.items()},
            "step_last_pruned": {f"{s}:{t}": int(v) for (s, t), v in self._step_last_pruned.items()},
            "nl_last_grown": {str(s): int(v) for s, v in self._nl_last_grown.items()},
            "nl_last_pruned": {str(s): int(v) for s, v in self._nl_last_pruned.items()},
            "stage_last_depth_change": {str(s): int(v) for s, v in self._stage_last_depth_change.items()},
            "loss_fast": self._loss_fast,
            "loss_slow": self._loss_slow,
            "loss_obs_count": self._loss_obs_count,
            "crystallized": self._crystallized,
            "history": [asdict(ev) for ev in self.history],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._initial_total_params = state.get("initial_total_params")
        self._initial_gflops = state.get("initial_gflops")
        self._last_evolve_step = int(state.get("last_evolve_step", -10**9))
        slg = state.get("step_last_grown", {})
        self._step_last_grown = {}
        for k, v in slg.items():
            parts = str(k).split(":")
            if len(parts) == 2:
                self._step_last_grown[(int(parts[0]), int(parts[1]))] = int(v)
        slp = state.get("step_last_pruned", {})
        self._step_last_pruned = {}
        for k, v in slp.items():
            parts = str(k).split(":")
            if len(parts) == 2:
                self._step_last_pruned[(int(parts[0]), int(parts[1]))] = int(v)
        self._nl_last_grown = {int(k): int(v) for k, v in state.get("nl_last_grown", {}).items()}
        self._nl_last_pruned = {int(k): int(v) for k, v in state.get("nl_last_pruned", {}).items()}
        self._stage_last_depth_change = {
            int(k): int(v) for k, v in state.get("stage_last_depth_change", {}).items()
        }
        self._loss_fast = state.get("loss_fast")
        self._loss_slow = state.get("loss_slow")
        self._loss_obs_count = int(state.get("loss_obs_count", 0))
        self._crystallized = bool(state.get("crystallized", False))
        self.history = [PlasticityEvent(**ev) for ev in state.get("history", [])]

    def reset_epoch_telemetry(self) -> None:
        for buf in self._stage_res:
            buf.clear()

    def record_telemetry(self, telemetry: Dict[str, Any]) -> None:
        res_list = telemetry.get("stage_residuals")
        if isinstance(res_list, list):
            for s, val in enumerate(res_list[:4]):
                self._stage_res[s].append(float(val))
                if len(self._stage_res[s]) > 32:
                    self._stage_res[s].pop(0)

    def record_step_loss(self, loss_value: float, num_steps: int = 1) -> None:
        """Update dual-timescale EMA loss sensors (0 GPU sync)."""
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
        """Sample telemetry only right before a refractory check opens (<0.5% overhead)."""
        if not self.continuous_mode or self._crystallized:
            return False
        if global_step < self.warmup_steps or global_step > self.crystallize_step:
            return False
        if self._last_evolve_step < 0:
            return global_step >= max(self.warmup_steps, self.warmup_steps + self.refractory_steps - 10)
        return (global_step - self._last_evolve_step) >= max(0, self.refractory_steps - 10)

    def _current_envelope_budget(self, global_step: int, initial_params: int) -> int:
        """Concave biological growth envelope unlocking headroom smoothly up to max_total_params."""
        if not self.continuous_mode or self.crystallize_step <= self.warmup_steps:
            return self.max_total_params
        progress = float(global_step - self.warmup_steps) / float(max(1, self.crystallize_step - self.warmup_steps))
        progress = min(1.0, max(0.0, progress))
        headroom = max(0, self.max_total_params - initial_params)
        return min(self.max_total_params, int(initial_params + headroom * (progress**0.70)))

    @staticmethod
    def _estimate_rank_delta_params(pde: DampedWaveMorphoPDE, delta_rank: int) -> int:
        c = pde.channels
        h = pde.reaction.hidden
        hm = pde.reaction.hormone_dim
        per_rank_in = c + (2 * h) + hm + 1
        per_rank_out = h + c + hm + 1
        return delta_rank * (per_rank_in + per_rank_out)

    @staticmethod
    def _estimate_rank_delta_gflops(stage_idx: int, pde: DampedWaveMorphoPDE, delta_rank: int, img_size: int = 224) -> float:
        hw = (img_size / float(2 ** (stage_idx + 2))) ** 2
        c = pde.channels
        h = pde.reaction.hidden
        macs = delta_rank * ((c + 2 * h) + (h + c)) * hw
        return float(2.0 * macs / 1e9)

    @staticmethod
    def _estimate_nonlocal_delta_params(pde: DampedWaveMorphoPDE, delta_rank: int) -> int:
        return int((4 * pde.channels + 1) * delta_rank)

    @staticmethod
    def _estimate_nonlocal_delta_gflops(stage_idx: int, pde: DampedWaveMorphoPDE, delta_rank: int, img_size: int = 224) -> float:
        hw = (img_size / float(2 ** (stage_idx + 2))) ** 2
        c = pde.channels
        nh = max(1, pde.nonlocal_op.num_heads)
        r0 = pde.nonlocal_op.rank
        r1 = r0 + delta_rank
        d_macs = pde.num_steps * (4 * c * delta_rank * hw + (2.0 / nh) * (r1 * r1 - r0 * r0) * hw)
        return float(2.0 * d_macs / 1e9)

    def _estimate_step_params(self, pde: DampedWaveMorphoPDE, rank: int) -> int:
        c = pde.channels
        k = pde.diffusion.kernel_size
        # Includes per-step RepDepthwiseConv (k^2 + 3^2 + 2*BN) + AdaGN/scales + LoRA + CFL
        dw_p = c * (k * k + (9 if k > 3 else 0) + (4 if k > 3 else 2))
        return dw_p + 4 * c + self._estimate_rank_delta_params(pde, rank) + 2

    @staticmethod
    def _estimate_step_gflops(stage_idx: int, pde: DampedWaveMorphoPDE, rank: int, img_size: int = 224) -> float:
        hw = (img_size / float(2 ** (stage_idx + 2))) ** 2
        c = pde.channels
        h = pde.reaction.hidden
        k2 = pde.diffusion.kernel_size ** 2
        g = pde.diffusion.num_groups
        diff_calls = 2 if pde.use_strang else 1
        diff_macs = diff_calls * (c * k2 + g * 9) * hw
        nl_r = pde.nonlocal_op.rank
        nl_h = max(1, pde.nonlocal_op.num_heads)
        nl_macs = (4 * c * nl_r * hw + (2.0 / nl_h) * nl_r * nl_r * hw) if nl_r > 0 else 0.0
        react_macs = (c * 2 * h + h * c + rank * (c + 2 * h + h + c)) * hw
        return float(2.0 * (diff_macs + nl_macs + react_macs) / 1e9)

    def _kleiber_free_energy(
        self,
        utility: float,
        base_util: float,
        delta_params: int,
        delta_gflops: float,
        cur_params: int,
        birth_params: int,
        birth_gflops: float,
    ) -> float:
        """Kleiber Allometric Free-Energy Selection Law: ``dF(a) = G(a) - T(a | P, F)``.

        Positive ``dF > 0`` selects high-value mutations; as the organism grows, smooth
        allometric tax ``lambda_0 * (P/P_0)^gamma`` naturally drives ``dF <= 0`` without
        needing a brittle hard FLOPs wall!
        """
        gain = max(0.0, float(utility) - float(base_util))
        if self.kleiber_lambda <= 0.0:
            return gain
        size_ratio = max(1.0, float(cur_params) / float(max(1, birth_params)))
        rel_cost = (float(max(0, delta_params)) / float(max(1, birth_params))) + (
            self.kleiber_flops_weight * float(max(0.0, delta_gflops)) / float(max(1e-3, birth_gflops))
        )
        tax = self.kleiber_lambda * (size_ratio ** self.kleiber_gamma) * rel_cost
        return gain - tax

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
        stages: nn.ModuleList = model.stages  # type: ignore[attr-defined]
        ema_model = ema.ema if ema is not None else None
        ema_stages: Optional[nn.ModuleList] = getattr(ema_model, "stages", None) if ema_model is not None else None
        cfg = model.config  # type: ignore[attr-defined]

        has_res = [len(b) > 0 for b in self._stage_res]
        mean_res = [sum(b) / max(len(b), 1) if b else 0.0 for b in self._stage_res]
        cur_total = int(model.total_parameter_count())  # type: ignore[attr-defined]
        cur_gflops = float(model.estimate_gflops(224)) if hasattr(model, "estimate_gflops") else 0.55
        if self._initial_total_params is None:
            self._initial_total_params = cur_total
        if self._initial_gflops is None or self._initial_gflops <= 0.0:
            self._initial_gflops = max(0.05, cur_gflops)
        birth_params = int(self._initial_total_params)
        birth_gflops = float(self._initial_gflops)
        raw_gf_cap = self.max_gflops if self.max_gflops > 0.0 else float(getattr(cfg, "max_gflops", 0.0))
        gflops_cap = raw_gf_cap if raw_gf_cap > 0.0 else float("inf")

        # Measure exact Eckart-Young-Mirsky SVD utilization & Kleiber Free-Energy across ALL slots
        svd_utils: List[Tuple[int, int, float, float]] = []
        for s_idx, pde in enumerate(stages):
            dp = self._estimate_rank_delta_params(pde, self.rank_delta)
            dgf = self._estimate_rank_delta_gflops(s_idx, pde, self.rank_delta)
            for t_idx in range(pde.num_steps):
                u_val = 0.5 * (
                    pde.reaction.epi_in[t_idx].effective_rank_utilization()
                    + pde.reaction.epi_out[t_idx].effective_rank_utilization()
                )
                fe = self._kleiber_free_energy(
                    u_val, self.grow_util_thresh, dp, dgf, cur_total, birth_params, birth_gflops
                )
                svd_utils.append((s_idx, t_idx, u_val, fe))
        max_util = max((u for _, _, u, _ in svd_utils), default=0.0)

        actions: List[str] = []
        pruned_this_event: set[Tuple[int, int]] = set()
        nl_pruned_this_event: set[int] = set()

        # ------------------------------------------------------------------
        # 1. SYNAPTIC PRUNING across all 4 scales (respects newborn grace period)
        # ------------------------------------------------------------------
        for s_idx, pde in enumerate(stages):
            for t_idx in range(pde.num_steps):
                last_g = self._step_last_grown.get((s_idx, t_idx), -10**9)
                if self.continuous_mode and (global_step - last_g) < self.grace_steps:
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
                    if ema_stages is not None:
                        _resize_lora_module(
                            ema_stages[s_idx].reaction.epi_in[t_idx], r_new, optimizer=None, keep_indices=keep_idx
                        )
                        _resize_lora_module(
                            ema_stages[s_idx].reaction.epi_out[t_idx], r_new, optimizer=None, keep_indices=keep_idx
                        )
                    cur_total -= self._estimate_rank_delta_params(pde, r_cur - r_new)
                    cur_gflops = max(0.0, cur_gflops - self._estimate_rank_delta_gflops(s_idx, pde, r_cur - r_new))
                    pruned_this_event.add((s_idx, t_idx))
                    self._step_last_pruned[(s_idx, t_idx)] = global_step
                    actions.append(f"prune(s{s_idx}.t{t_idx}:{r_cur}->{r_new})")

        # ------------------------------------------------------------------
        # 1B. BI-DIRECTIONAL DEPTH PRUNING (reclaim redundant steps after 25% maturation)
        # ------------------------------------------------------------------
        allow_depth_prune = (not self.continuous_mode) or (global_step >= int(round(self.total_steps * 0.25)))
        for s_idx in ((1, 2, 3) if allow_depth_prune else ()):
            if not has_res[s_idx] or mean_res[s_idx] >= self.residual_prune_thresh:
                continue
            if cfg.stage_steps[s_idx] <= self.min_stage_steps[s_idx]:
                continue
            last_dc = self._stage_last_depth_change.get(s_idx, -10**9)
            if self.continuous_mode and (global_step - last_dc) < self.grace_steps:
                continue
            pde = stages[s_idx]
            rem_idx = pde.num_steps - 1
            rem_r = pde.reaction.epi_in[rem_idx].rank
            freed_p = self._estimate_step_params(pde, rem_r)
            freed_gf = self._estimate_step_gflops(s_idx, pde, rem_r)
            rem_params = pde.remove_developmental_step(rem_idx)
            if rem_params:
                _remove_params_from_optimizer(optimizer, rem_params)
                cfg.stage_steps[s_idx] -= 1
                if ema_stages is not None and ema_model is not None:
                    ema_stages[s_idx].remove_developmental_step(rem_idx)
                    ema_model.config.stage_steps[s_idx] = cfg.stage_steps[s_idx]
                cur_total -= freed_p
                cur_gflops = max(0.0, cur_gflops - freed_gf)
                self._stage_last_depth_change[s_idx] = global_step
                actions.append(
                    f"prune_depth(s{s_idx}:{cfg.stage_steps[s_idx]+1}->{cfg.stage_steps[s_idx]}, res={mean_res[s_idx]:.3f})"
                )
                break

        # ------------------------------------------------------------------
        # 2. KLEIBER FREE-ENERGY ORTHOGONAL NEUROGENESIS (dF = G - T > 0)
        #    Self-limiting without hard FLOPs walls; anti-ping-pong + Stage-3 reservation!
        # ------------------------------------------------------------------
        svd_utils.sort(key=lambda item: (round(item[3], 4), item[0]), reverse=True)
        grew_count = 0
        for s_idx, t_idx, u_val, _fe0 in svd_utils:
            if grew_count >= 2:
                break
            if t_idx >= stages[s_idx].num_steps:
                continue
            if u_val < self.grow_util_thresh:
                continue
            if (s_idx, t_idx) in pruned_this_event:
                continue
            last_p = self._step_last_pruned.get((s_idx, t_idx), -10**9)
            if self.continuous_mode and (global_step - last_p) < self.grace_steps:
                continue
            pde = stages[s_idx]
            r_cur = pde.reaction.epi_in[t_idx].rank
            if r_cur + self.rank_delta > self.max_rank:
                continue
            cost = self._estimate_rank_delta_params(pde, self.rank_delta)
            dgf = self._estimate_rank_delta_gflops(s_idx, pde, self.rank_delta)
            # Re-evaluate live Kleiber Free-Energy at current size cur_total
            fe_live = self._kleiber_free_energy(
                u_val, self.grow_util_thresh, cost, dgf, cur_total, birth_params, birth_gflops
            )
            if fe_live <= 0.0:
                continue
            if cur_gflops + dgf > gflops_cap:
                continue
            if cur_total + cost > budget_cap:
                if (
                    (not is_crystallizing)
                    and (u_val >= self.sat_trigger_thresh)
                    and (cur_total + cost <= self.max_total_params)
                ):
                    break
                continue

            r_new = r_cur + self.rank_delta
            _resize_lora_module(pde.reaction.epi_in[t_idx], r_new, optimizer=optimizer)
            _resize_lora_module(pde.reaction.epi_out[t_idx], r_new, optimizer=optimizer)
            if ema_stages is not None:
                _resize_lora_module(ema_stages[s_idx].reaction.epi_in[t_idx], r_new, optimizer=None)
                _resize_lora_module(ema_stages[s_idx].reaction.epi_out[t_idx], r_new, optimizer=None)
            cur_total += cost
            cur_gflops += dgf
            grew_count += 1
            self._step_last_grown[(s_idx, t_idx)] = global_step
            actions.append(f"orth_grow(s{s_idx}.t{t_idx}:{r_cur}->{r_new}, svd={u_val:.2f}, dF={fe_live:+.3f})")

        # ------------------------------------------------------------------
        # 2B. MULTI-HEAD NON-LOCAL CHEMOTAXIS EVOLUTION on Omega_16 & Omega_32
        # ------------------------------------------------------------------
        for s_idx in (3, 2):
            pde = stages[s_idx]
            nl_op = getattr(pde, "nonlocal_op", None)
            if nl_op is None or nl_op.rank == 0:
                continue
            last_nlg = self._nl_last_grown.get(s_idx, -10**9)
            if (not self.continuous_mode or (global_step - last_nlg) >= self.grace_steps) and (
                nl_op.rank - self.nonlocal_delta >= self.min_nonlocal_rank
            ):
                e_nl = nl_op.column_energies()
                if e_nl.numel() == nl_op.rank and float(e_nl.mean().item()) > 1e-8:
                    e_norm = e_nl / (e_nl.mean() + 1e-6)
                    weak_nl = int((e_norm < self.prune_energy_ratio).sum().item())
                    if weak_nl >= self.nonlocal_delta:
                        r_old = nl_op.rank
                        nh = max(1, nl_op.num_heads)
                        r_new = max(self.min_nonlocal_rank, r_old - self.nonlocal_delta)
                        old_rh = r_old // nh
                        new_rh = r_new // nh
                        keep_parts = [
                            torch.topk(e_norm[h * old_rh : (h + 1) * old_rh], k=new_rh, largest=True).indices.sort().values
                            + h * old_rh
                            for h in range(nh)
                        ]
                        keep_nl = torch.cat(keep_parts, dim=0)
                        _resize_nonlocal_module(nl_op, r_new, optimizer=optimizer, keep_indices=keep_nl)
                        if ema_stages is not None:
                            _resize_nonlocal_module(ema_stages[s_idx].nonlocal_op, r_new, optimizer=None, keep_indices=keep_nl)
                        cur_total -= self._estimate_nonlocal_delta_params(pde, r_old - r_new)
                        cur_gflops = max(0.0, cur_gflops - self._estimate_nonlocal_delta_gflops(s_idx, pde, r_old - r_new))
                        nl_pruned_this_event.add(s_idx)
                        self._nl_last_pruned[s_idx] = global_step
                        actions.append(f"nl_prune(s{s_idx}:{r_old}->{r_new})")

        nl_grew = False
        for s_idx in (3, 2):
            if nl_grew or s_idx in nl_pruned_this_event:
                continue
            pde = stages[s_idx]
            nl_op = getattr(pde, "nonlocal_op", None)
            if nl_op is None or self.max_nonlocal_ranks[s_idx] <= 0:
                continue
            last_nlp = self._nl_last_pruned.get(s_idx, -10**9)
            if self.continuous_mode and (global_step - last_nlp) < self.grace_steps:
                continue
            r_cur = nl_op.rank
            if r_cur <= 0 or r_cur + self.nonlocal_delta > self.max_nonlocal_ranks[s_idx]:
                continue
            u_nl = nl_op.effective_rank_utilization()
            max_util = max(max_util, u_nl)
            if u_nl < self.grow_util_thresh:
                continue
            nl_cost = self._estimate_nonlocal_delta_params(pde, self.nonlocal_delta)
            nl_dgf = self._estimate_nonlocal_delta_gflops(s_idx, pde, self.nonlocal_delta)
            fe_nl = self._kleiber_free_energy(
                u_nl, self.grow_util_thresh, nl_cost, nl_dgf, cur_total, birth_params, birth_gflops
            )
            if fe_nl <= 0.0:
                continue
            if cur_total + nl_cost > budget_cap or cur_gflops + nl_dgf > gflops_cap:
                continue
            r_new = r_cur + self.nonlocal_delta
            _resize_nonlocal_module(nl_op, r_new, optimizer=optimizer)
            if ema_stages is not None:
                _resize_nonlocal_module(ema_stages[s_idx].nonlocal_op, r_new, optimizer=None)
            cur_total += nl_cost
            cur_gflops += nl_dgf
            self._nl_last_grown[s_idx] = global_step
            actions.append(f"nl_grow(s{s_idx}:{r_cur}->{r_new}, svd={u_nl:.2f}, dF={fe_nl:+.3f})")
            nl_grew = True

        # ------------------------------------------------------------------
        # 3. EQUILIBRIUM-DRIVEN DEPTH GROWTH on Omega_16 (s=2) or Omega_32 (s=3)
        # ------------------------------------------------------------------
        depth_candidates = sorted([2, 3], key=lambda s: mean_res[s], reverse=True)
        for s_idx in depth_candidates:
            if mean_res[s_idx] <= self.residual_grow_thresh:
                continue
            if cfg.stage_steps[s_idx] >= self.max_stage_steps[s_idx]:
                continue
            last_dc = self._stage_last_depth_change.get(s_idx, -10**9)
            if self.continuous_mode and (global_step - last_dc) < self.grace_steps:
                continue
            pde = stages[s_idx]
            init_r = max(self.min_rank, cfg.stage_base_ranks[s_idx] // 2)
            step_cost = self._estimate_step_params(pde, init_r)
            step_gf = self._estimate_step_gflops(s_idx, pde, init_r)
            fe_d = self._kleiber_free_energy(
                mean_res[s_idx], self.residual_grow_thresh, step_cost, step_gf, cur_total, birth_params, birth_gflops
            )
            if fe_d <= 0.0:
                continue
            if cur_total + step_cost > budget_cap or cur_gflops + step_gf > gflops_cap:
                continue

            ins_idx = pde.num_steps
            new_p = pde.insert_developmental_step(ins_idx, rank=init_r)
            _register_new_params_in_optimizer(optimizer, new_p)
            cfg.stage_steps[s_idx] += 1
            if ema_stages is not None and ema_model is not None:
                ema_stages[s_idx].insert_developmental_step(ins_idx, rank=init_r)
                ema_model.config.stage_steps[s_idx] = cfg.stage_steps[s_idx]
            cur_total += step_cost
            cur_gflops += step_gf
            self._step_last_grown[(s_idx, ins_idx)] = global_step
            self._stage_last_depth_change[s_idx] = global_step
            actions.append(f"grow_depth(s{s_idx}:{cfg.stage_steps[s_idx]-1}->{cfg.stage_steps[s_idx]}, res={mean_res[s_idx]:.2f})")
            break  # At most 1 depth step per evolution event

        # ------------------------------------------------------------------
        # 4. BALDWIN GENETIC ASSIMILATION at Maturation Crystallization
        # ------------------------------------------------------------------
        if is_crystallizing:
            assimilated = 0
            for s_idx, pde in enumerate(stages):
                assimilated += pde.reaction.assimilate_baldwin(self.baldwin_gate_thresh)
                if ema_stages is not None:
                    ema_stages[s_idx].reaction.assimilate_baldwin(self.baldwin_gate_thresh)
            if assimilated > 0:
                actions.append(f"baldwin_assimilate(gates={assimilated})")

        # Sync config with live PDE stages
        cfg.stage_step_ranks = [pde.current_step_ranks() for pde in stages]
        cfg.nonlocal_ranks = [pde.current_nonlocal_rank() for pde in stages]
        if ema_model is not None:
            ema_model.config.stage_step_ranks = [list(sr) for sr in cfg.stage_step_ranks]
            ema_model.config.nonlocal_ranks = list(cfg.nonlocal_ranks)

        if not actions:
            actions.append("homeostasis_stable")

        self._last_evolve_step = global_step
        self.reset_epoch_telemetry()
        if is_crystallizing:
            self._crystallized = True

        live_gflops = float(model.estimate_gflops(224)) if hasattr(model, "estimate_gflops") else cur_gflops
        event = PlasticityEvent(
            epoch=epoch,
            global_step=global_step,
            phase="crystallized" if is_crystallizing else "plastic",
            trigger=trigger,
            actions=actions,
            stage_step_ranks=[list(sr) for sr in cfg.stage_step_ranks],
            stage_steps=list(cfg.stage_steps),
            backbone_params=int(model.backbone_parameter_count()),  # type: ignore[attr-defined]
            total_params=int(model.total_parameter_count()),  # type: ignore[attr-defined]
            envelope_budget=budget_cap,
            stage_residuals=[round(r, 4) for r in mean_res],
            max_svd_util=round(max_util, 3),
            nonlocal_ranks=list(cfg.nonlocal_ranks),
            gflops=round(live_gflops, 4),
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
        """Autonomous intra-epoch self-evolution check driven by Dual-EMA loss & exact SVD stress."""
        if not self.continuous_mode or self._crystallized:
            return None
        if self._initial_total_params is None:
            self._initial_total_params = int(model.total_parameter_count())  # type: ignore[attr-defined]
        if global_step < self.warmup_steps:
            return None

        if global_step >= self.crystallize_step:
            return self._run_surgery(
                epoch=epoch,
                global_step=global_step,
                trigger="maturation_crystallization",
                budget_cap=self.max_total_params,
                is_crystallizing=True,
                model=model,
                optimizer=optimizer,
                ema=ema,
            )

        min_first = self.warmup_steps + self.refractory_steps
        if self._last_evolve_step < 0:
            if global_step < min_first:
                return None
        elif (global_step - self._last_evolve_step) < self.refractory_steps:
            return None

        trigger: Optional[str] = None
        if self._loss_fast is not None and self._loss_slow is not None and self._loss_obs_count >= self._fast_window:
            rel_improve = (self._loss_slow - self._loss_fast) / max(abs(self._loss_slow), 1e-6)
            if rel_improve < self.plateau_rel_thresh:
                trigger = f"dual_ema_plateau(rel={rel_improve:.4f})"

        env_budget = self._current_envelope_budget(global_step, self._initial_total_params)
        if trigger is None:
            stages: nn.ModuleList = model.stages  # type: ignore[attr-defined]
            cur_p = int(model.total_parameter_count())  # type: ignore[attr-defined]
            best_u = 0.0
            can_afford = False
            for s_idx, pde in enumerate(stages):
                cost = self._estimate_rank_delta_params(pde, self.rank_delta)
                if cur_p + cost <= env_budget:
                    can_afford = True
                for m_in, m_out in zip(pde.reaction.epi_in, pde.reaction.epi_out):
                    best_u = max(best_u, 0.5 * (m_in.effective_rank_utilization() + m_out.effective_rank_utilization()))
                nl_op = getattr(pde, "nonlocal_op", None)
                if nl_op is not None and nl_op.rank > 0 and nl_op.rank + self.nonlocal_delta <= self.max_nonlocal_ranks[s_idx]:
                    if cur_p + self._estimate_nonlocal_delta_params(pde, self.nonlocal_delta) <= env_budget:
                        can_afford = True
                    best_u = max(best_u, nl_op.effective_rank_utilization())
            if best_u >= self.sat_trigger_thresh and can_afford:
                trigger = f"svd_saturation(util={best_u:.2f})"

        if trigger is None:
            return None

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
        """Epoch-milestone fallback (for CVPR ablation: Fixed Milestones vs Continuous Intra-Epoch)."""
        if epoch not in self.milestones:
            return None
        return self._run_surgery(
            epoch=epoch,
            global_step=epoch,
            trigger=f"fixed_milestone(ep={epoch})",
            budget_cap=self.max_total_params,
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
