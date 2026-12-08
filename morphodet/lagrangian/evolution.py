"""True Population-Based Baldwin Connectome Evolution (P=16 Genomes, <2s/generation).

Solves a genuinely NON-DIFFERENTIABLE biological optimization problem that backprop
cannot optimize:
  1. Discrete Connectome Wiring Graph ``(pair_left, pair_right)`` selecting which
     cortical neuron pairs synchronize over time (fixing Sakana AI CTM's random frozen pairs!).
  2. Multi-timescale memory forgetting spectrum ``raw_decay`` & Norepinephrine
     arousal sensitivity ``raw_alpha_ne``.
  3. Metabolic certainty halting threshold ``cert_thresh`` balancing Clean Accuracy,
     Occlusion Survival Accuracy, and Compute Energy ``E[T]``:

       Fitness(p) = Acc_clean(p) + 0.5 * Acc_occluded(p) - energy_weight * (E[T_p] / T)

Runs in < 2 seconds on GPU by caching the 1-pass Retina features ONCE and evaluating
all P=16 candidate connectome genomes in parallel on the lightweight temporal-sync core!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class ConnectomeGenome:
    """Evolvable non-differentiable biological genome of one candidate organism."""

    pair_left: torch.Tensor  # [S] int64 neuron indices in [0, D-1]
    pair_right: torch.Tensor  # [S] int64 neuron indices in [0, D-1]
    raw_decay: torch.Tensor  # [S] float32 log-decay spectrum
    raw_alpha_ne: torch.Tensor  # scalar float32 Norepinephrine sensitivity
    cert_thresh: float  # scalar certainty halting threshold tau_cert in [0.45, 0.92]
    fitness: float = -1e9
    acc_clean: float = 0.0
    acc_occ: float = 0.0
    mean_ticks: float = 0.0

    def clone(self) -> "ConnectomeGenome":
        return ConnectomeGenome(
            pair_left=self.pair_left.clone(),
            pair_right=self.pair_right.clone(),
            raw_decay=self.raw_decay.clone(),
            raw_alpha_ne=self.raw_alpha_ne.clone(),
            cert_thresh=float(self.cert_thresh),
            fitness=float(self.fitness),
            acc_clean=float(self.acc_clean),
            acc_occ=float(self.acc_occ),
            mean_ticks=float(self.mean_ticks),
        )


def _apply_block_occlusion(images: torch.Tensor, occ_frac: float = 0.40) -> torch.Tensor:
    """Create a deterministic-size central/random block occlusion stress batch for survival fitness."""
    b, _, h, w = images.shape
    out = images.clone()
    side_h = max(1, int(round(h * (occ_frac ** 0.5))))
    side_w = max(1, int(round(w * (occ_frac ** 0.5))))
    for i in range(b):
        top = int(torch.randint(0, max(1, h - side_h + 1), (1,)).item())
        left = int(torch.randint(0, max(1, w - side_w + 1), (1,)).item())
        out[i, :, top : top + side_h, left : left + side_w] = 0.0
    return out


class BaldwinConnectomeEvolver:
    """Population-based evolutionary optimizer (Tournament + Crossover + Rewiring Mutation)."""

    def __init__(
        self,
        pop_size: int = 16,
        elite_count: int = 4,
        rewire_prob: float = 0.06,
        decay_mut_std: float = 0.12,
        energy_weight: float = 0.04,
        occ_weight: float = 0.50,
    ) -> None:
        self.pop_size = max(4, int(pop_size))
        self.elite_count = max(2, min(int(elite_count), self.pop_size // 2))
        self.rewire_prob = float(rewire_prob)
        self.decay_mut_std = float(decay_mut_std)
        self.energy_weight = float(energy_weight)
        self.occ_weight = float(occ_weight)
        self.population: List[ConnectomeGenome] = []
        self.generation: int = 0

    def _seed_from_model(self, model: nn.Module) -> ConnectomeGenome:
        core = model.core
        return ConnectomeGenome(
            pair_left=core.pair_left.detach().clone(),
            pair_right=core.pair_right.detach().clone(),
            raw_decay=core.raw_decay.detach().float().clone(),
            raw_alpha_ne=core.raw_alpha_ne.detach().float().clone(),
            cert_thresh=float(model.config.cert_halt_thresh),
        )

    def _mutate(self, g: ConnectomeGenome, embed_dim: int) -> ConnectomeGenome:
        child = g.clone()
        s_dim = child.pair_left.shape[0]
        device = child.pair_left.device

        # Discrete Connectome Rewiring Mutation (non-differentiable!)
        mask_l = torch.rand(s_dim, device=device) < self.rewire_prob
        mask_r = torch.rand(s_dim, device=device) < self.rewire_prob
        if mask_l.any():
            child.pair_left[mask_l] = torch.randint(0, embed_dim, (int(mask_l.sum().item()),), device=device)
        if mask_r.any():
            child.pair_right[mask_r] = torch.randint(0, embed_dim, (int(mask_r.sum().item()),), device=device)
        # Prevent degenerate self-pairs where i_m == j_m
        same = child.pair_left == child.pair_right
        if same.any():
            child.pair_right[same] = (child.pair_right[same] + 1) % embed_dim

        # Continuous neuromodulatory & decay genome mutation
        child.raw_decay = (child.raw_decay + torch.randn_like(child.raw_decay) * self.decay_mut_std).clamp(-4.5, 2.5)
        child.raw_alpha_ne = (child.raw_alpha_ne + torch.randn_like(child.raw_alpha_ne) * 0.15).clamp(-4.0, 2.0)
        child.cert_thresh = float(max(0.45, min(0.92, child.cert_thresh + float(torch.randn(()).item()) * 0.04)))
        return child

    def _crossover(self, p1: ConnectomeGenome, p2: ConnectomeGenome) -> ConnectomeGenome:
        device = p1.pair_left.device
        s_dim = p1.pair_left.shape[0]
        pick = torch.rand(s_dim, device=device) < 0.5
        return ConnectomeGenome(
            pair_left=torch.where(pick, p1.pair_left, p2.pair_left).clone(),
            pair_right=torch.where(pick, p1.pair_right, p2.pair_right).clone(),
            raw_decay=torch.where(pick, p1.raw_decay, p2.raw_decay).clone(),
            raw_alpha_ne=(0.5 * (p1.raw_alpha_ne + p2.raw_alpha_ne)).clone(),
            cert_thresh=0.5 * (p1.cert_thresh + p2.cert_thresh),
        )

    @torch.no_grad()
    def evolve_generation(
        self,
        model: nn.Module,
        val_images: torch.Tensor,
        val_targets: torch.Tensor,
        num_ticks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run ONE full Baldwin evolutionary generation on cached Retina features (<2s on GPU)."""
        was_training = model.training
        model.eval()
        device = val_images.device
        embed_dim = model.config.embed_dim
        t_total = int(num_ticks if num_ticks is not None else model.config.num_ticks)

        # Initialize population on first call (seed #0 = current model, rest = mutated variants)
        base = self._seed_from_model(model)
        if not self.population:
            self.population = [base] + [self._mutate(base, embed_dim) for _ in range(self.pop_size - 1)]
        else:
            # Always keep current lifetime-learned model genome in slot 0 (Baldwin inheritance!)
            self.population[0] = base

        # Encode Retina ONCE for clean images & ONCE for occluded survival images!
        f_clean = model.field(val_images)
        occ_images = _apply_block_occlusion(val_images, occ_frac=0.40)
        f_occ = model.field(occ_images)

        for g in self.population:
            p_ov = (g.pair_left.to(device), g.pair_right.to(device))
            d_ov = g.raw_decay.to(device)
            a_ov = g.raw_alpha_ne.to(device)

            out_c = model.forward_from_field(
                f_clean,
                num_ticks=t_total,
                cert_halt_thresh=g.cert_thresh,
                pair_override=p_ov,
                decay_override=d_ov,
                alpha_ne_override=a_ov,
            )
            out_o = model.forward_from_field(
                f_occ,
                num_ticks=t_total,
                cert_halt_thresh=g.cert_thresh,
                pair_override=p_ov,
                decay_override=d_ov,
                alpha_ne_override=a_ov,
            )

            acc_c = float((out_c["logits"].argmax(dim=-1) == val_targets).float().mean().item())
            acc_o = float((out_o["logits"].argmax(dim=-1) == val_targets).float().mean().item())
            mean_t = float(out_c["sample_ticks"].float().mean().item())
            g.acc_clean = acc_c
            g.acc_occ = acc_o
            g.mean_ticks = mean_t
            g.fitness = acc_c + self.occ_weight * acc_o - self.energy_weight * (mean_t / float(max(1, t_total)))

        # Sort population by multi-objective survival fitness
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        champ = self.population[0]

        # Install champion Connectome & neuromodulatory genome into the living organism!
        model.core.pair_left.copy_(champ.pair_left.to(device))
        model.core.pair_right.copy_(champ.pair_right.to(device))
        model.core.raw_decay.data.copy_(champ.raw_decay.to(device=device, dtype=model.core.raw_decay.dtype))
        model.core.raw_alpha_ne.data.copy_(champ.raw_alpha_ne.to(device=device, dtype=model.core.raw_alpha_ne.dtype))
        model.config.cert_halt_thresh = float(champ.cert_thresh)

        # Build next generation: Elites + Tournament Crossover + Mutation
        next_pop: List[ConnectomeGenome] = [g.clone() for g in self.population[: self.elite_count]]
        while len(next_pop) < self.pop_size:
            # 3-way tournament selection for both parents
            t1 = [self.population[int(torch.randint(0, self.pop_size, (1,)).item())] for _ in range(3)]
            t2 = [self.population[int(torch.randint(0, self.pop_size, (1,)).item())] for _ in range(3)]
            p1 = max(t1, key=lambda x: x.fitness)
            p2 = max(t2, key=lambda x: x.fitness)
            child = self._mutate(self._crossover(p1, p2), embed_dim)
            next_pop.append(child)

        self.population = next_pop
        self.generation += 1
        if was_training:
            model.train()

        return {
            "generation": self.generation,
            "best_fitness": champ.fitness,
            "best_acc_clean": champ.acc_clean,
            "best_acc_occ": champ.acc_occ,
            "best_mean_ticks": champ.mean_ticks,
            "best_cert_thresh": champ.cert_thresh,
        }
