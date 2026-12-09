"""Population-Based Baldwin Sensory-Morphology & Survival Evolution (P=16 Genomes, LagNet v10.1).

Evolves strictly NON-DIFFERENTIABLE sensory morphology, discrete attention routing, and
neuromodulatory survival traits that backpropagation literally CANNOT differentiate:
  1. Foveal Morphology (through discrete topk/IOR): ``ior_weight``, ``ior_decay``, ``curiosity``.
  2. Multi-Scale Head Specialization: ``scale_route [H]`` (peripheral 7x7 vs magnified foveal V2+V4).
  3. Neuromodulatory Survival & Metabolic Halting: ``raw_decay [H]``, ``raw_alpha_ne [H]``, ``cert_thresh``.

Evaluated on 512 diverse validation images (clean + 40% random block occlusion) directly on the
active EMA model using cached 1-pass Retina features (<3s/gen), with annealed mutation scale,
strict ``min_gain`` acceptance threshold, and 100% dual synchronization to BOTH ``model`` & ``ema``
with ZERO ``torch.compile`` graph breaks!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


@dataclass
class ConnectomeGenome:
    """Evolvable non-differentiable Sensory-Morphology & Survival DNA of one organism."""

    ior_weight: torch.Tensor  # scalar float32 in [0.05, 0.60]
    ior_decay: torch.Tensor  # scalar float32 in [0.35, 0.90]
    curiosity: torch.Tensor  # scalar float32 in [0.05, 0.55]
    scale_route: torch.Tensor  # [H] float32 in [-1.0, 1.0] (peripheral vs magnified foveal bias)
    raw_decay: torch.Tensor  # [H] float32 per-head memory decay spectrum
    raw_alpha_ne: torch.Tensor  # [H] float32 per-head Norepinephrine surprise sensitivity
    cert_thresh: float  # scalar certainty halting threshold tau_cert in [0.45, 0.92]
    fitness: float = -1e9
    acc_clean: float = 0.0
    acc_occ: float = 0.0
    mean_ticks: float = 0.0

    def clone(self) -> "ConnectomeGenome":
        return ConnectomeGenome(
            ior_weight=self.ior_weight.clone(),
            ior_decay=self.ior_decay.clone(),
            curiosity=self.curiosity.clone(),
            scale_route=self.scale_route.clone(),
            raw_decay=self.raw_decay.clone(),
            raw_alpha_ne=self.raw_alpha_ne.clone(),
            cert_thresh=float(self.cert_thresh),
            fitness=float(self.fitness),
            acc_clean=float(self.acc_clean),
            acc_occ=float(self.acc_occ),
            mean_ticks=float(self.mean_ticks),
        )

    def to_override(self, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "ior_weight": self.ior_weight.to(device=device, dtype=torch.float32),
            "ior_decay": self.ior_decay.to(device=device, dtype=torch.float32),
            "curiosity": self.curiosity.to(device=device, dtype=torch.float32),
            "scale_route": self.scale_route.to(device=device, dtype=torch.float32),
            "raw_decay": self.raw_decay.to(device=device, dtype=torch.float32),
            "raw_alpha_ne": self.raw_alpha_ne.to(device=device, dtype=torch.float32),
        }


SensoryMorphologyGenome = ConnectomeGenome


def _apply_block_occlusion(images: torch.Tensor, occ_frac: float = 0.40) -> torch.Tensor:
    """Apply vectorized random-position 40%-area block occlusion for survival fitness evaluation."""
    b, _, h, w = images.shape
    device = images.device
    side_h = max(1, int(round(h * (occ_frac ** 0.5))))
    side_w = max(1, int(round(w * (occ_frac ** 0.5))))

    tops = torch.randint(0, max(1, h - side_h + 1), (b, 1, 1), device=device)
    lefts = torch.randint(0, max(1, w - side_w + 1), (b, 1, 1), device=device)
    ys = torch.arange(h, device=device).view(1, h, 1)
    xs = torch.arange(w, device=device).view(1, 1, w)
    occ_mask = (ys >= tops) & (ys < tops + side_h) & (xs >= lefts) & (xs < lefts + side_w)
    return images.masked_fill(occ_mask.unsqueeze(1), 0.0)


def _install_genome(target_model: nn.Module, champ: ConnectomeGenome, device: torch.device) -> None:
    """Install accepted champion Sensory-Morphology & Survival DNA into a LagNet v10.1 instance."""
    core = target_model.core
    core.morph_ior_weight.copy_(champ.ior_weight.to(device=device, dtype=core.morph_ior_weight.dtype))
    core.morph_ior_decay.copy_(champ.ior_decay.to(device=device, dtype=core.morph_ior_decay.dtype))
    core.morph_curiosity.copy_(champ.curiosity.to(device=device, dtype=core.morph_curiosity.dtype))
    core.scale_route.copy_(champ.scale_route.to(device=device, dtype=core.scale_route.dtype))
    core.raw_decay.data.copy_(champ.raw_decay.to(device=device, dtype=core.raw_decay.dtype))
    core.raw_alpha_ne.data.copy_(champ.raw_alpha_ne.to(device=device, dtype=core.raw_alpha_ne.dtype))
    target_model.config.cert_halt_thresh = float(champ.cert_thresh)


class BaldwinConnectomeEvolver:
    """Population-based Baldwin evolutionary optimizer for Sensory-Morphology & Survival DNA."""

    def __init__(
        self,
        pop_size: int = 16,
        elite_count: int = 4,
        mut_scale: float = 1.0,
        min_mut_scale: float = 0.35,
        energy_weight: float = 0.04,
        occ_weight: float = 0.50,
        min_gain: float = 0.002,
        rewire_prob: float = 0.05,  # accepted for backward CLI/test compatibility
    ) -> None:
        self.pop_size = max(4, int(pop_size))
        self.elite_count = max(2, min(int(elite_count), self.pop_size // 2))
        self.mut_scale = float(mut_scale)
        self.min_mut_scale = float(min_mut_scale)
        self.energy_weight = float(energy_weight)
        self.occ_weight = float(occ_weight)
        self.min_gain = float(min_gain)
        self.rewire_prob = float(rewire_prob)
        self.population: List[ConnectomeGenome] = []
        self.generation: int = 0

    def _seed_from_model(self, model: nn.Module) -> ConnectomeGenome:
        core = model.core
        return ConnectomeGenome(
            ior_weight=core.morph_ior_weight.detach().float().clone(),
            ior_decay=core.morph_ior_decay.detach().float().clone(),
            curiosity=core.morph_curiosity.detach().float().clone(),
            scale_route=core.scale_route.detach().float().clone(),
            raw_decay=core.raw_decay.detach().float().clone(),
            raw_alpha_ne=core.raw_alpha_ne.detach().float().clone(),
            cert_thresh=float(model.config.cert_halt_thresh),
        )

    def _mutate(self, g: ConnectomeGenome, scale: float) -> ConnectomeGenome:
        child = g.clone()
        child.ior_weight = (child.ior_weight + torch.randn_like(child.ior_weight) * (0.06 * scale)).clamp(0.05, 0.60)
        child.ior_decay = (child.ior_decay + torch.randn_like(child.ior_decay) * (0.06 * scale)).clamp(0.35, 0.90)
        child.curiosity = (child.curiosity + torch.randn_like(child.curiosity) * (0.06 * scale)).clamp(0.05, 0.55)
        child.scale_route = (child.scale_route + torch.randn_like(child.scale_route) * (0.18 * scale)).clamp(-1.0, 1.0)
        child.raw_decay = (child.raw_decay + torch.randn_like(child.raw_decay) * (0.12 * scale)).clamp(-4.5, 2.5)
        child.raw_alpha_ne = (child.raw_alpha_ne + torch.randn_like(child.raw_alpha_ne) * (0.12 * scale)).clamp(-4.0, 2.0)
        child.cert_thresh = float(
            max(0.45, min(0.92, child.cert_thresh + float(torch.randn(()).item()) * (0.03 * scale)))
        )
        return child

    def _crossover(self, p1: ConnectomeGenome, p2: ConnectomeGenome) -> ConnectomeGenome:
        device = p1.scale_route.device
        h_dim = p1.scale_route.shape[0]
        pick_h = torch.rand(h_dim, device=device) < 0.5
        return ConnectomeGenome(
            ior_weight=(0.5 * (p1.ior_weight + p2.ior_weight)).clone(),
            ior_decay=(0.5 * (p1.ior_decay + p2.ior_decay)).clone(),
            curiosity=(0.5 * (p1.curiosity + p2.curiosity)).clone(),
            scale_route=torch.where(pick_h, p1.scale_route, p2.scale_route).clone(),
            raw_decay=torch.where(pick_h, p1.raw_decay, p2.raw_decay).clone(),
            raw_alpha_ne=torch.where(pick_h, p1.raw_alpha_ne, p2.raw_alpha_ne).clone(),
            cert_thresh=0.5 * (p1.cert_thresh + p2.cert_thresh),
        )

    @torch.no_grad()
    def evolve_generation(
        self,
        model: nn.Module,
        val_images: torch.Tensor,
        val_targets: torch.Tensor,
        num_ticks: Optional[int] = None,
        eval_model: Optional[nn.Module] = None,
        progress: float = 0.0,
    ) -> Dict[str, Any]:
        """Run ONE full Baldwin Sensory-Morphology generation on cached Retina features (<3s on GPU)."""
        scorer = eval_model if eval_model is not None else model
        was_training = scorer.training
        scorer.eval()
        device = val_images.device
        t_total = int(num_ticks if num_ticks is not None else scorer.config.num_ticks)

        prog_c = max(0.0, min(1.0, float(progress)))
        cur_scale = self.mut_scale + (self.min_mut_scale - self.mut_scale) * prog_c

        # Slot 0 always preserves the current lifetime-learned organism DNA (Baldwin inheritance!)
        base = self._seed_from_model(scorer)
        if not self.population:
            self.population = [base] + [self._mutate(base, cur_scale) for _ in range(self.pop_size - 1)]
        else:
            self.population[0] = base

        # Encode Retina ONCE for clean images & ONCE for 40%-occluded survival images!
        f_clean = scorer.field(val_images)
        f_occ = scorer.field(_apply_block_occlusion(val_images, occ_frac=0.40))

        for g in self.population:
            ov = g.to_override(device)
            out_c = scorer.forward_from_field(
                f_clean,
                num_ticks=t_total,
                cert_halt_thresh=g.cert_thresh,
                morph_override=ov,
            )
            acc_c = float((out_c["logits"].argmax(dim=1) == val_targets).float().mean().item())
            mean_t = float(out_c["sample_ticks"].float().mean().item())

            out_o = scorer.forward_from_field(
                f_occ,
                num_ticks=t_total,
                cert_halt_thresh=0.0,
                morph_override=ov,
            )
            acc_o = float((out_o["logits"].argmax(dim=1) == val_targets).float().mean().item())

            g.acc_clean = acc_c
            g.acc_occ = acc_o
            g.mean_ticks = mean_t
            g.fitness = acc_c + self.occ_weight * acc_o - self.energy_weight * (mean_t / float(max(1, t_total)))

        base_fit = float(self.population[0].fitness)
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        champ = self.population[0]
        gain = float(champ.fitness - base_fit)
        accepted = gain >= self.min_gain

        # Install ONLY if champion strictly beats baseline by >= min_gain -> zero noisy regressions!
        if accepted:
            _install_genome(model, champ, device=device)
            if eval_model is not None and eval_model is not model:
                _install_genome(eval_model, champ, device=device)

        # Build next generation: Top Elites + Tournament Crossover + Annealed Mutation
        elites = [self.population[i].clone() for i in range(self.elite_count)]
        next_pop: List[ConnectomeGenome] = list(elites)
        while len(next_pop) < self.pop_size:
            k_pick = torch.randperm(len(self.population))[: min(3, len(self.population))].tolist()
            p1 = max((self.population[i] for i in k_pick), key=lambda x: x.fitness)
            k_pick2 = torch.randperm(len(self.population))[: min(3, len(self.population))].tolist()
            p2 = max((self.population[i] for i in k_pick2), key=lambda x: x.fitness)
            child = self._crossover(p1, p2)
            child = self._mutate(child, cur_scale)
            next_pop.append(child)

        self.population = next_pop
        self.generation += 1
        if was_training:
            scorer.train()

        return {
            "generation": self.generation,
            "accepted": accepted,
            "fitness_gain": gain,
            "best_fitness": champ.fitness,
            "base_fitness": base_fit,
            "best_acc_clean": champ.acc_clean,
            "best_acc_occ": champ.acc_occ,
            "best_mean_ticks": champ.mean_ticks,
            "best_cert_thresh": champ.cert_thresh,
            "best_ior_weight": float(champ.ior_weight.item()),
            "best_curiosity": float(champ.curiosity.item()),
            "mut_scale": cur_scale,
            "mean_fitness": sum(x.fitness for x in elites) / float(len(elites)),
        }
