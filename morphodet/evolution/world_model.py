"""Architectural World Model (Dreamer-DNA) for Self-Refining MorphoDet Evolution.

Upgrades static 1-step surrogates into a **Latent Transition & Trajectory World Model**:
1. Encodes ``(MorphoGenome DNA + Hardware Profile)`` into a compact latent state ``z_t``.
2. Learns action-conditioned transition dynamics ``z_{t+1} = z_t + T_θ(z_t, ΔDNA)`` from real
   parent -> child evolutionary edits observed across generations.
3. Predicts **multi-horizon developmental trajectories** ``(loss_early, loss_late, val_top1,
   asymptotic_potential)`` using a lightweight 3-member Deep Ensemble for epistemic uncertainty,
   correcting 200-step sprint bias in favor of architectures with strong long-horizon scaling.
4. Performs **multi-step Imagination Rollouts** (beam search inside the World Model, <15ms)
   to propose targeted sequences of architectural refinements rather than blind random mutations.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morphodet.evolution.surrogate import encode_genome_vector
from morphodet.genome import MorphoGenome


@dataclass
class EvolutionTrajectory:
    """Observed real developmental trajectory of an evaluated organism."""

    genome: MorphoGenome
    parent_genome: Optional[MorphoGenome]
    params: int
    gflops: float
    loss_early: float       # mean loss in first 25% of proxy steps
    loss_late: float        # mean loss in final 25% of proxy steps
    val_top1: float
    asymptotic_score: float


def compute_asymptotic_score(
    val_top1: float,
    loss_early: float,
    loss_late: float,
    genome: MorphoGenome,
    params: int,
    max_params: int,
) -> float:
    """Estimate long-horizon fitness combining proxy Top-1, learning slope, and architectural depth.

    Mitigates 200-step sprint bias where shallow ``T=1+3`` models warm up slightly faster than
    deep ``T=4+2+2`` models that dominate at 150 epochs.
    """
    # Relative loss drop rate indicates ongoing learning velocity at step 200
    slope_gain = max(0.0, (loss_early - loss_late) / max(abs(loss_early), 1.0))
    # Mild structural capacity bonus for multi-scale depth (coarse >= 3 + macro stage)
    depth_bonus = 0.008 * min(genome.coarse_steps, 4) / 4.0 + (0.012 if genome.macro_steps > 0 else 0.0)
    over_pen = 0.5 * max(0.0, (params - max_params) / float(max(max_params, 1)))
    return float(val_top1 + 0.08 * slope_gain + depth_bonus - over_pen)


def _encode_state(genome: MorphoGenome, params: int = 0, gflops: float = 0.0) -> np.ndarray:
    dna = encode_genome_vector(genome).astype(np.float32)
    hw = np.array(
        [
            params / 2_000_000.0,
            gflops / 4.0,
            genome.total_morpho_steps / 12.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([dna, hw], axis=0)


class _WorldModelMember(nn.Module):
    """Single latent dynamics + trajectory predictor member in the World Model ensemble."""

    def __init__(self, state_dim: int, dna_dim: int, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
        )
        # Residual action-conditioned transition: z_{t+1} = z_t + f(z_t, delta_dna)
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + dna_dim, latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
        )
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)

        # Multi-horizon readout: [loss_drop_rate, val_top1, asymptotic_score]
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim // 2, 3),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def transition(self, z: torch.Tensor, action_delta: torch.Tensor) -> torch.Tensor:
        return z + self.dynamics(torch.cat([z, action_delta], dim=-1))

    def predict_metrics(self, z: torch.Tensor) -> torch.Tensor:
        return self.reward_head(z)


class ArchitecturalWorldModel:
    """Ensemble Latent World Model for Dreamer-style multi-step DNA refinement."""

    def __init__(
        self,
        ensemble_size: int = 3,
        latent_dim: int = 64,
        ucb_beta: float = 1.25,
        seed: int = 42,
    ) -> None:
        self.ensemble_size = ensemble_size
        self.latent_dim = latent_dim
        self.ucb_beta = ucb_beta
        self._rng = random.Random(seed)
        self._torch_seed = seed

        sample = MorphoGenome()
        self.dna_dim = int(encode_genome_vector(sample).shape[0])
        self.state_dim = self.dna_dim + 3

        self.models: List[_WorldModelMember] = []
        self._init_ensemble()
        self.history: List[EvolutionTrajectory] = []
        self._y_mean = np.zeros(3, dtype=np.float32)
        self._y_std = np.ones(3, dtype=np.float32)
        self.is_fitted = False

    def _init_ensemble(self) -> None:
        self.models = []
        for i in range(self.ensemble_size):
            torch.manual_seed(self._torch_seed + i * 97)
            self.models.append(_WorldModelMember(self.state_dim, self.dna_dim, self.latent_dim))

    def observe(self, traj: EvolutionTrajectory) -> None:
        """Record a real evaluated organism and its parent->child genetic transition."""
        self.history.append(traj)

    def fit(self, epochs: int = 60, lr: float = 3e-3) -> None:
        """Train the World Model ensemble on observed states + parent->child transitions."""
        if len(self.history) < 4:
            self.is_fitted = False
            return

        xs = np.stack([_encode_state(h.genome, h.params, h.gflops) for h in self.history], axis=0)
        ys = np.array(
            [
                [
                    max(0.0, (h.loss_early - h.loss_late) / max(abs(h.loss_early), 1.0)),
                    h.val_top1,
                    h.asymptotic_score,
                ]
                for h in self.history
            ],
            dtype=np.float32,
        )
        self._y_mean = ys.mean(axis=0)
        self._y_std = np.maximum(ys.std(axis=0), 1e-4)
        ys_norm = (ys - self._y_mean) / self._y_std

        # Collect observed parent -> child transition pairs for latent dynamics supervision
        p_idx: List[int] = []
        c_idx: List[int] = []
        deltas: List[np.ndarray] = []
        id_to_idx = {h.genome.genome_id(): i for i, h in enumerate(self.history)}
        for ci, h in enumerate(self.history):
            if h.parent_genome is not None:
                pid = h.parent_genome.genome_id()
                if pid in id_to_idx:
                    p_idx.append(id_to_idx[pid])
                    c_idx.append(ci)
                    d_vec = (
                        encode_genome_vector(h.genome) - encode_genome_vector(h.parent_genome)
                    ).astype(np.float32)
                    deltas.append(d_vec)

        x_t = torch.from_numpy(xs)
        y_t = torch.from_numpy(ys_norm)
        has_trans = len(p_idx) >= 2
        if has_trans:
            p_t = torch.tensor(p_idx, dtype=torch.int64)
            c_t = torch.tensor(c_idx, dtype=torch.int64)
            delta_t = torch.from_numpy(np.stack(deltas, axis=0))

        self._init_ensemble()
        for m_idx, net in enumerate(self.models):
            net.train()
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
            # Bootstrap subsampling per ensemble member for calibrated epistemic uncertainty
            n = len(self.history)
            gen = torch.Generator().manual_seed(self._torch_seed + m_idx * 31 + n)
            boot_idx = torch.randint(0, n, (n,), generator=gen)

            for _ in range(epochs):
                opt.zero_grad(set_to_none=True)
                z_all = net.encode(x_t)
                pred_y = net.predict_metrics(z_all[boot_idx])
                loss = F.smooth_l1_loss(pred_y, y_t[boot_idx])

                if has_trans:
                    z_pred_next = net.transition(z_all[p_t], delta_t)
                    z_true_next = z_all[c_t].detach()
                    # Latent consistency + imagined reward accuracy
                    loss_dyn = F.mse_loss(z_pred_next, z_true_next)
                    loss_img_r = F.smooth_l1_loss(net.predict_metrics(z_pred_next), y_t[c_t])
                    loss = loss + 0.3 * loss_dyn + 0.5 * loss_img_r

                loss.backward()
                opt.step()
            net.eval()

        self.is_fitted = True

    @torch.no_grad()
    def imagine_step(
        self,
        parent: MorphoGenome,
        candidate: MorphoGenome,
        parent_params: int = 0,
        parent_gflops: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Dream one transition ``parent -> candidate`` and return ``(mean_score, std_score, ucb)``."""
        if not self.is_fitted:
            return 0.0, 1.0, 1.0

        x_p = torch.from_numpy(_encode_state(parent, parent_params, parent_gflops)).unsqueeze(0)
        x_c = torch.from_numpy(_encode_state(candidate, parent_params, parent_gflops)).unsqueeze(0)
        delta = torch.from_numpy(
            (encode_genome_vector(candidate) - encode_genome_vector(parent)).astype(np.float32)
        ).unsqueeze(0)

        scores: List[float] = []
        for net in self.models:
            z_direct = net.encode(x_c)
            z_imagined = net.transition(net.encode(x_p), delta)
            # Blend direct encoding & dynamics-imagined future latent state
            z_fused = 0.5 * (z_direct + z_imagined)
            out_norm = net.predict_metrics(z_fused)[0].numpy()
            out = out_norm * self._y_std + self._y_mean
            scores.append(float(out[2]))  # asymptotic_score

        mean = float(np.mean(scores))
        std = float(np.std(scores))
        ucb = mean + self.ucb_beta * std
        return mean, std, ucb

    @torch.no_grad()
    def imagine_rollouts(
        self,
        seeds: Sequence[Tuple[MorphoGenome, int, float]],
        seen_ids: set[str],
        rng: random.Random,
        horizon: int = 3,
        beam_width: int = 6,
        branch_factor: int = 5,
        tier: Optional[str] = None,
    ) -> List[Tuple[MorphoGenome, MorphoGenome, float]]:
        """Run multi-step Dreamer imagination rollouts inside the World Model.

        Starting from elite organisms, dreams ``horizon`` consecutive mutation steps, keeping
        the highest-UCB trajectories at each step, and returns ``(refined_child, root_parent, ucb)``.
        """
        if not seeds:
            return []

        # Beam entries: (current_genome, root_parent, est_params, est_gflops, ucb)
        beam: List[Tuple[MorphoGenome, MorphoGenome, int, float, float]] = [
            (g, g, p, gf, 0.0) for g, p, gf in seeds[: max(beam_width, 1)]
        ]
        discovered: Dict[str, Tuple[MorphoGenome, MorphoGenome, float]] = {}

        for _step in range(max(1, horizon)):
            next_pool: List[Tuple[MorphoGenome, MorphoGenome, int, float, float]] = []
            for cur_g, root_p, p_est, gf_est, _ in beam:
                for _b in range(branch_factor):
                    mut_g = cur_g.mutate(mutation_rate=0.28, rng=rng, tier=tier)
                    gid = mut_g.genome_id()
                    if gid in seen_ids:
                        continue
                    _, _, ucb = self.imagine_step(cur_g, mut_g, p_est, gf_est)
                    next_pool.append((mut_g, root_p, p_est, gf_est, ucb))
                    if gid not in discovered or ucb > discovered[gid][2]:
                        discovered[gid] = (mut_g, root_p, ucb)

            if not next_pool:
                break
            next_pool.sort(key=lambda item: item[4], reverse=True)
            beam = next_pool[:beam_width]

        ranked = sorted(discovered.values(), key=lambda item: item[2], reverse=True)
        return ranked
