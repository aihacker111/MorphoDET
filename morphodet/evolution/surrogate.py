"""BOP-Elites Surrogate Model (Gaussian Process UCB in pure NumPy, 0 extra dependencies).

Learns a lightweight RBF Gaussian Process surrogate mapping ``MorphoGenome`` DNA
vectors -> expected phenotype fitness + epistemic uncertainty. Enables sample-efficient
acquisition (Upper Confidence Bound) so MAP-Elites focuses Fast Life training on
high-potential / under-explored architectural mutations (arXiv:2307.09326).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from morphodet.genome import (
    VALID_MIXING_OPS,
    VALID_PERCEPTION_OPS,
    MorphoGenome,
)


def encode_genome_vector(genome: MorphoGenome) -> np.ndarray:
    """Encode a ``MorphoGenome`` into a fixed-length normalized numerical vector."""
    feats: List[float] = [
        genome.channels / 256.0,
        genome.fine_stem_channels / 64.0,
        genome.coarse_steps / 6.0,
        genome.macro_steps / 4.0,
        genome.fine_steps / 6.0,
        genome.keep_ratio,
        genome.num_agents / 128.0,
        genome.agent_steps / 4.0,
        genome.expand_ratio / 3.0,
        1.0 if genome.use_step_film else 0.0,
        1.0 if genome.use_hormonal_context else 0.0,
        genome.forage_points / 8.0,
        1.0 if genome.lateral_inhibition else 0.0,
        genome.num_heads / 8.0,
        genome.epigenetic_rank / 32.0,
        genome.warehouse_cells / 8.0,
        genome.hyper_streams / 2.0,
        1.0 if genome.use_rep_perception else 0.0,
        1.0 if genome.use_macro_sh_attn else 0.0,
        1.0 if genome.use_soft_recursion else 0.0,
    ]
    # Multi-hot perception ops
    for op in VALID_PERCEPTION_OPS:
        feats.append(1.0 if op in genome.perception_ops else 0.0)
    # One-hot mixing op
    for mop in VALID_MIXING_OPS:
        feats.append(1.0 if genome.mixing_op == mop else 0.0)
    return np.asarray(feats, dtype=np.float64)


class BOPElitesSurrogate:
    """RBF-Kernel Gaussian Process surrogate providing (mean, std, UCB) over genome space."""

    def __init__(
        self,
        length_scale: float = 1.2,
        noise_var: float = 1e-2,
        ucb_beta: float = 1.5,
    ) -> None:
        self.length_scale = length_scale
        self.noise_var = noise_var
        self.ucb_beta = ucb_beta
        self._X: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._alpha: np.ndarray | None = None
        self._L: np.ndarray | None = None

    def _rbf_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq_dists = (
            np.sum(A**2, axis=1, keepdims=True)
            + np.sum(B**2, axis=1, keepdims=True).T
            - 2.0 * (A @ B.T)
        )
        return np.exp(-0.5 * np.maximum(sq_dists, 0.0) / (self.length_scale**2))

    @property
    def is_fitted(self) -> bool:
        return self._X is not None and self._alpha is not None and self._L is not None

    def fit(self, genomes: Sequence[MorphoGenome], fitnesses: Sequence[float]) -> None:
        """Fit exact GP posterior on observed ``(genome, fitness)`` archive history."""
        if len(genomes) < 3:
            self._X = None
            return
        X = np.stack([encode_genome_vector(g) for g in genomes], axis=0)
        y = np.asarray(fitnesses, dtype=np.float64)
        self._y_mean = float(np.mean(y))
        self._y_std = float(np.std(y))
        if self._y_std < 1e-6:
            self._y_std = 1.0
        y_norm = (y - self._y_mean) / self._y_std

        K = self._rbf_kernel(X, X) + (self.noise_var + 1e-6) * np.eye(len(X))
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_norm))

        self._X = X
        self._L = L
        self._alpha = alpha

    def predict(self, genome: MorphoGenome) -> Tuple[float, float, float]:
        """Return ``(pred_mean, pred_std, ucb_score)`` for an unseen candidate genome."""
        if not self.is_fitted:
            return 0.0, 1.0, 1.0

        x = encode_genome_vector(genome)[None, :]  # [1, D]
        k_star = self._rbf_kernel(self._X, x)  # [N, 1]
        mean_norm = float((k_star.T @ self._alpha)[0])
        v = np.linalg.solve(self._L, k_star)
        var_norm = max(1e-6, 1.0 - float((v.T @ v)[0, 0]))

        mean = mean_norm * self._y_std + self._y_mean
        std = float(np.sqrt(var_norm)) * self._y_std
        ucb = mean + self.ucb_beta * std
        return mean, std, ucb
