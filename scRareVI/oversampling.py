"""
LoRAS-based oversampling in scVI latent space.

LoRASOversampler          — standard LoRAS; noise scale is a fixed hyperparameter σ.
PosteriorLoRASOversampler — posterior-aware LoRAS; noise scale is per-cell σ_i = √Var_q(z|x_i),
                            using the scVI encoder's posterior variance as the per-dimension
                            shadow-point noise. This makes synthetic rare samples respect the
                            local uncertainty of the latent embedding.
"""

from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Tuple


class LoRASOversampler:
    """
    LoRAS oversampling in an arbitrary latent space.

    Parameters
    ----------
    k           : Number of nearest neighbours per rare cell. Defaults to
                  3 if n_rare < 100 else 30 (matching sc-SynO notebooks).
    shadow      : Shadow points generated per neighbour.
    sigma       : Gaussian noise std for shadow point generation.
    num_afcomb  : Shadow points selected per affine combination.
    random_state: Reproducibility seed.
    """

    def __init__(self, k: int | None = None, shadow: int = 100,
                 sigma: float = 0.005, num_afcomb: int = 50,
                 random_state: int = 42):
        self.k            = k
        self.shadow       = shadow
        self.sigma        = sigma
        self.num_afcomb   = num_afcomb
        self.random_state = random_state

    def fit_resample(
        self,
        Z_rare:  np.ndarray,   # (n_rare,  n_latent)  minority latent vectors
        Z_other: np.ndarray,   # (n_other, n_latent)  majority latent vectors
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (X_augmented, y_augmented).
        X_augmented : (n_rare + n_synthetic + n_other, n_latent)
        y_augmented : 1 for rare/synthetic, 0 for other — majority rows unchanged.
        """
        n_rare, n_latent = Z_rare.shape
        n_other          = len(Z_other)
        if n_rare < 2:
            raise ValueError(
                f"LoRAS requires at least 2 rare cells; got {n_rare}. "
                f"Either lower the rarity threshold, or skip oversampling for this run."
            )
        k = self._resolve_k(n_rare)
        num_racos = max(1, (n_other - n_rare) // n_rare)

        synthetic = self._generate_synthetic(Z_rare, k, num_racos)

        X = np.concatenate([synthetic, Z_rare, Z_other], axis=0)
        y = np.concatenate([
            np.ones(len(synthetic) + n_rare, dtype=np.int32),
            np.zeros(n_other, dtype=np.int32),
        ])
        return X, y

    def _resolve_k(self, n_rare: int) -> int:
        k = self.k if self.k is not None else (3 if n_rare < 100 else 30)
        return max(1, min(k, n_rare - 1))

    def _generate_synthetic(
        self, Z_rare: np.ndarray, k: int, num_racos: int
    ) -> np.ndarray:
        rng         = np.random.RandomState(self.random_state)
        n_rare, n_f = Z_rare.shape
        sigma_vec   = np.full(n_f, self.sigma)

        nbrs       = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(Z_rare)
        _, indices = nbrs.kneighbors(Z_rare)

        all_synthetic = []
        for i in range(n_rare):
            neighbourhood = Z_rare[indices[i]]
            shadow_pts    = self._shadow_points(neighbourhood, sigma_vec, rng, self.shadow)
            pts           = self._affine_combinations(shadow_pts, num_racos, rng)
            all_synthetic.append(pts)
        return np.concatenate(all_synthetic, axis=0)

    @staticmethod
    def _shadow_points(
        neighbourhood: np.ndarray,
        sigma_vec:     np.ndarray,
        rng:           np.random.RandomState,
        shadow:        int,
    ) -> np.ndarray:
        k, n_f = neighbourhood.shape
        pts    = []
        for j in range(k):
            noise = rng.normal(0, sigma_vec, size=(shadow, n_f))
            pts.append(neighbourhood[j] + noise)
        return np.concatenate(pts, axis=0)

    def _affine_combinations(
        self,
        shadow_arr: np.ndarray,
        num_racos:  int,
        rng:        np.random.RandomState,
    ) -> np.ndarray:
        total_shadow = len(shadow_arr)
        results = []
        for _ in range(num_racos):
            idx = rng.randint(0, total_shadow, size=self.num_afcomb)
            w   = rng.randint(1, 100, size=self.num_afcomb).astype(float)
            w  /= w.sum()
            results.append(w @ shadow_arr[idx])
        return np.array(results)


class PosteriorLoRASOversampler(LoRASOversampler):
    """
    Posterior-aware LoRAS oversampling.

    NOTE: This is a *posterior-informed* approximation, not strict posterior
    sampling. Within each rare cell's k-NN neighbourhood, we average the
    per-dimension posterior variance to obtain a single noise scale σ_neigh,
    then use σ_neigh in Gaussian shadow-point generation. A strict
    posterior-sampling variant would draw shadow points from N(μ_i, diag(σ_i²))
    per neighbour i; that requires per-cell σ vectors which this neighbourhood-
    averaged form trades off for stability when posterior variances are noisy.

    The `sigma` argument is ignored.
    """

    def fit_resample(
        self,
        Z_rare_mean: np.ndarray,   # (n_rare, n_latent)  posterior mean μ
        Z_rare_var:  np.ndarray,   # (n_rare, n_latent)  posterior variance σ²
        Z_other:     np.ndarray,   # (n_other, n_latent)
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_rare, n_latent = Z_rare_mean.shape
        n_other          = len(Z_other)
        if n_rare < 2:
            raise ValueError(
                f"Posterior LoRAS requires at least 2 rare cells; got {n_rare}."
            )
        k       = self._resolve_k(n_rare)
        num_racos = max(1, (n_other - n_rare) // n_rare)

        rng   = np.random.RandomState(self.random_state)
        nbrs  = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(Z_rare_mean)
        _, indices = nbrs.kneighbors(Z_rare_mean)

        all_synthetic = []
        for i in range(n_rare):
            neighbourhood = Z_rare_mean[indices[i]]
            # Per-cell noise scale: average posterior std over the neighbourhood
            sigma_i = np.sqrt(Z_rare_var[indices[i]].mean(axis=0))
            sigma_i = np.maximum(sigma_i, 1e-6)

            shadow_pts = self._shadow_points_posterior(
                neighbourhood, sigma_i, rng, self.shadow
            )
            pts = self._affine_combinations(shadow_pts, num_racos, rng)
            all_synthetic.append(pts)

        synthetic = np.concatenate(all_synthetic, axis=0)

        X = np.concatenate([synthetic, Z_rare_mean, Z_other], axis=0)
        y = np.concatenate([
            np.ones(len(synthetic) + n_rare, dtype=np.int32),
            np.zeros(n_other, dtype=np.int32),
        ])
        return X, y

    @staticmethod
    def _shadow_points_posterior(
        neighbourhood: np.ndarray,
        sigma_vec:     np.ndarray,
        rng:           np.random.RandomState,
        shadow:        int,
    ) -> np.ndarray:
        k, n_f = neighbourhood.shape
        pts    = []
        for j in range(k):
            noise = rng.normal(0, sigma_vec, size=(shadow, n_f))
            pts.append(neighbourhood[j] + noise)
        return np.concatenate(pts, axis=0)
