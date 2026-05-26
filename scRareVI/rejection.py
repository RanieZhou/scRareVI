"""
Three-gate rejection filter for rare-cell calling.

Gates (applied with AND logic):
  1. Probability gate  : P(rare | z) >= prob_threshold
  2. Distance gate     : Euclidean distance to rare-cell prototype <= dist_threshold
                         (threshold set at dist_quantile of reference distances)
  3. Density gate      : local kNN density score >= density_threshold
                         (threshold set at density_quantile of reference density,
                          using LEAVE-ONE-OUT kNN so the self-neighbour at
                          distance 0 does not inflate reference density)

Setting a quantile to None disables that gate.
"""

from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors


class RejectionFilter:
    """
    Parameters
    ----------
    prob_threshold    : Minimum P(rare) probability to pass gate 1.
    dist_quantile     : Quantile of prototype distances on reference rare cells used
                        to set the distance threshold. 0.95 = accept cells within the
                        95th-percentile distance of reference rare cells. None = off.
    density_quantile  : Quantile of kNN density on reference rare cells (LOO) below
                        which query cells are rejected. 0.05 = reject bottom-5%. None = off.
    k_density         : Neighbours used for local density estimation on the query side.
    """

    def __init__(self, prob_threshold: float = 0.5,
                 dist_quantile: float | None = 0.95,
                 density_quantile: float | None = 0.05,
                 k_density: int = 10):
        self.prob_threshold   = prob_threshold
        self.dist_quantile    = dist_quantile
        self.density_quantile = density_quantile
        self.k_density        = k_density
        self._Z_rare_ref: np.ndarray | None = None
        self._prototype:  np.ndarray | None = None
        self._dist_threshold:    float | None = None
        self._density_threshold: float | None = None
        self._density_nn        = None

    def fit(self, Z_rare_ref: np.ndarray) -> "RejectionFilter":
        """Fit thresholds from reference rare-cell latent vectors. (n_rare_ref, n_latent)"""
        n_ref = len(Z_rare_ref)
        if n_ref < 2:
            raise ValueError(
                f"RejectionFilter requires at least 2 reference rare cells; got {n_ref}."
            )
        self._Z_rare_ref = Z_rare_ref.copy()
        self._prototype  = Z_rare_ref.mean(axis=0)

        ref_dists = np.linalg.norm(Z_rare_ref - self._prototype, axis=1)
        if self.dist_quantile is not None:
            self._dist_threshold = float(np.quantile(ref_dists, self.dist_quantile))

        # Query-side kNN: k neighbours over reference rare cells.
        k_query = max(1, min(self.k_density, n_ref - 1))
        self._density_nn = NearestNeighbors(n_neighbors=k_query, algorithm='ball_tree')
        self._density_nn.fit(Z_rare_ref)

        if self.density_quantile is not None:
            # Leave-one-out density on reference: query k+1 neighbours of each ref
            # cell against the ref set itself, drop column 0 (self at distance 0).
            k_loo = max(2, min(self.k_density + 1, n_ref))
            nn_loo = NearestNeighbors(n_neighbors=k_loo, algorithm='ball_tree').fit(Z_rare_ref)
            dists_loo, _ = nn_loo.kneighbors(Z_rare_ref)
            ref_dens = 1.0 / (dists_loo[:, 1:].mean(axis=1) + 1e-9)
            self._density_threshold = float(np.quantile(ref_dens, self.density_quantile))

        return self

    def filter(self, Z_query: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Boolean mask — True if cell passes all active gates."""
        if self._prototype is None:
            raise RuntimeError("RejectionFilter is not fitted. Call fit() first.")

        mask = probs >= self.prob_threshold

        if self._dist_threshold is not None:
            dists = self.prototype_distances(Z_query)
            mask  = mask & (dists <= self._dist_threshold)

        if self._density_threshold is not None:
            dens = self.local_density(Z_query)
            mask = mask & (dens >= self._density_threshold)

        return mask

    def prototype_distances(self, Z: np.ndarray) -> np.ndarray:
        """Euclidean distance from each cell to the rare-cell prototype centroid."""
        if self._prototype is None:
            raise RuntimeError("RejectionFilter is not fitted. Call fit() first.")
        return np.linalg.norm(Z - self._prototype, axis=1)

    def local_density(self, Z: np.ndarray) -> np.ndarray:
        """Local density: inverse mean distance to k nearest reference rare cells."""
        if self._density_nn is None:
            raise RuntimeError("RejectionFilter is not fitted. Call fit() first.")
        dists, _ = self._density_nn.kneighbors(Z)
        return 1.0 / (dists.mean(axis=1) + 1e-9)
