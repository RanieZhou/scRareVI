import numpy as np
import pytest
from scRareVI.rejection import RejectionFilter


def _rare_ref(n=20, n_latent=5, seed=0):
    return np.random.RandomState(seed).randn(n, n_latent).astype(np.float32)


class TestRejectionFilter:

    def test_all_pass_near_prototype(self):
        Z_ref = _rare_ref(20)
        rf = RejectionFilter(prob_threshold=0.5,
                             dist_quantile=1.0,
                             density_quantile=0.0)
        rf.fit(Z_ref)
        probs    = np.ones(20)
        accepted = rf.filter(Z_ref, probs)
        assert accepted.all()

    def test_prob_gate(self):
        Z_ref = _rare_ref(20)
        rf = RejectionFilter(prob_threshold=0.9,
                             dist_quantile=1.0,
                             density_quantile=0.0)
        rf.fit(Z_ref)
        probs    = np.array([0.8]*10 + [0.95]*10)
        accepted = rf.filter(Z_ref, probs)
        assert accepted[:10].sum() == 0
        assert accepted[10:].sum() == 10

    def test_prototype_distances_shape(self):
        Z_ref  = _rare_ref(20)
        rf = RejectionFilter()
        rf.fit(Z_ref)
        Z_query = np.random.randn(50, 5).astype(np.float32)
        dists   = rf.prototype_distances(Z_query)
        assert dists.shape == (50,)
        assert (dists >= 0).all()

    def test_local_density_shape(self):
        Z_ref = _rare_ref(20)
        rf = RejectionFilter(k_density=5)
        rf.fit(Z_ref)
        Z_query = np.random.randn(30, 5).astype(np.float32)
        dens    = rf.local_density(Z_query)
        assert dens.shape == (30,)
        assert (dens >= 0).all()

    def test_far_cells_rejected(self):
        Z_ref = _rare_ref(20, n_latent=2, seed=0)
        rf = RejectionFilter(prob_threshold=0.5,
                             dist_quantile=0.95,
                             density_quantile=0.0)
        rf.fit(Z_ref)
        Z_far    = np.ones((10, 2), dtype=np.float32) * 100.0
        probs_ok = np.ones(10)
        accepted = rf.filter(Z_far, probs_ok)
        assert accepted.sum() == 0, "Far-away cells should be rejected by distance gate"

    def test_not_fit_raises(self):
        rf = RejectionFilter()
        with pytest.raises(RuntimeError, match="not fitted"):
            rf.filter(np.zeros((5, 3)), np.ones(5))

    def test_reference_density_uses_loo(self):
        """Reference density threshold must use leave-one-out kNN, so the self-neighbour
        at distance 0 does not inflate reference density and over-reject query cells."""
        rng = np.random.RandomState(0)
        Z_ref = rng.randn(30, 4).astype(np.float32)
        rf = RejectionFilter(prob_threshold=0.0,
                             dist_quantile=None,
                             density_quantile=0.5,    # median density
                             k_density=5)
        rf.fit(Z_ref)
        # A held-out cell drawn from the same distribution should pass the density
        # gate at least as often as a random reference cell — i.e., the threshold
        # is not pathologically high.
        Z_held = rng.randn(200, 4).astype(np.float32)
        probs  = np.ones(200)
        accepted = rf.filter(Z_held, probs)
        # If self-neighbour leak were present, density threshold would be inflated
        # (because ref densities all include a 0-distance neighbour) and almost
        # nothing would pass. With LOO, roughly half should pass.
        assert accepted.sum() >= 40, f"Only {accepted.sum()}/200 passed — density threshold likely inflated"
