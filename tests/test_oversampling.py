import numpy as np
import pytest
from scRareVI.oversampling import LoRASOversampler, PosteriorLoRASOversampler


def _make_latent(n_rare=20, n_other=200, n_latent=10, seed=0):
    rng = np.random.RandomState(seed)
    Z_rare  = rng.randn(n_rare,  n_latent).astype(np.float32) + 3.0
    Z_other = rng.randn(n_other, n_latent).astype(np.float32)
    return Z_rare, Z_other


class TestLoRASOversampler:

    def test_output_shapes(self):
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        n_min_aug = (y_aug == 1).sum()
        n_maj     = (y_aug == 0).sum()
        assert n_min_aug >= len(Z_rare)
        assert n_maj == len(Z_other)
        assert X_aug.shape[1] == Z_rare.shape[1]

    def test_no_test_contamination(self):
        """Synthetic cells must not duplicate original rare cells exactly."""
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        n_synthetic = (y_aug == 1).sum() - len(Z_rare)
        synthetic = X_aug[:n_synthetic]
        for s in synthetic:
            matches = np.all(np.isclose(Z_rare, s, atol=1e-6), axis=1)
            assert not matches.any(), "Synthetic sample is identical to original rare cell"

    def test_majority_preserved(self):
        """Majority cells must be passed through unchanged."""
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        X_maj = X_aug[y_aug == 0]
        assert np.allclose(np.sort(X_maj, axis=0), np.sort(Z_other, axis=0))

    def test_k_clamped_to_n_rare_minus_one(self):
        """k must not exceed n_rare - 1; LoRAS should not crash."""
        Z_rare, Z_other = _make_latent(n_rare=4, n_other=40)
        ovs = LoRASOversampler(k=10, shadow=5, num_afcomb=3, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        assert len(X_aug) > len(Z_rare) + len(Z_other)

    def test_determinism(self):
        Z_rare, Z_other = _make_latent()
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=7)
        X1, _ = ovs.fit_resample(Z_rare, Z_other)
        X2, _ = ovs.fit_resample(Z_rare, Z_other)
        assert np.allclose(X1, X2)

    def test_single_rare_raises(self):
        """LoRAS cannot oversample from a single rare cell — must raise, not crash."""
        Z_rare  = np.zeros((1, 5), dtype=np.float32)
        Z_other = np.ones((20, 5), dtype=np.float32)
        ovs = LoRASOversampler(k=3, random_state=0)
        with pytest.raises(ValueError, match="at least 2 rare cells"):
            ovs.fit_resample(Z_rare, Z_other)


class TestPosteriorLoRASOversampler:

    def test_output_shape(self):
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        Z_var = np.abs(np.random.RandomState(1).randn(*Z_rare.shape)) * 0.1
        ovs = PosteriorLoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_var, Z_other)
        assert X_aug.shape[1] == Z_rare.shape[1]
        assert (y_aug == 0).sum() == len(Z_other)

    def test_higher_variance_spreads_synthetics(self):
        """Cells with high posterior variance should produce more spread synthetics."""
        n_latent = 2
        Z_rare_lo = np.zeros((10, n_latent), dtype=np.float32)
        Z_var_lo  = np.full((10, n_latent), 0.001, dtype=np.float32)
        Z_rare_hi = np.zeros((10, n_latent), dtype=np.float32)
        Z_var_hi  = np.full((10, n_latent), 1.0,   dtype=np.float32)
        Z_other   = np.ones((100, n_latent), dtype=np.float32) * 10

        ovs = PosteriorLoRASOversampler(k=3, shadow=20, num_afcomb=5, random_state=42)
        X_lo, y_lo = ovs.fit_resample(Z_rare_lo, Z_var_lo, Z_other)
        X_hi, y_hi = ovs.fit_resample(Z_rare_hi, Z_var_hi, Z_other)

        n_syn_lo = (y_lo == 1).sum() - len(Z_rare_lo)
        n_syn_hi = (y_hi == 1).sum() - len(Z_rare_hi)
        syn_lo = X_lo[:n_syn_lo]
        syn_hi = X_hi[:n_syn_hi]
        std_lo = syn_lo.std(axis=0).mean()
        std_hi = syn_hi.std(axis=0).mean()
        assert std_hi > std_lo, "Higher posterior variance should spread synthetics more"
