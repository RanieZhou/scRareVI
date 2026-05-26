"""
Integration test for ScRareVI pipeline.
scVI training is mocked: we monkey-patch ScRareVI._train_scvi and
ScRareVI._get_latent so the test runs without a GPU or real scVI call.
"""
import warnings
import numpy as np
import pandas as pd
import anndata as ad
import pytest
from unittest.mock import patch
from scRareVI.pipeline import ScRareVI


N_CELLS_REF = 200
N_RARE_REF  = 25
N_LATENT    = 10
N_GENES     = 50


def _make_adata(n_cells, n_genes, n_rare, seed=0):
    rng = np.random.RandomState(seed)
    counts = rng.negative_binomial(5, 0.5, size=(n_cells, n_genes)).astype(np.float32)
    cell_type = ["other"] * n_cells
    for i in range(n_rare):
        cell_type[i] = "RareCell"
    adata = ad.AnnData(
        X   = counts,
        obs = pd.DataFrame({"cell_type": cell_type}, index=[f"c{i}" for i in range(n_cells)]),
        var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )
    return adata


def _fake_latent(adata, n_latent=N_LATENT, seed=0):
    """Synthetic latent: rare cells cluster at +3, others at 0."""
    rng = np.random.RandomState(seed)
    Z = rng.randn(adata.n_obs, n_latent).astype(np.float32)
    rare_mask = adata.obs["cell_type"] == "RareCell"
    Z[rare_mask.values] += 3.0
    return Z


def _fake_latent_var(adata, n_latent=N_LATENT, seed=1):
    rng = np.random.RandomState(seed)
    return np.abs(rng.randn(adata.n_obs, n_latent).astype(np.float32)) * 0.1 + 0.01


@pytest.fixture
def fitted_pipeline():
    adata_ref = _make_adata(N_CELLS_REF, N_GENES, N_RARE_REF)
    pipeline  = ScRareVI(n_latent=N_LATENT, oversampling="loras", random_state=0)

    with patch.object(pipeline, "_train_scvi",     return_value=None), \
         patch.object(pipeline, "_get_latent",     side_effect=lambda a: _fake_latent(a)), \
         patch.object(pipeline, "_get_latent_var", side_effect=lambda a: _fake_latent_var(a)):
        pipeline.fit(adata_ref, rare_label_col="cell_type", target_label="RareCell")

    return pipeline, adata_ref


class TestScRareVIFit:

    def test_fit_stores_model_components(self, fitted_pipeline):
        pipeline, _ = fitted_pipeline
        assert pipeline._classifier is not None
        assert pipeline._rejection  is not None
        assert pipeline._Z_rare_ref is not None
        assert pipeline._Z_rare_ref.shape[1] == N_LATENT

    def test_fit_rare_label_count(self, fitted_pipeline):
        pipeline, _ = fitted_pipeline
        assert len(pipeline._Z_rare_ref) == N_RARE_REF


class TestScRareVIPredict:

    def test_predict_returns_dataframe(self, fitted_pipeline):
        pipeline, adata_ref = fitted_pipeline
        adata_query = _make_adata(50, N_GENES, 5, seed=99)

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            result = pipeline.predict(adata_query)

        assert isinstance(result, pd.DataFrame)
        for col in ["cell_id", "rare_prob", "prototype_dist",
                    "local_density", "is_rare_call"]:
            assert col in result.columns, f"Missing column: {col}"
        assert len(result) == 50

    def test_predict_probabilities_in_range(self, fitted_pipeline):
        pipeline, _ = fitted_pipeline
        adata_query = _make_adata(50, N_GENES, 5, seed=88)

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            result = pipeline.predict(adata_query)

        assert result["rare_prob"].between(0, 1).all()
        assert result["is_rare_call"].isin([True, False]).all()

    def test_no_synthetic_in_output(self, fitted_pipeline):
        """Output must only contain real query cell IDs, never synthetic ones."""
        pipeline, _ = fitted_pipeline
        adata_query = _make_adata(30, N_GENES, 3, seed=77)
        query_ids   = set(adata_query.obs_names)

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            result = pipeline.predict(adata_query)

        assert set(result["cell_id"]).issubset(query_ids), \
            "Output contains non-query cell IDs (possibly synthetic)"


class TestOversamplingSetting:

    @pytest.mark.parametrize("ovs", ["none", "random", "smote", "loras", "posterior_loras"])
    def test_all_oversampling_modes_fit(self, ovs):
        adata_ref = _make_adata(N_CELLS_REF, N_GENES, N_RARE_REF)
        pipeline  = ScRareVI(oversampling=ovs, random_state=0)

        with patch.object(pipeline, "_train_scvi",     return_value=None), \
             patch.object(pipeline, "_get_latent",     side_effect=lambda a: _fake_latent(a)), \
             patch.object(pipeline, "_get_latent_var", side_effect=lambda a: _fake_latent_var(a)):
            pipeline.fit(adata_ref, rare_label_col="cell_type", target_label="RareCell")

        assert pipeline._classifier is not None


def test_public_api_importable():
    from scRareVI import (
        ScRareVI,
        LoRASOversampler,
        PosteriorLoRASOversampler,
        CalibratedRareClassifier,
        RejectionFilter,
    )
    from scRareVI.metrics import compute_all_metrics, auprc
    assert callable(ScRareVI)
    assert callable(compute_all_metrics)


class TestInputValidation:

    def test_target_label_absent_raises(self):
        adata = _make_adata(N_CELLS_REF, N_GENES, N_RARE_REF)
        pipeline = ScRareVI(n_latent=N_LATENT, random_state=0)
        with patch.object(pipeline, "_train_scvi",     return_value=None), \
             patch.object(pipeline, "_get_latent",     side_effect=lambda a: _fake_latent(a)), \
             patch.object(pipeline, "_get_latent_var", side_effect=lambda a: _fake_latent_var(a)):
            with pytest.raises(ValueError, match="target_label .* not found"):
                pipeline.fit(adata, rare_label_col="cell_type", target_label="NoSuchLabel")

    def test_rare_label_col_absent_raises(self):
        adata = _make_adata(N_CELLS_REF, N_GENES, N_RARE_REF)
        pipeline = ScRareVI(n_latent=N_LATENT, random_state=0)
        with pytest.raises(ValueError, match="rare_label_col .* not found"):
            pipeline.fit(adata, rare_label_col="missing_col", target_label="RareCell")

    def test_too_few_rare_raises(self):
        adata = _make_adata(N_CELLS_REF, N_GENES, n_rare=2)   # below MIN_RARE_TOTAL=4
        pipeline = ScRareVI(n_latent=N_LATENT, random_state=0)
        with patch.object(pipeline, "_train_scvi",     return_value=None), \
             patch.object(pipeline, "_get_latent",     side_effect=lambda a: _fake_latent(a)), \
             patch.object(pipeline, "_get_latent_var", side_effect=lambda a: _fake_latent_var(a)):
            with pytest.raises(ValueError, match="at least 4 rare cells"):
                pipeline.fit(adata, rare_label_col="cell_type", target_label="RareCell")


class TestCalibrationSplit:

    def test_holdout_calibration_used_when_enough_rare(self):
        """With n_rare=25 and cal_fraction=0.2, classifier should use
        the prefit-on-real-cells calibration path, not internal CV on augmented data."""
        from sklearn.calibration import CalibratedClassifierCV
        adata = _make_adata(N_CELLS_REF, N_GENES, N_RARE_REF)
        pipeline = ScRareVI(n_latent=N_LATENT, oversampling="loras",
                            calibration="isotonic", random_state=0)
        with patch.object(pipeline, "_train_scvi",     return_value=None), \
             patch.object(pipeline, "_get_latent",     side_effect=lambda a: _fake_latent(a)), \
             patch.object(pipeline, "_get_latent_var", side_effect=lambda a: _fake_latent_var(a)):
            pipeline.fit(adata, rare_label_col="cell_type", target_label="RareCell")
        clf = pipeline._classifier._clf
        assert isinstance(clf, CalibratedClassifierCV)
        # prefit pattern stores a single base estimator (no internal CV refits)
        assert len(clf.calibrated_classifiers_) == 1, \
            "Held-out calibration should use cv='prefit' (single calibrator)"

    @pytest.mark.parametrize("n_rare", [4, 5, 8])
    def test_small_rare_still_uses_holdout_calibration(self, n_rare):
        """At n_rare in [MIN_RARE_TOTAL .. moderate], calibration must still be
        prefit on real held-out cells — never fall back to internal CV that
        would see synthetic samples."""
        adata = _make_adata(N_CELLS_REF, N_GENES, n_rare=n_rare)
        pipeline = ScRareVI(n_latent=N_LATENT, oversampling="loras",
                            calibration="isotonic", random_state=0)
        with patch.object(pipeline, "_train_scvi",     return_value=None), \
             patch.object(pipeline, "_get_latent",     side_effect=lambda a: _fake_latent(a)), \
             patch.object(pipeline, "_get_latent_var", side_effect=lambda a: _fake_latent_var(a)):
            # n_rare=4 also triggers the small-cal warning
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pipeline.fit(adata, rare_label_col="cell_type", target_label="RareCell")
        assert len(pipeline._classifier._clf.calibrated_classifiers_) == 1, \
            "Held-out (prefit) calibration must be used regardless of rare count"

    def test_small_calibration_set_warns(self):
        """When n_rare_cal < SMALL_CAL_WARN, emit RuntimeWarning about calibration reliability."""
        adata = _make_adata(N_CELLS_REF, N_GENES, n_rare=5)   # cal_fraction=0.2 → 2 rare cal
        pipeline = ScRareVI(n_latent=N_LATENT, oversampling="loras",
                            calibration="isotonic", random_state=0)
        with patch.object(pipeline, "_train_scvi",     return_value=None), \
             patch.object(pipeline, "_get_latent",     side_effect=lambda a: _fake_latent(a)), \
             patch.object(pipeline, "_get_latent_var", side_effect=lambda a: _fake_latent_var(a)):
            with pytest.warns(RuntimeWarning, match="calibration may be unreliable"):
                pipeline.fit(adata, rare_label_col="cell_type", target_label="RareCell")


class TestGeneAlignment:

    def test_predict_reorders_query_genes(self, fitted_pipeline):
        """Query with shuffled gene order must still produce identical predictions."""
        pipeline, _ = fitted_pipeline
        adata_query = _make_adata(40, N_GENES, 4, seed=11)

        # Build a shuffled copy of adata_query
        rng = np.random.RandomState(0)
        perm = rng.permutation(N_GENES)
        X_shuf = adata_query.X[:, perm]
        adata_shuffled = ad.AnnData(
            X   = X_shuf,
            obs = adata_query.obs.copy(),
            var = pd.DataFrame(index=adata_query.var_names[perm]),
        )

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            ref_result   = pipeline.predict(adata_query)
            shuf_result  = pipeline.predict(adata_shuffled)

        # After alignment both should produce identical X going into _get_latent,
        # so probabilities and is_rare_call must match exactly.
        np.testing.assert_array_equal(ref_result["cell_id"], shuf_result["cell_id"])
        np.testing.assert_allclose(ref_result["rare_prob"],  shuf_result["rare_prob"])

    def test_predict_pads_missing_genes(self, fitted_pipeline):
        """Query missing some reference genes must not crash; missing genes are zero-padded."""
        pipeline, _ = fitted_pipeline
        adata_query = _make_adata(20, N_GENES, 2, seed=22)
        # Drop 5 genes from the query
        keep = list(adata_query.var_names[:-5])
        adata_subset = adata_query[:, keep].copy()

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            with pytest.warns(RuntimeWarning, match="padded with zeros"):
                result = pipeline.predict(adata_subset)
        assert len(result) == 20
        assert result["rare_prob"].between(0, 1).all()
