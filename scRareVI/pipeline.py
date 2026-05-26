"""
ScRareVI — end-to-end rare-cell retrieval pipeline.

fit(adata_ref, ...)  :  train scVI → embed reference → train/cal split → LoRAS on train →
                        base classifier + prefit calibration on held-out + rejection filter
predict(adata_query) :  align query genes to reference → embed → classify → rejection →
                        return DataFrame

The pipeline is split into protected helper methods (_train_scvi, _get_latent,
_get_latent_var) so they can be monkey-patched in tests without a GPU.
"""

from __future__ import annotations
import warnings
from typing import Optional
import numpy as np
import pandas as pd
import anndata as ad

from scRareVI.oversampling import LoRASOversampler, PosteriorLoRASOversampler
from scRareVI.classifier   import CalibratedRareClassifier
from scRareVI.rejection    import RejectionFilter

from imblearn.over_sampling import SMOTE, RandomOverSampler


# Below MIN_RARE_TOTAL rare cells, fit() raises. At this floor the train/cal split
# yields 2 rare cal + 2 rare train, which is the minimum for LoRAS (k>=1) and a
# 2-point calibration set. Calibration quality at that floor is poor — callers
# get a RuntimeWarning when n_rare_cal < SMALL_CAL_WARN.
MIN_RARE_TOTAL = 4
SMALL_CAL_WARN = 5


class ScRareVI:
    """
    Parameters
    ----------
    n_latent          : scVI latent dimension.
    n_layers          : scVI encoder/decoder depth.
    oversampling      : 'none' | 'random' | 'smote' | 'loras' | 'posterior_loras'
    classifier        : 'lr' | 'knn' | 'rf'
    calibration       : 'isotonic' | 'sigmoid' | None
    cal_fraction      : Fraction of reference cells (per class) reserved for held-out
                        probability calibration. Calibration is fit on REAL cells only,
                        never on synthetic samples.
    prob_threshold    : Minimum P(rare) for a query cell to be called rare.
    dist_quantile     : Quantile used to set prototype-distance threshold (None = off).
    density_quantile  : Quantile used to set local-density threshold (None = off).
    random_state      : Global reproducibility seed.
    """

    def __init__(
        self,
        n_latent:         int   = 20,
        n_layers:         int   = 2,
        oversampling:     str   = "loras",
        classifier:       str   = "lr",
        calibration:      Optional[str] = None,
        cal_fraction:     float = 0.2,
        prob_threshold:   float = 0.5,
        dist_quantile:    Optional[float] = 0.95,
        density_quantile: Optional[float] = 0.05,
        random_state:     int   = 42,
        accelerator:      str   = "auto",
    ):
        self.n_latent         = n_latent
        self.n_layers         = n_layers
        self.oversampling     = oversampling
        self.classifier       = classifier
        self.calibration      = calibration
        self.cal_fraction     = cal_fraction
        self.prob_threshold   = prob_threshold
        self.dist_quantile    = dist_quantile
        self.density_quantile = density_quantile
        self.random_state     = random_state
        self.accelerator      = accelerator

        self._scvi_model = None
        self._classifier: Optional[CalibratedRareClassifier] = None
        self._rejection:  Optional[RejectionFilter]          = None
        self._Z_rare_ref: Optional[np.ndarray]               = None
        self._ref_var_names: Optional[list[str]]             = None
        self._ref_batch_key: Optional[str]                   = None
        self._ref_layer: Optional[str]                       = None

    # ──────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────

    def fit(
        self,
        adata_ref:      ad.AnnData,
        rare_label_col: str,
        target_label:   str,
        batch_key:      Optional[str] = None,
        max_epochs:     int = 400,
        layer:          Optional[str] = None,
    ) -> "ScRareVI":
        """
        Train scVI on adata_ref, build LoRAS-augmented training set,
        fit calibrated classifier and rejection filter.
        """
        # ── Input validation ───────────────────────────────────────────
        if rare_label_col not in adata_ref.obs.columns:
            raise ValueError(
                f"rare_label_col '{rare_label_col}' not found in adata_ref.obs "
                f"(have: {list(adata_ref.obs.columns)})."
            )
        labels = adata_ref.obs[rare_label_col].astype(str).values
        rare_mask = labels == str(target_label)
        n_rare = int(rare_mask.sum())
        if n_rare == 0:
            raise ValueError(
                f"target_label '{target_label}' not found in adata_ref.obs['{rare_label_col}']. "
                f"Unique values: {sorted(set(labels))[:20]}..."
            )
        if n_rare < MIN_RARE_TOTAL:
            raise ValueError(
                f"Need at least {MIN_RARE_TOTAL} rare cells to fit; got {n_rare}. "
                f"Consider lowering Leiden resolution or relabelling."
            )
        if (~rare_mask).sum() < MIN_RARE_TOTAL:
            raise ValueError(
                f"Need at least {MIN_RARE_TOTAL} non-rare cells; got {(~rare_mask).sum()}."
            )

        # ── Persist reference schema for query alignment ───────────────
        self._ref_var_names = list(adata_ref.var_names)
        self._ref_batch_key = batch_key
        self._ref_layer = layer

        # ── Step 1: train scVI on all reference cells ──────────────────
        self._train_scvi(adata_ref, batch_key=batch_key,
                         max_epochs=max_epochs, layer=layer)

        # ── Step 2: latent embeddings ─────────────────────────────────
        Z_ref  = self._get_latent(adata_ref)
        Z_rare = Z_ref[rare_mask]
        Z_other = Z_ref[~rare_mask]
        self._Z_rare_ref = Z_rare   # full rare set for rejection prototype/density

        # ── Step 3: train/cal split on REAL cells only ────────────────
        # When calibration is requested we ALWAYS hold out real cells; the design
        # contract is that the calibrator never sees synthetic samples. Users who
        # want to skip calibration entirely pass calibration=None.
        use_holdout = (
            self.calibration is not None
            and self.cal_fraction is not None
            and self.cal_fraction > 0
        )

        (Z_rare_tr, Z_rare_cal,
         Z_other_tr, Z_other_cal) = self._split_train_cal(Z_rare, Z_other, use_holdout)

        if use_holdout and len(Z_rare_cal) < SMALL_CAL_WARN:
            warnings.warn(
                f"Calibration set has only {len(Z_rare_cal)} rare cells "
                f"(< {SMALL_CAL_WARN}); probability calibration may be unreliable. "
                f"Consider calibration=None or calibration='sigmoid'.",
                RuntimeWarning,
            )

        # ── Step 4: oversampling on TRAIN split only ──────────────────
        Z_rare_var_tr = None
        if self.oversampling == "posterior_loras":
            Z_var_all = self._get_latent_var(adata_ref)
            # Variance for the rare-train subset only (no leak from cal split)
            rare_indices = np.where(rare_mask)[0]
            # Z_rare ordering matches np.where(rare_mask)[0]; the split kept ordering
            # via a permutation we control. Map back via the permutation stored on self.
            Z_rare_var = Z_var_all[rare_indices]
            Z_rare_var_tr = Z_rare_var[self._rare_train_idx]

        X_train, y_train = self._oversample(
            Z_rare_tr, Z_other_tr, Z_rare_var_tr=Z_rare_var_tr
        )

        # ── Step 5: classifier + (optional) prefit calibration ────────
        if use_holdout:
            X_cal = np.concatenate([Z_rare_cal, Z_other_cal])
            y_cal = np.concatenate([
                np.ones(len(Z_rare_cal), dtype=np.int32),
                np.zeros(len(Z_other_cal), dtype=np.int32),
            ])
        else:
            X_cal, y_cal = None, None

        self._classifier = CalibratedRareClassifier(
            base=self.classifier,
            calibration=self.calibration,
            random_state=self.random_state,
        ).fit(X_train, y_train, X_cal=X_cal, y_cal=y_cal)

        # ── Step 6: rejection filter on all reference rare cells ──────
        self._rejection = RejectionFilter(
            prob_threshold   = self.prob_threshold,
            dist_quantile    = self.dist_quantile,
            density_quantile = self.density_quantile,
        ).fit(Z_rare)

        return self

    def predict(self, adata_query: ad.AnnData) -> pd.DataFrame:
        """
        Map query cells to latent space, classify, apply rejection filter.

        Query genes are aligned to the reference: shared genes are reordered to
        match training order; reference genes missing from the query are padded
        with zeros; query-only genes are dropped. Original cell IDs are preserved.
        """
        self._check_fitted()
        adata_query_aligned = self._align_query_genes(adata_query)
        Z_query = self._get_latent(adata_query_aligned)

        probs    = self._classifier.predict_proba(Z_query)
        dists    = self._rejection.prototype_distances(Z_query)
        density  = self._rejection.local_density(Z_query)
        accepted = self._rejection.filter(Z_query, probs)

        return pd.DataFrame({
            "cell_id":        adata_query.obs_names.tolist(),
            "rare_prob":      probs,
            "prototype_dist": dists,
            "local_density":  density,
            "is_rare_call":   accepted,
        })

    def transform(self, adata: ad.AnnData) -> np.ndarray:
        """Return latent embeddings for adata using the trained scVI model."""
        self._check_fitted()
        return self._get_latent(self._align_query_genes(adata))

    # ──────────────────────────────────────────────────────────────────
    # Protected helpers (monkey-patched in tests)
    # ──────────────────────────────────────────────────────────────────

    def _resolve_accelerator(self) -> str:
        """Resolve 'auto' → mps > cuda > cpu based on what's available."""
        if self.accelerator != "auto":
            return self.accelerator
        try:
            import torch
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _train_scvi(
        self,
        adata:      ad.AnnData,
        batch_key:  Optional[str] = None,
        max_epochs: int = 400,
        layer:      Optional[str] = None,
    ) -> None:
        import scvi
        scvi.settings.seed = self.random_state
        scvi.model.SCVI.setup_anndata(
            adata,
            layer     = layer,
            batch_key = batch_key,
        )
        self._scvi_model = scvi.model.SCVI(
            adata,
            n_latent = self.n_latent,
            n_layers = self.n_layers,
        )
        accelerator = self._resolve_accelerator()
        self._scvi_model.train(
            max_epochs     = max_epochs,
            early_stopping = True,
            plan_kwargs    = {"lr": 1e-3},
            accelerator    = accelerator,
            devices        = 1,
        )

    def _get_latent(self, adata: ad.AnnData) -> np.ndarray:
        return self._scvi_model.get_latent_representation(
            adata, give_mean=True
        ).astype(np.float32)

    def _get_latent_var(self, adata: ad.AnnData) -> np.ndarray:
        _, var = self._scvi_model.get_latent_representation(
            adata, give_mean=True, return_dist=True
        )
        return var.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────

    def _split_train_cal(
        self,
        Z_rare: np.ndarray,
        Z_other: np.ndarray,
        use_holdout: bool,
    ):
        """Stratified train/cal split. When use_holdout=False, cal arrays are empty."""
        rng_rare  = np.random.RandomState(self.random_state)
        rng_other = np.random.RandomState(self.random_state + 1)
        n_rare    = len(Z_rare)
        n_other   = len(Z_other)

        perm_rare  = rng_rare.permutation(n_rare)
        perm_other = rng_other.permutation(n_other)

        if not use_holdout:
            self._rare_train_idx = perm_rare
            return (Z_rare[perm_rare], Z_rare[:0],
                    Z_other[perm_other], Z_other[:0])

        n_rare_cal  = max(2, int(round(n_rare  * self.cal_fraction)))
        n_other_cal = max(2, int(round(n_other * self.cal_fraction)))
        # Cap cal sizes so train has enough cells for LoRAS (>= 2 rare)
        n_rare_cal  = min(n_rare_cal,  n_rare  - 2)
        n_other_cal = min(n_other_cal, n_other - 2)

        rare_cal_idx,  rare_tr_idx  = perm_rare[:n_rare_cal],  perm_rare[n_rare_cal:]
        other_cal_idx, other_tr_idx = perm_other[:n_other_cal], perm_other[n_other_cal:]

        self._rare_train_idx = rare_tr_idx
        return (
            Z_rare[rare_tr_idx],  Z_rare[rare_cal_idx],
            Z_other[other_tr_idx], Z_other[other_cal_idx],
        )

    def _oversample(
        self,
        Z_rare:  np.ndarray,
        Z_other: np.ndarray,
        Z_rare_var_tr: Optional[np.ndarray] = None,
    ):
        method = self.oversampling

        if method == "none":
            X = np.concatenate([Z_rare, Z_other])
            y = np.concatenate([np.ones(len(Z_rare)), np.zeros(len(Z_other))]).astype(np.int32)
            return X, y

        if method == "random":
            X_base = np.concatenate([Z_rare, Z_other])
            y_base = np.concatenate([np.ones(len(Z_rare)), np.zeros(len(Z_other))]).astype(np.int32)
            return RandomOverSampler(random_state=self.random_state).fit_resample(X_base, y_base)

        if method == "smote":
            X_base = np.concatenate([Z_rare, Z_other])
            y_base = np.concatenate([np.ones(len(Z_rare)), np.zeros(len(Z_other))]).astype(np.int32)
            k_sm   = max(1, min(5, len(Z_rare) - 1))
            return SMOTE(random_state=self.random_state, k_neighbors=k_sm).fit_resample(X_base, y_base)

        if method == "loras":
            return LoRASOversampler(random_state=self.random_state).fit_resample(Z_rare, Z_other)

        if method == "posterior_loras":
            if Z_rare_var_tr is None:
                raise ValueError("posterior_loras requires Z_rare_var_tr.")
            return PosteriorLoRASOversampler(random_state=self.random_state).fit_resample(
                Z_rare, Z_rare_var_tr, Z_other
            )

        raise ValueError(f"Unknown oversampling method '{method}'. "
                         f"Choose from: none, random, smote, loras, posterior_loras")

    def _align_query_genes(self, adata_query: ad.AnnData) -> ad.AnnData:
        """
        Reorder query genes to match reference; pad missing reference genes with 0;
        drop query-only genes. Preserves obs (including obs_names and batch column).
        """
        if self._ref_var_names is None:
            return adata_query  # not fitted yet; let downstream raise

        ref_vars   = self._ref_var_names
        query_vars = list(adata_query.var_names)
        if query_vars == ref_vars:
            if self._ref_layer is not None and self._ref_layer not in adata_query.layers:
                raise ValueError(
                    f"Query AnnData is missing layer '{self._ref_layer}', which was "
                    f"used when fitting the reference scVI model."
                )
            return adata_query  # already aligned

        query_idx = {g: i for i, g in enumerate(query_vars)}
        n_query   = adata_query.n_obs
        if self._ref_layer is not None:
            if self._ref_layer not in adata_query.layers:
                raise ValueError(
                    f"Query AnnData is missing layer '{self._ref_layer}', which was "
                    f"used when fitting the reference scVI model."
                )
            X_in = adata_query.layers[self._ref_layer]
        else:
            X_in = adata_query.X
        if hasattr(X_in, "toarray"):
            X_in = X_in.toarray()
        X_in = np.asarray(X_in)

        present_ref = [g for g in ref_vars if g in query_idx]
        n_missing   = len(ref_vars) - len(present_ref)
        n_dropped   = len(query_vars) - len(present_ref)
        if n_missing or n_dropped:
            warnings.warn(
                f"Query gene alignment: {len(present_ref)}/{len(ref_vars)} ref genes "
                f"present in query; {n_missing} padded with zeros; {n_dropped} query-"
                f"only genes dropped.",
                RuntimeWarning,
            )

        X_aligned = np.zeros((n_query, len(ref_vars)), dtype=np.float32)
        for i, g in enumerate(ref_vars):
            j = query_idx.get(g)
            if j is not None:
                X_aligned[:, i] = X_in[:, j].ravel()

        aligned = ad.AnnData(
            X   = X_aligned,
            obs = adata_query.obs.copy(),
            var = pd.DataFrame(index=ref_vars),
        )
        if self._ref_layer is not None:
            aligned.layers[self._ref_layer] = X_aligned.copy()
        return aligned

    def _check_fitted(self) -> None:
        if self._classifier is None or self._rejection is None:
            raise RuntimeError("ScRareVI is not fitted. Call fit() first.")
