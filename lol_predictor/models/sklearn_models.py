"""Optional scikit-learn neural network predictor with standardized pre-match feature support."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from scipy import sparse

from lol_predictor.config import FeatureMode
from lol_predictor.domain import MatchDataset, OptionalDependencyError
from lol_predictor.encoding import FeatureExtractor
from lol_predictor.models.base import BaseMatchPredictor

logger = logging.getLogger(__name__)

try:
    from sklearn.neural_network import MLPClassifier  # type: ignore[import-untyped]

    HAS_SKLEARN = True
except ImportError:
    MLPClassifier = None
    HAS_SKLEARN = False


class MLPChampionPredictor(BaseMatchPredictor):
    """Multi-Layer Perceptron classifier backed by scikit-learn (explicit optional dependency)."""

    def __init__(
        self,
        feature_mode: FeatureMode = "role_aware",
        hidden_layer_sizes: Tuple[int, ...] = (128, 64),
        alpha: float = 1e-2,
        max_iter: int = 50,
        use_extra_features: bool = False,
        random_state: int = 42,
        name: Optional[str] = None,
    ) -> None:
        if not HAS_SKLEARN:
            raise OptionalDependencyError(
                "MLPChampionPredictor requires scikit-learn. Install with: pip install '.[sklearn]'"
            )
        default_name = (
            f"Sklearn MLP ({feature_mode}) + Pre-Match"
            if use_extra_features
            else f"Sklearn MLP ({feature_mode})"
        )
        super().__init__(name=name or default_name)
        self.feature_mode: FeatureMode = feature_mode
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.use_extra_features = use_extra_features
        self.random_state = random_state
        self.extractor_: Optional[FeatureExtractor] = None
        self.extra_mean_: Optional[np.ndarray] = None
        self.extra_std_: Optional[np.ndarray] = None
        self.model_: Optional[object] = None

    def _build_matrix(self, dataset: MatchDataset, fit_scaler: bool = False) -> sparse.csr_matrix:
        assert self.extractor_ is not None
        X_draft = self.extractor_.transform(dataset)
        if not (self.use_extra_features and dataset.extra_features is not None):
            return X_draft
        extra = np.asarray(dataset.extra_features, dtype=np.float32)
        if fit_scaler:
            self.extra_mean_ = extra.mean(axis=0)
            std = extra.std(axis=0)
            self.extra_std_ = np.where(std > 1e-6, std, 1.0)
        assert self.extra_mean_ is not None and self.extra_std_ is not None
        extra_scaled = (extra - self.extra_mean_) / self.extra_std_
        return sparse.hstack([X_draft, sparse.csr_matrix(extra_scaled)], format="csr")

    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> MLPChampionPredictor:
        if sample_weight is not None:
            logger.debug(
                "%s: sklearn MLPClassifier does not support sample_weight; training unweighted.",
                self.name,
            )
        self.extractor_ = FeatureExtractor(train.num_champions, mode=self.feature_mode)
        X_train = self._build_matrix(train, fit_scaler=True)
        y_train = train.y.astype(np.int32)

        clf = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            max_iter=self.max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=self.random_state,
        )
        clf.fit(X_train, y_train)
        self.model_ = clf
        self._record_fit_metadata(train)
        return self

    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        self._require_fitted()
        assert self.extractor_ is not None and self.model_ is not None
        X = self._build_matrix(dataset, fit_scaler=False)
        return np.asarray(self.model_.predict_proba(X)[:, 1], dtype=np.float64)  # type: ignore[attr-defined]
