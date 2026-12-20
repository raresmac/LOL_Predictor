"""Optional XGBoost gradient boosted decision tree predictor."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import sparse

from lol_predictor.config import FeatureMode
from lol_predictor.domain import MatchDataset, OptionalDependencyError
from lol_predictor.encoding import FeatureExtractor
from lol_predictor.models.base import BaseMatchPredictor

try:
    import xgboost as xgb  # type: ignore[import-untyped]

    HAS_XGBOOST = True
except ImportError:
    xgb = None
    HAS_XGBOOST = False


class XGBoostPredictor(BaseMatchPredictor):
    """Gradient Boosted Decision Tree predictor backed by XGBoost with validation early stopping."""

    def __init__(
        self,
        feature_mode: FeatureMode = "role_aware",
        n_estimators: int = 400,
        max_depth: int = 4,
        learning_rate: float = 0.04,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        early_stopping_rounds: int = 25,
        use_extra_features: bool = False,
        extra_only: bool = False,
        random_state: int = 42,
        name: Optional[str] = None,
    ) -> None:
        if not HAS_XGBOOST:
            raise OptionalDependencyError(
                "XGBoostPredictor requires xgboost. Install with: pip install '.[xgboost]'"
            )
        if name is None:
            if extra_only:
                name = "XGBoost (Pre-Match Only)"
            elif use_extra_features:
                name = f"XGBoost ({feature_mode}) + Pre-Match"
            else:
                name = f"XGBoost ({feature_mode})"
        super().__init__(name=name)
        self.feature_mode: FeatureMode = feature_mode
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.early_stopping_rounds = early_stopping_rounds
        self.use_extra_features = use_extra_features
        self.extra_only = extra_only
        self.random_state = random_state
        self.extractor_: Optional[FeatureExtractor] = None
        self.model_: Optional[object] = None

    def _build_matrix(self, dataset: MatchDataset):
        if self.extra_only:
            if dataset.extra_features is None:
                raise ValueError("extra_only=True requires dataset.extra_features.")
            return np.asarray(dataset.extra_features, dtype=np.float32)
        assert self.extractor_ is not None
        X_draft = self.extractor_.transform(dataset)
        if self.use_extra_features and dataset.extra_features is not None:
            return sparse.hstack([X_draft, sparse.csr_matrix(dataset.extra_features)], format="csr")
        return X_draft

    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> XGBoostPredictor:
        if not self.extra_only:
            self.extractor_ = FeatureExtractor(train.num_champions, mode=self.feature_mode)
        X_train = self._build_matrix(train)
        y_train = train.y.astype(np.int32)

        params = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.random_state,
        )
        if val is not None and len(val) > 0:
            X_val = self._build_matrix(val)
            y_val = val.y.astype(np.int32)
            clf = xgb.XGBClassifier(**params, early_stopping_rounds=self.early_stopping_rounds)
            clf.fit(X_train, y_train, sample_weight=sample_weight, eval_set=[(X_val, y_val)], verbose=False)
        else:
            clf = xgb.XGBClassifier(**params)
            clf.fit(X_train, y_train, sample_weight=sample_weight, verbose=False)

        self.model_ = clf
        self._record_fit_metadata(train)
        return self

    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        self._require_fitted()
        assert self.model_ is not None
        X = self._build_matrix(dataset)
        return np.asarray(self.model_.predict_proba(X)[:, 1], dtype=np.float64)  # type: ignore[attr-defined]
