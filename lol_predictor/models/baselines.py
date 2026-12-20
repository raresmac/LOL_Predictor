"""Strong, zero-extra-dependency statistical baselines using NumPy and SciPy."""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, sparse

from lol_predictor.config import FeatureMode
from lol_predictor.domain import MatchDataset
from lol_predictor.encoding import FeatureExtractor
from lol_predictor.models.base import BaseMatchPredictor

logger = logging.getLogger(__name__)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class MajorityClassPredictor(BaseMatchPredictor):
    """
    Sanity baseline that always outputs the training set's Blue-side (Team 1) win rate.

    Essential benchmark: any learned model must outperform this in Log-Loss, Brier Score,
    ROC-AUC (> 0.50), and Accuracy.
    """

    def __init__(self, name: str = "Majority / Blue-Side Baseline") -> None:
        super().__init__(name=name)
        self._prior: float = 0.5

    @property
    def prior(self) -> float:
        return self._prior

    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> MajorityClassPredictor:
        if len(train) == 0:
            raise ValueError("Cannot fit MajorityClassPredictor on an empty dataset.")
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            prior = float(np.sum(w * train.y) / np.sum(w))
        else:
            prior = float(np.mean(train.y))
        self._prior = float(np.clip(prior, 1e-6, 1.0 - 1e-6))
        self._record_fit_metadata(train)
        return self

    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        self._require_fitted()
        return np.full(len(dataset), self._prior, dtype=np.float64)


class LogisticRegressionPredictor(BaseMatchPredictor):
    """
    Exact L2-regularized Logistic Regression solved via L-BFGS-B on sparse CSR features.

    Supports both:
    - 'composition': team-wide (+1/-1) champion indicator differences
    - 'role_aware': role-specific (+1/-1) indicators across (Top, Jungle, Mid, Bot, Support)

    The intercept captures the systematic Blue-side (Team 1) advantage.
    """

    def __init__(
        self,
        feature_mode: FeatureMode = "role_aware",
        l2_strength: float = 10.0,
        l2_extra: float = 1.0,
        l2_grid: Optional[Sequence[float]] = None,
        fit_intercept: bool = True,
        max_iter: int = 200,
        use_extra_features: bool = False,
        name: Optional[str] = None,
    ) -> None:
        if name is None:
            base_label = (
                "Logistic Regression (Role-Aware)"
                if feature_mode == "role_aware"
                else "Logistic Regression (Composition)"
            )
            label = f"{base_label} + Pre-Match" if use_extra_features else base_label
        else:
            label = name
        super().__init__(name=label)
        self.feature_mode: FeatureMode = feature_mode
        self.l2_strength = l2_strength
        self.l2_extra = l2_extra
        self.l2_grid: Tuple[float, ...] = tuple(l2_grid) if l2_grid else ()
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.use_extra_features = use_extra_features

        self.best_l2_: float = l2_strength
        self.extractor_: Optional[FeatureExtractor] = None
        self.weights_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.extra_feature_names_: Tuple[str, ...] = ()
        self._n_draft_features: int = 0

    def _fit_single(
        self,
        X_train: sparse.csr_matrix,
        y_train: np.ndarray,
        l2_strength: float,
        sample_weight: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        n_samples, n_features = X_train.shape
        y = y_train.astype(np.float64)
        sw = (
            np.asarray(sample_weight, dtype=np.float64)
            if sample_weight is not None
            else np.ones(n_samples, dtype=np.float64)
        )
        weight_sum = float(np.sum(sw))
        n_params = n_features + (1 if self.fit_intercept else 0)
        theta0 = np.zeros(n_params, dtype=np.float64)
        # Apply separate L2 penalty to sparse draft indicators vs dense pre-match features.
        l2_vec = np.full(n_features, l2_strength, dtype=np.float64)
        if n_features > self._n_draft_features:
            l2_vec[self._n_draft_features :] = min(l2_strength, self.l2_extra)

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w = theta[:n_features]
            b = theta[n_features] if self.fit_intercept else 0.0
            logits = X_train.dot(w) + b
            # Numerically stable weighted binary cross-entropy
            nll = np.sum(sw * (np.logaddexp(0.0, logits) - y * logits))
            reg = 0.5 * float(np.sum(l2_vec * w * w))
            loss = (nll + reg) / weight_sum

            probs = _sigmoid(logits)
            diff = sw * (probs - y)
            grad = np.empty_like(theta)
            grad[:n_features] = (X_train.T.dot(diff) + l2_vec * w) / weight_sum
            if self.fit_intercept:
                grad[n_features] = float(np.sum(diff)) / weight_sum
            return float(loss), grad

        result = optimize.minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-9},
        )
        if not result.success:
            logger.debug("L-BFGS-B note for %s (l2=%.3f): %s", self.name, l2_strength, result.message)

        w_opt = result.x[:n_features]
        b_opt = float(result.x[n_features]) if self.fit_intercept else 0.0
        return w_opt, b_opt

    @staticmethod
    def _binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
        p = np.clip(probs, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> LogisticRegressionPredictor:
        if len(train) == 0:
            raise ValueError("Cannot fit LogisticRegressionPredictor on an empty dataset.")

        self.extractor_ = FeatureExtractor(train.num_champions, mode=self.feature_mode)
        self._n_draft_features = self.extractor_.num_features
        if self.use_extra_features and train.extra_features is not None:
            n_extra = train.extra_features.shape[1]
            self.extra_feature_names_ = (
                train.extra_feature_names
                if len(train.extra_feature_names) == n_extra
                else tuple(f"extra_{i}" for i in range(n_extra))
            )
        else:
            self.extra_feature_names_ = ()

        X_train = self._build_matrix(train)
        y_train = train.y.astype(np.float64)

        if val is not None and len(val) > 0 and self.l2_grid:
            X_val = self._build_matrix(val)
            y_val = val.y.astype(np.float64)
            best_loss = float("inf")
            best_params: Optional[Tuple[np.ndarray, float]] = None
            best_l2 = self.l2_strength

            for candidate_l2 in self.l2_grid:
                w, b = self._fit_single(X_train, y_train, candidate_l2, sample_weight=sample_weight)
                val_probs = _sigmoid(X_val.dot(w) + b)
                val_loss = self._binary_log_loss(y_val, val_probs)
                logger.debug("%s candidate l2=%.3f -> val_log_loss=%.5f", self.name, candidate_l2, val_loss)
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_params = (w, b)
                    best_l2 = candidate_l2

            assert best_params is not None
            self.weights_, self.intercept_ = best_params
            self.best_l2_ = best_l2
        else:
            self.weights_, self.intercept_ = self._fit_single(
                X_train, y_train, self.l2_strength, sample_weight=sample_weight
            )
            self.best_l2_ = self.l2_strength

        self._record_fit_metadata(train)
        return self

    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        self._require_fitted()
        assert self.extractor_ is not None and self.weights_ is not None
        if len(dataset) == 0:
            return np.empty(0, dtype=np.float64)
        X = self._build_matrix(dataset)
        return _sigmoid(X.dot(self.weights_) + self.intercept_)

    def _build_matrix(self, dataset: MatchDataset) -> sparse.csr_matrix:
        assert self.extractor_ is not None
        X_draft = self.extractor_.transform(dataset)
        if self.use_extra_features and dataset.extra_features is not None:
            return sparse.hstack([X_draft, sparse.csr_matrix(dataset.extra_features)], format="csr")
        return X_draft

    def _feature_label(self, feature_index: int, champion_names: Sequence[str] = ()) -> str:
        assert self.extractor_ is not None
        if feature_index < self._n_draft_features:
            return self.extractor_.feature_name(feature_index, champion_names)
        extra_idx = feature_index - self._n_draft_features
        if extra_idx < len(self.extra_feature_names_):
            return self.extra_feature_names_[extra_idx]
        return f"extra_{extra_idx}"

    def explain_match(
        self,
        single_match: MatchDataset,
        champion_names: Sequence[str] = (),
        top_k: int = 5,
    ) -> Tuple[Tuple[str, float], ...]:
        """Returns the top-k signed log-odds contributions for a single match."""
        self._require_fitted()
        assert self.extractor_ is not None and self.weights_ is not None
        names = champion_names or self._champion_names
        X = self._build_matrix(single_match)
        row = X.getrow(0)
        contributions = [
            (self._feature_label(int(col), names), float(val * self.weights_[col]))
            for col, val in zip(row.indices, row.data)
        ]
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return tuple(contributions[:top_k])

    def top_champions(self, top_k: int = 10) -> Tuple[Tuple[Tuple[str, float], ...], Tuple[Tuple[str, float], ...]]:
        """Returns (strongest_positive_features, strongest_negative_features) learned by the model."""
        self._require_fitted()
        assert self.extractor_ is not None and self.weights_ is not None
        order = np.argsort(self.weights_)
        neg = tuple(
            (self._feature_label(int(i), self._champion_names), float(self.weights_[i]))
            for i in order[:top_k]
        )
        pos = tuple(
            (self._feature_label(int(i), self._champion_names), float(self.weights_[i]))
            for i in order[-top_k:][::-1]
        )
        return pos, neg
