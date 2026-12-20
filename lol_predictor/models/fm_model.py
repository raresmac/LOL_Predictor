"""Pure NumPy/SciPy 2nd-order Factorization Machine for champion synergy & counters."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import sparse

from lol_predictor.config import FeatureMode
from lol_predictor.domain import MatchDataset
from lol_predictor.encoding import FeatureExtractor
from lol_predictor.models.base import BaseMatchPredictor


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class FactorizationMachinePredictor(BaseMatchPredictor):
    """
    2nd-order Factorization Machine trained with mini-batch Adam on sparse draft features
    (plus optional standardized pre-match strength features).

    Models:
        logit(x) = b + w^T x + 0.5 * sum_f [ (sum_i v_{i,f} x_i)^2 - sum_i (v_{i,f} x_i)^2 ]

    The latent factors V capture pairwise champion synergy (ally duos) and cross-role
    counter interactions in O(k * nnz) time with zero extra dependencies.
    """

    def __init__(
        self,
        feature_mode: FeatureMode = "role_aware",
        n_factors: int = 8,
        l2_linear: float = 1e-3,
        l2_factor: float = 5e-3,
        learning_rate: float = 0.02,
        batch_size: int = 1024,
        epochs: int = 12,
        use_extra_features: bool = False,
        random_state: int = 42,
        name: Optional[str] = None,
    ) -> None:
        default_name = (
            f"Factorization Machine ({feature_mode}) + Pre-Match"
            if use_extra_features
            else f"Factorization Machine ({feature_mode})"
        )
        super().__init__(name=name or default_name)
        self.feature_mode: FeatureMode = feature_mode
        self.n_factors = n_factors
        self.l2_linear = l2_linear
        self.l2_factor = l2_factor
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.use_extra_features = use_extra_features
        self.random_state = random_state

        self.extractor_: Optional[FeatureExtractor] = None
        self.extra_mean_: Optional[np.ndarray] = None
        self.extra_std_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.V_: Optional[np.ndarray] = None
        self.b_: float = 0.0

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

    @staticmethod
    def _forward(
        X: sparse.csr_matrix,
        w: np.ndarray,
        V: np.ndarray,
        b: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        vx = X.dot(V)
        vx_sq = X.power(2).dot(V * V)
        inter = 0.5 * np.sum(vx * vx - vx_sq, axis=1)
        logits = X.dot(w) + inter + b
        return logits, vx

    @staticmethod
    def _log_loss(y_true: np.ndarray, logits: np.ndarray) -> float:
        return float(np.mean(np.logaddexp(0.0, logits) - y_true * logits))

    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> FactorizationMachinePredictor:
        self.extractor_ = FeatureExtractor(train.num_champions, mode=self.feature_mode)
        X_train = self._build_matrix(train, fit_scaler=True)
        y_train = train.y.astype(np.float64)
        n_samples, n_features = X_train.shape
        sw = (
            np.asarray(sample_weight, dtype=np.float64)
            if sample_weight is not None
            else np.ones(n_samples, dtype=np.float64)
        )

        X_val = self._build_matrix(val, fit_scaler=False) if (val is not None and len(val) > 0) else None
        y_val = val.y.astype(np.float64) if (val is not None and len(val) > 0) else None

        rng = np.random.default_rng(self.random_state)
        w = np.zeros(n_features, dtype=np.float64)
        V = rng.normal(0.0, 0.02, size=(n_features, self.n_factors))
        b = 0.0

        # Adam state
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        mw, vw = np.zeros_like(w), np.zeros_like(w)
        mV, vV = np.zeros_like(V), np.zeros_like(V)
        mb, vb = 0.0, 0.0
        step = 0

        best_loss = float("inf")
        best_state = (w.copy(), V.copy(), b)
        patience_left = 3

        for _epoch in range(self.epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                Xb = X_train[idx]
                Xb_sq = Xb.power(2)
                yb = y_train[idx]
                wb = sw[idx]
                w_sum = float(np.sum(wb))

                logits, vx = self._forward(Xb, w, V, b)
                err = wb * (_sigmoid(logits) - yb) / w_sum

                grad_b = float(np.sum(err))
                grad_w = np.asarray(Xb.T.dot(err)).ravel() + self.l2_linear * w

                # d(inter)/dV = X^T (err[:, None] * (X V)) - (X^2)^T (err[:, None]) * V
                term1 = Xb.T.dot(vx * err[:, None])
                term2 = np.asarray(Xb_sq.T.dot(err)).ravel()[:, None] * V
                grad_V = term1 - term2 + self.l2_factor * V

                step += 1
                lr_t = self.learning_rate * np.sqrt(1.0 - beta2**step) / (1.0 - beta1**step)

                mw = beta1 * mw + (1.0 - beta1) * grad_w
                vw = beta2 * vw + (1.0 - beta2) * (grad_w * grad_w)
                w -= lr_t * mw / (np.sqrt(vw) + eps)

                mV = beta1 * mV + (1.0 - beta1) * grad_V
                vV = beta2 * vV + (1.0 - beta2) * (grad_V * grad_V)
                V -= lr_t * mV / (np.sqrt(vV) + eps)

                mb = beta1 * mb + (1.0 - beta1) * grad_b
                vb = beta2 * vb + (1.0 - beta2) * (grad_b * grad_b)
                b -= lr_t * mb / (np.sqrt(vb) + eps)

            if X_val is not None and y_val is not None:
                val_logits, _ = self._forward(X_val, w, V, b)
                val_loss = self._log_loss(y_val, val_logits)
                if val_loss < best_loss - 1e-5:
                    best_loss = val_loss
                    best_state = (w.copy(), V.copy(), b)
                    patience_left = 3
                else:
                    patience_left -= 1
                    if patience_left == 0:
                        break
            else:
                best_state = (w.copy(), V.copy(), b)

        self.w_, self.V_, self.b_ = best_state
        self._record_fit_metadata(train)
        return self

    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        self._require_fitted()
        assert self.w_ is not None and self.V_ is not None
        if len(dataset) == 0:
            return np.empty(0, dtype=np.float64)
        X = self._build_matrix(dataset, fit_scaler=False)
        logits, _ = self._forward(X, self.w_, self.V_, self.b_)
        return _sigmoid(logits)
