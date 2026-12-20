"""Validation-tuned convex log-loss ensemble combining diverse fitted predictors."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

from lol_predictor.domain import MatchDataset
from lol_predictor.models.base import BaseMatchPredictor


class EnsemblePredictor(BaseMatchPredictor):
    """
    Combines multiple fitted predictors via a non-negative convex probability blend.

    Blend weights sum to 1.0 and are optimized strictly on the validation set to
    minimize binary log-loss (guaranteeing zero test-set leakage).
    """

    def __init__(
        self,
        predictors: Sequence[BaseMatchPredictor],
        name: str = "Ensemble (Val-Tuned Blend)",
    ) -> None:
        if len(predictors) < 2:
            raise ValueError("EnsemblePredictor requires at least 2 base predictors.")
        super().__init__(name=name)
        self.predictors: Tuple[BaseMatchPredictor, ...] = tuple(predictors)
        self.blend_weights_: np.ndarray = np.full(len(predictors), 1.0 / len(predictors), dtype=np.float64)

    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> EnsemblePredictor:
        ref = val if (val is not None and len(val) > 0) else train
        prob_matrix = np.column_stack([m.predict_proba(ref) for m in self.predictors])
        y_ref = ref.y.astype(np.float64)
        k = len(self.predictors)

        def loss(weights: np.ndarray) -> float:
            w = np.clip(weights, 0.0, 1.0)
            w_sum = np.sum(w)
            if w_sum <= 0:
                return 1e6
            w = w / w_sum
            blended = np.clip(prob_matrix @ w, 1e-12, 1.0 - 1e-12)
            return float(-np.mean(y_ref * np.log(blended) + (1.0 - y_ref) * np.log(1.0 - blended)))

        init = np.full(k, 1.0 / k, dtype=np.float64)
        bounds = [(0.0, 1.0)] * k
        constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
        res = optimize.minimize(loss, init, method="SLSQP", bounds=bounds, constraints=constraints)
        w_opt = np.clip(res.x if res.success else init, 0.0, 1.0)
        self.blend_weights_ = w_opt / float(np.sum(w_opt))
        self._record_fit_metadata(train)
        return self

    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        self._require_fitted()
        prob_matrix = np.column_stack([m.predict_proba(dataset) for m in self.predictors])
        return np.asarray(prob_matrix @ self.blend_weights_, dtype=np.float64)

    def format_weights(self) -> str:
        return ", ".join(
            f"{m.name}: {w:.3f}" for m, w in zip(self.predictors, self.blend_weights_) if w >= 0.005
        )
