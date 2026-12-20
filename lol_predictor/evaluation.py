"""Probabilistic and classification evaluation metrics with zero sklearn dependency."""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
from scipy.stats import rankdata

from lol_predictor.domain import EvaluationMetrics, MatchDataset
from lol_predictor.models.base import BaseMatchPredictor


def binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def accuracy_score(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    preds = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int32)
    return float(np.mean(preds == y))


def roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U statistic with tie handling."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(y_prob, dtype=np.float64)
    pos_mask = y == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(p, method="average")
    sum_pos_ranks = float(np.sum(ranks[pos_mask]))
    u_stat = sum_pos_ranks - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / (n_pos * n_neg)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) using equal-width bins over [0, 1]."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(y[mask]))
        bin_conf = float(np.mean(p[mask]))
        ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


class ModelEvaluator:
    """Evaluates one or more fitted predictors on the same dataset split."""

    def __init__(self, threshold: float = 0.5, ece_bins: int = 10) -> None:
        self.threshold = threshold
        self.ece_bins = ece_bins

    def evaluate(
        self,
        model: BaseMatchPredictor,
        dataset: MatchDataset,
        split_name: str = "test",
    ) -> EvaluationMetrics:
        probs = model.predict_proba(dataset)
        y_true = dataset.y
        return EvaluationMetrics(
            model_name=model.name,
            split_name=split_name,
            n_samples=len(dataset),
            accuracy=accuracy_score(y_true, probs, threshold=self.threshold),
            log_loss=binary_log_loss(y_true, probs),
            brier_score=brier_score(y_true, probs),
            roc_auc=roc_auc_score(y_true, probs),
            ece=expected_calibration_error(y_true, probs, n_bins=self.ece_bins),
            metadata={"best_l2": getattr(model, "best_l2_", None)},
        )

    @staticmethod
    def format_comparison_table(
        results: Iterable[EvaluationMetrics],
        baseline_name: Optional[str] = None,
    ) -> str:
        """Formats metrics into a readable aligned comparison table sorted by Log-Loss."""
        rows: List[EvaluationMetrics] = sorted(results, key=lambda r: r.log_loss)
        if not rows:
            return "No evaluation results."

        baseline_loss: Optional[float] = None
        if baseline_name:
            for r in rows:
                if r.model_name == baseline_name:
                    baseline_loss = r.log_loss
                    break

        name_width = max(len("Model"), max(len(r.model_name) for r in rows))
        header = (
            f"{'Model':<{name_width}}  {'Acc':>7}  {'LogLoss':>8}  "
            f"{'Brier':>7}  {'AUC':>6}  {'ECE':>6}"
        )
        if baseline_loss is not None:
            header += f"  {'dLL':>8}"
        sep = "-" * len(header)
        lines = [header, sep]

        for r in rows:
            line = (
                f"{r.model_name:<{name_width}}  "
                f"{r.accuracy * 100:>6.2f}%  "
                f"{r.log_loss:>8.4f}  "
                f"{r.brier_score:>7.4f}  "
                f"{r.roc_auc:>6.4f}  "
                f"{r.ece:>6.4f}"
            )
            if baseline_loss is not None:
                line += f"  {r.log_loss - baseline_loss:>+8.4f}"
            lines.append(line)
        return "\n".join(lines)
