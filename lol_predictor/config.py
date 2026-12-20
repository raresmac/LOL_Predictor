"""Configuration dataclasses for data fetching, preprocessing, splitting, and training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

FeatureMode = Literal["composition", "role_aware"]


@dataclass(frozen=True)
class FetchConfig:
    """Configuration for querying the Leaguepedia Cargo API."""

    api_url: str = "https://lol.fandom.com/api.php"
    timeout_seconds: float = 15.0
    page_size: int = 500
    max_retries: int = 5
    base_backoff_seconds: float = 2.0
    request_delay_seconds: float = 0.5
    user_agent: str = "LOL-Predictor/2.0 (esports research project; Python requests)"

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if not 1 <= self.page_size <= 500:
            raise ValueError("page_size must be between 1 and 500 (Cargo API limit).")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1.")
        if self.request_delay_seconds < 0:
            raise ValueError("request_delay_seconds cannot be negative.")


@dataclass(frozen=True)
class SplitConfig:
    """Train / validation / test split configuration."""

    val_size: float = 0.15
    test_size: float = 0.15
    random_state: int = 42
    stratify: bool = True
    temporal: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.val_size < 1.0):
            raise ValueError("val_size must be strictly between 0 and 1.")
        if not (0.0 < self.test_size < 1.0):
            raise ValueError("test_size must be strictly between 0 and 1.")
        if self.val_size + self.test_size >= 1.0:
            raise ValueError("val_size + test_size must be strictly less than 1.")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters shared across predictor models."""

    l2_strength: float = 10.0
    fit_intercept: bool = True
    feature_mode: FeatureMode = "role_aware"
    embedding_dim: int = 32
    hidden_units: Tuple[int, int] = (128, 64)
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 25
    early_stopping_patience: int = 4
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.05
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.l2_strength < 0:
            raise ValueError("l2_strength cannot be negative.")
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0, 1).")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1.")
