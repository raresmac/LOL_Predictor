"""Abstract base class for all match outcome predictors."""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from lol_predictor.domain import MatchDataset, PredictionResult, Side, TEAM_SIZE
from lol_predictor.encoding import ChampionEncoder


class BaseMatchPredictor(ABC):
    """
    Uniform Strategy interface for League of Legends match outcome predictors.

    All models predict P(Team 1 / Blue side wins | draft).
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._is_fitted = False
        self._num_champions: Optional[int] = None
        self._champion_names: Tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def champion_names(self) -> Tuple[str, ...]:
        return self._champion_names

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(f"Model '{self.name}' must be fitted before calling predict.")

    def _record_fit_metadata(self, dataset: MatchDataset) -> None:
        self._is_fitted = True
        self._num_champions = dataset.num_champions
        self._champion_names = dataset.champion_names

    @abstractmethod
    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> BaseMatchPredictor:
        """Trains the model on `train`, optionally using `val` and `sample_weight`."""

    @abstractmethod
    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        """Returns 1D float64 array of P(Team 1 / Blue side wins) in [0, 1]."""

    def predict(self, dataset: MatchDataset, threshold: float = 0.5) -> np.ndarray:
        """Returns binary predictions (1 = Team 1/Blue win, 0 = Team 2/Red win)."""
        probs = self.predict_proba(dataset)
        return (probs >= threshold).astype(np.int32)

    def predict_match(
        self,
        team1_picks: Sequence[str],
        team2_picks: Sequence[str],
        encoder: ChampionEncoder,
        has_role_order: bool = True,
    ) -> PredictionResult:
        """Predicts the outcome of a single 5v5 matchup given champion names."""
        self._require_fitted()
        t1_ids = np.asarray([encoder.encode_team(team1_picks, TEAM_SIZE)], dtype=np.int32)
        t2_ids = np.asarray([encoder.encode_team(team2_picks, TEAM_SIZE)], dtype=np.int32)
        dummy_y = np.zeros(1, dtype=np.float32)
        single = MatchDataset(
            team1_ids=t1_ids,
            team2_ids=t2_ids,
            y=dummy_y,
            num_champions=encoder.num_champions,
            champion_names=encoder.champions,
            has_role_order=has_role_order,
        )
        p_t1 = float(np.clip(self.predict_proba(single)[0], 0.0, 1.0))
        winner = Side.BLUE if p_t1 >= 0.5 else Side.RED
        factors = self.explain_match(single, encoder.champions)
        return PredictionResult(
            team1_win_probability=p_t1,
            team2_win_probability=1.0 - p_t1,
            predicted_winner=winner,
            model_name=self.name,
            team1_picks=tuple(team1_picks),
            team2_picks=tuple(team2_picks),
            top_factors=factors,
        )

    def explain_match(
        self,
        single_match: MatchDataset,
        champion_names: Sequence[str] = (),
        top_k: int = 5,
    ) -> Tuple[Tuple[str, float], ...]:
        """Optional hook returning top signed feature contributions for a prediction."""
        return ()

    def save(self, path: str | Path) -> Path:
        """Serializes the fitted predictor to disk."""
        self._require_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)
        return target

    @classmethod
    def load(cls, path: str | Path) -> BaseMatchPredictor:
        """Loads a previously saved predictor from disk."""
        with Path(path).open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is {type(obj).__name__}, expected {cls.__name__}.")
        return obj
