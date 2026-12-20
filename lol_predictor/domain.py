"""Core domain models, enums, and value objects for match prediction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

TEAM_SIZE = 5
DATASET_SCHEMA_VERSION = 2


class Role(IntEnum):
    """Standard competitive League of Legends role ordering."""

    TOP = 0
    JUNGLE = 1
    MID = 2
    BOT = 3
    SUPPORT = 4

    @property
    def label(self) -> str:
        return self.name.capitalize()


class Side(IntEnum):
    """Map side. Team 1 is always Blue side in Leaguepedia ScoreboardGames."""

    BLUE = 0
    RED = 1


class OptionalDependencyError(ImportError):
    """Raised when a model backend requires an optional package that is not installed."""


class DataValidationError(ValueError):
    """Raised when a dataset or match record fails integrity validation."""


@dataclass(frozen=True)
class MatchRecord:
    """
    Canonical representation of a single competitive 5v5 match.

    Label convention across the entire v2 codebase:
        team1_win == 1  -> Team 1 (Blue side) won
        team1_win == 0  -> Team 2 (Red side) won
    """

    team1_picks: tuple[str, ...]
    team2_picks: tuple[str, ...]
    team1_win: int
    patch: str | None = None
    played_at: str | None = None
    team1_name: str | None = None
    team2_name: str | None = None
    tournament: str | None = None
    match_id: str | None = None

    def __post_init__(self) -> None:
        if len(self.team1_picks) != TEAM_SIZE or len(self.team2_picks) != TEAM_SIZE:
            raise DataValidationError(
                f"Each team must have exactly {TEAM_SIZE} picks; "
                f"got {len(self.team1_picks)} vs {len(self.team2_picks)}."
            )
        if self.team1_win not in (0, 1):
            raise DataValidationError(f"team1_win must be 0 or 1; got {self.team1_win}.")

    @property
    def is_role_ordered(self) -> bool:
        return True

    def all_picks(self) -> tuple[str, ...]:
        return self.team1_picks + self.team2_picks


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of validation and cleaning performed while loading/processing matches."""

    source: str
    total_raw: int
    valid_count: int
    dropped_incomplete: int = 0
    dropped_invalid_label: int = 0
    dropped_unknown_champions: int = 0
    dropped_duplicates: int = 0
    dropped_mirror_picks: int = 0
    has_role_order: bool = True
    has_timestamps: bool = False
    has_champion_names: bool = False
    blue_win_rate: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    def format_summary(self) -> str:
        lines = [
            f"Source: {self.source}",
            f"Raw records: {self.total_raw:,} | Retained: {self.valid_count:,}",
            (
                f"Dropped -> incomplete: {self.dropped_incomplete:,}, "
                f"invalid label: {self.dropped_invalid_label:,}, "
                f"unknown champs: {self.dropped_unknown_champions:,}, "
                f"mirror/invalid drafts: {self.dropped_mirror_picks:,}, "
                f"duplicates: {self.dropped_duplicates:,}"
            ),
            (
                f"Metadata -> role-ordered: {self.has_role_order}, "
                f"timestamps: {self.has_timestamps}, "
                f"champion names: {self.has_champion_names}"
            ),
            f"Blue-side (Team 1) win rate: {self.blue_win_rate * 100:.2f}%",
        ]
        for note in self.notes:
            lines.append(f"Note: {note}")
        return "\n".join(lines)


@dataclass(frozen=True)
class MatchDataset:
    """
    Validated, vectorized match dataset using zero-indexed champion IDs (0..num_champions-1).

    Convention:
        team1_ids: shape (N, 5), int32, ordered [TOP, JUNGLE, MID, BOT, SUPPORT] if has_role_order
        team2_ids: shape (N, 5), int32, ordered [TOP, JUNGLE, MID, BOT, SUPPORT] if has_role_order
        y:         shape (N,),   float32, 1.0 = Team 1 (Blue) win, 0.0 = Team 2 (Red) win
    """

    team1_ids: np.ndarray
    team2_ids: np.ndarray
    y: np.ndarray
    num_champions: int
    champion_names: tuple[str, ...] = ()
    has_role_order: bool = True
    timestamps: np.ndarray | None = None
    patches: tuple[str | None, ...] | None = None
    extra_features: np.ndarray | None = None
    extra_feature_names: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.team1_ids.ndim != 2 or self.team1_ids.shape[1] != TEAM_SIZE:
            raise DataValidationError(
                f"team1_ids must have shape (N, {TEAM_SIZE}), got {self.team1_ids.shape}."
            )
        if self.team2_ids.ndim != 2 or self.team2_ids.shape[1] != TEAM_SIZE:
            raise DataValidationError(
                f"team2_ids must have shape (N, {TEAM_SIZE}), got {self.team2_ids.shape}."
            )
        n = len(self.y)
        if self.team1_ids.shape[0] != n or self.team2_ids.shape[0] != n:
            raise DataValidationError(
                "team1_ids, team2_ids, and y must have the same number of rows."
            )
        if self.num_champions < 1:
            raise DataValidationError("num_champions must be at least 1.")
        if n > 0:
            min_id = int(min(self.team1_ids.min(), self.team2_ids.min()))
            max_id = int(max(self.team1_ids.max(), self.team2_ids.max()))
            if min_id < 0 or max_id >= self.num_champions:
                raise DataValidationError(
                    f"Champion IDs out of bounds [0, {self.num_champions - 1}]: "
                    f"found [{min_id}, {max_id}]."
                )
        if self.timestamps is not None and len(self.timestamps) != n:
            raise DataValidationError("timestamps length must match dataset size.")
        if self.extra_features is not None and self.extra_features.shape[0] != n:
            raise DataValidationError("extra_features row count must match dataset size.")

    def __len__(self) -> int:
        return int(len(self.y))

    @property
    def blue_win_rate(self) -> float:
        return float(np.mean(self.y)) if len(self.y) > 0 else 0.0

    @property
    def has_champion_names(self) -> bool:
        return len(self.champion_names) == self.num_champions

    @property
    def has_timestamps(self) -> bool:
        return self.timestamps is not None and len(self.timestamps) == len(self.y)

    def subset(self, indices: Sequence[int] | np.ndarray) -> MatchDataset:
        """Returns a sliced MatchDataset preserving metadata."""
        idx = np.asarray(indices, dtype=np.int64)
        ts = self.timestamps[idx] if self.timestamps is not None else None
        patches = tuple(self.patches[int(i)] for i in idx) if self.patches is not None else None
        extra = self.extra_features[idx] if self.extra_features is not None else None
        return MatchDataset(
            team1_ids=self.team1_ids[idx],
            team2_ids=self.team2_ids[idx],
            y=self.y[idx],
            num_champions=self.num_champions,
            champion_names=self.champion_names,
            has_role_order=self.has_role_order,
            timestamps=ts,
            patches=patches,
            extra_features=extra,
            extra_feature_names=self.extra_feature_names,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class DatasetSplit:
    """Shared train / validation / test split used uniformly by all models."""

    train: MatchDataset
    val: MatchDataset
    test: MatchDataset
    strategy: str
    random_state: int


@dataclass(frozen=True)
class EvaluationMetrics:
    """Probabilistic and classification metrics computed on a single evaluation split."""

    model_name: str
    split_name: str
    n_samples: int
    accuracy: float
    log_loss: float
    brier_score: float
    roc_auc: float
    ece: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single 5v5 matchup."""

    team1_win_probability: float
    team2_win_probability: float
    predicted_winner: Side
    model_name: str
    team1_picks: tuple[str, ...] | None = None
    team2_picks: tuple[str, ...] | None = None
    top_factors: tuple[tuple[str, float], ...] = ()
