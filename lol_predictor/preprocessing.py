"""Match validation, dataset encoding, quality reporting, and leak-free splitting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lol_predictor.config import SplitConfig
from lol_predictor.data_sources import LeaguepediaCargoClient
from lol_predictor.domain import (
    TEAM_SIZE,
    DataQualityReport,
    DatasetSplit,
    DataValidationError,
    MatchDataset,
    MatchRecord,
)
from lol_predictor.encoding import ChampionEncoder


class DatasetPreprocessor:
    """
    Converts raw match records into a validated MatchDataset.

    Pure and side-effect-free on construction (no HTTP calls in `__init__`).
    """

    def __init__(
        self,
        encoder: ChampionEncoder,
        drop_duplicates: bool = True,
        drop_mirror_picks: bool = True,
    ) -> None:
        self.encoder = encoder
        self.drop_duplicates = drop_duplicates
        self.drop_mirror_picks = drop_mirror_picks

    def process_raw_api_rows(
        self,
        raw_rows: Sequence[Mapping[str, Any]],
        source: str = "Leaguepedia Cargo API",
    ) -> tuple[MatchDataset, DataQualityReport]:
        """Parses raw Cargo API dictionaries and builds a validated MatchDataset."""
        parsed: list[MatchRecord] = []
        dropped_incomplete = 0
        dropped_invalid_label = 0

        for row in raw_rows:
            record, reason = LeaguepediaCargoClient.parse_raw_match(row)
            if record is not None:
                parsed.append(record)
            elif reason == "incomplete":
                dropped_incomplete += 1
            else:
                dropped_invalid_label += 1

        return self.process_records(
            parsed,
            source=source,
            total_raw_override=len(raw_rows),
            pre_dropped_incomplete=dropped_incomplete,
            pre_dropped_invalid_label=dropped_invalid_label,
        )

    def process_records(
        self,
        records: Sequence[MatchRecord],
        source: str = "<records>",
        total_raw_override: int | None = None,
        pre_dropped_incomplete: int = 0,
        pre_dropped_invalid_label: int = 0,
    ) -> tuple[MatchDataset, DataQualityReport]:
        """Encodes validated MatchRecord objects into a MatchDataset with quality reporting."""
        t1_rows: list[list[int]] = []
        t2_rows: list[list[int]] = []
        y_rows: list[float] = []
        patches: list[str | None] = []
        timestamps: list[str] = []
        any_timestamp = False
        any_patch = False

        seen: set[tuple[tuple[int, ...], int]] = set()
        dropped_unknown = 0
        dropped_mirror = 0
        dropped_duplicates = 0

        for rec in records:
            t1_ids: list[int] = []
            t2_ids: list[int] = []
            unknown_found = False

            for name in rec.team1_picks:
                idx = self.encoder.encode_or_none(name)
                if idx is None:
                    unknown_found = True
                    break
                t1_ids.append(idx)

            if not unknown_found:
                for name in rec.team2_picks:
                    idx = self.encoder.encode_or_none(name)
                    if idx is None:
                        unknown_found = True
                        break
                    t2_ids.append(idx)

            if unknown_found:
                dropped_unknown += 1
                continue

            combined = tuple(t1_ids + t2_ids)
            if self.drop_mirror_picks and len(set(combined)) != TEAM_SIZE * 2:
                dropped_mirror += 1
                continue

            dedup_key = (combined, rec.team1_win)
            if self.drop_duplicates and dedup_key in seen:
                dropped_duplicates += 1
                continue
            seen.add(dedup_key)

            t1_rows.append(t1_ids)
            t2_rows.append(t2_ids)
            y_rows.append(float(rec.team1_win))
            patches.append(rec.patch)
            timestamps.append(rec.played_at or "")
            if rec.patch is not None:
                any_patch = True
            if rec.played_at is not None:
                any_timestamp = True

        dataset = MatchDataset(
            team1_ids=np.asarray(t1_rows, dtype=np.int32)
            if t1_rows
            else np.empty((0, TEAM_SIZE), dtype=np.int32),
            team2_ids=np.asarray(t2_rows, dtype=np.int32)
            if t2_rows
            else np.empty((0, TEAM_SIZE), dtype=np.int32),
            y=np.asarray(y_rows, dtype=np.float32),
            num_champions=self.encoder.num_champions,
            champion_names=self.encoder.champions,
            has_role_order=True,
            timestamps=np.asarray(timestamps, dtype=object) if any_timestamp else None,
            patches=tuple(patches) if any_patch else None,
            metadata={"source": source},
        )
        total_raw = total_raw_override if total_raw_override is not None else len(records)
        report = DataQualityReport(
            source=source,
            total_raw=total_raw,
            valid_count=len(dataset),
            dropped_incomplete=pre_dropped_incomplete,
            dropped_invalid_label=pre_dropped_invalid_label,
            dropped_unknown_champions=dropped_unknown,
            dropped_mirror_picks=dropped_mirror,
            dropped_duplicates=dropped_duplicates,
            has_role_order=True,
            has_timestamps=dataset.has_timestamps,
            has_champion_names=dataset.has_champion_names,
            blue_win_rate=dataset.blue_win_rate,
        )
        return dataset, report


class DatasetSplitter:
    """Produces deterministic, leak-free train / validation / test splits."""

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config or SplitConfig()

    def split(self, dataset: MatchDataset) -> DatasetSplit:
        n = len(dataset)
        if n < 10:
            raise DataValidationError(
                f"Need at least 10 records to create train/val/test splits; got {n}."
            )

        if self.config.temporal:
            if not dataset.has_timestamps:
                raise DataValidationError(
                    "Temporal split requested, but dataset has no timestamps. "
                    "Use a v2 dataset built with `build_dataset.py` or disable temporal splitting."
                )
            order = np.argsort(dataset.timestamps, kind="mergesort")
            n_test = max(1, int(round(n * self.config.test_size)))
            n_val = max(1, int(round(n * self.config.val_size)))
            n_train = n - n_val - n_test
            if n_train < 1:
                raise DataValidationError("Split fractions leave no training records.")
            train_idx = order[:n_train]
            val_idx = order[n_train : n_train + n_val]
            test_idx = order[n_train + n_val :]
            strategy = "temporal"
        else:
            rng = np.random.default_rng(self.config.random_state)
            if self.config.stratify and len(np.unique(dataset.y)) == 2:
                train_idx, val_idx, test_idx = self._stratified_split(
                    dataset.y, self.config.val_size, self.config.test_size, rng
                )
                strategy = "stratified_random"
            else:
                perm = rng.permutation(n)
                n_test = max(1, int(round(n * self.config.test_size)))
                n_val = max(1, int(round(n * self.config.val_size)))
                n_train = n - n_val - n_test
                train_idx = perm[:n_train]
                val_idx = perm[n_train : n_train + n_val]
                test_idx = perm[n_train + n_val :]
                strategy = "random"

        return DatasetSplit(
            train=dataset.subset(train_idx),
            val=dataset.subset(val_idx),
            test=dataset.subset(test_idx),
            strategy=strategy,
            random_state=self.config.random_state,
        )

    @staticmethod
    def _stratified_split(
        y: np.ndarray,
        val_size: float,
        test_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        train_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        test_parts: list[np.ndarray] = []

        for cls in np.unique(y):
            cls_idx = np.flatnonzero(y == cls)
            rng.shuffle(cls_idx)
            k = len(cls_idx)
            n_test = max(1, int(round(k * test_size)))
            n_val = max(1, int(round(k * val_size)))
            n_train = k - n_val - n_test
            if n_train < 1:
                raise DataValidationError("Dataset too small for stratified 3-way split.")
            train_parts.append(cls_idx[:n_train])
            val_parts.append(cls_idx[n_train : n_train + n_val])
            test_parts.append(cls_idx[n_train + n_val :])

        train_idx = np.concatenate(train_parts)
        val_idx = np.concatenate(val_parts)
        test_idx = np.concatenate(test_parts)
        rng.shuffle(train_idx)
        rng.shuffle(val_idx)
        rng.shuffle(test_idx)
        return train_idx, val_idx, test_idx
