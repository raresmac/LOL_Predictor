"""Dataset persistence repositories (versioned v2 JSON and validated legacy loader)."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lol_predictor.domain import (
    DATASET_SCHEMA_VERSION,
    TEAM_SIZE,
    DataQualityReport,
    DataValidationError,
    MatchDataset,
    MatchRecord,
)

logger = logging.getLogger(__name__)


class DatasetRepository(ABC):
    """Abstract persistence interface for MatchDataset objects."""

    @abstractmethod
    def load(self, path: str | Path) -> tuple[MatchDataset, DataQualityReport]:
        """Loads a dataset along with a data-quality report."""

    @abstractmethod
    def save(self, dataset: MatchDataset, path: str | Path) -> Path:
        """Saves a dataset atomically and returns the written path."""


class JsonDatasetRepository(DatasetRepository):
    """
    Stores and loads versioned v2 JSON datasets with full metadata and vocabulary.

    Schema v2:
    {
      "schema_version": 2,
      "num_champions": 170,
      "champion_names": [...],
      "has_role_order": true,
      "label_convention": "1=team1_blue_win, 0=team2_red_win",
      "metadata": {...},
      "records": [
        {"team1_ids": [...], "team2_ids": [...], "team1_win": 1, "patch": "...", "played_at": "..."}
      ]
    }
    """

    def save(self, dataset: MatchDataset, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        for i in range(len(dataset)):
            rec: dict[str, Any] = {
                "team1_ids": dataset.team1_ids[i].tolist(),
                "team2_ids": dataset.team2_ids[i].tolist(),
                "team1_win": int(dataset.y[i]),
            }
            if dataset.patches is not None and dataset.patches[i] is not None:
                rec["patch"] = dataset.patches[i]
            if dataset.timestamps is not None:
                rec["played_at"] = str(dataset.timestamps[i])
            records.append(rec)

        payload = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "num_champions": dataset.num_champions,
            "champion_names": list(dataset.champion_names),
            "has_role_order": dataset.has_role_order,
            "label_convention": "1=team1_blue_win, 0=team2_red_win",
            "metadata": dataset.metadata,
            "records": records,
        }
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(target)
        logger.info("Saved v2 dataset (%d records) to %s", len(dataset), target)
        return target

    def save_raw_records(
        self,
        records: Sequence[MatchRecord],
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persists raw named MatchRecord rows so datasets can always be re-encoded safely."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "record_type": "raw_matches",
            "label_convention": "1=team1_blue_win, 0=team2_red_win",
            "metadata": metadata or {},
            "records": [
                {
                    "match_id": r.match_id,
                    "patch": r.patch,
                    "played_at": r.played_at,
                    "tournament": r.tournament,
                    "team1_name": r.team1_name,
                    "team2_name": r.team2_name,
                    "team1_picks": list(r.team1_picks),
                    "team2_picks": list(r.team2_picks),
                    "team1_win": r.team1_win,
                }
                for r in records
            ],
        }
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(target)
        logger.info("Saved %d raw match records to %s", len(records), target)
        return target

    def load_raw_records(self, path: str | Path) -> list[MatchRecord]:
        """Loads raw named MatchRecord rows saved with `save_raw_records`."""
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("record_type") != "raw_matches":
            raise DataValidationError(f"File '{source}' is not a raw_matches v2 JSON file.")
        return [
            MatchRecord(
                team1_picks=tuple(item["team1_picks"]),
                team2_picks=tuple(item["team2_picks"]),
                team1_win=int(item["team1_win"]),
                patch=item.get("patch"),
                played_at=item.get("played_at"),
                team1_name=item.get("team1_name"),
                team2_name=item.get("team2_name"),
                tournament=item.get("tournament"),
                match_id=item.get("match_id"),
            )
            for item in payload["records"]
        ]

    def load(self, path: str | Path) -> tuple[MatchDataset, DataQualityReport]:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Dataset file not found: {source}")

        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("schema_version") == DATASET_SCHEMA_VERSION:
            if payload.get("record_type") == "raw_matches":
                raise DataValidationError(
                    f"'{source}' stores raw named matches; "
                    "encode it with DatasetPreprocessor first."
                )
            return self._load_v2(payload, source)

        if isinstance(payload, list):
            return LegacyTextDatasetLoader().decode_payload(payload, source=str(source))

        raise DataValidationError(f"Unrecognized dataset format in '{source}'.")

    @staticmethod
    def _load_v2(payload: dict[str, Any], source: Path) -> tuple[MatchDataset, DataQualityReport]:
        records = payload.get("records", [])
        num_champions = int(payload["num_champions"])
        champion_names = tuple(payload.get("champion_names") or ())
        has_role_order = bool(payload.get("has_role_order", True))

        t1_list: list[list[int]] = []
        t2_list: list[list[int]] = []
        y_list: list[float] = []
        patches: list[str | None] = []
        timestamps: list[str] = []
        any_timestamp = False
        any_patch = False

        for rec in records:
            t1_list.append([int(v) for v in rec["team1_ids"]])
            t2_list.append([int(v) for v in rec["team2_ids"]])
            y_list.append(float(rec["team1_win"]))
            patch = rec.get("patch")
            ts = rec.get("played_at")
            if patch is not None:
                any_patch = True
            if ts is not None:
                any_timestamp = True
            patches.append(patch)
            timestamps.append(ts or "")

        dataset = MatchDataset(
            team1_ids=np.asarray(t1_list, dtype=np.int32)
            if t1_list
            else np.empty((0, TEAM_SIZE), dtype=np.int32),
            team2_ids=np.asarray(t2_list, dtype=np.int32)
            if t2_list
            else np.empty((0, TEAM_SIZE), dtype=np.int32),
            y=np.asarray(y_list, dtype=np.float32),
            num_champions=num_champions,
            champion_names=champion_names,
            has_role_order=has_role_order,
            timestamps=np.asarray(timestamps, dtype=object) if any_timestamp else None,
            patches=tuple(patches) if any_patch else None,
            metadata=dict(payload.get("metadata") or {}),
        )
        report = DataQualityReport(
            source=str(source),
            total_raw=len(records),
            valid_count=len(dataset),
            has_role_order=has_role_order,
            has_timestamps=dataset.has_timestamps,
            has_champion_names=dataset.has_champion_names,
            blue_win_rate=dataset.blue_win_rate,
        )
        return dataset, report


class LegacyTextDatasetLoader:
    """
    Safely decodes the legacy v1 JSON `.txt` files (`withRole.txt`, etc.).

    Legacy encoding (from commit 8dd741f):
      - `withRole.txt`: `val = 10 * champ_idx + 5 * team + role`, `y = Winner - 1`
      - `withoutRole.txt`: KNOWN CORRUPTED (duplicated Team 1 picks as Team 2)
      - `bot.txt`: KNOWN CORRUPTED (length 2, duplicated Team 1 Top pick for both sides)

    Converts legacy label convention (`y=0` Team 1 win, `y=1` Team 2 win) into the
    canonical v2 convention (`team1_win=1.0` Team 1 win, `0.0` Team 2 win).
    """

    def __init__(self, drop_duplicates: bool = True, drop_mirror_picks: bool = True) -> None:
        self.drop_duplicates = drop_duplicates
        self.drop_mirror_picks = drop_mirror_picks

    def load(self, path: str | Path) -> tuple[MatchDataset, DataQualityReport]:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Legacy dataset file not found: {source}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise DataValidationError(f"Expected a JSON list in legacy file '{source}'.")
        return self.decode_payload(payload, source=str(source))

    def decode_payload(
        self,
        payload: Sequence[dict[str, Any]],
        source: str = "<memory>",
    ) -> tuple[MatchDataset, DataQualityReport]:
        if not payload:
            raise DataValidationError(f"Legacy dataset '{source}' is empty.")

        self._validate_not_corrupted(payload, source)

        t1_rows: list[list[int]] = []
        t2_rows: list[list[int]] = []
        y_rows: list[float] = []
        seen: set[tuple[tuple[int, ...], int]] = set()

        dropped_incomplete = 0
        dropped_invalid_label = 0
        dropped_mirror = 0
        dropped_duplicates = 0
        max_champ_id = -1

        for item in payload:
            if not isinstance(item, dict) or "X" not in item or "y" not in item:
                dropped_incomplete += 1
                continue

            raw_x = item["X"]
            raw_y = item["y"]
            if not isinstance(raw_x, list) or len(raw_x) != TEAM_SIZE * 2:
                dropped_incomplete += 1
                continue
            if raw_y not in (0, 1):
                dropped_invalid_label += 1
                continue

            # Verify expected withRole slot encoding: val % 10 == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            if [int(v) % 10 for v in raw_x] != list(range(TEAM_SIZE * 2)):
                dropped_incomplete += 1
                continue

            champs = [int(v) // 10 for v in raw_x]
            if any(c < 0 for c in champs):
                dropped_incomplete += 1
                continue

            if self.drop_mirror_picks and len(set(champs)) != TEAM_SIZE * 2:
                dropped_mirror += 1
                continue

            # Convert legacy (0=Team1 win, 1=Team2 win) -> canonical (1=Team1 win, 0=Team2 win)
            team1_win = 1 if int(raw_y) == 0 else 0
            dedup_key = (tuple(champs), team1_win)
            if self.drop_duplicates and dedup_key in seen:
                dropped_duplicates += 1
                continue
            seen.add(dedup_key)

            max_champ_id = max(max_champ_id, max(champs))
            t1_rows.append(champs[:TEAM_SIZE])
            t2_rows.append(champs[TEAM_SIZE:])
            y_rows.append(float(team1_win))

        if not y_rows:
            raise DataValidationError(f"No valid 5v5 records remained after validating '{source}'.")

        num_champions = max_champ_id + 1
        dataset = MatchDataset(
            team1_ids=np.asarray(t1_rows, dtype=np.int32),
            team2_ids=np.asarray(t2_rows, dtype=np.int32),
            y=np.asarray(y_rows, dtype=np.float32),
            num_champions=num_champions,
            champion_names=(),
            has_role_order=True,
            metadata={
                "source_format": "legacy_withRole_v1",
                "source_path": source,
                "label_converted_from": "legacy_winner_minus_1",
            },
        )
        notes = (
            "Decoded legacy withRole encoding via `champ_id = val // 10` "
            "(fixed prior `% num_champions` bug).",
            "Converted legacy labels (0=Team1 win, 1=Team2 win) to canonical "
            "(1=Team1/Blue win, 0=Team2/Red win).",
            "Champion names and timestamps are absent in legacy v1 files; "
            "re-fetch via Cargo API for named predictions and temporal splits.",
        )
        report = DataQualityReport(
            source=source,
            total_raw=len(payload),
            valid_count=len(dataset),
            dropped_incomplete=dropped_incomplete,
            dropped_invalid_label=dropped_invalid_label,
            dropped_mirror_picks=dropped_mirror,
            dropped_duplicates=dropped_duplicates,
            has_role_order=True,
            has_timestamps=False,
            has_champion_names=False,
            blue_win_rate=dataset.blue_win_rate,
            notes=notes,
        )
        return dataset, report

    @staticmethod
    def _validate_not_corrupted(payload: Sequence[dict[str, Any]], source: str) -> None:
        sample = payload[: min(100, len(payload))]
        lengths = {len(item.get("X", [])) for item in sample if isinstance(item, dict)}

        if lengths == {2}:
            raise DataValidationError(
                f"Legacy dataset '{source}' is corrupted (2 features per match instead of 10). "
                "The original 2024 script saved Team 1 Top twice for single-lane files "
                "like `bot.txt`. "
                "Use `withRole.txt` or rebuild fresh data with `python build_dataset.py`."
            )

        identical_teams = 0
        checked_10 = 0
        for item in sample:
            x = item.get("X", []) if isinstance(item, dict) else []
            if len(x) == TEAM_SIZE * 2:
                checked_10 += 1
                if x[:TEAM_SIZE] == x[TEAM_SIZE:]:
                    identical_teams += 1

        if checked_10 > 0 and identical_teams / checked_10 > 0.8:
            raise DataValidationError(
                f"Legacy dataset '{source}' is corrupted: "
                f"{identical_teams}/{checked_10} sampled rows have identical Team 1 and Team 2 "
                "picks (original `withoutRole.txt` copy-paste bug). "
                "Use `withRole.txt` or rebuild fresh data with `python build_dataset.py`."
            )

        with_role_matches = sum(
            1
            for item in sample
            if isinstance(item, dict)
            and len(item.get("X", [])) == TEAM_SIZE * 2
            and [int(v) % 10 for v in item["X"]] == list(range(TEAM_SIZE * 2))
        )
        if checked_10 > 0 and with_role_matches == 0:
            raise DataValidationError(
                f"Legacy dataset '{source}' does not match the `withRole` slot encoding "
                "(`val = 10 * champ_idx + 5 * team + role`). Cannot safely decode champion IDs "
                "without the original vocabulary."
            )
