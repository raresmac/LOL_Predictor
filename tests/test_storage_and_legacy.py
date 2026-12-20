"""Unit tests for dataset persistence and legacy `.txt` validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lol_predictor.domain import DataValidationError, MatchDataset, MatchRecord
from lol_predictor.storage import JsonDatasetRepository, LegacyTextDatasetLoader


class TestJsonDatasetRepository(unittest.TestCase):
    def test_v2_round_trip(self) -> None:
        ds = MatchDataset(
            team1_ids=np.array([[0, 1, 2, 3, 4], [2, 3, 4, 5, 6]], dtype=np.int32),
            team2_ids=np.array([[5, 6, 7, 8, 9], [0, 1, 7, 8, 9]], dtype=np.int32),
            y=np.array([1.0, 0.0], dtype=np.float32),
            num_champions=10,
            champion_names=tuple(f"Champ{i}" for i in range(10)),
            has_role_order=True,
            timestamps=np.array(["2026-01-01 10:00:00", "2026-01-02 10:00:00"], dtype=object),
            patches=("16.1", "16.1"),
        )
        repo = JsonDatasetRepository()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.json"
            repo.save(ds, path)
            loaded, report = repo.load(path)
            self.assertEqual(report.valid_count, 2)
            self.assertTrue(loaded.has_timestamps)
            self.assertTrue(loaded.has_champion_names)
            np.testing.assert_array_equal(loaded.team1_ids, ds.team1_ids)
            np.testing.assert_array_equal(loaded.team2_ids, ds.team2_ids)
            np.testing.assert_array_equal(loaded.y, ds.y)
            self.assertEqual(loaded.patches, ds.patches)

    def test_raw_records_round_trip(self) -> None:
        recs = [
            MatchRecord(
                team1_picks=("A", "B", "C", "D", "E"),
                team2_picks=("F", "G", "H", "I", "J"),
                team1_win=1,
                patch="16.1",
                played_at="2026-01-01 12:00:00",
                tournament="LCK",
                match_id="G1",
            )
        ]
        repo = JsonDatasetRepository()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.json"
            repo.save_raw_records(recs, path)
            loaded = repo.load_raw_records(path)
            self.assertEqual(loaded, recs)


class TestLegacyTextDatasetLoader(unittest.TestCase):
    def test_decodes_with_role_encoding_and_converts_labels(self) -> None:
        # pos = [50, 111, 165, 134, 16] vs [149, 68, 129, 18, 128]
        # legacy y=0 means Team 1 won -> canonical team1_win=1.0
        payload = [
            {"X": [500, 1111, 1652, 1343, 164, 1495, 686, 1297, 188, 1289], "y": 0},
            {"X": [320, 481, 1292, 663, 164, 355, 636, 1277, 1418, 479], "y": 1},
            # Duplicate of first row should be dropped
            {"X": [500, 1111, 1652, 1343, 164, 1495, 686, 1297, 188, 1289], "y": 0},
        ]
        ds, report = LegacyTextDatasetLoader().decode_payload(payload, source="withRole.txt")
        self.assertEqual(len(ds), 2)
        self.assertEqual(report.dropped_duplicates, 1)
        np.testing.assert_array_equal(ds.team1_ids[0], [50, 111, 165, 134, 16])
        np.testing.assert_array_equal(ds.team2_ids[0], [149, 68, 129, 18, 128])
        np.testing.assert_array_equal(ds.y, [1.0, 0.0])

    def test_rejects_corrupted_bot_format(self) -> None:
        payload = [{"X": [503, 508], "y": 0}, {"X": [323, 328], "y": 1}]
        with self.assertRaises(DataValidationError) as ctx:
            LegacyTextDatasetLoader().decode_payload(payload, source="bot.txt")
        self.assertIn("corrupted", str(ctx.exception).lower())

    def test_rejects_corrupted_without_role_format(self) -> None:
        payload = [
            {"X": [100, 222, 330, 268, 32, 100, 222, 330, 268, 32], "y": 0},
            {"X": [64, 96, 258, 132, 32, 64, 96, 258, 132, 32], "y": 1},
        ]
        with self.assertRaises(DataValidationError) as ctx:
            LegacyTextDatasetLoader().decode_payload(payload, source="withoutRole.txt")
        self.assertIn("identical", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
