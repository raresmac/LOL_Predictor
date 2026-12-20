"""Unit tests for ChampionEncoder and FeatureExtractor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lol_predictor.domain import MatchDataset
from lol_predictor.encoding import ChampionEncoder, FeatureExtractor, UnknownChampionError


class TestChampionEncoder(unittest.TestCase):
    def setUp(self) -> None:
        self.encoder = ChampionEncoder(["Nunu &amp; Willump", "Aatrox", "Ahri", "Zed", "Lee Sin"])

    def test_sorted_canonical_vocab_and_html_unescape(self) -> None:
        self.assertEqual(
            self.encoder.champions,
            ("Aatrox", "Ahri", "Lee Sin", "Nunu & Willump", "Zed"),
        )
        self.assertEqual(self.encoder.num_champions, 5)

    def test_alias_resolution(self) -> None:
        self.assertEqual(self.encoder.encode("Nunu"), self.encoder.encode("Nunu & Willump"))
        self.assertEqual(
            self.encoder.encode("nunu &amp; willump"), self.encoder.encode("Nunu & Willump")
        )

    def test_unknown_champion_does_not_collide_with_zero(self) -> None:
        self.assertIsNone(self.encoder.encode_or_none("NonExistentChamp"))
        with self.assertRaises(UnknownChampionError):
            self.encoder.encode("NonExistentChamp")

    def test_save_and_load_preserves_order(self) -> None:
        enc = ChampionEncoder.from_ordered_names(["Zed", "Ahri", "Aatrox"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json"
            enc.save(path)
            loaded = ChampionEncoder.load(path)
            self.assertEqual(loaded.champions, ("Zed", "Ahri", "Aatrox"))
            self.assertEqual(loaded.encode("Zed"), 0)


class TestFeatureExtractor(unittest.TestCase):
    def _sample_dataset(self) -> MatchDataset:
        return MatchDataset(
            team1_ids=np.array([[0, 1, 2, 3, 4]], dtype=np.int32),
            team2_ids=np.array([[5, 6, 7, 8, 9]], dtype=np.int32),
            y=np.array([1.0], dtype=np.float32),
            num_champions=10,
            has_role_order=True,
        )

    def test_composition_matrix(self) -> None:
        ext = FeatureExtractor(num_champions=10, mode="composition")
        mat = ext.transform(self._sample_dataset()).toarray()
        self.assertEqual(mat.shape, (1, 10))
        np.testing.assert_array_equal(mat[0, :5], np.ones(5))
        np.testing.assert_array_equal(mat[0, 5:], -np.ones(5))

    def test_role_aware_matrix(self) -> None:
        ext = FeatureExtractor(num_champions=10, mode="role_aware")
        mat = ext.transform(self._sample_dataset()).toarray()
        self.assertEqual(mat.shape, (1, 50))
        for role in range(5):
            self.assertEqual(mat[0, role * 10 + role], 1.0)
            self.assertEqual(mat[0, role * 10 + (role + 5)], -1.0)
        self.assertEqual(ext.feature_name(12, [f"C{i}" for i in range(10)]), "Jungle: C2")

    def test_role_aware_rejects_unordered_dataset(self) -> None:
        ds = MatchDataset(
            team1_ids=np.array([[0, 1, 2, 3, 4]], dtype=np.int32),
            team2_ids=np.array([[5, 6, 7, 8, 9]], dtype=np.int32),
            y=np.array([1.0], dtype=np.float32),
            num_champions=10,
            has_role_order=False,
        )
        with self.assertRaises(ValueError):
            FeatureExtractor(num_champions=10, mode="role_aware").transform(ds)


if __name__ == "__main__":
    unittest.main()
