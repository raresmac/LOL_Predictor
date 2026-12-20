"""Unit tests for Glicko PreMatchEloTracker, FactorizationMachine, Reworks, and Ensemble."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lol_predictor.domain import MatchDataset
from lol_predictor.elo import PreMatchEloTracker
from lol_predictor.models import (
    EnsemblePredictor,
    FactorizationMachinePredictor,
    LogisticRegressionPredictor,
    MajorityClassPredictor,
)
from lol_predictor.reworks import (
    ChampionReworkTracker,
    compute_exponential_time_weights,
    format_rework_impact_table,
    format_rework_matchup_shifts,
)


class TestReworksAndWeights(unittest.TestCase):
    def test_rework_tracker_splits_eras(self) -> None:
        tracker = ChampionReworkTracker()
        self.assertEqual(tracker.resolve("Aatrox", "2018-06-26 12:00:00"), "Aatrox")
        self.assertEqual(tracker.resolve("Aatrox", "2018-06-27 00:00:00"), "Aatrox (v2:2018)")
        self.assertEqual(tracker.resolve("Ahri", "2025-01-01"), "Ahri")

    def test_exponential_weights_normalized_and_monotonic(self) -> None:
        w = compute_exponential_time_weights(
            ["2020-01-01", "2023-01-01", "2026-01-01"],
            half_life_days=365.0,
        )
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=6)
        self.assertLess(w[0], w[1])
        self.assertLess(w[1], w[2])

    def test_rework_tables_produce_output(self) -> None:
        names = ["Aatrox", "Aatrox (v2:2018)", "Gnar", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
        t1 = np.array([[0, 3, 4, 5, 6], [1, 3, 4, 5, 6]], dtype=np.int32)
        t2 = np.array([[2, 7, 8, 9, 0], [2, 7, 8, 9, 1]], dtype=np.int32)
        y = np.array([0.0, 1.0], dtype=np.float32)
        tbl = format_rework_impact_table(t1, t2, y, names)
        self.assertIn("Aatrox", tbl)
        ms = format_rework_matchup_shifts(t1, t2, y, names, min_games=1, top_k=5)
        self.assertIn("Gnar", ms)


class TestPreMatchEloTracker(unittest.TestCase):
    def test_no_leakage_on_first_match_and_updates_after(self) -> None:
        tracker = PreMatchEloTracker()
        feats = tracker.compute_features(
            blue_teams=["T1", "T1"],
            red_teams=["GEN", "GEN"],
            blue_wins=np.array([1.0, 0.0], dtype=np.float32),
            timestamps=["2026-01-02 10:00:00", "2026-01-01 10:00:00"],
            leagues=["LCK", "LCK"],
        )
        self.assertEqual(feats.shape, (2, len(PreMatchEloTracker.FEATURE_NAMES)))
        # Earliest game (index 1) must have strictly zero prior rating/WR diff.
        self.assertEqual(feats[1, 0], 0.0)
        self.assertEqual(feats[1, 6], 0.0)
        # Second game (index 0) reflects T1 losing game 1.
        self.assertLess(feats[0, 0], 0.0)
        self.assertLess(feats[0, 6], 0.0)

    def test_league_priors_and_objective_stats_and_save_load(self) -> None:
        tracker = PreMatchEloTracker()
        feats = tracker.compute_features(
            blue_teams=["LCKTeam", "LCKTeam"],
            red_teams=["MinorTeam", "MinorTeam"],
            blue_wins=np.array([1.0, 1.0], dtype=np.float32),
            timestamps=["2025-12-01 10:00:00", "2026-01-10 10:00:00"],
            leagues=["LCK", "LRS"],
            blue_gd15=[1500.0, 0.0],
            blue_xpd15=[1200.0, 0.0],
            blue_csd15=[20.0, 0.0],
            blue_dpm_diff=[400.0, 0.0],
            blue_ft=[1.0, 0.0],
            blue_fd=[1.0, 0.0],
        )
        # Teams debuting in the same league start equal (diff == 0.0).
        self.assertEqual(feats[0, 0], 0.0)
        # League prior separates an unseen LCK team from an unseen minor-region team.
        self.assertGreater(
            tracker.extract_single_match_features(
                "NewLCK", "NewMinor", [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], league="LCK"
            )[0, 0]
            if False
            else (
                tracker._get_team_rating("NewLCK", "LCK", None)[0]
                - tracker._get_team_rating("NewMinor", "LRS", None)[0]
            ),
            0.0,
        )
        # Objective rolling stats appear in game 2.
        self.assertGreater(feats[1, 7], 0.0)  # gd15
        self.assertGreater(feats[1, 8], 0.0)  # xpd15
        self.assertGreater(feats[1, 9], 0.0)  # csd15
        self.assertGreater(feats[1, 10], 0.0)  # dpm
        self.assertGreater(feats[1, 11], 0.0)  # ft
        self.assertGreater(feats[1, 12], 0.0)  # fd

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tracker.pkl"
            tracker.save(p)
            loaded = PreMatchEloTracker.load(p)
            snap = loaded.team_snapshot("LCKTeam")
            self.assertIsNotNone(snap)
            single = loaded.extract_single_match_features(
                "LCKTeam", "MinorTeam", [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], match_date="2026-02-01"
            )
            self.assertEqual(single.shape, (1, len(PreMatchEloTracker.FEATURE_NAMES)))


class TestModelsAndEnsemble(unittest.TestCase):
    def test_fm_logreg_extra_features_and_ensemble(self) -> None:
        rng = np.random.default_rng(1)
        n = 200
        t1 = np.array([rng.choice(12, size=5, replace=False) for _ in range(n)], dtype=np.int32)
        t2 = np.array([rng.choice(12, size=5, replace=False) for _ in range(n)], dtype=np.int32)
        extra = rng.normal(size=(n, 3)).astype(np.float32)
        y = (extra[:, 0] > 0).astype(np.float32)
        ds = MatchDataset(
            team1_ids=t1,
            team2_ids=t2,
            y=y,
            num_champions=12,
            champion_names=tuple(f"C{i}" for i in range(12)),
            extra_features=extra,
            extra_feature_names=("glicko_diff", "wr_diff", "gd_diff"),
        )
        m1 = LogisticRegressionPredictor(feature_mode="role_aware", use_extra_features=True).fit(ds)
        pos, neg = m1.top_champions(top_k=5)
        self.assertEqual(len(pos), 5)
        self.assertEqual(pos[0][0], "glicko_diff")
        self.assertEqual(len(m1.explain_match(ds.subset([0]), top_k=3)), 3)

        fm = FactorizationMachinePredictor(
            feature_mode="role_aware", n_factors=4, epochs=5, batch_size=64, use_extra_features=True
        ).fit(ds)
        fm_probs = fm.predict_proba(ds)
        self.assertEqual(fm_probs.shape, (n,))
        self.assertTrue(np.all((fm_probs >= 0.0) & (fm_probs <= 1.0)))

        m2 = MajorityClassPredictor().fit(ds)
        ens = EnsemblePredictor([m1, fm, m2]).fit(ds)
        self.assertEqual(len(ens.predict_proba(ds)), n)
        self.assertAlmostEqual(float(np.sum(ens.blend_weights_)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
