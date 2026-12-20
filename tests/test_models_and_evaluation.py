"""Unit tests for preprocessing, splitting, models, and evaluation."""

from __future__ import annotations

import unittest

import numpy as np

from lol_predictor.config import SplitConfig
from lol_predictor.domain import (
    DataValidationError,
    MatchDataset,
    MatchRecord,
    OptionalDependencyError,
)
from lol_predictor.encoding import ChampionEncoder
from lol_predictor.evaluation import (
    ModelEvaluator,
    accuracy_score,
    binary_log_loss,
    brier_score,
    expected_calibration_error,
    roc_auc_score,
)
from lol_predictor.models import (
    HAS_TENSORFLOW,
    HAS_XGBOOST,
    LogisticRegressionPredictor,
    MajorityClassPredictor,
    SiameseEmbeddingPredictor,
    XGBoostPredictor,
)
from lol_predictor.pipeline import TrainingPipeline
from lol_predictor.preprocessing import DatasetPreprocessor, DatasetSplitter


def _make_synthetic_dataset(n: int = 800, seed: int = 7) -> MatchDataset:
    rng = np.random.default_rng(seed)
    num_champions = 20
    t1 = np.empty((n, 5), dtype=np.int32)
    t2 = np.empty((n, 5), dtype=np.int32)
    y = np.empty(n, dtype=np.float32)
    ts = np.empty(n, dtype=object)

    # Strong role-specific signal: champ 0 in Top (+3) and champ 0 in Support (-3)
    for i in range(n):
        picks = rng.choice(num_champions, size=10, replace=False)
        t1[i] = picks[:5]
        t2[i] = picks[5:]
        logit = 0.25
        if t1[i, 0] == 0:
            logit += 3.0
        if t2[i, 0] == 0:
            logit -= 3.0
        if t1[i, 4] == 0:
            logit -= 3.0
        if t2[i, 4] == 0:
            logit += 3.0
        prob = 1.0 / (1.0 + np.exp(-logit))
        y[i] = float(rng.random() < prob)
        ts[i] = f"2026-01-{(i // 40) + 1:02d} {i % 24:02d}:00:00"

    return MatchDataset(
        team1_ids=t1,
        team2_ids=t2,
        y=y,
        num_champions=num_champions,
        champion_names=tuple(f"Champ{i}" for i in range(num_champions)),
        has_role_order=True,
        timestamps=ts,
    )


class TestPreprocessingAndSplit(unittest.TestCase):
    def test_preprocessor_drops_unknown_mirror_and_duplicates(self) -> None:
        enc = ChampionEncoder([f"C{i}" for i in range(12)])
        prep = DatasetPreprocessor(enc)
        valid = MatchRecord(("C0", "C1", "C2", "C3", "C4"), ("C5", "C6", "C7", "C8", "C9"), 1)
        dup = MatchRecord(("C0", "C1", "C2", "C3", "C4"), ("C5", "C6", "C7", "C8", "C9"), 1)
        unknown = MatchRecord(("Bad", "C1", "C2", "C3", "C4"), ("C5", "C6", "C7", "C8", "C9"), 0)
        mirror = MatchRecord(("C0", "C1", "C2", "C3", "C4"), ("C0", "C6", "C7", "C8", "C9"), 0)
        ds, report = prep.process_records([valid, dup, unknown, mirror])
        self.assertEqual(len(ds), 1)
        self.assertEqual(report.dropped_duplicates, 1)
        self.assertEqual(report.dropped_unknown_champions, 1)
        self.assertEqual(report.dropped_mirror_picks, 1)

    def test_stratified_and_temporal_splits(self) -> None:
        ds = _make_synthetic_dataset(200)
        split = DatasetSplitter(SplitConfig(val_size=0.15, test_size=0.15, random_state=42)).split(
            ds
        )
        self.assertEqual(len(split.train) + len(split.val) + len(split.test), 200)
        self.assertAlmostEqual(split.train.blue_win_rate, split.test.blue_win_rate, delta=0.03)

        t_split = DatasetSplitter(SplitConfig(val_size=0.2, test_size=0.2, temporal=True)).split(ds)
        self.assertLessEqual(str(t_split.train.timestamps[-1]), str(t_split.val.timestamps[0]))
        self.assertLessEqual(str(t_split.val.timestamps[-1]), str(t_split.test.timestamps[0]))

    def test_temporal_split_fails_without_timestamps(self) -> None:
        ds = _make_synthetic_dataset(50)
        no_ts = MatchDataset(ds.team1_ids, ds.team2_ids, ds.y, ds.num_champions)
        with self.assertRaises(DataValidationError):
            DatasetSplitter(SplitConfig(temporal=True)).split(no_ts)


class TestModelsAndEvaluation(unittest.TestCase):
    def test_metric_functions(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.float32)
        p = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        self.assertEqual(accuracy_score(y, p), 1.0)
        self.assertEqual(roc_auc_score(y, p), 1.0)
        self.assertLess(binary_log_loss(y, p), 0.2)
        self.assertLess(brier_score(y, p), 0.03)
        self.assertAlmostEqual(expected_calibration_error(y, p, n_bins=5), 0.15, places=6)

    def test_role_aware_beats_composition_on_role_signal(self) -> None:
        ds = _make_synthetic_dataset(1200, seed=11)
        split = DatasetSplitter(SplitConfig(val_size=0.15, test_size=0.2, random_state=11)).split(
            ds
        )
        evaluator = ModelEvaluator()

        baseline = MajorityClassPredictor().fit(split.train, split.val)
        comp = LogisticRegressionPredictor(
            feature_mode="composition", l2_grid=(0.5, 2.0, 10.0)
        ).fit(split.train, split.val)
        role = LogisticRegressionPredictor(feature_mode="role_aware", l2_grid=(0.5, 2.0, 10.0)).fit(
            split.train, split.val
        )

        m_base = evaluator.evaluate(baseline, split.test)
        m_comp = evaluator.evaluate(comp, split.test)
        m_role = evaluator.evaluate(role, split.test)
        self.assertLess(m_role.log_loss, m_comp.log_loss)
        self.assertLess(m_role.log_loss, m_base.log_loss)

        enc = ChampionEncoder.from_ordered_names(ds.champion_names)
        pred = role.predict_match(
            ["Champ0", "Champ1", "Champ2", "Champ3", "Champ4"],
            ["Champ5", "Champ6", "Champ7", "Champ8", "Champ9"],
            encoder=enc,
        )
        self.assertGreater(pred.team1_win_probability, 0.7)
        self.assertTrue(len(pred.top_factors) > 0)

    def test_optional_backends_raise_explicitly_when_missing(self) -> None:
        if not HAS_TENSORFLOW:
            with self.assertRaises(OptionalDependencyError):
                SiameseEmbeddingPredictor()
        if not HAS_XGBOOST:
            with self.assertRaises(OptionalDependencyError):
                XGBoostPredictor()

    def test_pipeline_runs_end_to_end(self) -> None:
        ds = _make_synthetic_dataset(300)
        from lol_predictor.domain import DataQualityReport

        report = DataQualityReport(
            source="synthetic", total_raw=300, valid_count=300, blue_win_rate=ds.blue_win_rate
        )
        result = TrainingPipeline().run_on_dataset(ds, report)
        self.assertGreaterEqual(len(result.metrics), 3)
        table = ModelEvaluator.format_comparison_table(
            result.metrics, baseline_name="Majority / Blue-Side Baseline"
        )
        self.assertIn("LogLoss", table)


if __name__ == "__main__":
    unittest.main()
