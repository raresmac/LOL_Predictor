"""High-level orchestration pipelines for dataset building and model benchmarking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from lol_predictor.config import FetchConfig, SplitConfig, TrainingConfig
from lol_predictor.data_sources import LeaguepediaCargoClient, MatchDataSource
from lol_predictor.domain import (
    DataQualityReport,
    DatasetSplit,
    EvaluationMetrics,
    MatchDataset,
    MatchRecord,
)
from lol_predictor.encoding import ChampionEncoder
from lol_predictor.evaluation import ModelEvaluator
from lol_predictor.models import (
    BaseMatchPredictor,
    EnsemblePredictor,
    FactorizationMachinePredictor,
    HAS_SKLEARN,
    HAS_TENSORFLOW,
    HAS_XGBOOST,
    LogisticRegressionPredictor,
    MLPChampionPredictor,
    MajorityClassPredictor,
    SiameseEmbeddingPredictor,
    XGBoostPredictor,
)
from lol_predictor.preprocessing import DatasetPreprocessor, DatasetSplitter
from lol_predictor.reworks import compute_exponential_time_weights
from lol_predictor.storage import DatasetRepository, JsonDatasetRepository

logger = logging.getLogger(__name__)

DEFAULT_L2_GRID: Tuple[float, ...] = (0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0)


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete output of a single training and evaluation run."""

    dataset_report: DataQualityReport
    split: DatasetSplit
    metrics: Tuple[EvaluationMetrics, ...]
    models: Tuple[BaseMatchPredictor, ...]
    skipped_models: Tuple[Tuple[str, str], ...]


class TrainingPipeline:
    """
    Coordinates loading, splitting, training, and benchmarking on one shared split.

    Uses constructor injection for all collaborators so every stage is cleanly testable.
    """

    def __init__(
        self,
        repository: Optional[DatasetRepository] = None,
        splitter: Optional[DatasetSplitter] = None,
        evaluator: Optional[ModelEvaluator] = None,
        training_config: Optional[TrainingConfig] = None,
    ) -> None:
        self.repository = repository or JsonDatasetRepository()
        self.splitter = splitter or DatasetSplitter(SplitConfig())
        self.evaluator = evaluator or ModelEvaluator()
        self.training_config = training_config or TrainingConfig()

    def build_default_models(
        self,
        has_role_order: bool,
        has_extra_features: bool = False,
    ) -> Tuple[List[BaseMatchPredictor], List[Tuple[str, str]]]:
        """Constructs available models and explicitly records any skipped optional backends."""
        cfg = self.training_config
        models: List[BaseMatchPredictor] = [
            MajorityClassPredictor(),
            LogisticRegressionPredictor(
                feature_mode="composition",
                l2_strength=cfg.l2_strength,
                l2_grid=DEFAULT_L2_GRID,
                fit_intercept=cfg.fit_intercept,
            ),
        ]
        if has_role_order:
            models.append(
                LogisticRegressionPredictor(
                    feature_mode="role_aware",
                    l2_strength=cfg.l2_strength,
                    l2_grid=DEFAULT_L2_GRID,
                    fit_intercept=cfg.fit_intercept,
                )
            )
            models.append(
                FactorizationMachinePredictor(
                    feature_mode="role_aware",
                    use_extra_features=has_extra_features,
                    random_state=cfg.random_state,
                )
            )
            if has_extra_features:
                models.append(
                    LogisticRegressionPredictor(
                        feature_mode="role_aware",
                        l2_strength=cfg.l2_strength,
                        l2_grid=DEFAULT_L2_GRID,
                        fit_intercept=cfg.fit_intercept,
                        use_extra_features=True,
                    )
                )

        feature_mode = "role_aware" if has_role_order else "composition"
        skipped: List[Tuple[str, str]] = []

        if HAS_SKLEARN:
            models.append(
                MLPChampionPredictor(
                    feature_mode=feature_mode,
                    hidden_layer_sizes=cfg.hidden_units,
                    use_extra_features=has_extra_features,
                    random_state=cfg.random_state,
                )
            )
        else:
            skipped.append(("Sklearn MLP", "scikit-learn not installed"))

        if HAS_XGBOOST:
            if has_extra_features:
                models.append(
                    XGBoostPredictor(
                        feature_mode=feature_mode,
                        n_estimators=cfg.xgb_n_estimators,
                        max_depth=cfg.xgb_max_depth,
                        learning_rate=cfg.xgb_learning_rate,
                        use_extra_features=True,
                        random_state=cfg.random_state,
                    )
                )
                models.append(
                    XGBoostPredictor(
                        extra_only=True,
                        n_estimators=cfg.xgb_n_estimators,
                        max_depth=cfg.xgb_max_depth,
                        learning_rate=cfg.xgb_learning_rate,
                        random_state=cfg.random_state,
                    )
                )
            else:
                models.append(
                    XGBoostPredictor(
                        feature_mode=feature_mode,
                        n_estimators=cfg.xgb_n_estimators,
                        max_depth=cfg.xgb_max_depth,
                        learning_rate=cfg.xgb_learning_rate,
                        random_state=cfg.random_state,
                    )
                )
        else:
            skipped.append(("XGBoost", "xgboost not installed"))

        if HAS_TENSORFLOW:
            models.append(
                SiameseEmbeddingPredictor(
                    embedding_dim=cfg.embedding_dim,
                    hidden_units=cfg.hidden_units,
                    dropout_rate=cfg.dropout_rate,
                    learning_rate=cfg.learning_rate,
                    batch_size=cfg.batch_size,
                    epochs=cfg.epochs,
                    early_stopping_patience=cfg.early_stopping_patience,
                    use_role_embeddings=has_role_order,
                    random_state=cfg.random_state,
                )
            )
        else:
            skipped.append(("Siamese Embedding NN", "tensorflow not installed"))

        return models, skipped

    def run(
        self,
        dataset_path: str | Path,
        models: Optional[Sequence[BaseMatchPredictor]] = None,
        save_best_path: Optional[str | Path] = None,
    ) -> BenchmarkResult:
        dataset, report = self.repository.load(dataset_path)
        return self.run_on_dataset(dataset, report, models=models, save_best_path=save_best_path)

    def run_on_dataset(
        self,
        dataset: MatchDataset,
        report: DataQualityReport,
        models: Optional[Sequence[BaseMatchPredictor]] = None,
        save_best_path: Optional[str | Path] = None,
        half_life_days: Optional[float] = 365.0,
    ) -> BenchmarkResult:
        split = self.splitter.split(dataset)
        if models is None:
            model_list, skipped = self.build_default_models(
                has_role_order=dataset.has_role_order,
                has_extra_features=dataset.extra_features is not None,
            )
        else:
            model_list, skipped = list(models), []

        sample_weight = None
        if half_life_days is not None and split.train.has_timestamps and split.train.timestamps is not None:
            sample_weight = compute_exponential_time_weights(
                split.train.timestamps, half_life_days=half_life_days
            )
            logger.info(
                "Applied exponential recency weighting (half_life_days=%.1f, min=%.3f, max=%.3f).",
                half_life_days,
                float(sample_weight.min()),
                float(sample_weight.max()),
            )

        metrics_list: List[EvaluationMetrics] = []
        fitted_models: List[BaseMatchPredictor] = []

        for model in model_list:
            logger.info("Training %s ...", model.name)
            model.fit(split.train, val=split.val, sample_weight=sample_weight)
            test_metrics = self.evaluator.evaluate(model, split.test, split_name="test")
            metrics_list.append(test_metrics)
            fitted_models.append(model)
            logger.info(
                "Finished %s | acc=%.2f%% log_loss=%.4f auc=%.4f",
                model.name,
                test_metrics.accuracy * 100,
                test_metrics.log_loss,
                test_metrics.roc_auc,
            )

        if models is None and len(fitted_models) >= 3:
            non_baseline = [m for m in fitted_models if not isinstance(m, MajorityClassPredictor)]
            if len(non_baseline) >= 2:
                ensemble = EnsemblePredictor(non_baseline)
                logger.info("Training %s ...", ensemble.name)
                ensemble.fit(split.train, val=split.val)
                ens_metrics = self.evaluator.evaluate(ensemble, split.test, split_name="test")
                metrics_list.append(ens_metrics)
                fitted_models.append(ensemble)
                logger.info(
                    "Finished %s | acc=%.2f%% log_loss=%.4f auc=%.4f | weights: %s",
                    ensemble.name,
                    ens_metrics.accuracy * 100,
                    ens_metrics.log_loss,
                    ens_metrics.roc_auc,
                    ensemble.format_weights(),
                )

        if save_best_path and fitted_models:
            best_idx = min(range(len(metrics_list)), key=lambda i: metrics_list[i].log_loss)
            fitted_models[best_idx].save(save_best_path)
            logger.info("Saved best model (%s) to %s", fitted_models[best_idx].name, save_best_path)

        return BenchmarkResult(
            dataset_report=report,
            split=split,
            metrics=tuple(metrics_list),
            models=tuple(fitted_models),
            skipped_models=tuple(skipped),
        )


class DatasetBuilderPipeline:
    """Fetches matches from a MatchDataSource and persists both raw and encoded v2 datasets."""

    def __init__(
        self,
        data_source: Optional[MatchDataSource] = None,
        repository: Optional[JsonDatasetRepository] = None,
        fetch_config: Optional[FetchConfig] = None,
    ) -> None:
        self.data_source = data_source or LeaguepediaCargoClient(config=fetch_config)
        self.repository = repository or JsonDatasetRepository()

    def build(
        self,
        max_records: int = 20000,
        output_path: str | Path = "data/expanded_dataset.json",
        raw_output_path: Optional[str | Path] = "data/raw_matches.json",
        patch: Optional[str] = None,
        since_date: Optional[str] = None,
    ) -> Tuple[Path, DataQualityReport]:
        champions = self.data_source.fetch_champion_names()
        encoder = ChampionEncoder(champions)
        raw_rows = self.data_source.fetch_matches(
            max_records=max_records,
            patch=patch,
            since_date=since_date,
        )

        parsed_records: List[MatchRecord] = []
        dropped_incomplete = 0
        dropped_invalid_label = 0
        for row in raw_rows:
            rec, reason = self.data_source.parse_raw_match(row)
            if rec is not None:
                parsed_records.append(rec)
            elif reason == "incomplete":
                dropped_incomplete += 1
            else:
                dropped_invalid_label += 1

        if raw_output_path is not None:
            self.repository.save_raw_records(
                parsed_records,
                raw_output_path,
                metadata={"patch_filter": patch, "since_date": since_date},
            )

        preprocessor = DatasetPreprocessor(encoder)
        dataset, report = preprocessor.process_records(
            parsed_records,
            source="Leaguepedia Cargo API",
            total_raw_override=len(raw_rows),
            pre_dropped_incomplete=dropped_incomplete,
            pre_dropped_invalid_label=dropped_invalid_label,
        )
        saved_path = self.repository.save(dataset, output_path)
        return saved_path, report
