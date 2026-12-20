"""LOL_Predictor: object-oriented League of Legends competitive draft outcome predictor."""

from lol_predictor.config import FetchConfig, SplitConfig, TrainingConfig
from lol_predictor.data_sources import DataSourceError, LeaguepediaCargoClient, MatchDataSource
from lol_predictor.domain import (
    DATASET_SCHEMA_VERSION,
    DataQualityReport,
    DatasetSplit,
    DataValidationError,
    EvaluationMetrics,
    MatchDataset,
    MatchRecord,
    OptionalDependencyError,
    PredictionResult,
    Role,
    Side,
)
from lol_predictor.encoding import ChampionEncoder, FeatureExtractor, UnknownChampionError
from lol_predictor.evaluation import ModelEvaluator
from lol_predictor.pipeline import BenchmarkResult, DatasetBuilderPipeline, TrainingPipeline
from lol_predictor.preprocessing import DatasetPreprocessor, DatasetSplitter
from lol_predictor.storage import DatasetRepository, JsonDatasetRepository, LegacyTextDatasetLoader

__all__ = [
    "DATASET_SCHEMA_VERSION",
    "FetchConfig",
    "SplitConfig",
    "TrainingConfig",
    "MatchDataSource",
    "LeaguepediaCargoClient",
    "DataSourceError",
    "Role",
    "Side",
    "MatchRecord",
    "MatchDataset",
    "DatasetSplit",
    "DataQualityReport",
    "EvaluationMetrics",
    "PredictionResult",
    "DataValidationError",
    "OptionalDependencyError",
    "ChampionEncoder",
    "FeatureExtractor",
    "UnknownChampionError",
    "DatasetRepository",
    "JsonDatasetRepository",
    "LegacyTextDatasetLoader",
    "DatasetPreprocessor",
    "DatasetSplitter",
    "ModelEvaluator",
    "TrainingPipeline",
    "DatasetBuilderPipeline",
    "BenchmarkResult",
]
