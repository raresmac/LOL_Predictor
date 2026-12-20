"""Predictor model implementations and availability flags."""

from lol_predictor.models.base import BaseMatchPredictor
from lol_predictor.models.baselines import LogisticRegressionPredictor, MajorityClassPredictor
from lol_predictor.models.ensemble import EnsemblePredictor
from lol_predictor.models.fm_model import FactorizationMachinePredictor
from lol_predictor.models.siamese_nn import HAS_TENSORFLOW, SiameseEmbeddingPredictor
from lol_predictor.models.sklearn_models import HAS_SKLEARN, MLPChampionPredictor
from lol_predictor.models.xgboost_model import HAS_XGBOOST, XGBoostPredictor

__all__ = [
    "BaseMatchPredictor",
    "MajorityClassPredictor",
    "LogisticRegressionPredictor",
    "FactorizationMachinePredictor",
    "MLPChampionPredictor",
    "XGBoostPredictor",
    "SiameseEmbeddingPredictor",
    "EnsemblePredictor",
    "HAS_SKLEARN",
    "HAS_XGBOOST",
    "HAS_TENSORFLOW",
]
