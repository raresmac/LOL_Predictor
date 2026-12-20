"""Optional TensorFlow/Keras Siamese champion embedding neural network."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

from lol_predictor.domain import MatchDataset, OptionalDependencyError, TEAM_SIZE
from lol_predictor.models.base import BaseMatchPredictor

try:
    import tensorflow as tf  # type: ignore[import-untyped]

    HAS_TENSORFLOW = True
except ImportError:
    tf = None
    HAS_TENSORFLOW = False


class SiameseEmbeddingPredictor(BaseMatchPredictor):
    """
    Dual-input Siamese Neural Network with shared champion embeddings (optional TensorFlow backend).

    Improvements over the v1 implementation:
    - NO silent fallback to a completely different MLPClassifier when TensorFlow is absent.
    - Uses a dedicated validation split for early stopping (never leaks the test set).
    - Reserves index `num_champions` strictly as an optional UNK/PAD slot (no collision with champ 0).
    - Optional role-preserving concatenation mode alongside team-pooled difference mode.
    - Full `predict_proba`, `save`, and `load` support.
    """

    def __init__(
        self,
        embedding_dim: int = 32,
        hidden_units: Tuple[int, int] = (128, 64),
        dropout_rate: float = 0.25,
        learning_rate: float = 0.001,
        batch_size: int = 128,
        epochs: int = 25,
        early_stopping_patience: int = 4,
        use_role_embeddings: bool = True,
        random_state: int = 42,
        name: str = "Siamese Embedding NN",
    ) -> None:
        if not HAS_TENSORFLOW:
            raise OptionalDependencyError(
                "SiameseEmbeddingPredictor requires TensorFlow. "
                "Install with: pip install '.[tensorflow]' (requires a TF-supported Python version)."
            )
        super().__init__(name=name)
        self.embedding_dim = embedding_dim
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.use_role_embeddings = use_role_embeddings
        self.random_state = random_state
        self.model_: Optional[Any] = None

    def _build_model(self, num_champions: int) -> Any:
        tf.keras.utils.set_random_seed(self.random_state)

        t1_input = tf.keras.layers.Input(shape=(TEAM_SIZE,), dtype="int32", name="team1_ids")
        t2_input = tf.keras.layers.Input(shape=(TEAM_SIZE,), dtype="int32", name="team2_ids")

        # +1 reserves index `num_champions` for out-of-vocabulary/padding tokens.
        champ_emb = tf.keras.layers.Embedding(
            input_dim=num_champions + 1,
            output_dim=self.embedding_dim,
            name="champion_embeddings",
        )
        t1_vec = champ_emb(t1_input)
        t2_vec = champ_emb(t2_input)

        if self.use_role_embeddings:
            # Position-wise difference preserves lane matchups (Top vs Top, Mid vs Mid, ...).
            diff_per_role = tf.keras.layers.Subtract()([t1_vec, t2_vec])
            diff = tf.keras.layers.Flatten()(diff_per_role)
        else:
            t1_pooled = tf.keras.layers.GlobalAveragePooling1D()(t1_vec)
            t2_pooled = tf.keras.layers.GlobalAveragePooling1D()(t2_vec)
            diff = tf.keras.layers.Subtract()([t1_pooled, t2_pooled])

        x = tf.keras.layers.Dense(self.hidden_units[0], activation="relu")(diff)
        x = tf.keras.layers.Dropout(self.dropout_rate)(x)
        x = tf.keras.layers.Dense(self.hidden_units[1], activation="relu")(x)
        x = tf.keras.layers.Dropout(self.dropout_rate)(x)
        output = tf.keras.layers.Dense(1, activation="sigmoid", name="team1_win_probability")(x)

        model = tf.keras.Model(inputs=[t1_input, t2_input], outputs=output)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(
        self,
        train: MatchDataset,
        val: Optional[MatchDataset] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> SiameseEmbeddingPredictor:
        self.model_ = self._build_model(train.num_champions)
        callbacks = []
        fit_kwargs = {}
        if val is not None and len(val) > 0:
            fit_kwargs["validation_data"] = ([val.team1_ids, val.team2_ids], val.y)
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.early_stopping_patience,
                    restore_best_weights=True,
                )
            )
        self.model_.fit(
            [train.team1_ids, train.team2_ids],
            train.y,
            batch_size=self.batch_size,
            epochs=self.epochs,
            sample_weight=sample_weight,
            callbacks=callbacks,
            verbose=0,
            **fit_kwargs,
        )
        self._record_fit_metadata(train)
        return self

    def predict_proba(self, dataset: MatchDataset) -> np.ndarray:
        self._require_fitted()
        assert self.model_ is not None
        preds = self.model_.predict([dataset.team1_ids, dataset.team2_ids], verbose=0)
        return np.asarray(preds, dtype=np.float64).ravel()

    def save(self, path: str | Path) -> Path:
        self._require_fitted()
        assert self.model_ is not None
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.model_.save(str(target))
        return target

    @classmethod
    def load(cls, path: str | Path) -> SiameseEmbeddingPredictor:
        if not HAS_TENSORFLOW:
            raise OptionalDependencyError("Loading SiameseEmbeddingPredictor requires TensorFlow.")
        instance = cls()
        instance.model_ = tf.keras.models.load_model(str(path))
        instance._is_fitted = True
        return instance
