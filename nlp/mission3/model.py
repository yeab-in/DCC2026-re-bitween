"""Nine independent RandomForest classifiers for multilabel prediction."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS


class SymptomRandomForest:
    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int | None = None,
        min_samples_leaf: int = 2,
        max_features: str | float = "sqrt",
        random_state: int = DEFAULT_RANDOM_STATE,
        n_jobs: int = -1,
    ) -> None:
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
            "class_weight": "balanced_subsample",
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        self.models: list[RandomForestClassifier] = []
        # Keep float64: RF probabilities can land exactly on grid values such as 0.10.
        # Casting thresholds to float32 can make 0.10 slightly larger and change >= results.
        self.thresholds = np.full(len(TARGET_SYMPTOMS), 0.5, dtype=np.float64)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SymptomRandomForest":
        if labels.shape[1] != len(TARGET_SYMPTOMS):
            raise ValueError("Unexpected number of label columns")
        self.models = []
        for index, symptom in enumerate(TARGET_SYMPTOMS):
            model = RandomForestClassifier(**self.params)
            model.fit(features, labels[:, index])
            self.models.append(model)
            print(f"trained {symptom}: positives={int(labels[:, index].sum())}")
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if len(self.models) != len(TARGET_SYMPTOMS):
            raise RuntimeError("Model is not fitted")
        columns = []
        for model in self.models:
            if 1 in model.classes_:
                positive_index = list(model.classes_).index(1)
                columns.append(model.predict_proba(features)[:, positive_index])
            else:
                columns.append(np.zeros(len(features)))
        return np.column_stack(columns)

    def tune_thresholds(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        grid: np.ndarray | None = None,
    ) -> np.ndarray:
        if grid is None:
            grid = np.arange(0.10, 0.91, 0.02)
        for index, symptom in enumerate(TARGET_SYMPTOMS):
            scores = [f1_score(labels[:, index], probabilities[:, index] >= t, zero_division=0) for t in grid]
            best = int(np.argmax(scores))
            self.thresholds[index] = float(grid[best])
            print(f"threshold {symptom}: {self.thresholds[index]:.2f}, dev_f1={scores[best]:.4f}")
        return self.thresholds.copy()

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self.predict_proba(features) >= self.thresholds).astype(np.uint8)
