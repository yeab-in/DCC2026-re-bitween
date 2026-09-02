"""Independent Logistic Regression classifiers for sentence embeddings."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS


class SymptomLogisticRegression:
    def __init__(self, max_iter: int = 2000) -> None:
        self.max_iter = max_iter
        self.models: list[LogisticRegression] = []
        self.c_values = np.ones(len(TARGET_SYMPTOMS), dtype=np.float64)
        self.thresholds = np.full(len(TARGET_SYMPTOMS), 0.5, dtype=np.float64)

    def _new_model(self, c_value: float) -> LogisticRegression:
        return LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=DEFAULT_RANDOM_STATE,
        )

    def select_and_fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        dev_features: np.ndarray,
        dev_labels: np.ndarray,
        c_grid: tuple[float, ...] = (0.1, 1.0, 10.0),
        threshold_grid: np.ndarray | None = None,
    ) -> "SymptomLogisticRegression":
        if threshold_grid is None:
            threshold_grid = np.arange(0.10, 0.91, 0.02)
        self.models = []
        for index, symptom in enumerate(TARGET_SYMPTOMS):
            best_score = -1.0
            best_model = None
            best_c = None
            best_threshold = None
            for c_value in c_grid:
                candidate = self._new_model(c_value)
                candidate.fit(train_features, train_labels[:, index])
                probability = candidate.predict_proba(dev_features)[:, 1]
                scores = [
                    f1_score(dev_labels[:, index], probability >= threshold, zero_division=0)
                    for threshold in threshold_grid
                ]
                position = int(np.argmax(scores))
                if scores[position] > best_score:
                    best_score = float(scores[position])
                    best_model = candidate
                    best_c = c_value
                    best_threshold = float(threshold_grid[position])
            self.models.append(best_model)
            self.c_values[index] = best_c
            self.thresholds[index] = best_threshold
            print(
                f"selected {symptom}: C={best_c:g}, threshold={best_threshold:.2f}, "
                f"dev_f1={best_score:.4f}"
            )
        return self

    def refit(self, features: np.ndarray, labels: np.ndarray) -> "SymptomLogisticRegression":
        self.models = []
        for index, symptom in enumerate(TARGET_SYMPTOMS):
            model = self._new_model(float(self.c_values[index]))
            model.fit(features, labels[:, index])
            self.models.append(model)
            print(f"refit {symptom}: positives={int(labels[:, index].sum())}")
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if len(self.models) != len(TARGET_SYMPTOMS):
            raise RuntimeError("Model is not fitted")
        return np.column_stack([model.predict_proba(features)[:, 1] for model in self.models])

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self.predict_proba(features) >= self.thresholds).astype(np.uint8)
