"""Metrics and threshold selection shared by Mission 3 Transformer scripts."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from config import TARGET_SYMPTOMS


def tune_thresholds(probability: np.ndarray, labels: np.ndarray) -> np.ndarray:
    grid = np.arange(0.10, 0.91, 0.02)
    thresholds = []
    for index, symptom in enumerate(TARGET_SYMPTOMS):
        scores = [
            f1_score(labels[:, index], probability[:, index] >= threshold, zero_division=0)
            for threshold in grid
        ]
        best = int(np.argmax(scores))
        thresholds.append(float(grid[best]))
        print(f"threshold {symptom}: {grid[best]:.2f}, dev_f1={scores[best]:.4f}")
    return np.asarray(thresholds, dtype=np.float64)


def print_scores(name: str, labels: np.ndarray, prediction: np.ndarray) -> float:
    scores = f1_score(labels, prediction, average=None, zero_division=0)
    for symptom, score in zip(TARGET_SYMPTOMS, scores):
        print(f"{name} {symptom}: F1={score:.4f}")
    macro = float(np.mean(scores))
    print(f">>> {name} Macro F1 = {macro:.4f}")
    return macro
