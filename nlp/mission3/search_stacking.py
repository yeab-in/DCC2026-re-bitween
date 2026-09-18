"""Evaluate score stacking with a held-out half of Training internal-dev data."""

from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS


def threshold(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(values[:-1]))])


def main() -> None:
    root = Path(__file__).parent / "artifacts"
    specs = [
        (root / "kcelectra_full/dev_scores.npz", "probabilities"),
        (root / "kcelectra_full/dev_scores_mean.npz", "probabilities"),
        (root / "nbsvm_search/svm_char_2_6_scores.npz", "c_0.1"),
        (root / "sparse_search/char_2_5_scores.npz", "c_0.1"),
        (root / "sparse_search/char_wb_2_5_scores.npz", "c_0.25"),
        (root / "sparse_search/word_1_2_scores.npz", "c_0.1"),
    ]
    matrices, labels, indices = [], None, None
    for path, key in specs:
        archive = np.load(path)
        if labels is None:
            labels, indices = archive["labels"], archive["dev_indices"]
        if not np.array_equal(indices, archive["dev_indices"]):
            raise ValueError(f"Split mismatch: {path}")
        scores = archive[key]
        matrices.append(np.column_stack([rankdata(scores[:, j]) / len(scores) for j in range(9)]))
    features = np.concatenate(matrices, axis=1)
    split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=DEFAULT_RANDOM_STATE)
    calibration, test = next(split.split(features, labels))
    scaler = StandardScaler().fit(features[calibration])
    train_x, test_x = scaler.transform(features[calibration]), scaler.transform(features[test])
    prediction = np.zeros_like(labels[test])
    for j, symptom in enumerate(TARGET_SYMPTOMS):
        model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
        model.fit(train_x, labels[calibration, j])
        train_score = model.predict_proba(train_x)[:, 1]
        cutoff = threshold(labels[calibration, j], train_score)
        prediction[:, j] = model.predict_proba(test_x)[:, 1] >= cutoff
        print(symptom, f1_score(labels[test, j], prediction[:, j], zero_division=0), flush=True)
    print("heldout macro", f1_score(labels[test], prediction, average="macro", zero_division=0), flush=True)


if __name__ == "__main__":
    main()
