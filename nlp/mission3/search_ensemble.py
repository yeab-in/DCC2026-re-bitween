"""Search low-complexity score blends on the shared Training internal split."""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import precision_recall_curve

from config import TARGET_SYMPTOMS


def main() -> None:
    root = Path(__file__).parent / "artifacts"
    sources = [
        ("kcmax", root / "kcelectra_full/dev_scores.npz", "probabilities"),
        ("kcmean", root / "kcelectra_full/dev_scores_mean.npz", "probabilities"),
        ("kcfreeze9", root / "kcelectra_freeze9_full/dev_scores.npz", "probabilities"),
        ("kcasl", root / "kcelectra_asl_full/dev_scores.npz", "probabilities"),
        ("nbsvm", root / "nbsvm_search/svm_char_2_6_scores.npz", "c_0.1"),
        ("char", root / "sparse_search/char_2_5_scores.npz", "c_0.1"),
        ("charwb", root / "sparse_search/char_wb_2_5_scores.npz", "c_0.25"),
        ("word", root / "sparse_search/word_1_2_scores.npz", "c_0.1"),
    ]
    loaded = []
    expected_indices = None
    labels = None
    for name, path, key in sources:
        archive = np.load(path)
        if expected_indices is None:
            expected_indices = archive["dev_indices"]
            labels = archive["labels"]
        if not np.array_equal(expected_indices, archive["dev_indices"]):
            raise ValueError(f"Internal split mismatch: {name}")
        loaded.append((name, archive[key]))
    ranks = [
        np.column_stack([rankdata(scores[:, j]) / len(scores) for j in range(len(TARGET_SYMPTOMS))])
        for _, scores in loaded
    ]
    macro = []
    for class_index, symptom in enumerate(TARGET_SYMPTOMS):
        best = (-1.0, None, None)
        for left in range(len(loaded)):
            for right in range(left, len(loaded)):
                for weight in np.linspace(0, 1, 11):
                    score = weight * ranks[left][:, class_index] + (1 - weight) * ranks[right][:, class_index]
                    precision, recall, thresholds = precision_recall_curve(labels[:, class_index], score)
                    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
                    position = int(np.argmax(f1[:-1]))
                    candidate = (float(f1[position]), (loaded[left][0], loaded[right][0], float(weight)), float(thresholds[position]))
                    if candidate[0] > best[0]:
                        best = candidate
        macro.append(best[0])
        print(symptom, best, flush=True)
    print(f"optimistic internal-dev macro={np.mean(macro):.6f}", flush=True)


if __name__ == "__main__":
    main()
