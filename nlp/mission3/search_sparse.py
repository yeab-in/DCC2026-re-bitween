"""CPU search for sparse text baselines using Training internal validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.svm import LinearSVC

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, read_dataset


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    index = int(np.nanargmax(f1[:-1]))
    return float(thresholds[index]), float(f1[index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--output_dir", default="artifacts/sparse_search")
    parser.add_argument("--analyzer", choices=["char", "char_wb", "word"], default="char_wb")
    parser.add_argument("--min_n", type=int, default=2)
    parser.add_argument("--max_n", type=int, default=5)
    parser.add_argument("--min_df", type=int, default=2)
    parser.add_argument("--max_features", type=int, default=300000)
    parser.add_argument("--c_values", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = read_dataset(args.train_csv)
    labels = encode_labels(frame["symptom_str"])
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=DEFAULT_RANDOM_STATE
    )
    train_index, dev_index = next(splitter.split(frame, labels))
    vectorizer = TfidfVectorizer(
        analyzer=args.analyzer,
        ngram_range=(args.min_n, args.max_n),
        min_df=args.min_df,
        max_features=args.max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_x = vectorizer.fit_transform(frame.iloc[train_index]["text"])
    dev_x = vectorizer.transform(frame.iloc[dev_index]["text"])
    print(f"features={train_x.shape[1]} train_nnz={train_x.nnz}")

    results = []
    score_matrices = {}
    for c_value in args.c_values:
        predictions = np.zeros_like(labels[dev_index])
        decision_scores = np.zeros_like(labels[dev_index], dtype=np.float32)
        thresholds, per_class = [], {}
        for class_index, symptom in enumerate(TARGET_SYMPTOMS):
            classifier = LinearSVC(
                C=c_value,
                class_weight="balanced",
                random_state=DEFAULT_RANDOM_STATE,
                dual="auto",
                max_iter=5000,
            )
            classifier.fit(train_x, labels[train_index, class_index])
            scores = classifier.decision_function(dev_x)
            decision_scores[:, class_index] = scores
            threshold, score = best_threshold(labels[dev_index, class_index], scores)
            predictions[:, class_index] = scores >= threshold
            thresholds.append(threshold)
            per_class[symptom] = score
        macro = f1_score(labels[dev_index], predictions, average="macro", zero_division=0)
        result = {
            "analyzer": args.analyzer,
            "ngram_range": [args.min_n, args.max_n],
            "min_df": args.min_df,
            "max_features": args.max_features,
            "C": c_value,
            "internal_dev_macro_f1": float(macro),
            "per_class_f1": per_class,
            "thresholds": thresholds,
        }
        results.append(result)
        score_matrices[str(c_value)] = decision_scores
        print(json.dumps(result, ensure_ascii=False))
    results.sort(key=lambda row: row["internal_dev_macro_f1"], reverse=True)
    (output_dir / f"{args.analyzer}_{args.min_n}_{args.max_n}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        output_dir / f"{args.analyzer}_{args.min_n}_{args.max_n}_scores.npz",
        labels=labels[dev_index],
        dev_indices=dev_index,
        **{f"c_{key}": value for key, value in score_matrices.items()},
    )
    print("BEST", json.dumps(results[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
