"""CPU-only NB-SVM search using only the Training internal split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.svm import LinearSVC

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, read_dataset


def tune_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y, score)
    values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    index = int(np.nanargmax(values[:-1]))
    return float(thresholds[index]), float(values[index])


def log_count_ratio(x: sparse.csr_matrix, y: np.ndarray) -> np.ndarray:
    binary_x = x.sign()
    positive = np.asarray(binary_x[y == 1].sum(axis=0)).ravel() + 1.0
    negative = np.asarray(binary_x[y == 0].sum(axis=0)).ravel() + 1.0
    return np.log(positive / positive.sum()) - np.log(negative / negative.sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--output_dir", default="artifacts/nbsvm_search")
    parser.add_argument("--analyzer", choices=["char", "char_wb", "word"], default="char")
    parser.add_argument("--min_n", type=int, default=2)
    parser.add_argument("--max_n", type=int, default=6)
    parser.add_argument("--min_df", type=int, default=2)
    parser.add_argument("--max_features", type=int, default=500000)
    parser.add_argument("--model", choices=["svm", "lr"], default="svm")
    parser.add_argument("--c_values", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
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
        analyzer=args.analyzer, ngram_range=(args.min_n, args.max_n), min_df=args.min_df,
        max_features=args.max_features, sublinear_tf=True, dtype=np.float32,
    )
    train_x = vectorizer.fit_transform(frame.iloc[train_index]["text"])
    dev_x = vectorizer.transform(frame.iloc[dev_index]["text"])
    print(f"features={train_x.shape[1]} train_nnz={train_x.nnz}", flush=True)

    results, matrices = [], {}
    for c_value in args.c_values:
        predictions = np.zeros_like(labels[dev_index])
        scores_matrix = np.zeros_like(labels[dev_index], dtype=np.float32)
        thresholds, per_class = [], {}
        for class_index, symptom in enumerate(TARGET_SYMPTOMS):
            y = labels[train_index, class_index]
            ratio = log_count_ratio(train_x, y)
            if args.model == "svm":
                classifier = LinearSVC(C=c_value, class_weight="balanced", dual="auto", max_iter=5000)
            else:
                classifier = LogisticRegression(C=c_value, class_weight="balanced", max_iter=1000)
            classifier.fit(train_x.multiply(ratio), y)
            scores = classifier.decision_function(dev_x.multiply(ratio))
            scores_matrix[:, class_index] = scores
            threshold, score = tune_threshold(labels[dev_index, class_index], scores)
            predictions[:, class_index] = scores >= threshold
            thresholds.append(threshold)
            per_class[symptom] = score
        macro = float(f1_score(labels[dev_index], predictions, average="macro", zero_division=0))
        result = {"model": args.model, "analyzer": args.analyzer,
                  "ngram_range": [args.min_n, args.max_n], "C": c_value,
                  "internal_dev_macro_f1": macro, "per_class_f1": per_class,
                  "thresholds": thresholds}
        results.append(result)
        matrices[f"c_{c_value}"] = scores_matrix
        print(json.dumps(result, ensure_ascii=False), flush=True)
    results.sort(key=lambda row: row["internal_dev_macro_f1"], reverse=True)
    stem = f"{args.model}_{args.analyzer}_{args.min_n}_{args.max_n}"
    (output_dir / f"{stem}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(output_dir / f"{stem}_scores.npz", labels=labels[dev_index],
                        dev_indices=dev_index, **matrices)
    print("BEST", json.dumps(results[0], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
