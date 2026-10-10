"""Build the reproducible Transformer + NB-SVM rank ensemble."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, read_dataset
from search_nbsvm import log_count_ratio


def best_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--artifacts_dir", default="artifacts")
    parser.add_argument("--output_dir", default="artifacts/ensemble_v1")
    parser.add_argument(
        "--transformer_dirs", nargs="+",
        default=["kcelectra_full", "kcelectra_asl_full", "kcelectra_freeze9_full"],
        help="General multilabel checkpoints, relative to artifacts_dir",
    )
    parser.add_argument(
        "--specialist", action="append", default=[], metavar="LABEL=DIR",
        help="Focused checkpoint for one label; may be repeated",
    )
    args = parser.parse_args()
    root, output = Path(args.artifacts_dir), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    frame = read_dataset(args.train_csv)
    labels = encode_labels(frame["symptom_str"])
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=DEFAULT_RANDOM_STATE
    )
    train_index, dev_index = next(splitter.split(frame, labels))

    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 6), min_df=2, max_features=500_000,
        sublinear_tf=True, dtype=np.float32,
    )
    train_x = vectorizer.fit_transform(frame.iloc[train_index]["text"])
    dev_x = vectorizer.transform(frame.iloc[dev_index]["text"])
    classifiers, ratios = [], []
    nb_dev = np.zeros((len(dev_index), len(TARGET_SYMPTOMS)), dtype=np.float32)
    for class_index in range(len(TARGET_SYMPTOMS)):
        ratio = log_count_ratio(train_x, labels[train_index, class_index])
        classifier = LinearSVC(C=0.1, class_weight="balanced", dual="auto", max_iter=5000)
        classifier.fit(train_x.multiply(ratio), labels[train_index, class_index])
        nb_dev[:, class_index] = classifier.decision_function(dev_x.multiply(ratio))
        classifiers.append(classifier)
        ratios.append(ratio.astype(np.float32))
    joblib.dump(
        {"vectorizer": vectorizer, "classifiers": classifiers, "ratios": ratios},
        output / "nbsvm.joblib", compress=3,
    )

    source_specs = []
    for name in args.transformer_dirs:
        directory = (root / name).resolve()
        source_metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        source_type = source_metadata.get("model_type", "transformer")
        if source_type not in ("transformer", "evidence_transformer"):
            raise ValueError(f"Unsupported transformer source type: {source_type}")
        source_specs.append({"type": source_type, "path": os.path.relpath(directory, output.resolve())})
    for value in args.specialist:
        if "=" not in value:
            raise ValueError(f"Expected LABEL=DIR, got {value!r}")
        label, directory = value.split("=", 1)
        if label not in TARGET_SYMPTOMS:
            raise ValueError(f"Unknown specialist label: {label}")
        source_specs.append(
            {"type": "transformer", "path": os.path.relpath((root / directory).resolve(), output.resolve()), "label": label}
        )

    raw_scores = []
    for source in source_specs:
        relative_dir = (output / source["path"]).resolve()
        archive = np.load(relative_dir / "dev_scores.npz")
        if not np.array_equal(dev_index, archive["dev_indices"]):
            raise ValueError(f"Internal split mismatch: {relative_dir}")
        if not np.array_equal(labels[dev_index], archive["labels"]) or not np.isfinite(archive["probabilities"]).all():
            raise ValueError(f"Invalid internal dev labels/probabilities: {relative_dir}")
        raw_scores.append(archive["probabilities"])
    raw_scores.append(nb_dev)
    source_specs.append({"type": "nbsvm", "path": "nbsvm.joblib"})
    ranks = [
        np.column_stack([rankdata(score[:, j]) / len(score) for j in range(9)])
        for score in raw_scores
    ]

    configs, prediction = [], np.zeros_like(labels[dev_index])
    for class_index, symptom in enumerate(TARGET_SYMPTOMS):
        folds = list(StratifiedKFold(
            5, shuffle=True, random_state=DEFAULT_RANDOM_STATE
        ).split(ranks[0], labels[dev_index, class_index]))
        best = (-1.0, None)
        eligible = [
            index for index, source in enumerate(source_specs)
            if source.get("label") in (None, symptom)
        ]
        for left_position, left in enumerate(eligible):
            for right in eligible[left_position:]:
                for weight in np.linspace(0, 1, 21):
                    score = weight * ranks[left][:, class_index] + (1 - weight) * ranks[right][:, class_index]
                    fold_scores, thresholds = [], []
                    for fit, heldout in folds:
                        threshold = best_threshold(labels[dev_index[fit], class_index], score[fit])
                        thresholds.append(threshold)
                        fold_scores.append(f1_score(
                            labels[dev_index[heldout], class_index], score[heldout] >= threshold,
                            zero_division=0,
                        ))
                    candidate = (float(np.mean(fold_scores)), (left, right, float(weight), float(np.median(thresholds))))
                    if candidate[0] > best[0]:
                        best = candidate
        _, (left, right, weight, threshold) = best
        prediction[:, class_index] = (
            weight * ranks[left][:, class_index] + (1 - weight) * ranks[right][:, class_index]
        ) >= threshold
        configs.append({"left": left, "right": right, "weight": weight, "threshold": threshold})
        print(symptom, configs[-1])

    np.savez_compressed(
        output / "calibration_scores.npz",
        **{f"source_{index}": score for index, score in enumerate(raw_scores)},
    )
    metadata = {
        "model_type": "rank_ensemble",
        "classes": TARGET_SYMPTOMS,
        "sources": source_specs,
        "configs": configs,
        "internal_dev_macro_f1": float(f1_score(
            labels[dev_index], prediction, average="macro", zero_division=0
        )),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
