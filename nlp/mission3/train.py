"""Train and evaluate the sentence-embedding + RandomForest model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.metrics import f1_score

from config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, make_prediction_frame, read_dataset, validate_prediction_frame
from embedding import encode_documents
from model import SymptomRandomForest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv")
    parser.add_argument("--output_dir", default="artifacts/sentence_rf")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--model_name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--chunk_chars", type=int, default=700)
    parser.add_argument("--overlap_chars", type=int, default=100)
    parser.add_argument("--pooling", choices=["mean", "mean_max"], default="mean_max")
    parser.add_argument("--dev_size", type=float, default=0.2)
    parser.add_argument("--n_estimators", type=int, default=500)
    parser.add_argument("--max_depth", type=int)
    parser.add_argument("--min_samples_leaf", type=int, default=2)
    parser.add_argument("--device")
    return parser.parse_args()


def print_scores(name: str, truth: np.ndarray, prediction: np.ndarray) -> float:
    scores = f1_score(truth, prediction, average=None, zero_division=0)
    for symptom, score in zip(TARGET_SYMPTOMS, scores):
        print(f"{name} {symptom}: F1={score:.4f}")
    macro = float(scores.mean())
    print(f">>> {name} Macro F1 = {macro:.4f}")
    return macro


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_dataset(args.train_csv)
    labels = encode_labels(train_df["symptom_str"])
    features = encode_documents(
        train_df["text"].tolist(), train_df["label_file"].tolist(), args.model_name,
        args.batch_size, args.chunk_chars, args.overlap_chars, args.pooling,
        args.cache_dir, args.device,
    )

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=args.dev_size, random_state=DEFAULT_RANDOM_STATE
    )
    train_index, dev_index = next(splitter.split(features, labels))
    model = SymptomRandomForest(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
    )
    model.fit(features[train_index], labels[train_index])
    dev_probabilities = model.predict_proba(features[dev_index])
    model.tune_thresholds(dev_probabilities, labels[dev_index])
    dev_macro = print_scores("internal-dev", labels[dev_index], model.predict(features[dev_index]))

    # Refit on all allowed Training rows after all settings are fixed.
    final_model = SymptomRandomForest(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
    )
    final_model.thresholds = model.thresholds.copy()
    final_model.fit(features, labels)
    # Tree ensembles are large; moderate compression keeps the submission manageable.
    joblib.dump(final_model, output_dir / "random_forest.ckpt", compress=3)

    metadata = {
        "model_type": "random_forest",
        "checkpoint_file": "random_forest.ckpt",
        "embedding_model": args.model_name,
        "chunk_chars": args.chunk_chars,
        "overlap_chars": args.overlap_chars,
        "pooling": args.pooling,
        "classes": TARGET_SYMPTOMS,
        "thresholds": final_model.thresholds.tolist(),
        "random_state": DEFAULT_RANDOM_STATE,
        "internal_dev_macro_f1": dev_macro,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.val_csv:
        val_df = read_dataset(args.val_csv)
        val_features = encode_documents(
            val_df["text"].tolist(), val_df["label_file"].tolist(), args.model_name,
            args.batch_size, args.chunk_chars, args.overlap_chars, args.pooling,
            args.cache_dir, args.device,
        )
        prediction = final_model.predict(val_features)
        pred_df = make_prediction_frame(val_df["label_file"], prediction)
        validate_prediction_frame(pred_df, val_df["label_file"])
        pred_path = output_dir / "val_predictions.csv"
        pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
        print_scores("official-val", encode_labels(val_df["symptom_str"]), prediction)
        print(f"saved predictions: {pred_path}")


if __name__ == "__main__":
    main()
