"""Train Logistic Regression on the same cached embeddings as the RF baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, make_prediction_frame, read_dataset, validate_prediction_frame
from embedding import encode_documents
from linear_model import SymptomLogisticRegression
from train import print_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--output_dir", default="artifacts/sentence_logreg")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--model_name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--chunk_chars", type=int, default=700)
    parser.add_argument("--overlap_chars", type=int, default=100)
    parser.add_argument("--pooling", choices=["mean", "mean_max"], default="mean_max")
    parser.add_argument("--dev_size", type=float, default=0.2)
    parser.add_argument("--device")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = read_dataset(args.train_csv)
    val_df = read_dataset(args.val_csv)
    labels = encode_labels(train_df["symptom_str"])

    features = encode_documents(
        train_df["text"].tolist(), train_df["label_file"].tolist(), args.model_name,
        args.batch_size, args.chunk_chars, args.overlap_chars, args.pooling,
        args.cache_dir, args.device,
    )
    val_features = encode_documents(
        val_df["text"].tolist(), val_df["label_file"].tolist(), args.model_name,
        args.batch_size, args.chunk_chars, args.overlap_chars, args.pooling,
        args.cache_dir, args.device,
    )

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=args.dev_size, random_state=DEFAULT_RANDOM_STATE
    )
    train_index, dev_index = next(splitter.split(features, labels))
    model = SymptomLogisticRegression()
    model.select_and_fit(
        features[train_index], labels[train_index], features[dev_index], labels[dev_index]
    )
    dev_macro = print_scores("internal-dev", labels[dev_index], model.predict(features[dev_index]))
    model.refit(features, labels)
    joblib.dump(model, output_dir / "logistic_regression.ckpt", compress=3)

    prediction = model.predict(val_features)
    pred_df = make_prediction_frame(val_df["label_file"], prediction)
    validate_prediction_frame(pred_df, val_df["label_file"])
    pred_df.to_csv(output_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    val_macro = print_scores("official-val", encode_labels(val_df["symptom_str"]), prediction)
    metadata = {
        "model_type": "logistic_regression",
        "checkpoint_file": "logistic_regression.ckpt",
        "embedding_model": args.model_name,
        "chunk_chars": args.chunk_chars,
        "overlap_chars": args.overlap_chars,
        "pooling": args.pooling,
        "classes": TARGET_SYMPTOMS,
        "c_values": model.c_values.tolist(),
        "thresholds": model.thresholds.tolist(),
        "random_state": DEFAULT_RANDOM_STATE,
        "internal_dev_macro_f1": dev_macro,
        "official_val_macro_f1": val_macro,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
