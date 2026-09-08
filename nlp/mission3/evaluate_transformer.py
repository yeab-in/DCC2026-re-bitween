"""Evaluate a saved Mission 3 Transformer checkpoint on a labelled CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_utils import encode_labels, make_prediction_frame, read_dataset
from metrics import print_scores
from train_transformer import ChunkDataset, aggregate_probabilities, tokenize_documents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    metadata = json.loads((checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    frame = read_dataset(args.csv)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    encodings, mapping = tokenize_documents(
        tokenizer, frame["text"].tolist(), metadata["max_length"], metadata["stride"]
    )
    loader = DataLoader(
        ChunkDataset(encodings, mapping), batch_size=args.batch_size, shuffle=False
    )
    probability = aggregate_probabilities(
        model, loader, len(frame), device, metadata["pooling"]
    )
    prediction = (probability >= np.asarray(metadata["thresholds"])).astype(np.uint8)
    score = print_scores("official-val", encode_labels(frame["symptom_str"]), prediction)
    result = make_prediction_frame(frame["label_file"], prediction)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    metadata["official_val_macro_f1"] = score
    (checkpoint_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
