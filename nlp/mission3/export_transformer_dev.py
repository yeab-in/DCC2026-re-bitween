"""Export document probabilities for the fixed Training internal dev split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import DEFAULT_RANDOM_STATE
from data_utils import encode_labels, read_dataset
from train_transformer import ChunkDataset, aggregate_probabilities, tokenize_documents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pooling", choices=["mean", "max"])
    args = parser.parse_args()

    frame = read_dataset(args.train_csv)
    labels = encode_labels(frame["symptom_str"])
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=DEFAULT_RANDOM_STATE
    )
    _, dev_indices = next(splitter.split(frame, labels))
    checkpoint_dir = Path(args.checkpoint_dir)
    metadata = json.loads((checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(args.device)
    encodings, mapping = tokenize_documents(
        tokenizer, frame.iloc[dev_indices]["text"].tolist(),
        metadata["max_length"], metadata["stride"],
    )
    loader = DataLoader(
        ChunkDataset(encodings, mapping), batch_size=args.batch_size, shuffle=False
    )
    probability = aggregate_probabilities(
        model, loader, len(dev_indices), torch.device(args.device),
        args.pooling or metadata["pooling"],
    )
    np.savez_compressed(
        args.output, probabilities=probability, labels=labels[dev_indices], dev_indices=dev_indices
    )


if __name__ == "__main__":
    main()
