"""Train a small multilabel MLP on cached sentence embeddings."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, make_prediction_frame, read_dataset, validate_prediction_frame
from embedding import encode_documents
from train import print_scores


class SymptomMLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(TARGET_SYMPTOMS)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def probabilities(model: nn.Module, features: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start:start + batch_size]).float()
            output.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(output)


def tune_thresholds(probability: np.ndarray, labels: np.ndarray) -> np.ndarray:
    grid = np.arange(0.10, 0.91, 0.02)
    thresholds = []
    for index, symptom in enumerate(TARGET_SYMPTOMS):
        scores = [f1_score(labels[:, index], probability[:, index] >= t, zero_division=0) for t in grid]
        best = int(np.argmax(scores))
        thresholds.append(float(grid[best]))
        print(f"threshold {symptom}: {grid[best]:.2f}, dev_f1={scores[best]:.4f}")
    return np.asarray(thresholds, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--output_dir", default="artifacts/sentence_mlp")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--model_name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding_batch_size", type=int, default=128)
    parser.add_argument("--train_batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    args = parser.parse_args()

    np.random.seed(DEFAULT_RANDOM_STATE)
    torch.manual_seed(DEFAULT_RANDOM_STATE)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = read_dataset(args.train_csv)
    val_df = read_dataset(args.val_csv)
    labels = encode_labels(train_df["symptom_str"]).astype(np.float32)
    common = dict(
        model_name=args.model_name, batch_size=args.embedding_batch_size,
        chunk_chars=700, overlap_chars=100, pooling="mean_max",
        cache_dir=args.cache_dir, device="cpu",
    )
    features = encode_documents(
        train_df["text"].tolist(), train_df["label_file"].tolist(), **common
    )
    val_features = encode_documents(
        val_df["text"].tolist(), val_df["label_file"].tolist(), **common
    )
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=DEFAULT_RANDOM_STATE
    )
    train_index, dev_index = next(splitter.split(features, labels))

    model = SymptomMLP(features.shape[1], args.hidden_size, args.dropout)
    positives = labels[train_index].sum(axis=0)
    negatives = len(train_index) - positives
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(negatives / positives).float())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    dataset = TensorDataset(
        torch.from_numpy(features[train_index]).float(),
        torch.from_numpy(labels[train_index]).float(),
    )
    generator = torch.Generator().manual_seed(DEFAULT_RANDOM_STATE)
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, generator=generator)
    dev_x = torch.from_numpy(features[dev_index]).float()
    dev_y = torch.from_numpy(labels[dev_index]).float()
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            dev_loss = float(criterion(model(dev_x), dev_y))
        print(f"epoch={epoch:02d} dev_loss={dev_loss:.5f}")
        if dev_loss < best_loss - 1e-4:
            best_loss = dev_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    dev_probability = probabilities(model, features[dev_index], args.train_batch_size)
    thresholds = tune_thresholds(dev_probability, labels[dev_index])
    dev_prediction = (dev_probability >= thresholds).astype(np.uint8)
    dev_macro = print_scores("internal-dev", labels[dev_index], dev_prediction)

    # Refit from scratch on every allowed Training row for the selected epoch count.
    final_model = SymptomMLP(features.shape[1], args.hidden_size, args.dropout)
    all_positives = labels.sum(axis=0)
    all_negatives = len(labels) - all_positives
    final_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.from_numpy(all_negatives / all_positives).float()
    )
    final_optimizer = torch.optim.AdamW(
        final_model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    all_dataset = TensorDataset(
        torch.from_numpy(features).float(), torch.from_numpy(labels).float()
    )
    all_generator = torch.Generator().manual_seed(DEFAULT_RANDOM_STATE)
    all_loader = DataLoader(
        all_dataset, batch_size=args.train_batch_size, shuffle=True, generator=all_generator
    )
    for epoch in range(1, best_epoch + 1):
        final_model.train()
        for batch_x, batch_y in all_loader:
            final_optimizer.zero_grad()
            loss = final_criterion(final_model(batch_x), batch_y)
            loss.backward()
            final_optimizer.step()
        print(f"refit epoch={epoch:02d}/{best_epoch:02d}")

    val_probability = probabilities(final_model, val_features, args.train_batch_size)
    val_prediction = (val_probability >= thresholds).astype(np.uint8)
    val_macro = print_scores("official-val", encode_labels(val_df["symptom_str"]), val_prediction)
    pred_df = make_prediction_frame(val_df["label_file"], val_prediction)
    validate_prediction_frame(pred_df, val_df["label_file"])
    pred_df.to_csv(output_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    torch.save(final_model.state_dict(), output_dir / "mlp.ckpt")
    metadata = {
        "embedding_model": args.model_name,
        "chunk_chars": 700,
        "overlap_chars": 100,
        "pooling": "mean_max",
        "classes": TARGET_SYMPTOMS,
        "input_size": features.shape[1],
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
        "model_type": "mlp",
        "checkpoint_file": "mlp.ckpt",
        "best_epoch": best_epoch,
        "thresholds": thresholds.tolist(),
        "internal_dev_macro_f1": dev_macro,
        "official_val_macro_f1": val_macro,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
