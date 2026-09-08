"""Fine-tune a Korean Transformer for Mission 3 multilabel classification.

Documents are split into overlapping token chunks. Labels are learned per chunk,
then chunk probabilities are aggregated back to document-level predictions.
Model selection and thresholds use only an internal split of Training data.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, make_prediction_frame, read_dataset, validate_prediction_frame
from metrics import print_scores, tune_thresholds


class ChunkDataset(Dataset):
    def __init__(self, encodings, document_indices, labels=None):
        self.encodings = encodings
        self.document_indices = np.asarray(document_indices)
        self.labels = labels

    def __len__(self):
        return len(self.document_indices)

    def __getitem__(self, index):
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["document_index"] = torch.tensor(self.document_indices[index])
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[self.document_indices[index]]).float()
        return item


def tokenize_documents(tokenizer, texts, max_length, stride):
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        padding="max_length",
    )
    document_indices = encodings.pop("overflow_to_sample_mapping")
    return encodings, document_indices


def aggregate_probabilities(model, loader, document_count, device, pooling):
    model.eval()
    sums = np.zeros((document_count, len(TARGET_SYMPTOMS)), dtype=np.float64)
    maxima = np.zeros_like(sums)
    counts = np.zeros(document_count, dtype=np.int64)
    with torch.no_grad():
        for batch in loader:
            document_indices = batch.pop("document_index").numpy()
            batch.pop("labels", None)
            inputs = {key: value.to(device) for key, value in batch.items()}
            probability = torch.sigmoid(model(**inputs).logits).cpu().numpy()
            for row, document_index in enumerate(document_indices):
                sums[document_index] += probability[row]
                maxima[document_index] = np.maximum(maxima[document_index], probability[row])
                counts[document_index] += 1
    if pooling == "max":
        return maxima.astype(np.float32)
    return (sums / counts[:, None]).astype(np.float32)


def evaluate_internal(model, loader, labels, device, pooling):
    probability = aggregate_probabilities(model, loader, len(labels), device, pooling)
    thresholds = tune_thresholds(probability, labels)
    prediction = probability >= thresholds
    score = f1_score(labels, prediction, average="macro", zero_division=0)
    return float(score), thresholds, probability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv")
    parser.add_argument("--output_dir", default="artifacts/klue_roberta")
    parser.add_argument("--model_name", default="klue/roberta-base")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--pooling", choices=["mean", "max"], default="max")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_train_rows", type=int, help="Only for smoke tests")
    args = parser.parse_args()

    random.seed(DEFAULT_RANDOM_STATE)
    np.random.seed(DEFAULT_RANDOM_STATE)
    torch.manual_seed(DEFAULT_RANDOM_STATE)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device={device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = read_dataset(args.train_csv)
    if args.max_train_rows:
        frame = frame.iloc[:args.max_train_rows].reset_index(drop=True)
    labels = encode_labels(frame["symptom_str"]).astype(np.float32)
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=DEFAULT_RANDOM_STATE
    )
    train_indices, dev_indices = next(splitter.split(frame, labels))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(TARGET_SYMPTOMS),
        problem_type="multi_label_classification",
    ).to(device)
    train_encodings, train_mapping = tokenize_documents(
        tokenizer, frame.iloc[train_indices]["text"].tolist(), args.max_length, args.stride
    )
    dev_encodings, dev_mapping = tokenize_documents(
        tokenizer, frame.iloc[dev_indices]["text"].tolist(), args.max_length, args.stride
    )
    train_labels = labels[train_indices]
    dev_labels = labels[dev_indices]
    train_dataset = ChunkDataset(train_encodings, train_mapping, train_labels)
    dev_dataset = ChunkDataset(dev_encodings, dev_mapping, dev_labels)
    generator = torch.Generator().manual_seed(DEFAULT_RANDOM_STATE)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator
    )
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False)

    positives = train_labels.sum(axis=0)
    negatives = len(train_labels) - positives
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.from_numpy(negatives / np.maximum(positives, 1)).float().to(device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    best_score, best_state, best_thresholds, best_epoch = -1.0, None, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch.pop("document_index")
            targets = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            logits = model(**inputs).logits
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach())
            if step % 200 == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} loss={running_loss / step:.4f}")
        dev_score, thresholds, _ = evaluate_internal(
            model, dev_loader, dev_labels, device, args.pooling
        )
        print(f">>> epoch={epoch} internal-dev Macro F1={dev_score:.4f}")
        if dev_score > best_score:
            best_score = dev_score
            best_state = copy.deepcopy(model.state_dict())
            best_thresholds = thresholds
            best_epoch = epoch

    model.load_state_dict(best_state)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metadata = {
        "model_type": "transformer",
        "model_name": args.model_name,
        "classes": TARGET_SYMPTOMS,
        "max_length": args.max_length,
        "stride": args.stride,
        "pooling": args.pooling,
        "thresholds": best_thresholds.tolist(),
        "best_epoch": best_epoch,
        "internal_dev_macro_f1": best_score,
    }

    # Optional final check. Do not pass --val_csv while selecting configurations.
    if args.val_csv:
        val_frame = read_dataset(args.val_csv)
        val_labels = encode_labels(val_frame["symptom_str"]).astype(np.float32)
        val_encodings, val_mapping = tokenize_documents(
            tokenizer, val_frame["text"].tolist(), args.max_length, args.stride
        )
        val_loader = DataLoader(
            ChunkDataset(val_encodings, val_mapping), batch_size=args.batch_size, shuffle=False
        )
        val_probability = aggregate_probabilities(
            model, val_loader, len(val_frame), device, args.pooling
        )
        val_prediction = (val_probability >= best_thresholds).astype(np.uint8)
        metadata["official_val_macro_f1"] = print_scores(
            "official-val", val_labels, val_prediction
        )
        prediction_frame = make_prediction_frame(val_frame["label_file"], val_prediction)
        validate_prediction_frame(prediction_frame, val_frame["label_file"])
        prediction_frame.to_csv(
            output_dir / "val_predictions.csv", index=False, encoding="utf-8-sig"
        )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
