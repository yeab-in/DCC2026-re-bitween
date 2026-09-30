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
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from config import DEFAULT_RANDOM_STATE, TARGET_SYMPTOMS
from data_utils import encode_labels, make_prediction_frame, read_dataset, validate_prediction_frame
from metrics import print_scores, tune_thresholds


class ChunkDataset(Dataset):
    def __init__(self, encodings, document_indices, labels=None, balance_documents=False):
        self.encodings = encodings
        self.document_indices = np.asarray(document_indices)
        self.labels = labels
        counts = np.bincount(self.document_indices)
        self.sample_weights = (
            (len(self.document_indices) / len(counts)) / counts[self.document_indices]
            if balance_documents
            else np.ones(len(self.document_indices), dtype=np.float32)
        )

    def __len__(self):
        return len(self.document_indices)

    def __getitem__(self, index):
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["document_index"] = torch.tensor(self.document_indices[index])
        item["sample_weight"] = torch.tensor(self.sample_weights[index]).float()
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[self.document_indices[index]]).float()
        return item


class AsymmetricLoss(nn.Module):
    """Asymmetric focal loss for imbalanced multilabel classification."""

    def __init__(self, gamma_negative=4.0, gamma_positive=1.0, clip=0.05):
        super().__init__()
        self.gamma_negative = gamma_negative
        self.gamma_positive = gamma_positive
        self.clip = clip

    def forward(self, logits, targets):
        positive = torch.sigmoid(logits)
        negative = 1.0 - positive
        if self.clip:
            negative = (negative + self.clip).clamp(max=1.0)
        log_likelihood = targets * torch.log(positive.clamp_min(1e-8))
        log_likelihood += (1.0 - targets) * torch.log(negative.clamp_min(1e-8))
        probability_true = targets * positive + (1.0 - targets) * negative
        gamma = targets * self.gamma_positive + (1.0 - targets) * self.gamma_negative
        weight = torch.pow(1.0 - probability_true, gamma)
        return -(weight * log_likelihood)


def parse_label_loss_weights(values: list[str] | None) -> np.ndarray:
    """Parse LABEL=WEIGHT pairs into a vector aligned with TARGET_SYMPTOMS."""
    weights = np.ones(len(TARGET_SYMPTOMS), dtype=np.float32)
    for value in values or []:
        try:
            label, raw_weight = value.rsplit("=", 1)
            index = TARGET_SYMPTOMS.index(label)
            weight = float(raw_weight)
        except (ValueError, TypeError) as error:
            raise argparse.ArgumentTypeError(
                f"Expected LABEL=WEIGHT with LABEL in {TARGET_SYMPTOMS}, got {value!r}"
            ) from error
        if not np.isfinite(weight) or weight <= 0:
            raise argparse.ArgumentTypeError(f"Label loss weight must be positive, got {value!r}")
        weights[index] = weight
    return weights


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
            batch.pop("sample_weight", None)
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
    parser.add_argument("--freeze_layers", type=int, default=0,
                        help="Freeze embeddings and this many lower encoder layers")
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--loss", choices=["weighted_bce", "asymmetric"], default="weighted_bce")
    parser.add_argument("--gamma_negative", type=float, default=4.0)
    parser.add_argument("--gamma_positive", type=float, default=1.0)
    parser.add_argument("--asl_clip", type=float, default=0.05)
    parser.add_argument("--pos_weight_power", type=float, default=1.0,
                        help="Exponent applied to negative/positive ratio for weighted BCE")
    parser.add_argument(
        "--label_loss_weights", nargs="*", default=[], metavar="LABEL=WEIGHT",
        help="Extra per-label loss multipliers, e.g. 오심=2.0 두통=1.5",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument(
        "--balance_documents", action=argparse.BooleanOptionalAction, default=True,
        help="Weight each chunk inversely by its document's chunk count",
    )
    parser.add_argument(
        "--refit_full", action=argparse.BooleanOptionalAction, default=True,
        help="After model selection, retrain for best_epoch on all Training rows",
    )
    parser.add_argument("--focus_class", choices=TARGET_SYMPTOMS,
                        help="Optimize one label using a balanced Training subset")
    parser.add_argument("--focus_negative_ratio", type=float, default=1.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_train_rows", type=int, help="Only for smoke tests")
    args = parser.parse_args()

    label_loss_weights = parse_label_loss_weights(args.label_loss_weights)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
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
    if args.focus_class:
        focus_index = TARGET_SYMPTOMS.index(args.focus_class)
        positive_indices = train_indices[labels[train_indices, focus_index] == 1]
        negative_indices = train_indices[labels[train_indices, focus_index] == 0]
        rng = np.random.default_rng(DEFAULT_RANDOM_STATE)
        negative_count = min(len(negative_indices), int(len(positive_indices) * args.focus_negative_ratio))
        train_indices = np.concatenate([
            positive_indices,
            rng.choice(negative_indices, size=negative_count, replace=False),
        ])
        rng.shuffle(train_indices)
        print(f"focus={args.focus_class}; positives={len(positive_indices)} negatives={negative_count}")
    else:
        focus_index = None

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(TARGET_SYMPTOMS),
        problem_type="multi_label_classification",
    ).to(device)
    if args.freeze_layers:
        base = model.base_model
        for parameter in base.embeddings.parameters():
            parameter.requires_grad = False
        layers = base.encoder.layer
        if args.freeze_layers > len(layers):
            raise ValueError(f"freeze_layers={args.freeze_layers}, encoder only has {len(layers)} layers")
        for layer in layers[:args.freeze_layers]:
            for parameter in layer.parameters():
                parameter.requires_grad = False
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in model.parameters())
        print(f"frozen lower layers={args.freeze_layers}; trainable={trainable:,}/{total:,}")
    train_encodings, train_mapping = tokenize_documents(
        tokenizer, frame.iloc[train_indices]["text"].tolist(), args.max_length, args.stride
    )
    dev_encodings, dev_mapping = tokenize_documents(
        tokenizer, frame.iloc[dev_indices]["text"].tolist(), args.max_length, args.stride
    )
    train_labels = labels[train_indices]
    dev_labels = labels[dev_indices]
    train_dataset = ChunkDataset(
        train_encodings, train_mapping, train_labels,
        balance_documents=args.balance_documents,
    )
    dev_dataset = ChunkDataset(dev_encodings, dev_mapping, dev_labels)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator
    )
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False)

    positives = train_labels.sum(axis=0)
    negatives = len(train_labels) - positives
    if args.loss == "asymmetric":
        criterion = AsymmetricLoss(args.gamma_negative, args.gamma_positive, args.asl_clip)
    else:
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.from_numpy(
                np.power(negatives / np.maximum(positives, 1), args.pos_weight_power)
            ).float().to(device),
            reduction="none",
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    best_score, best_state, best_thresholds, best_epoch = -1.0, None, None, 0
    best_dev_probability = None
    label_weight_tensor = torch.from_numpy(label_loss_weights).to(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch.pop("document_index")
            sample_weight = batch.pop("sample_weight").to(device)
            targets = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            logits = model(**inputs).logits
            if focus_index is None:
                raw_loss = criterion(logits, targets)
                per_sample_loss = (
                    raw_loss if raw_loss.ndim == 1
                    else (raw_loss * label_weight_tensor).sum(dim=1) / label_weight_tensor.sum()
                )
                loss = (per_sample_loss * sample_weight).mean()
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits[:, focus_index], targets[:, focus_index]
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            if step % 50 == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} loss={running_loss / step:.4f}")
        dev_score, thresholds, dev_probability = evaluate_internal(
            model, dev_loader, dev_labels, device, args.pooling
        )
        print(f">>> epoch={epoch} internal-dev Macro F1={dev_score:.4f}")
        selection_score = dev_score
        if focus_index is not None:
            selection_score = f1_score(
                dev_labels[:, focus_index],
                dev_probability[:, focus_index] >= thresholds[focus_index],
                zero_division=0,
            )
            print(f">>> epoch={epoch} focus {args.focus_class} F1={selection_score:.4f}")
        if selection_score > best_score:
            best_score = selection_score
            best_state = copy.deepcopy(model.state_dict())
            best_thresholds = thresholds
            best_epoch = epoch
            best_dev_probability = dev_probability.copy()

    if args.refit_full and focus_index is None:
        print(f">>> refitting on all {len(frame)} Training rows for {best_epoch} epoch(s)")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=len(TARGET_SYMPTOMS),
            problem_type="multi_label_classification",
        ).to(device)
        if args.freeze_layers:
            for parameter in model.base_model.embeddings.parameters():
                parameter.requires_grad = False
            for layer in model.base_model.encoder.layer[:args.freeze_layers]:
                for parameter in layer.parameters():
                    parameter.requires_grad = False
        full_encodings, full_mapping = tokenize_documents(
            tokenizer, frame["text"].tolist(), args.max_length, args.stride
        )
        full_dataset = ChunkDataset(
            full_encodings, full_mapping, labels,
            balance_documents=args.balance_documents,
        )
        full_loader = DataLoader(
            full_dataset, batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
        full_positives = labels.sum(axis=0)
        full_negatives = len(labels) - full_positives
        if args.loss == "asymmetric":
            full_criterion = AsymmetricLoss(
                args.gamma_negative, args.gamma_positive, args.asl_clip
            )
        else:
            full_criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.from_numpy(np.power(
                    full_negatives / np.maximum(full_positives, 1), args.pos_weight_power
                )).float().to(device),
                reduction="none",
            )
        full_optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        full_steps = len(full_loader) * best_epoch
        full_scheduler = get_linear_schedule_with_warmup(
            full_optimizer,
            num_warmup_steps=int(full_steps * args.warmup_ratio),
            num_training_steps=full_steps,
        )
        for epoch in range(1, best_epoch + 1):
            model.train()
            for step, batch in enumerate(full_loader, start=1):
                batch.pop("document_index")
                sample_weight = batch.pop("sample_weight").to(device)
                targets = batch.pop("labels").to(device)
                inputs = {key: value.to(device) for key, value in batch.items()}
                full_optimizer.zero_grad()
                raw_loss = full_criterion(model(**inputs).logits, targets)
                per_sample_loss = (
                    raw_loss if raw_loss.ndim == 1
                    else (raw_loss * label_weight_tensor).sum(dim=1) / label_weight_tensor.sum()
                )
                loss = (per_sample_loss * sample_weight).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                full_optimizer.step()
                full_scheduler.step()
                if step % 50 == 0:
                    print(f"refit epoch={epoch} step={step}/{len(full_loader)} loss={loss.item():.4f}")
    else:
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
        "freeze_layers": args.freeze_layers,
        "warmup_ratio": args.warmup_ratio,
        "loss": args.loss,
        "gamma_negative": args.gamma_negative,
        "gamma_positive": args.gamma_positive,
        "asl_clip": args.asl_clip,
        "pos_weight_power": args.pos_weight_power,
        "label_loss_weights": dict(zip(TARGET_SYMPTOMS, label_loss_weights.tolist())),
        "seed": args.seed,
        "balance_documents": args.balance_documents,
        "refit_full": args.refit_full and focus_index is None,
        "refit_rows": len(frame) if args.refit_full and focus_index is None else len(train_indices),
        "thresholds": best_thresholds.tolist(),
        "best_epoch": best_epoch,
        "internal_dev_macro_f1": dev_score if focus_index is not None else best_score,
        "selection_score": best_score,
        "focus_class": args.focus_class,
        "focus_negative_ratio": args.focus_negative_ratio,
    }
    best_dev_prediction = best_dev_probability >= best_thresholds
    best_per_class = f1_score(
        dev_labels, best_dev_prediction, average=None, zero_division=0
    )
    metadata["internal_dev_per_class_f1"] = {
        symptom: float(score) for symptom, score in zip(TARGET_SYMPTOMS, best_per_class)
    }
    np.savez_compressed(
        output_dir / "dev_scores.npz",
        probabilities=best_dev_probability,
        labels=dev_labels,
        dev_indices=dev_indices,
    )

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
