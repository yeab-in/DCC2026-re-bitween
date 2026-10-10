"""Runtime for the calibrated rank ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_transformer import ChunkDataset, aggregate_probabilities, tokenize_documents


def _percentiles(reference, values):
    result = np.empty_like(values, dtype=np.float32)
    for class_index in range(values.shape[1]):
        ordered = np.sort(reference[:, class_index])
        result[:, class_index] = np.searchsorted(
            ordered, values[:, class_index], side="right"
        ) / len(ordered)
    return result


def predict_ensemble(checkpoint_dir, texts, batch_size, device):
    checkpoint_dir = Path(checkpoint_dir)
    metadata = json.loads((checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
    calibration = np.load(checkpoint_dir / "calibration_scores.npz")
    ranked_scores = []
    for source_index, source in enumerate(metadata["sources"]):
        source_path = (checkpoint_dir / source["path"]).resolve()
        if source["type"] == "evidence_transformer":
            from evidence_inference import evidence_probabilities
            raw = evidence_probabilities(source_path, texts, min(batch_size, 4), device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        elif source["type"] == "transformer":
            source_metadata = json.loads((source_path / "metadata.json").read_text(encoding="utf-8"))
            tokenizer = AutoTokenizer.from_pretrained(source_path)
            model = AutoModelForSequenceClassification.from_pretrained(source_path).to(device)
            encodings, mapping = tokenize_documents(
                tokenizer, texts, source_metadata["max_length"], source_metadata["stride"]
            )
            loader = DataLoader(ChunkDataset(encodings, mapping), batch_size=batch_size, shuffle=False)
            raw = aggregate_probabilities(
                model, loader, len(texts), device, source_metadata["pooling"]
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            bundle = joblib.load(source_path)
            features = bundle["vectorizer"].transform(texts)
            raw = np.column_stack([
                classifier.decision_function(features.multiply(ratio))
                for classifier, ratio in zip(bundle["classifiers"], bundle["ratios"])
            ])
        ranked_scores.append(_percentiles(calibration[f"source_{source_index}"], raw))

    prediction = np.zeros((len(texts), len(metadata["classes"])), dtype=np.uint8)
    for class_index, config in enumerate(metadata["configs"]):
        score = (
            config["weight"] * ranked_scores[config["left"]][:, class_index]
            + (1 - config["weight"]) * ranked_scores[config["right"]][:, class_index]
        )
        prediction[:, class_index] = score >= config["threshold"]
    return prediction
