"""Data loading, label conversion, and prediction-file validation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config import TARGET_SYMPTOMS


def read_dataset(path: str | Path, require_labels: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"label_file", "text"}
    if require_labels:
        required.add("symptom_str")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    if df["label_file"].isna().any() or not df["label_file"].is_unique:
        raise ValueError("label_file must be non-null and unique")
    if df["text"].isna().any() or (df["text"].str.strip() == "").any():
        raise ValueError("text must be non-empty")
    return df


def encode_labels(values: Iterable[object]) -> np.ndarray:
    rows = []
    allowed = set(TARGET_SYMPTOMS)
    for value in values:
        labels = set() if pd.isna(value) or value == "" else set(str(value).split("|"))
        unknown = labels - allowed
        if unknown:
            raise ValueError(f"Unknown symptom labels: {sorted(unknown)}")
        rows.append([int(label in labels) for label in TARGET_SYMPTOMS])
    return np.asarray(rows, dtype=np.uint8)


def decode_labels(binary: np.ndarray) -> list[str]:
    binary = np.asarray(binary)
    if binary.ndim != 2 or binary.shape[1] != len(TARGET_SYMPTOMS):
        raise ValueError(f"Expected shape (n, {len(TARGET_SYMPTOMS)}), got {binary.shape}")
    return [
        "|".join(label for label, present in zip(TARGET_SYMPTOMS, row) if present)
        for row in binary
    ]


def make_prediction_frame(label_files: Iterable[str], binary: np.ndarray) -> pd.DataFrame:
    result = pd.DataFrame({
        "label_file": list(label_files),
        "symptom_str": decode_labels(binary),
    })
    if not result["label_file"].is_unique:
        raise ValueError("Prediction label_file values are not unique")
    return result


def validate_prediction_frame(pred: pd.DataFrame, expected_ids: Iterable[str]) -> None:
    if list(pred.columns) != ["label_file", "symptom_str"]:
        raise ValueError("Prediction columns must be exactly: label_file, symptom_str")
    expected = set(expected_ids)
    actual = set(pred["label_file"])
    if len(pred) != len(expected) or not pred["label_file"].is_unique or actual != expected:
        raise ValueError(
            f"Prediction IDs mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}"
        )
    encode_labels(pred["symptom_str"])
