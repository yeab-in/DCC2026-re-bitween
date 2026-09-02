"""Sentence-transformer encoding with overlap and document-level pooling."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np


def split_text(text: str, chunk_chars: int = 700, overlap_chars: int = 100) -> list[str]:
    """Split a dialogue into overlapping character chunks without using labels."""
    if chunk_chars <= 0 or overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("Require chunk_chars > overlap_chars >= 0")
    text = " ".join(str(text).split())
    if len(text) <= chunk_chars:
        return [text]
    step = chunk_chars - overlap_chars
    return [text[start:start + chunk_chars] for start in range(0, len(text), step)]


def _cache_key(
    ids: Sequence[str], model_name: str, chunk_chars: int, overlap_chars: int, pooling: str
) -> str:
    payload = "\n".join(ids) + f"\n{model_name}\n{chunk_chars}\n{overlap_chars}\n{pooling}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def encode_documents(
    texts: Sequence[str],
    ids: Sequence[str],
    model_name: str,
    batch_size: int = 64,
    chunk_chars: int = 700,
    overlap_chars: int = 100,
    pooling: str = "mean_max",
    cache_dir: str | Path | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Encode chunks, then pool them into one vector per call."""
    if len(texts) != len(ids):
        raise ValueError("texts and ids must have the same length")
    if pooling not in {"mean", "mean_max"}:
        raise ValueError("pooling must be 'mean' or 'mean_max'")

    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"embeddings_{_cache_key(ids, model_name, chunk_chars, overlap_chars, pooling)}.npy"
        if cache_path.exists():
            return np.load(cache_path)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    all_chunks: list[str] = []
    bounds: list[tuple[int, int]] = []
    for text in texts:
        chunks = split_text(text, chunk_chars, overlap_chars)
        start = len(all_chunks)
        all_chunks.extend(chunks)
        bounds.append((start, len(all_chunks)))

    chunk_vectors = model.encode(
        all_chunks,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    documents = []
    for start, end in bounds:
        vectors = chunk_vectors[start:end]
        mean = vectors.mean(axis=0)
        documents.append(mean if pooling == "mean" else np.concatenate([mean, vectors.max(axis=0)]))
    result = np.asarray(documents, dtype=np.float32)
    if cache_path is not None:
        np.save(cache_path, result)
    return result
