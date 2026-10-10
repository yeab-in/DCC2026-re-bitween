"""Inference companion for the new checkpoint format; transcript fields only."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from evidence_model import EvidenceModel, TextDocuments
from train_evidence import evaluate


def evidence_probabilities(checkpoint_dir, texts, batch_size, device):
    root = Path(checkpoint_dir)
    metadata = json.loads((root / "metadata.json").read_text())
    config = json.loads((root / "encoder_config.json").read_text())
    if metadata.get('best_sha256') and hashlib.sha256((root / 'best.pt').read_bytes()).hexdigest() != metadata['best_sha256']:
        raise ValueError('Model checkpoint integrity check failed')
    model = EvidenceModel(metadata["model_name"], head=metadata["head"], freeze_layers=0,
                          pretrained=False, encoder_config=config).to(device)
    model.load_state_dict(torch.load(root / "best.pt", map_location="cpu", weights_only=True))
    proof_file = root / 'tokenizer_proof.json'
    if proof_file.exists():
        proof = json.loads(proof_file.read_text())
        for filename, digest in proof['files'].items():
            if Path(filename).name != filename:
                raise ValueError('Unsafe tokenizer filename')
            if hashlib.sha256((root / 'tokenizer' / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Tokenizer integrity check failed: {filename}')
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    dataset = TextDocuments(tokenizer, texts, np.zeros((len(texts), 9), dtype=np.float32),
                            metadata["max_length"], metadata["stride"])
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=dataset.collate)
    return evaluate(model, loader, device)


def predict_evidence(checkpoint_dir, texts, batch_size, device):
    root = Path(checkpoint_dir)
    metadata = json.loads((root / "metadata.json").read_text())
    probability = evidence_probabilities(root, texts, batch_size, device)
    return (probability >= np.asarray(metadata["thresholds"])).astype(np.uint8)
