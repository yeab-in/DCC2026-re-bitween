"""Official one-command inference entrypoint for Mission 3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREPROCESS_DIR = HERE
sys.path.insert(0, str(PREPROCESS_DIR))

from preprocess import process_directory  # noqa: E402
from data_utils import make_prediction_frame  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", help="Accepted for the official interface; unused in Mission 3")
    parser.add_argument("--label_dir", required=True)
    parser.add_argument("--ckpt_path", required=True, help="Directory containing model and metadata")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device")
    args = parser.parse_args()

    checkpoint_dir = Path(args.ckpt_path)
    metadata = json.loads((checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
    records = process_directory(args.label_dir)
    ids = [record["label_file"] for record in records]
    texts = [record["text"] for record in records]
    if metadata.get("model_type") == "evidence_transformer":
        import torch
        from evidence_inference import predict_evidence

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        prediction = predict_evidence(checkpoint_dir, texts, min(args.batch_size, 4), device)
        result = make_prediction_frame(ids, prediction).rename(
            columns={"label_file": "label file name", "symptom_str": "symptom"})
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        print(f"saved {len(result)} predictions to {output}")
        return
    if metadata.get("model_type") == "rank_ensemble":
        import torch
        from ensemble import predict_ensemble

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        prediction = predict_ensemble(
            checkpoint_dir, texts, args.batch_size, device
        )
        result = make_prediction_frame(ids, prediction)
        result = result.rename(columns={"label_file": "label file name", "symptom_str": "symptom"})
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        print(f"saved {len(result)} predictions to {output}")
        return
    if metadata.get("model_type") != "transformer":
        raise ValueError(f"Unsupported model_type: {metadata.get('model_type')}")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from train_transformer import ChunkDataset, aggregate_probabilities, tokenize_documents

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    encodings, mapping = tokenize_documents(
        tokenizer, texts, metadata["max_length"], metadata["stride"]
    )
    loader = DataLoader(
        ChunkDataset(encodings, mapping), batch_size=args.batch_size, shuffle=False
    )
    probability = aggregate_probabilities(
        model, loader, len(texts), device, metadata["pooling"]
    )
    prediction = (probability >= np.asarray(metadata["thresholds"])).astype(np.uint8)
    result = make_prediction_frame(ids, prediction)

    # Official PDF names the columns "label file name" and "symptom".
    result = result.rename(columns={"label_file": "label file name", "symptom_str": "symptom"})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"saved {len(result)} predictions to {output}")


if __name__ == "__main__":
    main()
