"""Official one-command inference entrypoint for Mission 3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
PREPROCESS_DIR = HERE.parent / "preprocess"
sys.path.insert(0, str(PREPROCESS_DIR))

from preprocess import process_directory  # noqa: E402
from data_utils import make_prediction_frame  # noqa: E402
from embedding import encode_documents  # noqa: E402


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
    features = encode_documents(
        texts, ids, metadata["embedding_model"], args.batch_size,
        metadata["chunk_chars"], metadata["overlap_chars"], metadata["pooling"],
        cache_dir=None, device=args.device,
    )
    model_type = metadata.get("model_type", "random_forest")
    checkpoint_file = metadata.get("checkpoint_file", "random_forest.ckpt")
    if model_type == "mlp":
        import numpy as np
        import torch
        from train_mlp import SymptomMLP

        model = SymptomMLP(
            metadata["input_size"], metadata["hidden_size"], metadata["dropout"]
        )
        model.load_state_dict(torch.load(checkpoint_dir / checkpoint_file, map_location="cpu"))
        model.eval()
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(features), args.batch_size):
                batch = torch.from_numpy(features[start:start + args.batch_size]).float()
                probabilities.append(torch.sigmoid(model(batch)).numpy())
        probability = np.concatenate(probabilities)
        prediction = (probability >= np.asarray(metadata["thresholds"])).astype(np.uint8)
    else:
        model = joblib.load(checkpoint_dir / checkpoint_file)
        prediction = model.predict(features)
    result = make_prediction_frame(ids, prediction)

    # Official PDF names the columns "label file name" and "symptom".
    result = result.rename(columns={"label_file": "label file name", "symptom_str": "symptom"})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"saved {len(result)} predictions to {output}")


if __name__ == "__main__":
    main()
