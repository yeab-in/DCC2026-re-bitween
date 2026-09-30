"""Evaluate a locked rank ensemble on the official labelled Validation CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data_utils import encode_labels, make_prediction_frame, read_dataset
from ensemble import predict_ensemble
from metrics import print_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    frame = read_dataset(args.csv)
    prediction = predict_ensemble(
        args.checkpoint_dir, frame["text"].tolist(), args.batch_size, device
    )
    score = print_scores("official-val", encode_labels(frame["symptom_str"]), prediction)
    make_prediction_frame(frame["label_file"], prediction).to_csv(
        args.output, index=False, encoding="utf-8-sig"
    )
    metadata_path = Path(args.checkpoint_dir) / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["official_val_macro_f1"] = score
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
