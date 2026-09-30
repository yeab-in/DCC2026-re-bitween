"""Train resumable binary specialists for the weakest Mission 3 labels."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from config import TARGET_SYMPTOMS


DEFAULT_RATIOS = {"오심": 2.0, "두통": 2.5, "전신쇠약": 2.5}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--output_dir", default="artifacts/specialists")
    parser.add_argument("--model_name", default="beomi/KcELECTRA-base-v2022")
    parser.add_argument("--labels", nargs="+", default=list(DEFAULT_RATIOS), choices=TARGET_SYMPTOMS)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).with_name("train_transformer.py")
    manifest = {}
    for label in args.labels:
        run_dir = root / label
        metadata_path = run_dir / "metadata.json"
        if not (args.resume and metadata_path.exists()):
            command = [
                sys.executable, str(train_script),
                "--train_csv", args.train_csv,
                "--output_dir", str(run_dir),
                "--model_name", args.model_name,
                "--focus_class", label,
                "--focus_negative_ratio", str(DEFAULT_RATIOS.get(label, 2.5)),
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--device", args.device,
                "--seed", str(args.seed),
                "--no-refit_full",
            ]
            print(f"[train specialist] {label}", flush=True)
            subprocess.run(command, check=True)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        manifest[label] = {
            "path": str(run_dir),
            "focus_f1": metadata["selection_score"],
            "negative_ratio": metadata["focus_negative_ratio"],
        }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
