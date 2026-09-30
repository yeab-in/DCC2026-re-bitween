"""Run a resumable overnight sweep focused on weak Mission 3 symptoms."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from config import TARGET_SYMPTOMS


DEFAULT_WEAK_LABELS = ["오심", "두통", "전신쇠약"]


def experiment_grid() -> list[dict]:
    return [
        {"name": "bce-p08-w150", "loss": "weighted_bce", "power": 0.8, "weight": 1.5},
        {"name": "bce-p08-w200", "loss": "weighted_bce", "power": 0.8, "weight": 2.0},
        {"name": "bce-p10-w150", "loss": "weighted_bce", "power": 1.0, "weight": 1.5},
        {"name": "bce-p10-w200", "loss": "weighted_bce", "power": 1.0, "weight": 2.0},
        {"name": "bce-p12-w150", "loss": "weighted_bce", "power": 1.2, "weight": 1.5},
        {"name": "asl-g4-w150", "loss": "asymmetric", "power": 1.0, "weight": 1.5},
        {"name": "asl-g2-w200", "loss": "asymmetric", "power": 1.0, "weight": 2.0,
         "gamma_negative": 2.0},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--output_dir", default="artifacts/weak_symptom_sweep")
    parser.add_argument("--model_name", default="beomi/KcELECTRA-base-v2022")
    parser.add_argument("--weak_labels", nargs="+", default=DEFAULT_WEAK_LABELS,
                        choices=TARGET_SYMPTOMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 77])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).with_name("train_transformer.py")
    results = []

    for config in experiment_grid():
        for seed in args.seeds:
            run_name = f"{config['name']}-s{seed}"
            run_dir = output_dir / run_name
            metadata_path = run_dir / "metadata.json"
            if args.resume and metadata_path.exists():
                print(f"[skip] {run_name} already completed", flush=True)
            else:
                weights = [f"{label}={config['weight']}" for label in args.weak_labels]
                command = [
                    sys.executable, str(train_script),
                    "--train_csv", args.train_csv,
                    "--output_dir", str(run_dir),
                    "--model_name", args.model_name,
                    "--epochs", str(args.epochs),
                    "--batch_size", str(args.batch_size),
                    "--device", args.device,
                    "--seed", str(seed),
                    "--loss", config["loss"],
                    "--pos_weight_power", str(config["power"]),
                    "--gamma_negative", str(config.get("gamma_negative", 4.0)),
                    "--label_loss_weights", *weights,
                    "--no-refit_full",
                ]
                print(f"[run] {run_name}", flush=True)
                subprocess.run(command, check=True)

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            per_class = metadata["internal_dev_per_class_f1"]
            weak_mean = sum(per_class[label] for label in args.weak_labels) / len(args.weak_labels)
            results.append({
                "run": run_name,
                "macro_f1": metadata["internal_dev_macro_f1"],
                "weak_mean_f1": weak_mean,
                **{f"f1_{label}": per_class[label] for label in TARGET_SYMPTOMS},
            })
            results.sort(key=lambda row: (row["macro_f1"], row["weak_mean_f1"]), reverse=True)
            with (output_dir / "leaderboard.csv").open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)

    print("\nTop runs:")
    for row in results[:5]:
        print(f"{row['run']}: macro={row['macro_f1']:.4f}, weak={row['weak_mean_f1']:.4f}")


if __name__ == "__main__":
    main()
