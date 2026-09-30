"""Rule-safe, resumable overnight training and ensemble build for Mission 3."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


EXPERIMENTS = [
    {"name": "kc_bce_s42", "model_name": "beomi/KcELECTRA-base-v2022", "seed": 42,
     "pooling": "max", "loss": "weighted_bce", "pos_weight_power": 0.55, "learning_rate": 2e-5},
    {"name": "kc_bce_s77", "model_name": "beomi/KcELECTRA-base-v2022", "seed": 77,
     "pooling": "mean", "loss": "weighted_bce", "pos_weight_power": 0.70, "learning_rate": 2e-5},
    {"name": "kc_asl_s123", "model_name": "beomi/KcELECTRA-base-v2022", "seed": 123,
     "pooling": "max", "loss": "asymmetric", "pos_weight_power": 1.0, "learning_rate": 1.5e-5,
     "gamma_negative": 2.0, "gamma_positive": 0.0, "asl_clip": 0.05},
    {"name": "koelectra_bce_s42", "model_name": "monologg/koelectra-base-v3-discriminator", "seed": 42,
     "pooling": "max", "loss": "weighted_bce", "pos_weight_power": 0.60, "learning_rate": 2e-5},
    {"name": "klue_roberta_bce_s42", "model_name": "klue/roberta-base", "seed": 42,
     "pooling": "max", "loss": "weighted_bce", "pos_weight_power": 0.60, "learning_rate": 1.5e-5},
    {"name": "kc_weak_weight_s2026", "model_name": "beomi/KcELECTRA-base-v2022", "seed": 2026,
     "pooling": "max", "loss": "weighted_bce", "pos_weight_power": 0.65, "learning_rate": 1.5e-5,
     "label_loss_weights": ["오심=1.8", "두통=1.35", "전신쇠약=1.35"]},
]


def run(command: list[str], log_path: Path) -> None:
    print("+", " ".join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    completed: list[str] = []
    for experiment in EXPERIMENTS:
        name = str(experiment["name"])
        target = root / name
        if (target / "metadata.json").exists() and (target / "dev_scores.npz").exists():
            print(f">>> skip completed: {name}", flush=True)
            completed.append(name)
            continue
        command = [
            sys.executable, "-u", str(script_dir / "train_transformer.py"),
            "--train_csv", args.train_csv, "--output_dir", str(target),
            "--model_name", str(experiment["model_name"]),
            "--max_length", "256", "--stride", "64", "--batch_size", str(args.batch_size),
            "--epochs", str(args.epochs), "--learning_rate", str(experiment["learning_rate"]),
            "--pooling", str(experiment["pooling"]), "--loss", str(experiment["loss"]),
            "--pos_weight_power", str(experiment["pos_weight_power"]),
            "--seed", str(experiment["seed"]), "--device", args.device, "--no-refit_full",
        ]
        if experiment["loss"] == "asymmetric":
            command += ["--gamma_negative", str(experiment["gamma_negative"]),
                        "--gamma_positive", str(experiment["gamma_positive"]),
                        "--asl_clip", str(experiment["asl_clip"])]
        if experiment.get("label_loss_weights"):
            command += ["--label_loss_weights", *experiment["label_loss_weights"]]
        run(command, root / "logs" / f"{name}.log")
        completed.append(name)

    ensemble_dir = root / "ensemble_locked"
    run([sys.executable, "-u", str(script_dir / "build_ensemble.py"),
         "--train_csv", args.train_csv, "--artifacts_dir", str(root),
         "--output_dir", str(ensemble_dir), "--transformer_dirs", *completed],
        root / "logs" / "ensemble.log")

    # Only after Training-dev selection is locked do we touch official Validation.
    run([sys.executable, "-u", str(script_dir / "evaluate_ensemble.py"),
         "--csv", args.val_csv, "--checkpoint_dir", str(ensemble_dir),
         "--output", str(ensemble_dir / "val_predictions.csv"),
         "--batch_size", str(args.batch_size), "--device", args.device],
        root / "logs" / "official_validation.log")
    metadata = json.loads((ensemble_dir / "metadata.json").read_text(encoding="utf-8"))
    print(">>> OVERNIGHT COMPLETE", flush=True)
    print(json.dumps({"internal_dev_macro_f1": metadata.get("internal_dev_macro_f1"),
                      "official_val_macro_f1": metadata.get("official_val_macro_f1"),
                      "models": completed}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
