"""Sequential training queue; bounded retries resume optimizer, scheduler and RNG."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from train_evidence import atomic_json

EXPERIMENTS = [
    {"name": "kc512_attention", "model": "beomi/KcELECTRA-base-v2022", "head": "attention", "epochs": 3},
    {"name": "kc512_cls_control", "model": "beomi/KcELECTRA-base-v2022", "head": "cls", "epochs": 2},
    {"name": "klue512_attention", "model": "klue/roberta-base", "head": "attention", "epochs": 3},
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(args.output_dir); root.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    for experiment in EXPERIMENTS:
        target = root / experiment["name"]
        target.mkdir(exist_ok=True)
        status_path = target / "status.json"
        if status_path.exists() and json.loads(status_path.read_text()).get("state") == "complete":
            print("SKIP_COMPLETED", experiment["name"], flush=True)
            continue
        command = [sys.executable, "-u", str(here / "train_evidence.py"), "--train_csv", args.train_csv,
                   "--output_dir", str(target), "--model_name", experiment["model"], "--head", experiment["head"],
                   "--epochs", str(experiment["epochs"]), "--device", args.device]
        for attempt in range(3):
            atomic_json(root / "queue_status.json", {"state": "running", "experiment": experiment["name"],
                        "attempt": attempt+1, "timestamp": time.time()})
            with (target / "train.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
                code = process.wait()
            if code == 0:
                break
            print(f"RETRY experiment={experiment['name']} exit={code} attempt={attempt+1}", flush=True)
            time.sleep(10)
        else:
            atomic_json(root / "queue_status.json", {"state": "failed", "experiment": experiment["name"], "exit_code": code})
            raise RuntimeError(f"Repeated training failure: {experiment['name']}; preserved all checkpoints")
    atomic_json(root / "queue_status.json", {"state": "complete", "timestamp": time.time()})
    print("ALL_EXPERIMENTS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
