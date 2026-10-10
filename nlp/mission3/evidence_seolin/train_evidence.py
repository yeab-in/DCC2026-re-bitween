"""Resumable experiments. Only train.csv is accepted; official val is never read."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.metrics import f1_score, precision_recall_curve, average_precision_score
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from config import TARGET_SYMPTOMS
from data_utils import read_dataset, encode_labels
from evidence_model import EvidenceModel, TextDocuments


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def threshold_for(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))]) if len(thresholds) else 0.5


def evaluate_thresholds(y, p):
    # Cross-fit thresholds to avoid reporting their optimistic in-sample tuning score.
    split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=1701)
    first, second = next(split.split(p, y))
    prediction = np.zeros_like(y)
    for fit, held in ((first, second), (second, first)):
        thresholds = np.array([threshold_for(y[fit, c], p[fit, c]) for c in range(y.shape[1])])
        prediction[held] = p[held] >= thresholds
    thresholds = np.array([threshold_for(y[:, c], p[:, c]) for c in range(y.shape[1])])
    return thresholds, float(f1_score(y, prediction, average="macro", zero_division=0)), f1_score(y, prediction, average=None, zero_division=0)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probabilities = []
    for inputs, mapping, target in loader:
        inputs = {key: value.to(device) for key, value in inputs.items()}
        mapping = mapping.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs, mapping, len(target))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits; refusing misleading F1=0 result")
        probabilities.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(probabilities)


def random_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_random(value, device):
    random.setstate(value["python"]); np.random.set_state(value["numpy"]); torch.set_rng_state(value["torch"])
    if device.type == "cuda" and value.get("cuda"):
        torch.cuda.set_rng_state_all(value["cuda"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="beomi/KcELECTRA-base-v2022")
    parser.add_argument("--head", choices=["attention", "cls"], default="attention")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation", type=int, default=4)
    parser.add_argument("--encoder_lr", type=float, default=1.5e-5)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--freeze_layers", type=int, default=6)
    parser.add_argument("--pos_weight_power", type=float, default=0.5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--max_updates", type=int, default=0, help="Smoke test only")
    parser.add_argument("--limit_rows", type=int, default=0, help="Smoke test only")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    configuration = vars(args).copy()
    configuration.pop("output_dir"); configuration.pop("device")
    configuration.pop("max_updates"); configuration.pop("save_every")
    configuration["data_sha256"] = hashlib.sha256(Path(args.train_csv).read_bytes()).hexdigest()
    configuration.pop("train_csv")
    fingerprint = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    atomic_json(output / "config.json", configuration)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    frame = read_dataset(args.train_csv)
    if args.limit_rows:
        frame = frame.iloc[:args.limit_rows].copy()
    labels = encode_labels(frame.symptom_str).astype(np.float32)
    train_index, dev_index = next(MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=args.split_seed).split(frame, labels))
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.save_pretrained(output / "tokenizer")
    resume = output / "resume.pt"
    saved_config = output / "encoder_config.json"
    resuming = resume.exists() and saved_config.exists()
    model = EvidenceModel(args.model_name, head=args.head, freeze_layers=args.freeze_layers,
                          pretrained=not resuming,
                          encoder_config=json.loads(saved_config.read_text()) if resuming else None).to(device)
    atomic_json(output / "encoder_config.json", model.encoder.config.to_dict())
    train_set = TextDocuments(tokenizer, frame.iloc[train_index].text.tolist(), labels[train_index], args.max_length, args.stride)
    dev_set = TextDocuments(tokenizer, frame.iloc[dev_index].text.tolist(), labels[dev_index], args.max_length, args.stride)
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, collate_fn=dev_set.collate, shuffle=False)
    encoder_parameters = [p for p in model.encoder.parameters() if p.requires_grad]
    head_parameters = [p for name, p in model.named_parameters() if not name.startswith("encoder.") and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": encoder_parameters, "lr": args.encoder_lr},
                                  {"params": head_parameters, "lr": args.head_lr}], weight_decay=0.01)
    steps_per_epoch = math.ceil(math.ceil(len(train_set) / args.batch_size) / args.gradient_accumulation)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(total_steps * 0.06)), total_steps)
    positives = labels[train_index].sum(0)
    pos_weight = torch.tensor(((len(train_index) - positives) / np.maximum(positives, 1)) ** args.pos_weight_power, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, start_batch, update, best_score, best_epoch = 0, 0, 0, -1.0, 0
    if resume.exists():
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint["fingerprint"] != fingerprint:
            raise ValueError("Checkpoint configuration/data mismatch; refusing unsafe resume")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        # Optimizer step counters remain on CPU unless explicitly capturable.
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(device)
        scheduler.load_state_dict(checkpoint["scheduler"])
        if device.type == "cuda":
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, start_batch, update = checkpoint["epoch"], checkpoint["batch"], checkpoint["update"]
        best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
        restore_random(checkpoint["rng"], device)
        del checkpoint
        print(f"RESUMED epoch={start_epoch+1} batch={start_batch} update={update}", flush=True)

    def status(**extra):
        atomic_json(output / "status.json", {"state": "training", "update": update, "best_score": best_score,
                    "model_name": args.model_name, "head": args.head, "timestamp": time.time(), **extra})

    def save_checkpoint(epoch, batch):
        payload = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                   "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                   "epoch": epoch, "batch": batch, "update": update, "best_score": best_score, "best_epoch": best_epoch,
                   "rng": random_state(), "fingerprint": fingerprint}
        temporary = output / "resume.pt.tmp"
        torch.save(payload, temporary)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, resume)
        atomic_json(output / "resume_manifest.json", {"sha256": digest, "bytes": resume.stat().st_size,
                    "update": update, "epoch": epoch, "batch": batch, "fingerprint": fingerprint})
        print(f"CHECKPOINT update={update} epoch={epoch+1} batch={batch}", flush=True)

    print(f"START train={len(train_set)} dev={len(dev_set)} train_chunks={sum(map(len,train_set.groups))} "
          f"head={args.head} device={device} total_updates={total_steps}", flush=True)
    status()
    nonfinite_updates = 0
    started = time.time()
    for epoch in range(start_epoch, args.epochs):
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_set)).tolist()
        loader = DataLoader(Subset(train_set, order), batch_size=args.batch_size, collate_fn=train_set.collate,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        model.train(); optimizer.zero_grad(set_to_none=True)
        running = 0.0; count = 0
        for batch_number, (inputs, mapping, target) in enumerate(loader):
            if epoch == start_epoch and batch_number < start_batch:
                continue
            inputs = {key: value.to(device) for key, value in inputs.items()}
            mapping, target = mapping.to(device), target.to(device)
            group_start = (batch_number // args.gradient_accumulation) * args.gradient_accumulation
            group_size = min(args.gradient_accumulation, len(loader) - group_start)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(inputs, mapping, len(target))
            loss = criterion(logits.float(), target.float())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; refusing to train/save corrupt model")
            scaler.scale(loss / group_size).backward()
            running += float(loss.detach()); count += 1
            if (batch_number + 1) % args.gradient_accumulation == 0 or batch_number + 1 == len(loader):
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(norm):
                    scaler.step(optimizer); scaler.update(); scheduler.step(); update += 1
                else:
                    nonfinite_updates += 1
                    scaler.update()
                    print(f"SKIP_NONFINITE_GRAD count={nonfinite_updates}", flush=True)
                    if nonfinite_updates >= 10:
                        raise FloatingPointError("Repeated non-finite gradients")
                optimizer.zero_grad(set_to_none=True)
                if update and (update == 2 or update % args.save_every == 0):
                    save_checkpoint(epoch, batch_number + 1)
                if update % 25 == 0:
                    status(epoch=epoch+1, batch=batch_number+1, batches=len(loader), loss=running/max(count,1),
                           updates_per_second=(update / max(time.time()-started,1)))
                    print(f"PROGRESS epoch={epoch+1} update={update}/{total_steps} loss={running/max(count,1):.4f}", flush=True)
                if args.max_updates and update >= args.max_updates:
                    save_checkpoint(epoch, batch_number + 1)
                    status(state="smoke_complete", epoch=epoch+1, batch=batch_number+1)
                    return
        probability = evaluate(model, dev_loader, device)
        thresholds, score, per_class = evaluate_thresholds(labels[dev_index], probability)
        fixed_score = float(f1_score(labels[dev_index], probability >= 0.5, average="macro", zero_division=0))
        ap = float(average_precision_score(labels[dev_index], probability, average="macro"))
        result = {"epoch": epoch+1, "crossfit_macro_f1": score, "fixed05_macro_f1": fixed_score,
                  "macro_ap": ap, "per_class_f1": dict(zip(TARGET_SYMPTOMS, per_class.tolist())),
                  "probability_min": float(probability.min()), "probability_max": float(probability.max())}
        print("EVALUATION " + json.dumps(result, ensure_ascii=False), flush=True)
        with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        if score > best_score:
            best_score, best_epoch = score, epoch+1
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, output / "best.pt.tmp")
            os.replace(output / "best.pt.tmp", output / "best.pt")
            np.savez_compressed(output / "dev_scores.npz", probabilities=probability, labels=labels[dev_index], dev_indices=dev_index)
            atomic_json(output / "metadata.json", {"model_type": "evidence_transformer", "model_name": args.model_name,
                        "classes": TARGET_SYMPTOMS, "head": args.head, "max_length": args.max_length, "stride": args.stride,
                        "thresholds": thresholds.tolist(), "best_epoch": best_epoch, "split_seed": args.split_seed,
                        "refit_full": False, "selection_metric": "crossfit_macro_f1", "internal_dev_macro_f1": score,
                        "configuration": configuration, "per_class_f1": result["per_class_f1"]})
        save_checkpoint(epoch + 1, 0)
        status(epoch=epoch+1, evaluation=result)
        start_batch = 0
    status(state="complete", epoch=args.epochs, best_epoch=best_epoch)
    print(f"COMPLETE best_crossfit_macro_f1={best_score:.4f} epoch={best_epoch}", flush=True)


if __name__ == "__main__":
    main()
