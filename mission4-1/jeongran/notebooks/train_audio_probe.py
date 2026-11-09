"""음성 정보 확인 실험(2단계): 음성만으로 4-1 증상 예측 (텍스트 미사용).

입력: tools/extract_audio_feats.py가 만든 발화조각별 음성 임베딩 (조각 단위 독립 인코딩)
      --feat_kind wavlm : 사전학습 WavLM-large 4개 층 평균 [n, 4, 1024]
      --feat_kind bilstm: Mission 2 biLSTM_swa의 ASP 출력+embedding [n, 1536] (층 1개로 취급)
      + speaker, 조각 길이(end_ms - start_ms). 모두 RULES.md 허용 입력이다.
모델: 층 가중합(softmax) -> LayerNorm -> Linear(1024,256) + speaker 임베딩 + 길이 특징
      -> 단방향 GRU (step t 출력은 0..t 조각에만 의존) -> Linear(256, 9)
손실: train_text.compute_loss (기본 bce_jaccard). 통화 안 step 평균 -> 통화 평균 (score.py 4-1 가중과 동일).
검증·출력: train_text와 같은 지표와 파일 (val_score = score.py moment_score, 임계값 0.5).
분할: 학습 train.jsonl, early stopping dev.jsonl (둘 다 train_full 특징 파일에서 골라 쓴다),
      테스트 validation.jsonl (학습 후 best.pt로 한 번만 평가, test_* 파일).

사용 예
    python notebooks/train_audio_probe.py --out_dir ckpt/audio_probe_wavlm
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
from score import SYMPTOM_CLASSES  # noqa: E402
from train_text import (append_metrics_csv, compute_loss, multilabel_report, val_metrics,  # noqa: E402
                        write_confusion, write_val_pred)

CLS_IDX = {c: i for i, c in enumerate(SYMPTOM_CLASSES)}


def load_split(jsonl: Path, feat_dir: Path, name: str, kind: str):
    """통화별 조각 범위, 정답 multi-hot, speaker, log 길이(초)와 임베딩(RAM 적재).

    name: 특징 파일 이름 (train_full 또는 validation). jsonl의 통화가 특징 파일의 일부(train, dev)이면
    label_file로 해당 통화의 조각만 골라 jsonl 순서로 다시 쌓는다.
    """
    idx = json.load(open(feat_dir / f"{name}_index.json", encoding="utf-8"))
    feats = np.load(feat_dir / f"{name}_{'bilstm_' if kind == 'bilstm' else ''}feats.npy", mmap_mode="r")
    if feats.ndim == 2:
        feats = feats[:, None, :]
    jsonl_names = [json.loads(l)["label_file"] for l in open(jsonl, encoding="utf-8")]
    if jsonl_names != idx["label_files"]:
        pos = {n: i for i, n in enumerate(idx["label_files"])}
        missing = [n for n in jsonl_names if n not in pos]
        assert not missing, f"{name}: 특징 파일에 없는 통화 {len(missing)}개 (예: {missing[0]})"
        o = idx["offsets"]
        rows = np.concatenate([np.arange(o[pos[n]], o[pos[n] + 1]) for n in jsonl_names])
        lens = [o[pos[n] + 1] - o[pos[n]] for n in jsonl_names]
        feats = feats[rows]
        idx = {"label_files": jsonl_names, "offsets": np.cumsum([0] + lens).tolist()}
    labels, spk, dur, names = [], [], [], []
    for line in open(jsonl, encoding="utf-8"):
        r = json.loads(line)
        y = np.zeros(len(SYMPTOM_CLASSES), dtype=np.float32)
        for c in r["labels"]:
            y[CLS_IDX[c]] = 1.0
        labels.append(y)
        names.append(r["label_file"])
        for u in r["utterances"]:
            spk.append(int(u["speaker"]))
            dur.append(np.log1p(max(0, u["end_ms"] - u["start_ms"]) / 1000.0))
    assert names == idx["label_files"], f"{name}: jsonl과 특징 파일의 통화 순서 불일치"
    off = np.asarray(idx["offsets"], dtype=np.int64)
    return {
        "feats": torch.from_numpy(np.ascontiguousarray(feats)),  # [n_utt, n_layer, 1024] float16
        "spk": torch.tensor(spk, dtype=torch.long),
        "dur": torch.tensor(dur, dtype=torch.float32),
        "call_ranges": np.stack([off[:-1], off[1:]], 1),
        "labels": np.stack(labels),
        "names": names,
    }


class AudioProbe(nn.Module):
    def __init__(self, n_layers, dim=1024, hidden=256, dropout=0.2):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, hidden)
        self.spk = nn.Embedding(2, hidden)
        self.dur = nn.Linear(1, hidden)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(SYMPTOM_CLASSES))

    def forward(self, x, spk, dur, lengths):
        """x [B, T, L, D], spk [B, T], dur [B, T], lengths [B] -> logits [B, T, 9]."""
        w = torch.softmax(self.layer_w, 0)
        h = self.norm((x * w[None, None, :, None]).sum(2))
        h = self.drop(torch.relu(self.proj(h) + self.spk(spk) + self.dur(dur.unsqueeze(-1))))
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.gru(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=x.shape[1])
        return self.head(self.drop(o))


def make_batch(d, calls, device):
    rng = d["call_ranges"][calls]
    lens = torch.tensor(rng[:, 1] - rng[:, 0])
    T = int(lens.max())
    n_layer, D = d["feats"].shape[1:]
    x = torch.zeros(len(calls), T, n_layer, D, dtype=torch.float16)
    spk = torch.zeros(len(calls), T, dtype=torch.long)
    dur = torch.zeros(len(calls), T)
    for i, (s, e) in enumerate(rng):
        x[i, :e - s] = d["feats"][s:e]
        spk[i, :e - s] = d["spk"][s:e]
        dur[i, :e - s] = d["dur"][s:e]
    y = torch.from_numpy(d["labels"][calls])
    return x.to(device).float(), spk.to(device), dur.to(device), lens.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, d, device, bs=64):
    model.eval()
    out = []
    for k in range(0, len(d["names"]), bs):
        calls = np.arange(k, min(k + bs, len(d["names"])))
        x, spk, dur, lens, _ = make_batch(d, calls, device)
        p = torch.sigmoid(model(x, spk, dur, lens)).cpu().numpy()
        out += [p[i, :int(lens[i])] for i in range(len(calls))]
    item_call = np.concatenate([np.full(len(o), c) for c, o in enumerate(out)])
    item_t = np.concatenate([np.arange(1, len(o) + 1) for o in out])
    probs = np.concatenate(out).astype(np.float32)
    metrics, reports = val_metrics(probs, d, item_call, item_t)
    return metrics, reports, probs, item_call, item_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "prepared/text/train.jsonl")
    ap.add_argument("--val", type=Path, default=ROOT / "prepared/text/dev.jsonl", help="early stopping용 dev")
    ap.add_argument("--test", type=str, default=str(ROOT / "prepared/text/validation.jsonl"),
                    help="학습 후 best.pt로 한 번 평가할 테스트셋. 빈 문자열이면 건너뛴다")
    ap.add_argument("--feat_dir", type=Path, default=ROOT / "prepared/audio_feats")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "ckpt/audio_probe_wavlm")
    ap.add_argument("--feat_kind", choices=["wavlm", "bilstm"], default="wavlm")
    ap.add_argument("--loss", choices=["bce", "focal", "bce_jaccard"], default="bce_jaccard")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--jaccard_weight", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_calls", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(args.out_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    log("args " + json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False))
    device = torch.device(args.device)
    tr = load_split(args.train, args.feat_dir, "train_full", args.feat_kind)
    va = load_split(args.val, args.feat_dir, "train_full", args.feat_kind)  # dev는 Training 특징 파일의 일부다
    log(f"train {len(tr['names'])} calls / {len(tr['spk'])} utts | val {len(va['names'])} calls / {len(va['spk'])} utts")

    model = AudioProbe(tr["feats"].shape[1], tr["feats"].shape[2], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_epoch, bad = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(len(tr["names"]))
        losses, bces, tr_pred, tr_gold = [], [], [], []
        for k in range(0, len(perm), args.batch_calls):
            calls = perm[k:k + args.batch_calls]
            x, spk, dur, lens, y = make_batch(tr, calls, device)
            logits = model(x, spk, dur, lens)
            B, T, C = logits.shape
            mask = torch.arange(T, device=device)[None] < lens[:, None]
            yy = y[:, None, :].expand(B, T, C)
            row = compute_loss(logits.reshape(-1, C), yy.reshape(-1, C), args.loss,
                               args.focal_gamma, args.jaccard_weight).view(B, T)
            loss = ((row * mask).sum(1) / lens).mean()  # 통화 안 step 평균 -> 통화 평균
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                bce = nn.functional.binary_cross_entropy_with_logits(logits, yy, reduction="none").mean(2)
                bces.append(float(((bce * mask).sum(1) / lens).mean()))
                tr_pred.append((torch.sigmoid(logits[mask]) >= 0.5).cpu().numpy())
                tr_gold.append((yy[mask] > 0.5).cpu().numpy())
            losses.append(float(loss))
        rep_tr = multilabel_report(np.concatenate(tr_pred), np.concatenate(tr_gold))
        train_sec = int(time.time() - t0)
        t1 = time.time()
        metrics, reports, probs, item_call, item_t = evaluate(model, va, device)
        reports = {"train": rep_tr["per_class"], **reports}
        score = metrics["val_score"]
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_bce": float(np.mean(bces)),
               "train_acc": rep_tr["acc"], "train_macro_f1": rep_tr["macro_f1"],
               "train_score": rep_tr["moment_score"], **metrics,
               "train_sec": train_sec, "val_sec": int(time.time() - t1)}
        improved = score > best
        if improved:
            best, best_epoch, bad = score, epoch, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch},
                       args.out_dir / "best.pt")
            write_val_pred(args.out_dir, va["names"], probs, item_call, item_t)
        else:
            bad += 1
        rec.update({"best": improved, "best_epoch": best_epoch,
                    "layer_w": [round(float(v), 4) for v in torch.softmax(model.layer_w, 0)]})
        append_metrics_csv(args.out_dir / "metrics.csv", {k: v for k, v in rec.items() if k != "layer_w"})
        with open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "per_class": reports}, ensure_ascii=False) + "\n")
        write_confusion(args.out_dir / "confusion" / f"epoch_{epoch:02d}.csv", reports)
        log(f"epoch {epoch} | train_loss({args.loss}) {rec['train_loss']:.4f} bce {rec['train_bce']:.4f} "
            f"acc {rep_tr['acc']:.4f} macroF1 {rep_tr['macro_f1']:.4f} score {rep_tr['moment_score']:.4f} "
            f"| val_loss {metrics['val_loss']:.4f} acc {metrics['val_acc']:.4f} macroF1 {metrics['val_macro_f1']:.4f} "
            f"score {score:.4f} | last-step macroF1 {metrics['val_last_macro_f1']:.4f} score {metrics['val_last_score']:.4f} "
            f"| empty {metrics['val_empty_rate']:.3f} | layer_w {rec['layer_w']} | train {train_sec}s val {rec['val_sec']}s")
        if improved:
            log(f"  best 갱신 (epoch {epoch}, val_score {score:.4f}) -> best.pt, mission4-1_val.csv, val_probs_best.csv 저장")
        if bad >= args.patience:
            log(f"early stopping: {args.patience} epoch 연속 개선 없음 (best epoch {best_epoch}, val_score {best:.4f})")
            break

    if args.test:
        # 테스트: best.pt를 다시 불러 한 번만 평가한다. 결과는 모델 선택에 쓰지 않는다.
        del tr, va
        model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"])
        te = load_split(Path(args.test), args.feat_dir, "validation", args.feat_kind)
        tm, test_reports, probs, item_call, item_t = evaluate(model, te, device)
        tm = {k.replace("val_", "test_", 1): v for k, v in tm.items()}
        with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"best_epoch": best_epoch, "dev_score": best, **tm, "per_class": test_reports}, f, ensure_ascii=False, indent=2)
        write_confusion(args.out_dir / "confusion" / "test.csv", test_reports)
        write_val_pred(args.out_dir, te["names"], probs, item_call, item_t, tag="test")
        log(f"test (best epoch {best_epoch}) | 통화 {len(te['names'])} | loss {tm['test_loss']:.4f} acc {tm['test_acc']:.4f} "
            f"macroF1 {tm['test_macro_f1']:.4f} score {tm['test_score']:.4f} | last-step macroF1 {tm['test_last_macro_f1']:.4f} "
            f"score {tm['test_last_score']:.4f} | empty {tm['test_empty_rate']:.3f}")
    log(f"종료 | best epoch {best_epoch} | best val_score {best:.4f}")


if __name__ == "__main__":
    main()
