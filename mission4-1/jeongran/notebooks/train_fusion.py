"""텍스트+음성 결합 헤드 실험: 음성이 텍스트에 없는 정보를 더하는지 확인한다.

입력 (encoder는 모두 고정, 미리 추출한 특징만 쓴다)
  텍스트: tools/extract_text_emb.py 산출 prefix embedding [n_utt, 768] (prefix t = 0..t 조각 누적 텍스트)
  음성  : --feat_dir의 발화조각별 음성 특징 [n_utt, 층, d] + speaker, 조각 길이
          (WavLM-large: tools/extract_audio_feats.py, Whisper-large-v3: tools/extract_whisper_feats.py)
모델
  logits_t = base(text_t) + delta_t
  base   : Linear(768, 9). 텍스트 모델 best.pt의 헤드로 초기화한다 (head_smote_none과 같은 출발점).
  delta  : MLP(concat(텍스트 분기, 음성 분기)). 마지막 층은 0으로 초기화해 학습 시작 시 base와 같다.
           텍스트 분기 = LayerNorm -> Linear(768, H) -> ReLU
           음성 분기   = train_audio_probe.AudioProbe와 같은 층 가중합 -> 투영 + speaker + 길이 -> 단방향 GRU
  --modalities text       : 음성 분기 없음 (대조군)
  --modalities text,audio : 음성 분기 포함 (실험군)
  두 조건은 구조·손실·seed·early stopping이 같고 음성 분기 유무만 다르다.
인과성: 텍스트 prefix t와 단방향 GRU 출력 t는 0..t 조각에만 의존한다.
손실: train_text.compute_loss (bce_jaccard). 통화 안 step 평균 -> 통화 평균 (score.py 4-1 가중과 같다).
검증: val_score = score.py moment_score, 임계값 0.5.
분할: 학습 train.jsonl, early stopping dev.jsonl (둘 다 train_full 특징 파일에서 골라 쓴다),
      테스트 validation.jsonl (학습 후 best.pt로 한 번만 평가, test_* 파일).
      텍스트 특징을 뽑는 모델도 train.jsonl로만 학습한 것이어야 dev·테스트가 깨끗하다.

--ema d: 헤드 가중치 EMA (train_text.py WeightEMA). 평가·best.pt 저장은 EMA 가중치로 한다.
--predict_train 1: 학습 없이 out_dir/best.pt로 학습 통화 모든 step 확률을 train_probs_best.csv로 쓴다 (증류 교사용).

사용 예
    python notebooks/train_fusion.py --modalities text --out_dir ckpt/fusion_text
    python notebooks/train_fusion.py --modalities text,audio --out_dir ckpt/fusion_text_audio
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
from train_audio_probe import load_split  # noqa: E402
from train_text import (WeightEMA, append_metrics_csv, compute_loss, multilabel_report, val_metrics,  # noqa: E402
                        write_confusion, write_val_pred)


def add_text(d, emb_dir, name):
    """name 텍스트 특징 파일에서 d의 통화(load_split 결과) prefix embedding을 d 순서로 붙인다."""
    ix = json.load(open(emb_dir / f"{name}_text_index.json", encoding="utf-8"))
    emb = np.load(emb_dir / f"{name}_text_emb.npy", mmap_mode="r")  # [n_utt, hidden] float16
    o = ix["offsets"]
    pos = {n: i for i, n in enumerate(ix["label_files"])}
    rows = np.concatenate([np.arange(o[pos[n]], o[pos[n] + 1]) for n in d["names"]])
    lens = np.array([o[pos[n] + 1] - o[pos[n]] for n in d["names"]])
    assert np.array_equal(lens, d["call_ranges"][:, 1] - d["call_ranges"][:, 0]), f"{name}: 텍스트·음성 조각 수 불일치"
    d["text"] = torch.from_numpy(np.ascontiguousarray(emb[rows]))
    return ix["ckpt"]


class FusionHead(nn.Module):
    def __init__(self, text_dim, use_audio, n_layers=4, audio_dim=1024, hidden=256, dropout=0.2):
        super().__init__()
        n_cls = len(SYMPTOM_CLASSES)
        self.use_audio = use_audio
        self.base = nn.Linear(text_dim, n_cls)
        self.t_norm = nn.LayerNorm(text_dim)
        self.t_proj = nn.Linear(text_dim, hidden)
        self.drop = nn.Dropout(dropout)
        if use_audio:
            self.layer_w = nn.Parameter(torch.zeros(n_layers))
            self.a_norm = nn.LayerNorm(audio_dim)
            self.a_proj = nn.Linear(audio_dim, hidden)
            self.spk = nn.Embedding(2, hidden)
            self.dur = nn.Linear(1, hidden)
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.mix = nn.Linear(hidden * (2 if use_audio else 1), hidden)
        self.out = nn.Linear(hidden, n_cls)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, text, x, spk, dur, lengths):
        """text [B, T, 768], x [B, T, L, D] (use_audio일 때), spk/dur [B, T], lengths [B] -> logits [B, T, 9]."""
        parts = [torch.relu(self.t_proj(self.t_norm(text)))]
        if self.use_audio:
            w = torch.softmax(self.layer_w, 0)
            h = self.a_norm((x * w[None, None, :, None]).sum(2))
            h = self.drop(torch.relu(self.a_proj(h) + self.spk(spk) + self.dur(dur.unsqueeze(-1))))
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            o, _ = self.gru(packed)
            o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=text.shape[1])
            parts.append(o)
        delta = self.out(self.drop(torch.relu(self.mix(self.drop(torch.cat(parts, -1))))))
        return self.base(text) + delta


def make_batch(d, calls, device, use_audio):
    rng = d["call_ranges"][calls]
    lens = torch.tensor(rng[:, 1] - rng[:, 0])
    T = int(lens.max())
    text = torch.zeros(len(calls), T, d["text"].shape[1], dtype=torch.float16)
    x = torch.zeros(len(calls), T, *d["feats"].shape[1:], dtype=torch.float16) if use_audio else None
    spk = torch.zeros(len(calls), T, dtype=torch.long)
    dur = torch.zeros(len(calls), T)
    for i, (s, e) in enumerate(rng):
        text[i, :e - s] = d["text"][s:e]
        if use_audio:
            x[i, :e - s] = d["feats"][s:e]
        spk[i, :e - s] = d["spk"][s:e]
        dur[i, :e - s] = d["dur"][s:e]
    y = torch.from_numpy(d["labels"][calls])
    x = x.to(device).float() if use_audio else None
    return text.to(device).float(), x, spk.to(device), dur.to(device), lens.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, d, device, use_audio, bs=64):
    model.eval()
    out = []
    for k in range(0, len(d["names"]), bs):
        calls = np.arange(k, min(k + bs, len(d["names"])))
        text, x, spk, dur, lens, _ = make_batch(d, calls, device, use_audio)
        p = torch.sigmoid(model(text, x, spk, dur, lens)).cpu().numpy()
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
    ap.add_argument("--emb_dir", type=Path, default=ROOT / "prepared/text_emb")
    ap.add_argument("--modalities", choices=["text", "text,audio"], required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--jaccard_weight", type=float, default=1.0)
    ap.add_argument("--atleast1", type=float, default=0.0, help="최소 1개 양성 보조 손실 가중치 λ (0이면 끔)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_calls", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ema", type=float, default=0.0, help="가중치 EMA decay (0이면 끔)")
    ap.add_argument("--predict_train", type=int, default=0, help="1이면 best.pt로 train 예측만 저장하고 끝낸다")
    args = ap.parse_args()
    use_audio = "audio" in args.modalities

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(args.out_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    log("args " + json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False))
    device = torch.device(args.device)
    tr = load_split(args.train, args.feat_dir, "train_full", "wavlm")
    va = load_split(args.val, args.feat_dir, "train_full", "wavlm")  # dev는 Training 특징 파일의 일부다
    ckpt = add_text(tr, args.emb_dir, "train_full")
    add_text(va, args.emb_dir, "train_full")
    log(f"train {len(tr['names'])} calls / {len(tr['spk'])} utts | val {len(va['names'])} calls / {len(va['spk'])} utts "
        f"| text encoder {ckpt}")

    model = FusionHead(tr["text"].shape[1], use_audio, tr["feats"].shape[1], tr["feats"].shape[2],
                       args.hidden, args.dropout)
    sd_ck = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    model.base.load_state_dict({"weight": sd_ck["head.weight"], "bias": sd_ck["head.bias"]})
    model.to(device)
    if args.predict_train:
        model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"])
        _, _, probs, item_call, item_t = evaluate(model, tr, device, use_audio)
        write_val_pred(args.out_dir, tr["names"], probs, item_call, item_t, tag="train")
        log(f"train 예측 저장 | 통화 {len(tr['names'])} | step {len(item_t)}")
        return
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = WeightEMA(model, args.ema) if args.ema > 0 else None

    m0, *_ = evaluate(model, va, device, use_audio)
    log(f"epoch 0 (best.pt 헤드 그대로) val score {m0['val_score']:.4f} macroF1 {m0['val_macro_f1']:.4f}")
    best, best_epoch, bad = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(len(tr["names"]))
        losses, tr_pred, tr_gold = [], [], []
        for k in range(0, len(perm), args.batch_calls):
            calls = perm[k:k + args.batch_calls]
            text, x, spk, dur, lens, y = make_batch(tr, calls, device, use_audio)
            logits = model(text, x, spk, dur, lens)
            B, T, C = logits.shape
            mask = torch.arange(T, device=device)[None] < lens[:, None]
            yy = y[:, None, :].expand(B, T, C)
            row = compute_loss(logits.reshape(-1, C), yy.reshape(-1, C), "bce_jaccard",
                               2.0, args.jaccard_weight, atleast1=args.atleast1).view(B, T)
            loss = ((row * mask).sum(1) / lens).mean()  # 통화 안 step 평균 -> 통화 평균
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema:
                ema.update(model)
            with torch.no_grad():
                tr_pred.append((logits[mask] >= 0).cpu().numpy())
                tr_gold.append((yy[mask] > 0.5).cpu().numpy())
            losses.append(float(loss))
        rep_tr = multilabel_report(np.concatenate(tr_pred), np.concatenate(tr_gold))
        train_sec = int(time.time() - t0)
        if ema:
            ema.swap(model)  # 평가·저장은 EMA 가중치로 한다
        metrics, reports, probs, item_call, item_t = evaluate(model, va, device, use_audio)
        reports = {"train": rep_tr["per_class"], **reports}
        score = metrics["val_score"]
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_macro_f1": rep_tr["macro_f1"],
               "train_score": rep_tr["moment_score"], **metrics, "train_sec": train_sec}
        improved = score > best
        if improved:
            best, best_epoch, bad = score, epoch, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "text_ckpt": ckpt},
                       args.out_dir / "best.pt")
            write_val_pred(args.out_dir, va["names"], probs, item_call, item_t)
        else:
            bad += 1
        if ema:
            ema.swap(model)  # 학습 가중치로 되돌린다
        rec.update({"best": improved, "best_epoch": best_epoch})
        append_metrics_csv(args.out_dir / "metrics.csv", rec)
        with open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "per_class": reports}, ensure_ascii=False) + "\n")
        write_confusion(args.out_dir / "confusion" / f"epoch_{epoch:02d}.csv", reports)
        log(f"epoch {epoch} | train_loss {rec['train_loss']:.4f} macroF1 {rep_tr['macro_f1']:.4f} "
            f"score {rep_tr['moment_score']:.4f} | val macroF1 {metrics['val_macro_f1']:.4f} score {score:.4f} "
            f"| last-step macroF1 {metrics['val_last_macro_f1']:.4f} score {metrics['val_last_score']:.4f} "
            f"| empty {metrics['val_empty_rate']:.3f} | train {train_sec}s")
        log("  val F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in reports["val_all"].items()))
        if improved:
            log(f"  best 갱신 (epoch {epoch}, val_score {score:.4f})")
        if bad >= args.patience:
            log(f"early stopping: {args.patience} epoch 연속 개선 없음 (best epoch {best_epoch}, val_score {best:.4f})")
            break

    if args.test:
        # 테스트: best.pt를 다시 불러 한 번만 평가한다. 결과는 모델 선택에 쓰지 않는다.
        del tr, va
        model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"])
        te = load_split(Path(args.test), args.feat_dir, "validation", "wavlm")
        add_text(te, args.emb_dir, "validation")
        tm, test_reports, probs, item_call, item_t = evaluate(model, te, device, use_audio)
        tm = {k.replace("val_", "test_", 1): v for k, v in tm.items()}
        with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"best_epoch": best_epoch, "dev_score": best, **tm, "per_class": test_reports}, f, ensure_ascii=False, indent=2)
        write_confusion(args.out_dir / "confusion" / "test.csv", test_reports)
        write_val_pred(args.out_dir, te["names"], probs, item_call, item_t, tag="test")
        log(f"test (best epoch {best_epoch}) | 통화 {len(te['names'])} | macroF1 {tm['test_macro_f1']:.4f} "
            f"score {tm['test_score']:.4f} | last-step macroF1 {tm['test_last_macro_f1']:.4f} "
            f"score {tm['test_last_score']:.4f} | empty {tm['test_empty_rate']:.3f}")
        log("  test F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in test_reports["val_all"].items()))
    log(f"종료 | best epoch {best_epoch} | best val_score {best:.4f}")


if __name__ == "__main__":
    main()
