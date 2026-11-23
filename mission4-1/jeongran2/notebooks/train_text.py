"""Mission 4-1 텍스트 모델 학습: 누적 prefix -> 9개 증상 multi-label 분류.

데이터
- 학습: prepared/text/train.jsonl (Training에서 dev를 뺀 나머지, 제외 통화 제거본)
- early stopping: prepared/text/dev.jsonl (Training에서 통화 단위로 나눈 자체 검증셋. 가중치 갱신에는 쓰지 않는다)
- 테스트: prepared/text/validation.jsonl (제공 Validation 폴더). 학습이 끝난 뒤 best.pt로 한 번만 평가한다.
  early stopping·튜닝에는 쓰지 않는다 (2026-11-04 사용자 결정). 아래 지표·파일 이름의 val은 dev를 뜻한다.

학습 샘플 구성
- 매 epoch 통화마다 prefix 길이 t를 1..N에서 k개 균등 추출하고, 통화 단위 정답(최종 symptom)을 붙인다.
  통화마다 k개씩이므로 통화가 균등 가중되고, 통화 안에서는 순간이 균등 추출된다.
  score.py 4-1(순간 평균 -> 샘플 평균)과 같은 가중이다. N은 추출에만 쓰고 입력으로 쓰지 않는다.

검증
- validation 모든 통화의 모든 prefix를 추론해 score.py의 moment_score로 4-1 점수를 계산한다.
- early stopping 기준: val_score (임계값 0.5, 빈 예측 = 0점) 최대.

지표 정의 (판정 임계값 0.5)
- train_loss: --loss로 고른 학습 목적함수. train_bce·val_loss는 손실 종류와 무관하게 BCE로 기록해 실험 간 비교한다.
  val_loss는 4-1과 같이 순간 평균 -> 통화 평균으로 집계한다.
- acc: exact match. 한 순간의 9개 클래스 예측이 정답과 모두 같으면 1.
- macro_f1: 클래스별 F1(모든 순간 풀링)의 9개 평균.
- score: 4-1 점수(score.py moment_score). train은 추출된 순간의 평균이다.
- confusion: 클래스별 TP/FP/FN/TN. val은 전체 순간(val_all)과 통화 마지막 순간(val_last)을 따로 기록한다.

출력 (--out_dir)
- train_log.txt          실행 로그
- metrics.csv            epoch별 요약 지표 한 줄씩
- metrics.jsonl          epoch별 전체 지표(클래스별 포함)
- confusion/epoch_XX.XX.csv 평가 지점(소수 epoch)별 클래스별 confusion matrix와 precision/recall/F1

일반화 보조 (기본값은 모두 끔)
- --evals_per_epoch k : epoch마다 k번 dev 평가. patience는 평가 횟수 단위가 된다.
- --ema d             : 가중치 EMA. 평가·best.pt 저장에 EMA 가중치를 쓴다.
- --awp_lr, --awp_eps : Adversarial Weight Perturbation. 미니배치마다 forward·backward가 한 번 더 든다.
- --llrd g            : 층별 학습률 감소. 인코더 i번째 층 lr = lr * g^(L-1-i), 임베딩 lr * g^L
                        (Revisiting Few-sample BERT Fine-tuning, ICLR 2021). 1.0이면 끔.
- --reinit_layers n   : 인코더 상위 n개 층을 다시 초기화한다 (같은 논문). 0이면 끔.
- --msd k             : multi-sample dropout (Multi-Sample Dropout for Accelerated Training and Better Generalization).
- --snapshot_k k      : Snapshot 앙상블 (Snapshot Ensembles: Train 1, get M for free, ICLR 2017). 평가 지점마다 dev 확률을
                        저장하고 dev 점수 상위 k개 가중치를 --snapshot_dir(E:)에 보관한다. 학습 뒤 dev에서 탐욕적으로
                        고른 조합(Ensemble Selection from Libraries of Models, ICML 2004)의 확률 평균을 쓴다.
- --swa_start e       : SWA (Averaging Weights Leads to Wider Optima and Better Generalization). epoch e 이후 평가 지점의
                        학습 가중치를 균등 평균한다 (EMA를 켜도 EMA가 아닌 학습 가중치를 평균). -1이면 끔.
                        두 결과는 best.pt와 따로 dev·test를 기록한다 (val_swa_*, val_snapshot_*, test_swa_*, test_snapshot_*).
- --rdrop a           : R-Drop (R-Drop: Regularized Dropout for Neural Networks). 같은 배치를 dropout을 달리해 두 번
                        forward하고, 두 손실 평균 + a * 클래스별 Bernoulli 대칭 KL을 쓴다. 활성 메모리가 두 배다.
- --soft_targets f    : 지식 증류 (Distilling the Knowledge in a Neural Network; Born-Again Neural Networks).
                        f는 tools/ensemble_dev_test.py가 쓴 test_metrics.json(models, w, kind)이다. 각 모델 폴더의
                        train_probs_best.csv(학습 통화 모든 prefix 확률)를 같은 방식으로 결합한 교사 확률 q로
                        정답을 y' = (1 - soft_alpha) * y + soft_alpha * q로 바꾼다. 교사는 train으로만 학습한 모델이다.
- best.pt                val_score 최고 갱신 시마다 덮어쓰는 가중치
- mission4-1_val.csv     best epoch의 validation 예측. README 4-1 규격(label_file,step,symptom) 그대로다.
- val_probs_best.csv     같은 순서의 클래스별 확률 (분석용)
- mission4-1_test.csv, test_probs_best.csv, test_metrics.json, confusion/test.csv  best.pt의 테스트(validation) 결과

사용 예
    python notebooks/train_text.py --out_dir ckpt/axenc_text_v1
"""
import argparse
import csv
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from score import SYMPTOM_CLASSES, moment_score  # noqa: E402  채점과 같은 함수로 검증
from m4.text_model import PrefixClassifier  # noqa: E402
from m4.text_preprocess import build_prefix, encode_utterance, load_tokenizer  # noqa: E402

CLS_IDX = {c: i for i, c in enumerate(SYMPTOM_CLASSES)}


# =============================================================================
# 데이터
# =============================================================================

def load_calls(path: Path, tokenizer):
    """JSONL -> 발화별 토큰(평탄화 int32 배열 + offset), 통화별 발화 범위, 정답 multi-hot."""
    flat, offsets, call_ranges, labels, names = [], [0], [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            start = len(offsets) - 1
            for u in r["utterances"]:  # 이미 (start_ms, end_ms) 시간순
                ids = encode_utterance(tokenizer, u["speaker"], u["text_raw"])
                flat.extend(ids)
                offsets.append(len(flat))
            call_ranges.append((start, len(offsets) - 1))
            y = np.zeros(len(SYMPTOM_CLASSES), dtype=np.float32)
            for c in r["labels"]:
                y[CLS_IDX[c]] = 1.0
            labels.append(y)
            names.append(r["label_file"])
    return {
        "flat": np.asarray(flat, dtype=np.int32),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "call_ranges": np.asarray(call_ranges, dtype=np.int64),
        "labels": np.stack(labels),
        "names": names,
    }


class PrefixDataset(Dataset):
    """항목 = (통화 번호, prefix 길이 t). t개 발화를 이어 붙인 토큰 시퀀스와 정답을 반환한다."""

    def __init__(self, data, bos_id, sep_id, max_len):
        self.d, self.bos, self.sep, self.max_len = data, bos_id, sep_id, max_len
        self.items = []

    def utt_ids(self, call, t):
        s, _ = self.d["call_ranges"][call]
        off, flat = self.d["offsets"], self.d["flat"]
        return [flat[off[i]:off[i + 1]].tolist() for i in range(s, s + t)]

    def seq_len(self, call, t):
        s, _ = self.d["call_ranges"][call]
        off = self.d["offsets"]
        return min(1 + int(off[s + t] - off[s]) + t, self.max_len)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        call, t = self.items[i]
        ids = build_prefix(self.utt_ids(call, t), self.bos, self.sep, self.max_len)
        y = self.d["labels"][call]
        if self.d.get("soft") is not None:  # 증류: 정답과 교사 확률의 혼합
            a = self.d["soft_alpha"]
            y = ((1 - a) * y + a * self.d["soft"][call][t - 1]).astype(np.float32)
        return ids, y


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        L = max(len(ids) for ids, _ in batch)
        x = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        m = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            x[i, :len(ids)] = torch.tensor(ids)
            m[i, :len(ids)] = 1
        y = torch.from_numpy(np.stack([lab for _, lab in batch]))
        return x, m, y


def sample_train_items(data, k, rng, oversample=None, call_mult=None, sampling="uniform"):
    """통화마다 prefix 길이 k개를 1..N에서 중복 없이 균등 추출한다 (N < k면 전부).

    sampling="stratified": 1..N을 길이가 거의 같은 연속 구간 k개로 나누고 구간마다 1개씩 균등 추출한다 (층화 추출).
    위치별 기대 추출 비율은 uniform과 같고(채점의 통화 내 1/N 가중과 일치), 한 epoch 안에서 초반·중반·후반이 빠지지 않는다.

    oversample {클래스 번호: 배수}: 해당 클래스가 정답에 있는 통화는 추출을 배수만큼 반복한다
    (무작위 오버샘플링. 여러 클래스에 해당하면 가장 큰 배수를 쓴다).
    call_mult {label_file: 배수}: 지정 통화만 배수만큼 반복한다 (경계 샘플 오버샘플링). 위와 겹치면 큰 값.
    """
    items = []
    for call, (s, e) in enumerate(data["call_ranges"]):
        n = int(e - s)
        r = max([m for c, m in (oversample or {}).items() if data["labels"][call][c] > 0.5], default=1)
        r = max(r, (call_mult or {}).get(data["names"][call], 1))
        for _ in range(r):
            if sampling == "stratified" and n > k:
                cuts = [1 + (i * n) // k for i in range(k + 1)]          # 구간 i = [cuts[i], cuts[i+1])
                ts = [rng.randrange(cuts[i], cuts[i + 1]) for i in range(k)]
            else:
                ts = rng.sample(range(1, n + 1), min(k, n))
            items.extend((call, t) for t in ts)
    return items


def bucket_batches(ds, batch_size, rng, chunk=50):
    """무작위로 섞은 뒤 batch_size*chunk 묶음 안에서 길이순 정렬해 padding을 줄인다."""
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    batches = []
    for c in range(0, len(idx), batch_size * chunk):
        part = sorted(idx[c:c + batch_size * chunk], key=lambda i: ds.seq_len(*ds.items[i]))
        batches.extend(part[b:b + batch_size] for b in range(0, len(part), batch_size))
    rng.shuffle(batches)
    return batches


def token_budget_batches(ds, max_tokens):
    """검증용: 길이순 정렬 후 (배치 크기 x 최대 길이) <= max_tokens로 묶는다."""
    order = sorted(range(len(ds)), key=lambda i: ds.seq_len(*ds.items[i]))
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = ds.seq_len(*ds.items[i])
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    return batches


# =============================================================================
# 지표
# =============================================================================

def names_of(row):
    return [SYMPTOM_CLASSES[j] for j in np.flatnonzero(row)]


def multilabel_report(pred: np.ndarray, gold: np.ndarray) -> dict:
    """pred, gold: [M, 9] bool. exact-match acc, 4-1 순간 점수 평균, macro-F1, 클래스별 confusion."""
    tp = (pred & gold).sum(0)
    fp = (pred & ~gold).sum(0)
    fn = (~pred & gold).sum(0)
    tn = (~pred & ~gold).sum(0)
    per_class = {}
    for j, c in enumerate(SYMPTOM_CLASSES):
        p = tp[j] / (tp[j] + fp[j]) if tp[j] + fp[j] else 0.0
        r = tp[j] / (tp[j] + fn[j]) if tp[j] + fn[j] else 0.0
        f = 2 * tp[j] / (2 * tp[j] + fp[j] + fn[j]) if 2 * tp[j] + fp[j] + fn[j] else 0.0
        per_class[c] = {"TP": int(tp[j]), "FP": int(fp[j]), "FN": int(fn[j]), "TN": int(tn[j]),
                        "precision": float(p), "recall": float(r), "f1": float(f)}
    return {
        "acc": float((pred == gold).all(1).mean()),
        "moment_score": float(np.mean([moment_score(names_of(g), names_of(p)) for p, g in zip(pred, gold)])),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "empty_rate": float((pred.sum(1) == 0).mean()),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate(model, ds, loader_kwargs, max_tokens, device):
    """validation 모든 prefix의 확률을 구하고 지표를 계산한다."""
    model.eval()
    batches = token_budget_batches(ds, max_tokens)
    loader = DataLoader(ds, batch_sampler=batches, **loader_kwargs)
    probs = np.zeros((len(ds), len(SYMPTOM_CLASSES)), dtype=np.float32)
    for b_idx, (x, m, _) in zip(batches, loader):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.to(device, non_blocking=True), m.to(device, non_blocking=True))
        probs[b_idx] = torch.sigmoid(logits.float()).cpu().numpy()

    item_call = np.array([c for c, _ in ds.items])
    item_t = np.array([t for _, t in ds.items])
    metrics, reports = val_metrics(probs, ds.d, item_call, item_t)
    return metrics, reports, probs, item_call, item_t


def val_metrics(probs, d, item_call, item_t):
    """validation 순간별 확률 [M, 9] -> 4-1 점수(통화 균등), loss, acc, macro-F1, confusion.

    item_call[i], item_t[i]: i번째 순간의 통화 번호와 step(1-based). d는 load_calls 결과.
    train_text.py와 train_causal.py가 같은 함수로 검증한다.
    """
    pred = probs >= 0.5
    gold = d["labels"][item_call] > 0.5

    # 4-1 점수와 loss: 통화별 순간 평균 -> 통화 평균 (score_mission_4_1과 같은 집계)
    eps = 1e-7
    bce = -(gold * np.log(probs + eps) + (~gold) * np.log(1 - probs + eps)).mean(1)
    per_call = {"score": {}, "bce": {}}
    for i in range(len(probs)):
        c = item_call[i]
        g, p = names_of(gold[i]), names_of(pred[i])
        per_call["score"].setdefault(c, []).append(moment_score(g, p))
        per_call["bce"].setdefault(c, []).append(bce[i])
    agg = {k: float(np.mean([np.mean(v) for v in per_call[k].values()])) for k in per_call}

    n_utt = (d["call_ranges"][:, 1] - d["call_ranges"][:, 0])[item_call]
    last = item_t == n_utt
    rep_all = multilabel_report(pred, gold)
    rep_last = multilabel_report(pred[last], gold[last])
    metrics = {
        "val_loss": agg["bce"],
        "val_acc": rep_all["acc"],
        "val_macro_f1": rep_all["macro_f1"],
        "val_score": agg["score"],
        "val_empty_rate": rep_all["empty_rate"],
        "val_last_acc": rep_last["acc"],
        "val_last_macro_f1": rep_last["macro_f1"],
        "val_last_score": rep_last["moment_score"],
    }
    return metrics, {"val_all": rep_all["per_class"], "val_last": rep_last["per_class"]}


def write_confusion(path: Path, reports: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "TP", "FP", "FN", "TN", "precision", "recall", "f1"])
        for split, per_class in reports.items():
            for c, v in per_class.items():
                w.writerow([split, c, v["TP"], v["FP"], v["FN"], v["TN"],
                            f"{v['precision']:.4f}", f"{v['recall']:.4f}", f"{v['f1']:.4f}"])


def write_val_pred(out_dir: Path, names, probs, item_call, item_t, tag="val"):
    """best epoch의 예측을 두 파일로 쓴다. (통화, step) 순. tag: val(dev) 또는 test.

    mission4-1_{tag}.csv : README 4-1 규격 그대로 (label_file,step,symptom, UTF-8). score.py로 바로 채점한다.
    {tag}_probs_best.csv : 같은 순서의 클래스별 확률 (분석용).
    """
    order = np.lexsort((item_t, item_call))
    with open(out_dir / f"mission4-1_{tag}.csv", "w", encoding="utf-8", newline="") as f_pred, \
            open(out_dir / f"{tag}_probs_best.csv", "w", encoding="utf-8-sig", newline="") as f_prob:
        wp, wq = csv.writer(f_pred), csv.writer(f_prob)
        wp.writerow(["label_file", "step", "symptom"])
        wq.writerow(["label_file", "step"] + [f"p_{c}" for c in SYMPTOM_CLASSES])
        for i in order:
            lf, t = names[item_call[i]], int(item_t[i])
            wp.writerow([lf, t, ";".join(names_of(probs[i] >= 0.5))])
            wq.writerow([lf, t] + [f"{p:.4f}" for p in probs[i]])


def append_metrics_csv(path: Path, rec: dict):
    new = not path.exists()
    with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        if new:
            w.writeheader()
        w.writerow(rec)


# =============================================================================
# 손실
# =============================================================================

def asl_loss(logits, y, gamma_pos, gamma_neg, clip, pos_weight=None):
    """Asymmetric Loss 클래스별 항 [B, 9] (Asymmetric Loss For Multi-Label Classification).
    음성: 확률을 clip만큼 내린 p_m에 p_m^gamma_neg 가중 -> 쉬운 음성(p < clip)의 손실은 0이 된다.
    양성: (1-p)^gamma_pos 가중. gamma_pos=0이면 BCE 양성 항과 같다.
    """
    p = torch.sigmoid(logits)
    p_m = (p - clip).clamp(min=0) if clip > 0 else p
    pos = y * (1 - p) ** gamma_pos * F.logsigmoid(logits)
    if pos_weight is not None:
        pos = pos * pos_weight
    neg = (1 - y) * p_m ** gamma_neg * torch.log((1 - p_m).clamp(min=1e-8))
    return -(pos + neg)


def load_soft_targets(spec_path, data):
    """증류 교사 확률: ensemble_dev_test.py 결과 json의 models·w·kind로 각 모델의 train_probs_best.csv를 결합한다.
    반환: 통화 번호 -> [N, 9] (step 1..N 순). 모든 (통화, step)이 있어야 한다."""
    spec = json.load(open(spec_path, encoding="utf-8"))
    idx = {n: i for i, n in enumerate(data["names"])}
    acc = {}
    for mdir, w in zip(spec["models"], spec["w"]):
        if w == 0:
            continue
        with open(Path(mdir) / "train_probs_best.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                c = idx.get(r["label_file"])
                if c is None:
                    continue
                p = np.clip(np.array([float(r[f"p_{k}"]) for k in SYMPTOM_CLASSES]), 1e-6, 1 - 1e-6)
                v = np.log(p / (1 - p)) if spec["kind"] == "logit" else p
                key = (c, int(r["step"]))
                acc[key] = acc.get(key, 0.0) + w * v
    soft = {}
    for c, (s, e) in enumerate(data["call_ranges"]):
        rows = [acc[(c, t)] for t in range(1, int(e - s) + 1)]  # 없으면 KeyError로 멈춘다
        q = np.stack(rows)
        soft[c] = (1 / (1 + np.exp(-q)) if spec["kind"] == "logit" else q).astype(np.float32)
    return soft


class SnapshotKeeper:
    """평가 지점마다 dev 확률을 저장하고 dev 점수 상위 k개 가중치만 보관한다."""

    def __init__(self, k, d):
        self.k, self.d, self.saved = k, d, []  # saved: [(dev 점수, 소수 epoch)] 내림차순
        d.mkdir(parents=True, exist_ok=True)

    def add(self, ep, score, probs, model):
        np.save(self.d / f"val_{ep:05.2f}.npy", probs.astype(np.float16))
        self.saved.append((score, ep))
        self.saved.sort(reverse=True)
        if (score, ep) in self.saved[:self.k]:
            torch.save(model.state_dict(), self.d / f"snap_{ep:05.2f}.pt")
        for _, e in self.saved[self.k:]:
            f = self.d / f"snap_{e:05.2f}.pt"
            if f.exists():
                f.unlink()

    def top(self):
        return [e for _, e in self.saved[:self.k]]


class WeightAverage:
    """평가 지점 가중치의 균등 평균 (SWA). CPU fp32로 누적한다."""

    def __init__(self):
        self.n, self.avg = 0, None

    @torch.no_grad()
    def update(self, model):
        sd = model.state_dict()
        self.n += 1
        if self.avg is None:
            self.avg = {k: v.detach().float().cpu().clone() for k, v in sd.items() if v.is_floating_point()}
        else:
            for k in self.avg:
                self.avg[k].add_(sd[k].detach().float().cpu() - self.avg[k], alpha=1.0 / self.n)

    def state(self, model):
        sd = model.state_dict()
        return {k: (self.avg[k].to(sd[k].dtype) if k in self.avg else sd[k]) for k in sd}


def greedy_select(prob_list, d, item_call, item_t, max_rounds=10):
    """dev 점수가 오르는 동안 확률 평균에 후보를 하나씩 더한다 (중복 허용). 반환: 고른 번호 목록, dev 점수."""
    sc = lambda p: val_metrics(p, d, item_call, item_t)[0]["val_score"]  # noqa: E731
    ps = [p.astype(np.float32) for p in prob_list]
    first = [sc(p) for p in ps]
    chosen = [int(np.argmax(first))]
    best, acc = first[chosen[0]], ps[chosen[0]].copy()
    for _ in range(max_rounds):
        n = len(chosen)
        s_best, j_best = max((sc((acc * n + p) / (n + 1)), j) for j, p in enumerate(ps))
        if s_best <= best:
            break
        best, acc = s_best, (acc * n + ps[j_best]) / (n + 1)
        chosen.append(j_best)
    return chosen, best, acc


def bernoulli_sym_kl(z1, z2):
    """클래스별 Bernoulli 분포의 대칭 KL 평균 (R-Drop의 multi-label 형태)."""
    lp1, lq1 = F.logsigmoid(z1), F.logsigmoid(-z1)
    lp2, lq2 = F.logsigmoid(z2), F.logsigmoid(-z2)
    p1, p2 = lp1.exp(), lp2.exp()
    kl12 = p1 * (lp1 - lp2) + (1 - p1) * (lq1 - lq2)
    kl21 = p2 * (lp2 - lp1) + (1 - p2) * (lq2 - lq1)
    return 0.5 * (kl12 + kl21).mean()


def compute_loss(logits, y, kind, focal_gamma, jaccard_weight, pos_weight=None,
                 asl=None, atleast1=0.0, class_mask=None):
    """학습 목적함수. 행(순간)별 손실 [B]를 반환한다. 호출부에서 평균 또는 가중 평균한다.
    모든 손실은 클래스별 sigmoid 출력을 쓴다 (임계값 0.5 판정과 호환).

    bce          : 클래스별 BCE 평균.
    focal        : (1-p_t)^gamma * BCE (Focal Loss for Dense Object Detection). alpha 가중 없음.
    bce_jaccard  : BCE + w * (1 - soft Jaccard). soft Jaccard = sum(p*y) / (sum(p) + sum(y) - sum(p*y)).
                   4-1 순간 점수(|G∩P|/|G∪P|)의 연속 근사다.
    pos_weight   : [9] 클래스별 양성 항 가중 (torch BCEWithLogitsLoss의 pos_weight). None이면 1.
    asl          : (gamma_pos, gamma_neg, clip)이면 bce·bce_jaccard의 BCE 항을 Asymmetric Loss로 바꾼다.
    atleast1     : 가중치 λ > 0이면 λ * -log(1 - prod_c(1 - p_c))를 더한다. 정답이 1개 이상인 순간에서
                   "적어도 한 클래스가 양성"일 확률의 음의 로그우도다. 빈 예측(전 클래스 < 0.5)을 줄이는 항이다.
    class_mask   : [9] bool. 지정 클래스의 BCE만 평균한다 (단일 클래스 전용 모델). bce에서만 쓴다.
    """
    if asl is not None:
        assert kind in ("bce", "bce_jaccard"), "asl은 bce·bce_jaccard에서만 쓴다"
        bce = asl_loss(logits, y, *asl, pos_weight=pos_weight)
    else:
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    if class_mask is not None:
        assert kind == "bce" and not atleast1, "class_mask는 bce 단독에서만 쓴다"
        return bce[:, class_mask].mean(1)
    if kind == "bce":
        row = bce.mean(1)
    elif kind == "focal":
        p = torch.sigmoid(logits)
        p_t = p * y + (1 - p) * (1 - y)
        row = ((1 - p_t) ** focal_gamma * bce).mean(1)
    elif kind == "bce_jaccard":
        p = torch.sigmoid(logits)
        inter = (p * y).sum(1)
        union = p.sum(1) + y.sum(1) - inter
        jac = inter / union.clamp(min=1e-6)
        row = bce.mean(1) + jaccard_weight * (1 - jac)
    else:
        raise ValueError(kind)
    if atleast1:
        log_none = -F.softplus(logits).sum(1)  # log prod_c(1 - p_c), log(1 - p) = -softplus(z)
        row = row + atleast1 * -torch.log(-torch.expm1(log_none.clamp(max=-1e-6)))
    return row


# =============================================================================
# 일반화 보조: 가중치 EMA, AWP
# =============================================================================

class WeightEMA:
    """가중치 지수이동평균 (Averaging Weights Leads to Wider Optima and Better Generalization).
    optimizer step마다 ema = d*ema + (1-d)*w. 초기에는 d를 (1+n)/(10+n)으로 낮춰 사전학습 가중치 쏠림을 줄인다.
    평가·저장 때 swap()으로 모델 가중치와 맞바꾸고, 평가 뒤 다시 swap()한다.
    """

    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1 - d)

    @torch.no_grad()
    def swap(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                tmp = p.detach().clone()
                p.copy_(self.shadow[n].to(p.dtype))
                self.shadow[n].copy_(tmp.float())


class AWP:
    """Adversarial Weight Perturbation (Adversarial Weight Perturbation Helps Robust Generalization).
    현재 기울기 방향으로 가중치를 상대 크기 adv_lr만큼 옮기되 원소별로 |w|*adv_eps 안에 가두고,
    그 지점의 손실 기울기를 더한 뒤 가중치를 되돌린다. 대상은 이름에 'weight'가 있는 2차원 이상 파라미터다.
    """

    def __init__(self, model, adv_lr, adv_eps):
        self.model, self.adv_lr, self.adv_eps = model, adv_lr, adv_eps
        self.backup = {}

    def _params(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad and p.grad is not None and "weight" in n and p.dim() >= 2:
                yield n, p

    @torch.no_grad()
    def attack(self):
        for n, p in self._params():
            self.backup[n] = p.detach().clone()
            g_norm, w_norm = p.grad.norm(), p.detach().norm()
            if g_norm != 0 and torch.isfinite(g_norm):
                eps = self.adv_eps * p.detach().abs()
                p.add_(self.adv_lr * p.grad / (g_norm + 1e-6) * (w_norm + 1e-6))
                p.copy_(torch.max(torch.min(p, self.backup[n] + eps), self.backup[n] - eps))

    @torch.no_grad()
    def restore(self):
        for n, p in self.model.named_parameters():
            if n in self.backup:
                p.copy_(self.backup[n])
        self.backup = {}


# =============================================================================
# 학습
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "prepared/text/train.jsonl")
    ap.add_argument("--val", type=Path, default=ROOT / "prepared/text/dev.jsonl", help="early stopping용 dev")
    ap.add_argument("--test", type=str, default=str(ROOT / "prepared/text/validation.jsonl"),
                    help="학습 후 best.pt로 한 번 평가할 테스트셋. 빈 문자열이면 건너뛴다")
    ap.add_argument("--pretrained", type=str, default=str(ROOT / "ckpt/pretrained/A.X-Encoder-base"))
    ap.add_argument("--out_dir", type=Path, default=ROOT / "ckpt/axenc_text_v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--prefixes_per_call", type=int, default=4)
    ap.add_argument("--loss", choices=["bce", "focal", "bce_jaccard"], default="bce")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--jaccard_weight", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--head", choices=["mean", "label_attn"], default="mean", help="m4.text_model.PrefixClassifier 헤드")
    ap.add_argument("--head_lr", type=float, default=0.0,
                    help="label_attn 헤드 파라미터(label_q/w/b) 학습률. 0이면 --lr과 같다. query가 0에서 시작해 인코더보다 크게 둔다")
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--val_max_tokens", type=int, default=65536)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--pos_weight", choices=["none", "neg_pos", "sqrt"], default="none",
                    help="BCE 양성 가중: neg_pos = 학습 통화 기준 음성/양성 수, sqrt = 그 제곱근")
    ap.add_argument("--pos_weight_classes", type=str, default="",
                    help="pos_weight를 적용할 클래스. 예: 두통,오심 (나머지는 1). 빈 문자열이면 전체")
    ap.add_argument("--asl", type=str, default="",
                    help="Asymmetric Loss 'gamma_pos,gamma_neg,clip'. 예: 0,4,0.05. 빈 문자열이면 BCE")
    ap.add_argument("--atleast1", type=float, default=0.0, help="최소 1개 양성 보조 손실 가중치 λ (0이면 끔)")
    ap.add_argument("--loss_classes", type=str, default="",
                    help="이 클래스의 BCE만 학습한다 (단일 클래스 전용 모델). 예: 오심. --loss bce와 함께 쓴다")
    ap.add_argument("--select_metric", type=str, default="score",
                    help="best.pt 선택 기준 (dev). score = 4-1 점수, f1:<클래스> = 해당 클래스 F1")
    ap.add_argument("--oversample", type=str, default="", help="무작위 오버샘플링 배수. 예: 오심=2,두통=2")
    ap.add_argument("--oversample_calls", type=str, default="",
                    help="통화별 오버샘플링 배수 CSV (label_file,mult). 경계 샘플 오버샘플링용")
    ap.add_argument("--prefix_sampling", choices=["uniform", "stratified"], default="uniform",
                    help="학습 prefix 길이 추출: uniform = 1..N에서 k개 무작위, stratified = k등분 구간마다 1개")
    ap.add_argument("--limit_calls", type=int, default=0, help="디버그용: 학습·검증 통화 수 제한")
    ap.add_argument("--evals_per_epoch", type=int, default=1,
                    help="epoch마다 dev 평가 횟수. 2 이상이면 patience는 평가 횟수 단위다")
    ap.add_argument("--ema", type=float, default=0.0, help="가중치 EMA decay (0이면 끔). 켜면 평가·저장에 EMA 가중치를 쓴다")
    ap.add_argument("--awp_lr", type=float, default=0.0, help="AWP 상대 이동 크기 (0이면 끔)")
    ap.add_argument("--awp_eps", type=float, default=0.001, help="AWP 원소별 상대 상한 |Δw| <= eps*|w|")
    ap.add_argument("--awp_start", type=float, default=0.0, help="AWP 시작 시점 (epoch 단위, 소수 가능)")
    ap.add_argument("--rdrop", type=float, default=0.0, help="R-Drop 대칭 KL 가중치 (0이면 끔)")
    ap.add_argument("--snapshot_k", type=int, default=0, help="Snapshot 앙상블 후보 가중치 수 (0이면 끔)")
    ap.add_argument("--snapshot_dir", type=Path, default=None, help="스냅샷·SWA 가중치 저장 위치 (기본 E:/Mission4_snapshots/{out_dir 이름})")
    ap.add_argument("--swa_start", type=float, default=-1.0, help="SWA 평균 시작 epoch (-1이면 끔)")
    ap.add_argument("--llrd", type=float, default=1.0, help="층별 학습률 감소율 (1.0이면 끔)")
    ap.add_argument("--reinit_layers", type=int, default=0, help="인코더 상위 층 재초기화 개수")
    ap.add_argument("--msd", type=int, default=1, help="multi-sample dropout 표본 수 (1이면 끔)")
    ap.add_argument("--soft_targets", type=str, default="", help="증류 교사 앙상블 json (ensemble_dev_test.py 결과)")
    ap.add_argument("--soft_alpha", type=float, default=0.5, help="정답 대신 교사 확률을 섞는 비율")
    ap.add_argument("--final_epoch", type=float, default=0.0,
                    help="최종 재학습 모드: dev 평가 없이 이 (소수) epoch 평가 지점까지 학습하고 그 가중치를 best.pt로 저장한다. "
                         "--train에 train+dev를 주고 --epochs·--evals_per_epoch는 원래 실행과 같게 둔다 (학습률 일정 유지)")
    args = ap.parse_args()
    final = args.final_epoch > 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(args.out_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    from transformers import get_linear_schedule_with_warmup
    tok = load_tokenizer(args.pretrained)
    # 토크나이저 기본 pair 템플릿의 시작·구분 토큰 (A.X: <s> A </s> B </s>, DeBERTa: [CLS] A [SEP] B [SEP])
    # BertTokenizer(KcELECTRA)는 bos/eos가 없어 cls/sep을 쓴다
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    sep_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    pad_id = tok.pad_token_id
    log(f"bos {bos_id} sep {sep_id} pad {pad_id} | {type(tok).__name__}")

    t0 = time.time()
    train_d = load_calls(args.train, tok)
    val_d = train_d if final else load_calls(args.val, tok)  # 최종 모드: dev를 읽지 않는다 (val_d는 자리만 채운다)
    if args.limit_calls:
        for d in ((train_d,) if final else (train_d, val_d)):
            d["call_ranges"] = d["call_ranges"][:args.limit_calls]
            d["labels"] = d["labels"][:args.limit_calls]
            d["names"] = d["names"][:args.limit_calls]
    log(f"args {json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False)}")
    log(f"토큰화 완료 {time.time() - t0:.0f}s | train 통화 {len(train_d['names'])} | "
        + (f"최종 모드: dev 평가 없음, epoch {args.final_epoch} 지점 저장" if final else f"val 통화 {len(val_d['names'])}"))
    log(f"train 클래스 빈도 {dict(zip(SYMPTOM_CLASSES, train_d['labels'].sum(0).astype(int).tolist()))}")

    pos_weight = None
    if args.pos_weight != "none":
        n_pos = train_d["labels"].sum(0)
        pw = (len(train_d["labels"]) - n_pos) / n_pos
        pw = np.sqrt(pw) if args.pos_weight == "sqrt" else pw
        if args.pos_weight_classes:
            keep = {CLS_IDX[c] for c in args.pos_weight_classes.split(",")}
            pw = np.array([w if j in keep else 1.0 for j, w in enumerate(pw)])
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)
        log(f"pos_weight({args.pos_weight}) {dict(zip(SYMPTOM_CLASSES, np.round(pw, 3).tolist()))}")

    if args.soft_targets:
        train_d["soft"], train_d["soft_alpha"] = load_soft_targets(args.soft_targets, train_d), args.soft_alpha
        q = np.concatenate(list(train_d["soft"].values()))
        log(f"증류 교사 {args.soft_targets} | alpha {args.soft_alpha} | 교사 확률 평균 "
            f"{dict(zip(SYMPTOM_CLASSES, np.round(q.mean(0), 3).tolist()))}")
    train_ds = PrefixDataset(train_d, bos_id, sep_id, args.max_len)
    val_ds = PrefixDataset(val_d, bos_id, sep_id, args.max_len)
    val_ds.items = [(c, t) for c, (s, e) in enumerate(val_d["call_ranges"]) for t in range(1, int(e - s) + 1)]
    log(f"val prefix 수 {len(val_ds.items)}")

    loader_kwargs = dict(collate_fn=Collator(pad_id), num_workers=args.num_workers, pin_memory=True,
                         persistent_workers=False)

    model = PrefixClassifier(args.pretrained, dropout=args.dropout, head=args.head, msd=args.msd).to(device)
    enc_layers = model.encoder.encoder.layer if hasattr(model.encoder, "encoder") else None
    n_layers = len(enc_layers) if enc_layers is not None else 0
    if args.reinit_layers:
        for layer in enc_layers[n_layers - args.reinit_layers:]:
            layer.apply(model.encoder._init_weights)
        log(f"인코더 상위 {args.reinit_layers}개 층 재초기화 (전체 {n_layers}층)")

    def lr_mult(n):  # 층별 학습률 감소 배수
        if args.llrd == 1.0 or not n.startswith("encoder."):
            return 1.0
        m = re.search(r"encoder\.encoder\.layer\.(\d+)\.", n)
        if m:
            return args.llrd ** (n_layers - 1 - int(m.group(1)))
        return args.llrd ** n_layers if "embeddings" in n else 1.0
    no_decay = ("bias", "norm", "LayerNorm")
    is_label = lambda n: n.startswith("label_")  # noqa: E731  label_attn 헤드 파라미터
    groups = {}
    for n, p in model.named_parameters():
        if is_label(n):
            key = ("label", args.head_lr or args.lr, 0.0)
        else:
            key = ("enc", args.lr * lr_mult(n), 0.0 if any(k in n for k in no_decay) else args.weight_decay)
        groups.setdefault(key, []).append(p)
    groups = [{"params": ps, "lr": lr, "weight_decay": wd} for (_, lr, wd), ps in groups.items()]
    if args.head == "label_attn":
        log(f"헤드 label_attn | 헤드 학습률 {args.head_lr or args.lr}")
    if args.llrd != 1.0:
        log(f"층별 학습률 감소 {args.llrd} | 최저 배수 {args.llrd ** n_layers:.4f} | 파라미터 그룹 {len(groups)}")
    opt = torch.optim.AdamW(groups, lr=args.lr)
    oversample = {CLS_IDX[c]: int(m) for c, m in (x.split("=") for x in args.oversample.split(",") if x)}
    call_mult = None
    if args.oversample_calls:
        with open(args.oversample_calls, encoding="utf-8-sig") as f:
            call_mult = {r["label_file"]: int(r["mult"]) for r in csv.DictReader(f)}
        n_hit = sum(n in call_mult for n in train_d["names"])
        log(f"통화별 오버샘플링 {args.oversample_calls}: 지정 {len(call_mult)}통화 중 train에 있는 {n_hit}통화")
    asl = tuple(float(v) for v in args.asl.split(",")) if args.asl else None
    class_mask = None
    if args.loss_classes:
        class_mask = torch.zeros(len(SYMPTOM_CLASSES), dtype=torch.bool, device=device)
        class_mask[[CLS_IDX[c] for c in args.loss_classes.split(",")]] = True
    log(f"손실 {args.loss} | asl {asl} | atleast1 {args.atleast1} | loss_classes {args.loss_classes or '전체'} "
        f"| best 선택 기준 {args.select_metric}")
    n_train_items = len(sample_train_items(train_d, args.prefixes_per_call, random.Random(0), oversample, call_mult,
                                            args.prefix_sampling))
    steps_per_epoch = math.ceil(math.ceil(n_train_items / args.batch_size) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup_ratio), total_steps)
    log(f"epoch당 학습 prefix {n_train_items} | optimizer step/epoch {steps_per_epoch} | 총 step {total_steps}")

    ema = WeightEMA(model, args.ema) if args.ema else None
    awp = AWP(model, args.awp_lr, args.awp_eps) if args.awp_lr else None
    awp_start_step = int(args.awp_start * steps_per_epoch)
    if ema or awp or args.rdrop:
        log(f"EMA decay {args.ema} | AWP lr {args.awp_lr} eps {args.awp_eps} 시작 step {awp_start_step} | R-Drop {args.rdrop}")
    log(f"dev 평가 epoch당 {args.evals_per_epoch}회 | patience {args.patience} (평가 횟수 단위)")
    snap_dir = args.snapshot_dir or Path("E:/Mission4_snapshots") / args.out_dir.name
    snap = SnapshotKeeper(args.snapshot_k, snap_dir) if args.snapshot_k else None
    swa = WeightAverage() if args.swa_start >= 0 else None
    if snap or swa:
        snap_dir.mkdir(parents=True, exist_ok=True)  # swa.pt·snapshot 저장 위치 (없으면 torch.save가 실패한다)
        log(f"Snapshot 상위 {args.snapshot_k}개 | SWA 시작 epoch {args.swa_start} | 저장 {snap_dir}")

    best, best_epoch, bad_epochs, opt_steps = -1.0, 0, 0, 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_ds.items = sample_train_items(train_d, args.prefixes_per_call, rng, oversample, call_mult, args.prefix_sampling)
        batches = bucket_batches(train_ds, args.batch_size, rng)
        loader = DataLoader(train_ds, batch_sampler=batches, **loader_kwargs)
        # 평가 지점: epoch을 evals_per_epoch 등분한 위치 다음의 optimizer step 경계 (마지막은 epoch 끝)
        eval_its = {min(len(batches), math.ceil(len(batches) * k / args.evals_per_epoch / args.grad_accum) * args.grad_accum)
                    for k in range(1, args.evals_per_epoch)} | {len(batches)}
        t_ep, run_loss, run_bce, n_seen = time.time(), 0.0, 0.0, 0
        tr_pred, tr_gold = [], []
        opt.zero_grad(set_to_none=True)
        for it, (x, m, y) in enumerate(loader, 1):
            x, m, y = x.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, m)
            loss = compute_loss(logits.float(), y, args.loss, args.focal_gamma, args.jaccard_weight, pos_weight,
                                asl=asl, atleast1=args.atleast1, class_mask=class_mask).mean()
            if args.rdrop:  # 같은 배치를 다른 dropout으로 한 번 더 forward
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits2 = model(x, m)
                loss2 = compute_loss(logits2.float(), y, args.loss, args.focal_gamma, args.jaccard_weight, pos_weight,
                                     asl=asl, atleast1=args.atleast1, class_mask=class_mask).mean()
                loss = 0.5 * (loss + loss2) + args.rdrop * bernoulli_sym_kl(logits.float(), logits2.float())
            (loss / args.grad_accum).backward()
            if awp is not None and opt_steps >= awp_start_step:
                awp.attack()  # 교란된 가중치에서의 손실 기울기를 더한다
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    adv_logits = model(x, m)
                adv_loss = compute_loss(adv_logits.float(), y, args.loss, args.focal_gamma, args.jaccard_weight, pos_weight,
                                        asl=asl, atleast1=args.atleast1, class_mask=class_mask).mean()
                (adv_loss / args.grad_accum).backward()
                awp.restore()
            run_bce += F.binary_cross_entropy_with_logits(logits.detach().float(), y).item() * len(y)
            if it % args.grad_accum == 0 or it == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                if ema is not None:
                    ema.update(model)
            run_loss += loss.item() * len(y)
            n_seen += len(y)
            tr_pred.append((logits.detach() >= 0).cpu().numpy())  # sigmoid >= 0.5
            tr_gold.append((y > 0.5).cpu().numpy())
            if it % 500 == 0:
                log(f"epoch {epoch} iter {it}/{len(batches)} train_loss {run_loss / n_seen:.4f} lr {sched.get_last_lr()[0]:.2e}")
            if it not in eval_its:
                continue

            # ---- dev 평가 (epoch 끝 또는 중간 지점). 아래 지표의 train 값은 직전 평가 이후 구간의 값이다 ----
            ep_pos = round(epoch - 1 + it / len(batches), 2)  # 소수 epoch
            if final:  # 최종 모드: 평가하지 않고 지정 지점에서 (EMA) 가중치를 저장하고 끝낸다
                log(f"epoch {ep_pos} (step {opt_steps}) | train_loss({args.loss}) {run_loss / max(n_seen, 1):.4f} "
                    f"bce {run_bce / max(n_seen, 1):.4f} | train {time.time() - t_ep:.0f}s")
                t_ep, run_loss, run_bce, n_seen = time.time(), 0.0, 0.0, 0
                tr_pred, tr_gold = [], []
                if ep_pos >= args.final_epoch - 1e-6:
                    if ema is not None:
                        ema.swap(model)
                    best_epoch = ep_pos
                    torch.save({"model": model.state_dict(), "epoch": ep_pos, "opt_step": opt_steps, "val_score": None,
                                "final": True, "pretrained": Path(args.pretrained).name, "max_len": args.max_len,
                                "dropout": args.dropout, "classes": SYMPTOM_CLASSES,
                                "args": {k: str(v) for k, v in vars(args).items()}}, args.out_dir / "best.pt")
                    log(f"최종 모드: epoch {ep_pos} 가중치 저장 -> best.pt")
                    stop = True
                    break
                continue
            train_loss = run_loss / max(n_seen, 1)
            train_bce = run_bce / max(n_seen, 1)
            rep_tr = multilabel_report(np.concatenate(tr_pred), np.concatenate(tr_gold))
            t_val = time.time()
            if ema is not None:
                ema.swap(model)
            metrics, val_reports, probs, item_call, item_t = evaluate(model, val_ds, loader_kwargs, args.val_max_tokens, device)
            score = metrics["val_score"]
            if args.select_metric.startswith("f1:"):  # 단일 클래스 전용 모델: 해당 클래스 dev F1로 best를 고른다
                score = val_reports["val_all"][args.select_metric[3:]]["f1"]
            improved = score > best
            if improved:
                best, best_epoch, bad_epochs = score, ep_pos, 0
            else:
                bad_epochs += 1

            rec = {"epoch": ep_pos, "opt_step": opt_steps, "lr": sched.get_last_lr()[0],
                   "train_loss": train_loss, "train_bce": train_bce, "train_acc": rep_tr["acc"], "train_macro_f1": rep_tr["macro_f1"],
                   "train_score": rep_tr["moment_score"], **metrics,
                   "train_sec": round(t_val - t_ep), "val_sec": round(time.time() - t_val),
                   "best": improved, "best_epoch": best_epoch}
            append_metrics_csv(args.out_dir / "metrics.csv", rec)
            reports = {"train": rep_tr["per_class"], **val_reports}
            with open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({**rec, "per_class": reports}, ensure_ascii=False) + "\n")
            write_confusion(args.out_dir / "confusion" / f"epoch_{ep_pos:05.2f}.csv", reports)

            log(f"epoch {ep_pos} (step {opt_steps}) | train_loss({args.loss}) {train_loss:.4f} bce {train_bce:.4f} acc {rep_tr['acc']:.4f} "
                f"macroF1 {rep_tr['macro_f1']:.4f} score {rep_tr['moment_score']:.4f} | val_loss {metrics['val_loss']:.4f} "
                f"acc {metrics['val_acc']:.4f} macroF1 {metrics['val_macro_f1']:.4f} score {score:.4f} "
                f"| last-step acc {metrics['val_last_acc']:.4f} macroF1 {metrics['val_last_macro_f1']:.4f} "
                f"score {metrics['val_last_score']:.4f} | empty {metrics['val_empty_rate']:.3f} "
                f"| train {rec['train_sec']}s val {rec['val_sec']}s")
            log("  val F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in val_reports["val_all"].items()))

            if improved:  # EMA를 켰으면 EMA 가중치가 저장된다
                torch.save({"model": model.state_dict(), "epoch": ep_pos, "opt_step": opt_steps, "val_score": score,
                            "metrics": metrics, "pretrained": Path(args.pretrained).name, "max_len": args.max_len,
                            "dropout": args.dropout, "classes": SYMPTOM_CLASSES,
                            "args": {k: str(v) for k, v in vars(args).items()}},
                           args.out_dir / "best.pt")
                write_val_pred(args.out_dir, val_d["names"], probs, item_call, item_t)
                log(f"  best 갱신 (epoch {ep_pos}, step {opt_steps}, val_score {score:.4f}) -> best.pt, mission4-1_val.csv, val_probs_best.csv 저장")
            if snap is not None:  # 평가한 가중치(EMA를 켰으면 EMA)를 후보로 둔다
                snap.add(ep_pos, score, probs, model)
            if ema is not None:
                ema.swap(model)
            if swa is not None and ep_pos >= args.swa_start:  # 학습 가중치를 평균한다
                swa.update(model)
            model.train()
            t_ep, run_loss, run_bce, n_seen = time.time(), 0.0, 0.0, 0
            tr_pred, tr_gold = [], []
            if not improved and bad_epochs >= args.patience:
                log(f"early stopping: {args.patience}회 연속 개선 없음 (best epoch {best_epoch}, val_score {best:.4f})")
                stop = True
                break
        if stop:
            break

    v_call = np.array([c for c, _ in val_ds.items])
    v_t = np.array([t for _, t in val_ds.items])
    if swa is not None and swa.n:
        model.load_state_dict(swa.state(model))
        m_swa, rep_swa, p_swa, _, _ = evaluate(model, val_ds, loader_kwargs, args.val_max_tokens, device)
        torch.save({"model": swa.state(model), "n_avg": swa.n, "swa_start": args.swa_start,
                    "args": {k: str(v) for k, v in vars(args).items()}}, snap_dir / "swa.pt")
        write_val_pred(args.out_dir, val_d["names"], p_swa, v_call, v_t, tag="val_swa")
        log(f"SWA (epoch {args.swa_start} 이후 평가 지점 {swa.n}개 가중치 평균) dev score {m_swa['val_score']:.4f} "
            f"macroF1 {m_swa['val_macro_f1']:.4f} empty {m_swa['val_empty_rate']:.3f} -> {snap_dir / 'swa.pt'}")
        log("  val F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in rep_swa["val_all"].items()))
    snap_sel = None
    if snap is not None and snap.saved:
        eps_top = snap.top()
        chosen, s_snap, p_snap = greedy_select([np.load(snap_dir / f"val_{e:05.2f}.npy") for e in eps_top], val_d, v_call, v_t)
        snap_sel = [eps_top[j] for j in chosen]
        write_val_pred(args.out_dir, val_d["names"], p_snap, v_call, v_t, tag="val_snapshot")
        log(f"Snapshot 앙상블 dev score {s_snap:.4f} | 후보 {eps_top} | 선택(중복 허용) {snap_sel}")

    if args.test:
        # 테스트: best.pt를 다시 불러 한 번만 평가한다. 결과는 모델 선택에 쓰지 않는다.
        model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"])
        test_d = load_calls(Path(args.test), tok)
        if args.limit_calls:
            test_d["call_ranges"] = test_d["call_ranges"][:args.limit_calls]
            test_d["labels"] = test_d["labels"][:args.limit_calls]
            test_d["names"] = test_d["names"][:args.limit_calls]
        test_ds = PrefixDataset(test_d, bos_id, sep_id, args.max_len)
        test_ds.items = [(c, t) for c, (s, e) in enumerate(test_d["call_ranges"]) for t in range(1, int(e - s) + 1)]
        tm, test_reports, probs, item_call, item_t = evaluate(model, test_ds, loader_kwargs, args.val_max_tokens, device)
        tm = {k.replace("val_", "test_", 1): v for k, v in tm.items()}
        with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"best_epoch": best_epoch, "dev_score": None if final else best, "final": final, **tm, "per_class": test_reports}, f, ensure_ascii=False, indent=2)
        write_confusion(args.out_dir / "confusion" / "test.csv", test_reports)
        write_val_pred(args.out_dir, test_d["names"], probs, item_call, item_t, tag="test")
        log(f"test (best epoch {best_epoch}) | 통화 {len(test_d['names'])} | loss {tm['test_loss']:.4f} acc {tm['test_acc']:.4f} "
            f"macroF1 {tm['test_macro_f1']:.4f} score {tm['test_score']:.4f} | last-step macroF1 {tm['test_last_macro_f1']:.4f} "
            f"score {tm['test_last_score']:.4f} | empty {tm['test_empty_rate']:.3f}")
        log("  test F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in test_reports["val_all"].items()))

        def log_test(name, p):
            m, r = val_metrics(p, test_d, item_call, item_t)
            write_val_pred(args.out_dir, test_d["names"], p, item_call, item_t, tag=f"test_{name}")
            log(f"test {name} | macroF1 {m['val_macro_f1']:.4f} score {m['val_score']:.4f} | empty {m['val_empty_rate']:.3f}")
            log(f"  test {name} F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in r["val_all"].items()))

        if swa is not None and swa.n:
            model.load_state_dict(torch.load(snap_dir / "swa.pt", map_location=device, weights_only=False)["model"])
            log_test("swa", evaluate(model, test_ds, loader_kwargs, args.val_max_tokens, device)[2])
        if snap_sel:
            acc = None
            for e in sorted(set(snap_sel)):
                model.load_state_dict(torch.load(snap_dir / f"snap_{e:05.2f}.pt", map_location=device, weights_only=False))
                p = evaluate(model, test_ds, loader_kwargs, args.val_max_tokens, device)[2] * snap_sel.count(e)
                acc = p if acc is None else acc + p
            log_test("snapshot", acc / len(snap_sel))
    log(f"종료 | best epoch {best_epoch} | best val_score {best:.4f}")


if __name__ == "__main__":
    main()
