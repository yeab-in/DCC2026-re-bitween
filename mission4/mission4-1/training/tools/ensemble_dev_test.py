"""여러 모델의 step 확률을 가중 결합한다. 결합 방식과 가중치는 dev에서만 고르고, 테스트(Validation)는 고른 설정으로 한 번 평가한다.

결합 방식: prob = Σ w_i p_i, logit = sigmoid(Σ w_i z_i) (w_i >= 0, Σ w_i = 1, --step 간격 격자). 판정은 0.5 고정이다.
입력: 각 모델 폴더의 val_probs_best.csv(dev), test_probs_best.csv(테스트) (train_text/train_fusion/train_causal 산출물).

사용: python tools/ensemble_dev_test.py --out_dir ckpt/ens_A_bge_a1 ckpt/klue_A_atleast1 ckpt/fusion_bge_m3_text_a1 [...]
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score import SYMPTOM_CLASSES, moment_score  # noqa: E402

C = SYMPTOM_CLASSES


def load_probs(path):
    keys, rows = [], []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            keys.append((r["label_file"], int(r["step"])))
            rows.append([float(r[f"p_{c}"]) for c in C])
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    return [keys[i] for i in order], np.asarray(rows, dtype=np.float64)[order]


def load_gold(jsonl):
    return {d["label_file"]: set(d["labels"]) for d in map(json.loads, open(jsonl, encoding="utf-8"))}


class Scorer:
    """score.py 4-1과 같은 계산(순간 Jaccard, 빈 예측 0 -> 통화 평균 -> 통화 간 평균)을 행렬로 한다."""

    def __init__(self, keys, gold):
        self.G = np.array([[c in gold[lf] for c in C] for lf, _ in keys])
        calls = [lf for lf, _ in keys]
        uniq = {lf: i for i, lf in enumerate(dict.fromkeys(calls))}
        self.cid = np.array([uniq[lf] for lf in calls])
        self.n = np.bincount(self.cid)

    def __call__(self, pred):
        inter = (pred & self.G).sum(1)
        union = (pred | self.G).sum(1)
        m = np.where(pred.any(1), inter / np.maximum(union, 1), 0.0)
        return float((np.bincount(self.cid, weights=m) / self.n).mean())


def combine(ps, w, kind):
    if kind == "prob":
        return sum(wi * p for wi, p in zip(w, ps))
    z = sum(wi * np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)) for wi, p in zip(w, ps))
    return 1 / (1 + np.exp(-z))


def simplex(k, step):
    n = round(1 / step)
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield tuple(round(x * step, 4) for x in c) + (round((n - sum(c)) * step, 4),)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--dev", type=Path, default=ROOT / "prepared/text/dev.jsonl")
    ap.add_argument("--test", type=Path, default=ROOT / "prepared/text/validation.jsonl")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    res = {}
    for split, fname, gold in (("dev", "val_probs_best.csv", load_gold(args.dev)),
                               ("test", "test_probs_best.csv", load_gold(args.test))):
        loaded = [load_probs(m / fname) for m in args.models]
        assert all(x[0] == loaded[0][0] for x in loaded), f"{split}: 모델들의 (label_file, step) 목록이 다르다"
        keys = loaded[0][0]
        res[split] = (keys, [p for _, p in loaded], Scorer(keys, gold))
        sc = res[split][2]  # 행렬 채점이 score.py moment_score와 같은지 첫 모델로 확인
        pred = loaded[0][1] >= 0.5
        per = {}
        for (lf, _), row in zip(keys, pred):
            per.setdefault(lf, []).append(moment_score(sorted(gold[lf]), [c for c, q in zip(C, row) if q]))
        assert abs(sc(pred) - np.mean([np.mean(v) for v in per.values()])) < 1e-9

    # dev에서 결합 방식과 가중치를 고른다
    keys, ps, sc = res["dev"]
    grid = []
    for kind in ("prob", "logit"):
        for w in simplex(len(ps), args.step):
            p = combine(ps, w, kind) >= 0.5
            grid.append({"kind": kind, "w": list(w), "dev_score": sc(p), "dev_empty": float((~p.any(1)).mean())})
    best = max(grid, key=lambda r: r["dev_score"])
    with open(args.out_dir / "dev_grid.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kind"] + [f"w_{m.name}" for m in args.models] + ["dev_score", "dev_empty"])
        for r in grid:
            wr.writerow([r["kind"]] + r["w"] + [f"{r['dev_score']:.5f}", f"{r['dev_empty']:.4f}"])

    # 테스트: dev에서 고른 설정 하나와, 참고용 단일 모델
    keys, ps, sc = res["test"]
    pred = combine(ps, best["w"], best["kind"]) >= 0.5
    out = {"models": [str(m) for m in args.models], **best,
           "test_score": sc(pred), "test_empty": float((~pred.any(1)).mean()),
           "test_single": [sc(q >= 0.5) for q in ps]}
    with open(args.out_dir / "mission4-1_test.csv", "w", encoding="utf-8", newline="") as f:  # write_val_pred와 같은 형식
        wr = csv.writer(f)
        wr.writerow(["label_file", "step", "symptom"])
        for (lf, t), row in zip(keys, pred):
            wr.writerow([lf, t, ";".join(c for c, q in zip(C, row) if q)])
    with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))
    for kind in ("prob", "logit"):  # 같은 방식 안 dev 상위 5개
        top = sorted((r for r in grid if r["kind"] == kind), key=lambda r: -r["dev_score"])[:5]
        print(kind, " | ".join(f"{r['w']}:{r['dev_score']:.4f}" for r in top))


if __name__ == "__main__":
    main()
