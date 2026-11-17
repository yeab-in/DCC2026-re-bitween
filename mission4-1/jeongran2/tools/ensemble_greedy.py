"""후보 모델이 많을 때 쓰는 앙상블 선택 (Ensemble Selection from Libraries of Models, ICML 2004).

dev에서만 고른다: 빈 앙상블에서 시작해 dev 4-1 점수를 가장 많이 올리는 모델을 하나씩 더한다(중복 선택 허용 = 가중치).
개선이 없으면 멈춘다. 결합은 확률 평균(prob)·로짓 평균(logit) 각각 수행하고, dev 점수가 높은 쪽을 고른다.
테스트(Validation)는 고른 설정으로 한 번만 평가한다. 판정 임계값은 0.5 고정이다.

사용: python tools/ensemble_greedy.py --out_dir ckpt/ens_greedy ckpt/모델1 E:/Mission4_ckpt/모델2 ...
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from ensemble_dev_test import C, Scorer, load_gold, load_probs  # noqa: E402


def to_space(p, kind):
    if kind == "prob":
        return p
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def decide(s, kind):
    return s >= (0.5 if kind == "prob" else 0.0)  # 로짓 0 = 확률 0.5


def greedy(xs, sc, kind, max_iter):
    # 개선이 없어도 max_iter회까지 계속 더하고, dev 점수가 가장 높은 시점까지를 앙상블로 쓴다 (ICML 2004 3절)
    total, chosen, hist = np.zeros_like(xs[0]), [], []
    for _ in range(max_iter):
        n = len(chosen) + 1
        s, i = max((sc(decide((total + x) / n, kind)), i) for i, x in enumerate(xs))
        total = total + xs[i]
        chosen.append(i)
        hist.append(s)
    k = int(np.argmax(hist)) + 1
    return chosen[:k], hist[k - 1], hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--max_iter", type=int, default=30)
    ap.add_argument("--dev", type=Path, default=ROOT / "prepared/text/dev.jsonl")
    ap.add_argument("--test", type=Path, default=ROOT / "prepared/text/validation.jsonl")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = [m.name for m in args.models]

    data = {}
    for split, fname, gold in (("dev", "val_probs_best.csv", load_gold(args.dev)),
                               ("test", "test_probs_best.csv", load_gold(args.test))):
        loaded = [load_probs(m / fname) for m in args.models]
        for m, x in zip(args.models, loaded):
            assert x[0] == loaded[0][0], f"{split}: {m} 의 (label_file, step) 목록이 다르다"
        data[split] = (loaded[0][0], [p for _, p in loaded], Scorer(loaded[0][0], gold))

    _, dps, dsc = data["dev"]
    tkeys, tps, tsc = data["test"]
    single = [{"model": n, "dev": dsc(d >= 0.5), "test": tsc(t >= 0.5)} for n, d, t in zip(names, dps, tps)]

    runs = {}
    for kind in ("prob", "logit"):
        chosen, dev_s, hist = greedy([to_space(p, kind) for p in dps], dsc, kind, args.max_iter)
        w = Counter(chosen)
        tx = sum(w[i] * to_space(tps[i], kind) for i in w) / len(chosen)
        pred = decide(tx, kind)
        runs[kind] = {"weights": {names[i]: w[i] / len(chosen) for i in w}, "order": [names[i] for i in chosen],
                      "dev_curve": hist, "dev_score": dev_s, "test_score": tsc(pred),
                      "test_empty": float((~pred.any(1)).mean()), "_pred": pred}
    sel = max(runs, key=lambda k: runs[k]["dev_score"])  # dev 기준 선택

    pred = runs[sel]["_pred"]
    with open(args.out_dir / "mission4-1_test.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["label_file", "step", "symptom"])
        for (lf, t), row in zip(tkeys, pred):
            wr.writerow([lf, t, ";".join(c for c, q in zip(C, row) if q)])
    out = {"selected_kind": sel, "single": single,
           **{k: {kk: vv for kk, vv in v.items() if kk != "_pred"} for k, v in runs.items()}}
    with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
