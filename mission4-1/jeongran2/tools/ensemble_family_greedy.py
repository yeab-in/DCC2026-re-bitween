"""계열(사전학습 백본)당 모델 1개 제한을 둔 greedy 앙상블 선택 (Ensemble Selection from Libraries of Models, ICML 2004).

- 후보: 지정한 루트들에서 val_probs_best.csv(dev)와 test_probs_best.csv(Validation)가 모두 있는 모델 디렉터리.
- 제약: 한 계열에서 처음 뽑힌 모델만 이후 다시 뽑을 수 있다(중복 선택 = 가중치). 같은 계열의 다른 모델은 후보에서 빠진다.
- 선택은 dev 4-1 점수로만 한다. 결합은 prob/logit 평균 각각 수행하고 dev가 높은 쪽을 고른다.
- test(Validation)는 고른 조합으로 한 번만 계산해 보고한다. 판정 임계값 0.5 고정.

사용: python tools/ensemble_family_greedy.py --out_dir ckpt/ens_family_all
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ensemble_dev_test import C, Scorer, load_gold, load_probs  # noqa: E402
from ensemble_greedy import decide, to_space  # noqa: E402

ROOTS = [ROOT / "prepared/probs_cache", ROOT / "ckpt", Path("D:/Mission4_ckpt"), Path("E:/Mission4_ckpt")]
EXCLUDE = ("kd_teacher", "_check", "audio_probe_wavlm_dev", "ens_", "final_")  # 2-fold 교사, 점검용 실행, dev 학습 의심 실행, 앙상블 결과, train+dev 재학습(dev 평가 불가)
FAMILY = [  # (이름 접두/포함 문자열, 계열) 위에서부터 첫 일치
    ("qwen25", "qwen2.5-14b"), ("qwen3", "qwen3-14b"), ("llama3_bllossom", "llama3-bllossom"),
    ("klue", "klue-roberta-large"), ("e5_large", "multilingual-e5-large"), ("deberta", "deberta-v3-base-korean"),
    ("kcelectra", "kcelectra"), ("bge_m3", "bge-m3"),
    ("audio_probe_multi", "hubert"), ("hubert", "hubert"), ("whisper", "whisper"), ("wavlm", "wavlm"),
    ("w2vbert", "w2v-bert"), ("emotion2vec", "emotion2vec"), ("voicequality", "voicequality"),
]


def family(name):
    for key, fam in FAMILY:
        if key in name:
            return fam
    return None


def greedy_family(xs, fams, sc, kind, max_iter):
    total, chosen, hist, used = np.zeros_like(xs[0]), [], [], {}
    for _ in range(max_iter):
        n = len(chosen) + 1
        cand = [i for i in range(len(xs)) if used.get(fams[i], i) == i]
        s, i = max((sc(decide((total + xs[i]) / n, kind)), i) for i in cand)
        total = total + xs[i]
        chosen.append(i)
        hist.append(s)
        used[fams[i]] = i
    k = int(np.argmax(hist)) + 1
    return chosen[:k], hist[k - 1], hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--max_iter", type=int, default=40)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gd, gt = load_gold(ROOT / "prepared/text/dev.jsonl"), load_gold(ROOT / "prepared/text/validation.jsonl")

    paths, seen = [], set()
    for r in ROOTS:  # 같은 이름은 앞 루트 것만 쓴다 (로컬 사본 우선)
        for d in sorted(r.glob("*")) if r.exists() else []:
            if d.name in seen or any(e in d.name for e in EXCLUDE):
                continue
            if (d / "val_probs_best.csv").exists() and (d / "test_probs_best.csv").exists():
                seen.add(d.name); paths.append(d)

    ref_d = load_probs(ROOT / "prepared/probs_cache/qwen25_14b_a1_ema_ev4/val_probs_best.csv")[0]
    ref_t = load_probs(ROOT / "prepared/probs_cache/qwen25_14b_a1_ema_ev4/test_probs_best.csv")[0]
    names, fams, dps, tps, skipped = [], [], [], [], []
    for d in paths:
        f = family(d.name)
        kd_, pd_ = load_probs(d / "val_probs_best.csv")
        kt_, pt_ = load_probs(d / "test_probs_best.csv")
        if f is None or kd_ != ref_d or kt_ != ref_t:
            skipped.append({"model": str(d), "reason": "family?" if f is None else "keys differ"}); continue
        names.append(d.name); fams.append(f); dps.append(pd_); tps.append(pt_)
    sd, st = Scorer(ref_d, gd), Scorer(ref_t, gt)
    single = [{"model": n, "family": f, "dev": sd(d >= 0.5), "test": st(t >= 0.5)} for n, f, d, t in zip(names, fams, dps, tps)]

    runs = {}
    for kind in ("prob", "logit"):
        ch, dev_s, hist = greedy_family([to_space(p, kind) for p in dps], fams, sd, kind, args.max_iter)
        w = Counter(ch)
        pred = decide(sum(w[i] * to_space(tps[i], kind) for i in w) / len(ch), kind)
        runs[kind] = {"weights": {f"{names[i]} ({fams[i]})": round(w[i] / len(ch), 4) for i in w}, "n_picks": len(ch),
                      "dev_score": dev_s, "test_score": st(pred), "test_empty": float((~pred.any(1)).mean()), "dev_curve": hist}
    sel = max(runs, key=lambda k: runs[k]["dev_score"])
    out = {"selected_kind": sel, "selected": runs[sel], "runs": runs, "single": sorted(single, key=lambda r: -r["dev"]),
           "skipped": skipped, "roots": [str(r) for r in ROOTS]}
    json.dump(out, open(args.out_dir / "test_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k in runs:
        print(k, json.dumps({x: runs[k][x] for x in ("weights", "dev_score", "test_score", "test_empty")}, ensure_ascii=False))
    print("selected", sel, "| candidates", len(names), "| skipped", len(skipped))


if __name__ == "__main__":
    main()
