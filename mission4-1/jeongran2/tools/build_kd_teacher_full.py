"""train+dev 최종 재학습용 KD 교사 확률을 만든다.

- train 통화: 기존 2-fold 교사의 OOF 예측 (각 fold의 train_probs_best.csv = 그 fold가 학습하지 않은 절반).
- dev 통화: 두 fold 교사 모두 dev를 학습하지 않았으므로 두 교사의 dev 예측(val_probs_best.csv) 평균.
결과: out_dir/train_probs_best.csv (train+dev 전체, step 1..N) 와 spec json (models=[out_dir], w=[1], kind=prob).

사용: python tools/build_kd_teacher_full.py --spec E:/Mission4_ckpt/kd_teacher_klue_spec.json --out_dir D:/Mission4_ckpt/kd_teacher_klue_full
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score import SYMPTOM_CLASSES  # noqa: E402

COLS = [f"p_{c}" for c in SYMPTOM_CLASSES]


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return {(r["label_file"], int(r["step"])): np.array([float(r[c]) for c in COLS]) for r in csv.DictReader(f)}


def n_steps(jsonl):
    return {json.loads(l)["label_file"]: len(json.loads(l)["utterances"]) for l in open(jsonl, encoding="utf-8")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()
    spec = json.load(open(args.spec, encoding="utf-8"))
    assert spec["kind"] == "prob" and all(w == 1 for w in spec["w"]), spec
    tr, dv = n_steps(ROOT / "prepared/text/train.jsonl"), n_steps(ROOT / "prepared/text/dev.jsonl")

    oof, devp = {}, []
    for m in spec["models"]:
        t = read(Path(m) / "train_probs_best.csv")
        assert not (t.keys() & oof.keys()), f"{m}: fold OOF가 겹친다"
        oof.update(t)
        devp.append(read(Path(m) / "val_probs_best.csv"))
    want_tr = {(n, s) for n, k in tr.items() for s in range(1, k + 1)}
    want_dv = {(n, s) for n, k in dv.items() for s in range(1, k + 1)}
    assert oof.keys() == want_tr, f"train OOF 누락/초과 {len(want_tr ^ oof.keys())}"
    for d in devp:
        assert d.keys() == want_dv, "dev 예측 누락/초과"
    dev = {k: np.mean([d[k] for d in devp], 0) for k in want_dv}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "train_probs_best.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label_file", "step"] + COLS)
        for (n, s), p in sorted({**oof, **dev}.items()):
            w.writerow([n, s] + [f"{v:.6f}" for v in p])
    json.dump({"models": [str(args.out_dir)], "w": [1], "kind": "prob",
               "source": str(args.spec), "note": "train=2-fold OOF, dev=두 fold 교사 dev 예측 평균"},
              open(args.out_dir / "spec.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"train {len(oof)} rows + dev {len(dev)} rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
