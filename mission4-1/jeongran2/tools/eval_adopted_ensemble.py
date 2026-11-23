"""채택 앙상블(tools/ensemble_adopted.json)의 test(Validation) 4-1 평가. 구성·가중치는 dev에서 이미 정했고 여기서는 한 번 평가만 한다.

결합: 확률 평균, 모델 가중치 = picks / Σpicks. 판정은 평균 확률 >= 0.5 (고정).
입력: 각 멤버 폴더의 test_probs_best.csv. 출력: out_dir/mission4-1_test.csv, out_dir/test_metrics.json.

사용: python tools/eval_adopted_ensemble.py --spec tools/ensemble_adopted.json --out_dir ckpt/ens_final
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ensemble_dev_test import C, Scorer, load_gold, load_probs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, default=ROOT / "tools/ensemble_adopted.json")
    ap.add_argument("--test", type=Path, default=ROOT / "prepared/text/validation.jsonl")
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))

    keys, ps, w, members = None, [], [], []
    for m in spec["members"]:
        d = Path(m["dir"]) if Path(m["dir"]).is_absolute() else ROOT / m["dir"]
        k, p = load_probs(d / "test_probs_best.csv")
        assert keys is None or k == keys, m["name"]  # 모든 멤버의 (label_file, step) 순서가 같아야 한다
        keys = k
        ps.append(p); w.append(m["picks"])
    w = np.array(w, float) / sum(w)
    prob = np.tensordot(w, np.stack(ps), axes=1)
    pred = prob >= spec["threshold"]

    sc = Scorer(keys, load_gold(args.test))
    res = {"test_score": float(sc(pred)), "test_empty": float((pred.sum(1) == 0).mean()), "n_steps": len(keys),
           "members": [{"name": m["name"], "weight": float(x), "test_score_single": float(sc(p >= spec["threshold"]))}
                       for m, x, p in zip(spec["members"], w, ps)]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "test_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(args.out_dir / "mission4-1_test.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["label_file", "step", "symptom"])
        for (lf, t), row in zip(keys, pred):
            wr.writerow([lf, t, ";".join(c for c, q in zip(C, row) if q)])
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
