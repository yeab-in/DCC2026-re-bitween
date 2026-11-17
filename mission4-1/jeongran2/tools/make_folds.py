"""증류 교사용 OOF 분할: prepared/text/train.jsonl을 통화 단위로 K개로 나눈다 (dev·Validation은 건드리지 않는다).

train_fold{k}.jsonl  = k번 fold 통화 (교사 k가 예측할 통화, 교사 k의 학습에는 쓰지 않는다)
train_notfold{k}.jsonl = 나머지 통화 (교사 k의 학습 데이터)
통화 순서를 seed로 섞은 뒤 차례로 나눈다. 라벨을 보지 않는다.

사용: python tools/make_folds.py --k 2 --seed 0
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "prepared/text/train.jsonl")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    lines = open(args.train, encoding="utf-8").read().splitlines()
    fold = np.random.default_rng(args.seed).permutation(len(lines)) % args.k
    for k in range(args.k):
        for name, sel in ((f"train_fold{k}.jsonl", fold == k), (f"train_notfold{k}.jsonl", fold != k)):
            out = args.train.parent / name
            out.write_text("\n".join(l for l, s in zip(lines, sel) if s) + "\n", encoding="utf-8")
            print(out, int(sel.sum()))


if __name__ == "__main__":
    main()
