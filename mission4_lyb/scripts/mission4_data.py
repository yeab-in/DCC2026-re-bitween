"""Mission 4 임계값 0.5 고정 평가 (파일 21). GPU 필요 없음, numpy 만 쓴다.

운영사무국 안내: 4-1/4-2 모두 Decision Threshold 는 0.5 로 고정이고 클래스별 임계값은 허용되지 않는다.
그래서 임계값을 고르지 않고 0.5 하나로만 Validation 점수를 잰다. (dev 는 쓰지 않는다.)
앙상블은 모델별 로짓 평균 후 확률로 바꾼 값을 0.5 와 비교한다 (= 로짓 평균이 0 이상인지와 같다).

top1 규칙(아무 증상도 0.5 를 못 넘으면 가장 높은 하나를 켜는 규칙)이 "0.5 고정"에 맞는지는 안내문에 없다.
그래서 top1 켠 경우/끈 경우를 둘 다 보여 준다. 어느 쪽을 쓸지는 팀이 정한다.

출력: 그룹마다 top1 켬/끔 두 줄.
  Val A, Val B, 마지막 step macro F1, 오심 F1 (마지막 step), 증상이 하나도 안 켜진 step 비율.
"""
import argparse
import os

import numpy as np

import eval_val as ev

OSHIM = ev.SYMPTOMS.index("오심")


def last_rows(D):
    """통화마다 마지막 step 의 행 번호."""
    return D["starts"] + D["n"] - 1


def f1_of(pred, gold):
    """증상 한 개의 F1."""
    tp = (pred & gold).sum()
    fp = (pred & ~gold).sum()
    fn = (~pred & gold).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def load_group(probs_dir, names):
    """그룹의 Validation 확률을 불러 로짓 평균한다."""
    Ds = [ev.load(os.path.join(probs_dir, f"{n}_val.npz")) for n in names]
    for d in Ds[1:]:
        if not ev.same_rows(Ds[0], d):
            raise SystemExit("확률 파일끼리 통화/step 순서가 달라서 합칠 수 없다")
    return Ds[0], ev.combine([d["probs"] for d in Ds], "로짓")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs_dir", required=True)
    ap.add_argument("--group", action="append", required=True)   # 이름:모델1,모델2 (여러 번)
    args = ap.parse_args()

    print(f"{'그룹':<10}{'top1':>5}{'Val A':>9}{'Val B':>9}{'macroF1':>9}{'오심F1':>8}{'무예측step':>11}")
    for g in args.group:
        name, models = g.split(":")
        D, p = load_group(args.probs_dir, models.split(","))
        rows, gold = last_rows(D), D["gold"][:, OSHIM]
        for top1 in (True, False):
            pred = ev.decode(p, 0.5, top1)
            empty = float((~pred.any(axis=1)).mean())
            print(f"{name:<10}{'켬' if top1 else '끔':>5}{ev.metric_A(D, pred):>9.4f}{ev.metric_B(D, pred):>9.4f}"
                  f"{ev.last_step_f1(D, pred)[2]:>9.4f}{f1_of(pred[rows][:, OSHIM], gold):>8.4f}{empty:>11.3f}")
    print("\n임계값은 전부 0.5. Validation 3,638통화 기준. 오심 정답 수가 적어서 오심 F1 은 흔들린다.")


if __name__ == "__main__":
    main()
