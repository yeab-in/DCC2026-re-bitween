"""Mission 4 증상별 점검, 임계값 0.5 고정 (파일 22). GPU 필요 없음, numpy 만 쓴다.

임계값 0.5 에서 어느 증상이 "확률이 낮게 눌려서" 거의 안 켜지는지 본다.
통화마다 마지막 step 의 예측을 정답과 비교해서 증상별로 낸다.
  F1, 정밀도(P), 재현율(R), 예측 수 / 정답 수.
예측 수가 정답 수보다 훨씬 작으면 그 증상은 0.5 를 못 넘고 있는 것이다 (재현율이 낮다).
그룹은 --group 이름:모델1,모델2 로 여러 번 줄 수 있고, 모델이 여러 개면 로짓 평균이다.
top1 규칙은 --top1 on/off 로 고른다 (기본 on).
"""
import argparse
import os

import numpy as np

import eval_val as ev


def last_rows(D):
    """통화마다 마지막 step 의 행 번호."""
    return D["starts"] + D["n"] - 1


def prf(pred, gold):
    """증상 한 개의 (F1, 정밀도, 재현율)."""
    tp = int((pred & gold).sum())
    fp = int((pred & ~gold).sum())
    fn = int((~pred & gold).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * tp / max(2 * tp + fp + fn, 1)
    return f, p, r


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
    ap.add_argument("--group", action="append", required=True)
    ap.add_argument("--top1", choices=["on", "off"], default="on")
    args = ap.parse_args()
    top1 = args.top1 == "on"

    tables = {}
    for g in args.group:
        name, models = g.split(":")
        D, p = load_group(args.probs_dir, models.split(","))
        rows = last_rows(D)
        pred, gold = ev.decode(p, 0.5, top1)[rows], D["gold"]      # 정답은 통화당 한 줄
        tables[name] = [prf(pred[:, j], gold[:, j]) + (int(pred[:, j].sum()), int(gold[:, j].sum()))
                        for j in range(len(ev.SYMPTOMS))]

    print(f"임계값 0.5 / top1 {args.top1} / 통화마다 마지막 step\n")
    for name, t in tables.items():
        print(f"== {name}")
        print(f"  {'증상':<8}{'F1':>7}{'P':>7}{'R':>7}{'예측수':>8}{'정답수':>8}")
        for sym, (f, pr, rc, npred, ngold) in zip(ev.SYMPTOMS, t):
            print(f"  {sym:<8}{f:>7.3f}{pr:>7.3f}{rc:>7.3f}{npred:>8d}{ngold:>8d}")
        print(f"  {'macro':<8}{np.mean([x[0] for x in t]):>7.3f}")
        print()


if __name__ == "__main__":
    main()
