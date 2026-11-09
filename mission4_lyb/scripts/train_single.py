"""Mission 4 4-1 / 4-2 동시 평가, 임계값 0.5 고정 (파일 24). GPU 필요 없음, numpy 만 쓴다.

Validation 확률(.npz) 하나 이상을 로짓 평균해서 한 표에 4-1 과 4-2 점수를 같이 낸다.

[4-1] 매 step 에서 0.5 로 판정한 예측의 점수.
  Val A  : step 마다 Jaccard 를 구해 통화 평균 (score.py 방식)
  Val B  : 증상별 F1 을 step 마다 구하고 평균 (PDF 문구에 가까운 쪽, 증상 먼저 평균)
  마지막step macroF1 : 통화의 마지막 step 예측으로 잰 증상별 F1 의 평균

[4-2] 멈추는 규칙을 적용해서 통화마다 멈춘 step 의 예측으로 잰 점수.
  *** 가정 *** 안내문은 "중단 판단 기준값도 0.5" 라고만 했고 어떤 값과 비교하는지는 말하지 않았다.
  여기서는 "증상 중 하나라도 확률이 0.5 이상이면 그 step 에서 멈춘다" 로 가정한다 (--rule any).
  멈추지 않으면 마지막 step 까지 간다. --min_step 으로 이 step 이전에는 멈추지 않게 할 수 있다.
  전체 길이는 멈추는 판단에 쓰지 않는다. 점수를 매길 때만 쓴다(조기판단력 식에 들어가므로).
  조기판단력 = 0.5 + 0.5 * (1 - max(멈춘 조각 수, 5) / 전체 조각 수)   (통화마다 구해 평균)
  4-2 성능 = (멈춘 step 예측으로 잰 macro F1) x (조기판단력 평균)
  macro F1 은 증상별로 통화 전체에 대해 F1 을 구해 평균한다. 통화별 F1 평균 방식인지는 확인이 필요하다.
  조각 수는 발화 조각 개수(step 번호)로 센다. 통화 시간 기준인지는 확인이 필요하다.
top1 규칙(아무 증상도 0.5 를 못 넘으면 가장 높은 하나를 켜는 규칙)은 --top1 on/off 로 고른다.
  멈춘 통화는 이미 증상이 켜져 있어서 영향이 없고, 끝까지 간 통화의 마지막 step 에만 영향을 준다.
"""
import argparse
import os

import numpy as np

import eval_val as ev


def f1_per_class(pred, gold):
    """증상별 F1 (행 = 통화 또는 step, 열 = 증상)."""
    tp = (pred & gold).sum(axis=0)
    fp = (pred & ~gold).sum(axis=0)
    fn = (~pred & gold).sum(axis=0)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def load_group(probs_dir, names):
    """그룹의 Validation 확률을 불러 로짓 평균한다."""
    Ds = [ev.load(os.path.join(probs_dir, f"{n}_val.npz")) for n in names]
    for d in Ds[1:]:
        if not ev.same_rows(Ds[0], d):
            raise SystemExit("확률 파일끼리 통화/step 순서가 달라서 합칠 수 없다")
    return Ds[0], ev.combine([d["probs"] for d in Ds], "로짓")


def stop_steps(D, p, min_step):
    """통화마다 멈춘 step 번호(1부터). 규칙: 증상 하나라도 확률 >= 0.5 이면 멈춘다. 없으면 마지막 step."""
    stops = np.empty(len(D["n"]), dtype=int)
    for c in range(len(D["n"])):
        s, n = D["starts"][c], D["n"][c]
        hit = np.nonzero(p[s:s + n].max(axis=1) >= 0.5)[0]
        hit = hit[hit + 1 >= min_step]               # min_step 이전에는 멈추지 않는다
        stops[c] = (hit[0] + 1) if len(hit) else n
    return stops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs_dir", required=True)
    ap.add_argument("--group", action="append", required=True)   # 이름:모델1,모델2 (여러 번)
    ap.add_argument("--top1", choices=["on", "off"], default="on")
    ap.add_argument("--min_step", type=int, default=1)
    args = ap.parse_args()
    top1 = args.top1 == "on"

    print(f"임계값 0.5 / top1 {args.top1} / 멈춤 규칙 any(증상 하나라도 >= 0.5) / min_step {args.min_step}\n")
    print(f"{'그룹':<10}| {'Val A':>7}{'Val B':>8}{'macroF1':>9} | {'멈춤비율':>8}{'평균위치':>8}{'조기판단력':>10}{'macroF1':>9}{'4-2 성능':>10}")
    for g in args.group:
        name, models = g.split(":")
        D, p = load_group(args.probs_dir, models.split(","))
        gold = D["gold"]
        pred = ev.decode(p, 0.5, top1)

        last = D["starts"] + D["n"] - 1
        a, b = ev.metric_A(D, pred), ev.metric_B(D, pred)
        m41 = float(f1_per_class(pred[last], gold).mean())

        stops = stop_steps(D, p, args.min_step)
        rows = D["starts"] + stops - 1
        m42 = float(f1_per_class(pred[rows], gold).mean())
        early = float((0.5 + 0.5 * (1 - np.maximum(stops, 5) / D["n"])).clip(0.5, 1.0).mean())
        stopped = float((stops < D["n"]).mean())
        pos = float((stops / D["n"]).mean())
        print(f"{name:<10}| {a:>7.4f}{b:>8.4f}{m41:>9.4f} | {stopped:>8.3f}{pos:>8.3f}{early:>10.4f}{m42:>9.4f}{m42 * early:>10.4f}")

    print("\n평균위치 = 멈춘 step / 전체 step 의 평균 (작을수록 일찍 멈춘다). Validation 3,638통화 기준.")
    print("4-2 규칙·macro F1 계산 방식·조각 수 기준은 가정이다. 공식 정의가 확인되면 맞춰 고친다.")


if __name__ == "__main__":
    main()
