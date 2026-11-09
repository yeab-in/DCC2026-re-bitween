"""Mission 4 Validation 결과 확인 (파일 8). GPU 필요 없음, numpy만 쓴다.

학습이 끝난 모델의 Validation 확률 파일(make_probs.py --jsonl validation.jsonl)로 점수를 계산한다.
Validation은 학습에 쓰지 않고, 학습이 끝난 뒤 결과를 보는 용도로만 쓴다.

임계값은 dev 확률 파일에서 정한다 (모든 증상에 하나만, 0.10~0.90 중 A 점수가 가장 높은 값).
Validation에서 임계값을 다시 고르지 않고 dev에서 정한 값을 그대로 적용해서 점수만 잰다.
--dev 와 --val 에는 같은 모델을 같은 순서로 적는다.

모델 하나씩(단독)과 모델 2개 이상을 합친 모든 조합(평균, 로짓 평균)을 계산하고
dev 점수와 Validation 점수를 나란히 보여 준다. 합치는 방법은 ensemble_eval.py와 같다.
점수는 두 채점식을 둘 다 계산한다. 어느 쪽을 쓸지는 정하지 않는다.
  A: score.py / README 방식    B: PDF 문구를 그대로 읽은 방식(추정)
F1은 통화를 끝까지 들은 마지막 step만 모아서 계산한다.
"""
import argparse
import itertools
import os

import numpy as np

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
GRID = np.round(np.arange(0.10, 0.91, 0.05), 2)


def load(path):
    d = np.load(path, allow_pickle=False)
    n = d["n_utts"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    return dict(probs=d["probs"].astype(np.float64), gold=d["gold"].astype(bool), n=n, starts=starts,
                call_idx=d["call_idx"].astype(np.int64), step=d["step"].astype(np.int64),
                files=d["call_files"])


def same_rows(a, b):
    return (a["probs"].shape == b["probs"].shape and (a["call_idx"] == b["call_idx"]).all()
            and (a["step"] == b["step"]).all() and (a["files"] == b["files"]).all())


def decode(probs, thr, top1=True):
    pred = probs >= thr
    if top1:
        pred[np.arange(len(probs)), probs.argmax(axis=1)] = True      # 확률 1위 증상은 항상 낸다
    return pred


def metric_A(D, pred):
    g = D["gold"][D["call_idx"]]
    j = (pred & g).sum(1) / np.maximum((pred | g).sum(1), 1)
    return float((np.add.reduceat(j, D["starts"]) / D["n"]).mean())


def metric_B(D, pred):
    g = D["gold"][D["call_idx"]]
    s_def = np.add.reduceat((g | pred).astype(np.float64), D["starts"], axis=0)
    s_hit = np.add.reduceat((g & pred).astype(np.float64), D["starts"], axis=0)
    has = s_def > 0
    per_call = np.where(has, s_hit / np.maximum(s_def, 1), 0.0)
    cls = (per_call * has).sum(0) / np.maximum(has.sum(0), 1)
    return float(cls[has.sum(0) > 0].mean())


def last_step_f1(D, pred):
    """통화마다 마지막 step의 예측만 모아 증상별 F1, micro F1, macro F1을 구한다."""
    rows = D["starts"] + D["n"] - 1
    p, g = pred[rows], D["gold"]
    tp = (p & g).sum(0).astype(np.float64)
    fp = (p & ~g).sum(0).astype(np.float64)
    fn = (~p & g).sum(0).astype(np.float64)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    micro = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
    return f1, float(micro), float(f1[den > 0].mean())


def pick_thr(D, probs, top1):
    """dev에서 A 점수가 가장 높은 임계값을 고른다."""
    best_t, best_a = None, -1
    for t in GRID:
        a = metric_A(D, decode(probs, t, top1))
        if a > best_a:
            best_t, best_a = t, a
    return float(best_t), best_a


def logit_mean(plist):
    eps = 1e-6
    z = np.mean([np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))) for p in plist], axis=0)
    return 1 / (1 + np.exp(-z))


def combine(plist, how):
    if len(plist) == 1:
        return plist[0]
    return np.mean(plist, axis=0) if how == "평균" else logit_mean(plist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", nargs="+", required=True)     # dev 확률 파일들 (임계값을 정하는 데 쓴다)
    ap.add_argument("--val", nargs="+", required=True)     # Validation 확률 파일들 (같은 모델, 같은 순서)
    ap.add_argument("--no_top1", action="store_true")
    args = ap.parse_args()
    top1 = not args.no_top1
    if len(args.dev) != len(args.val):
        raise SystemExit("--dev 와 --val 의 파일 수가 달라서 모델을 짝지을 수 없다")

    dev = [load(p) for p in args.dev]
    val = [load(p) for p in args.val]
    names = [os.path.basename(p).replace("_dev.npz", "").replace(".npz", "") for p in args.dev]
    for n_, D in zip(names[1:], dev[1:]):
        if not same_rows(dev[0], D):
            raise SystemExit(f"dev의 {n_} 파일이 첫 파일과 통화/step 순서가 달라서 합칠 수 없다")
    for n_, V in zip(names[1:], val[1:]):
        if not same_rows(val[0], V):
            raise SystemExit(f"validation의 {n_} 파일이 첫 파일과 통화/step 순서가 달라서 합칠 수 없다")
    d0, v0 = dev[0], val[0]
    print(f"dev: 통화 {len(d0['n'])}개 / step {len(d0['probs'])}개   "
          f"Validation: 통화 {len(v0['n'])}개 / step {len(v0['probs'])}개   모델 {len(dev)}개")
    print(f"임계값은 dev에서 정해 Validation에 그대로 적용했다 (top1 규칙 {'켬' if top1 else '끔'})\n")

    rows = []
    for k in range(1, len(dev) + 1):
        for idx in itertools.combinations(range(len(dev)), k):
            label = "+".join(names[i] for i in idx)
            for how in (["단독"] if k == 1 else ["평균", "로짓"]):
                dp = combine([dev[i]["probs"] for i in idx], how)
                vp = combine([val[i]["probs"] for i in idx], how)
                thr, dev_a = pick_thr(d0, dp, top1)
                pred = decode(vp, thr, top1)
                f1, micro, macro = last_step_f1(v0, pred)
                rows.append(dict(label=label, how=how, thr=thr, dev_A=dev_a, A=metric_A(v0, pred),
                                 B=metric_B(v0, pred), micro=micro, macro=macro, f1=f1))

    rows.sort(key=lambda r: -r["A"])
    print(f"{'조합':<46}{'방식':<5}{'임계값':>6}{'dev A':>9}{'Val A':>9}{'Val B':>9}{'Val micro F1':>13}{'Val macro F1':>13}")
    for r in rows:
        print(f"{r['label']:<46}{r['how']:<5}{r['thr']:>6.2f}{r['dev_A']:>9.4f}{r['A']:>9.4f}{r['B']:>9.4f}"
              f"{r['micro']:>13.4f}{r['macro']:>13.4f}")

    allm = [r for r in rows if r["label"] == "+".join(names) and r["how"] in ("로짓", "단독")]
    if allm:
        r = allm[0]
        sup = v0["gold"].sum(0)
        print(f"\n[{r['label']} / {r['how']}] Validation 마지막 step 증상별 F1 (임계값 {r['thr']:.2f})")
        for i, s in enumerate(SYMPTOMS):
            print(f"  {s:<8}{r['f1'][i]:.4f}  (정답 {int(sup[i])})")
    print("\n주의: dev A와 Val A의 차이가 크면 dev에서 정한 임계값이 Validation에 안 맞는 것이다."
          " Val A 차이가 0.002~0.005 안쪽이면 노이즈 수준일 수 있다.")


if __name__ == "__main__":
    main()
