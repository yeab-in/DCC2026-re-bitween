"""Mission 4 증상별 임계값 찾기 (파일 5). GPU 필요 없음, numpy만 쓴다.

make_probs.py가 만든 .npz에서 증상 9개 각각의 임계값을 따로 정한다.
dev를 통화 단위로 K등분해서 (K-1)조각으로 임계값을 정하고 남은 1조각으로 점수를 확인한다.
정한 곳에서 그대로 점수를 재면 실제보다 높게 나오기 때문이다.

채점식이 두 가지로 읽혀서 둘 다 계산한다. 어느 쪽을 쓸지는 이 파일이 정하지 않는다.
  A) score.py / README 방식: 순간마다 클래스를 평균 -> 순간 평균 -> 샘플 평균
  B) PDF 문구를 그대로 읽은 방식(추정): 클래스별로 순간 평균 -> 샘플 평균 -> 마지막에 클래스 평균
     (정답에도 예측에도 없는 순간은 A와 같이 제외한다)
"""
import argparse
import json

import numpy as np

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
GRID = np.round(np.arange(0.10, 0.91, 0.05), 2)     # 후보 임계값


def load(path):
    d = np.load(path, allow_pickle=False)
    n = d["n_utts"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    assert (d["call_idx"][starts] == np.arange(len(n))).all()
    return dict(probs=d["probs"], gold=d["gold"].astype(bool), n=n, starts=starts,
                call_idx=d["call_idx"].astype(np.int64))


def subset(D, calls):
    """통화 번호 목록 calls만 남긴 새 데이터를 만든다."""
    calls = np.sort(calls)
    rows = np.concatenate([np.arange(D["starts"][c], D["starts"][c] + D["n"][c]) for c in calls])
    n = D["n"][calls]
    return dict(probs=D["probs"][rows], gold=D["gold"][calls], n=n,
                starts=np.concatenate([[0], np.cumsum(n)[:-1]]),
                call_idx=np.repeat(np.arange(len(calls)), n))


def decode(probs, thr_vec, top1=True):
    """증상마다 자기 임계값을 쓴다. top1이면 확률 1위 증상은 항상 낸다."""
    pred = probs >= thr_vec[None, :]
    if top1:
        pred[np.arange(len(probs)), probs.argmax(axis=1)] = True
    return pred


def metric_A(D, pred):
    """score.py 방식 (4-1)."""
    g = D["gold"][D["call_idx"]]
    j = (pred & g).sum(1) / np.maximum((pred | g).sum(1), 1)
    return float((np.add.reduceat(j, D["starts"]) / D["n"]).mean())


def metric_B(D, pred):
    """PDF 문구를 그대로 읽은 방식(추정). 클래스별 순간 평균 -> 샘플 평균 -> 클래스 평균."""
    g = D["gold"][D["call_idx"]]
    defined = (g | pred).astype(np.float64)       # 이 클래스가 정답이거나 예측된 순간
    hit = (g & pred).astype(np.float64)
    s_def = np.add.reduceat(defined, D["starts"], axis=0)    # (통화, 9)
    s_hit = np.add.reduceat(hit, D["starts"], axis=0)
    has = s_def > 0
    per_call = np.where(has, s_hit / np.maximum(s_def, 1), 0.0)
    cls = (per_call * has).sum(0) / np.maximum(has.sum(0), 1)   # 클래스별 샘플 평균
    return float(cls[has.sum(0) > 0].mean())


METRICS = {"A (score.py)": metric_A, "B (PDF 문구 해석)": metric_B}


def tune_global(D, metric, top1):
    """모든 증상에 같은 임계값 하나를 쓸 때의 최선."""
    best_s, best_t = -1, None
    for v in GRID:
        t = np.full(9, v)
        s = metric(D, decode(D["probs"], t, top1))
        if s > best_s:
            best_s, best_t = s, t
    return best_t, best_s


def tune_per_class(D, metric, top1, init, passes=3):
    """증상 하나씩 임계값을 바꿔 보며 점수가 오르면 채택하는 일을 몇 바퀴 반복한다."""
    thr = init.copy()
    best = metric(D, decode(D["probs"], thr, top1))
    for _ in range(passes):
        improved = False
        for c in range(9):
            for v in GRID:
                if v == thr[c]:
                    continue
                t = thr.copy()
                t[c] = v
                s = metric(D, decode(D["probs"], t, top1))
                if s > best + 1e-9:
                    best, thr, improved = s, t, True
        if not improved:
            break
    return thr, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_top1", action="store_true")      # 확률 1위 증상 항상 포함 규칙을 끈다
    ap.add_argument("--save_json", default="")
    args = ap.parse_args()
    top1 = not args.no_top1

    D = load(args.probs)
    C = len(D["n"])
    perm = np.random.default_rng(args.seed).permutation(C)
    folds = np.array_split(perm, args.folds)
    print(f"통화 {C}개, {args.folds}등분 교차 확인 (top1 규칙 {'켬' if top1 else '끔'})\n")

    result = {}
    for name, metric in METRICS.items():
        g_scores, p_scores = [], []
        for k in range(args.folds):
            test = subset(D, folds[k])
            train = subset(D, np.concatenate([folds[i] for i in range(args.folds) if i != k]))
            tg, _ = tune_global(train, metric, top1)
            tp, _ = tune_per_class(train, metric, top1, tg)
            g_scores.append(metric(test, decode(test["probs"], tg, top1)))
            p_scores.append(metric(test, decode(test["probs"], tp, top1)))
        g, p = np.array(g_scores), np.array(p_scores)
        gain = p - g
        print(f"[{name}]  (남겨 둔 조각에서 잰 점수)")
        print(f"    임계값 하나만 쓸 때   : {g.mean():.4f}")
        print(f"    증상별 임계값         : {p.mean():.4f}   차이 {gain.mean():+.4f}")
        print(f"    조각별 차이           : " + " ".join(f"{x:+.4f}" for x in gain)
              + f"   (플러스 {int((gain > 0).sum())}/{args.folds}조각)")

        # 참고용: dev 전체로 정한 임계값 (이 값의 점수는 정한 곳에서 잰 것이라 실제보다 높다)
        tg_all, sg_all = tune_global(D, metric, top1)
        tp_all, sp_all = tune_per_class(D, metric, top1, tg_all)
        print(f"    dev 전체로 정한 임계값 (같은 데이터에서 잰 점수, 실제보다 높게 나옴)")
        print(f"      하나만: {tg_all[0]:.2f} -> {sg_all:.4f} / 증상별 -> {sp_all:.4f}")
        print("      " + "  ".join(f"{s}:{t:.2f}" for s, t in zip(SYMPTOMS, tp_all)) + "\n")
        result[name] = {"global": float(tg_all[0]),
                        "per_class": {s: float(t) for s, t in zip(SYMPTOMS, tp_all)},
                        "heldout_global": float(g.mean()), "heldout_per_class": float(p.mean())}

    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("저장:", args.save_json)


if __name__ == "__main__":
    main()
