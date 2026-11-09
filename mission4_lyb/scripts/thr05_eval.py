"""정지 규칙별 4-2 계산.
규칙: 최소 m번째 step부터, 예측한 증상 목록이 연속 k번 같으면 멈춘다 (w step 평균 확률, 임계값 0.5).
4-2 = 멈춘 시점 macro F1 x 조기판단력, 조기판단력 = 0.5 + 0.5 x (1 - max(멈춘 step, 5) / 전체 step).
사용: python stop_rule.py --probs_dir DIR --suffix val --models a,b,c [--m 6 --k 3 --w 1 | --grid]
"""
import argparse, numpy as np, eval_val as ev

def smooth(Pm, w):
    if w == 1: return Pm
    c = np.cumsum(np.vstack([np.zeros((1, Pm.shape[1])), Pm]), axis=0)
    idx = np.arange(1, len(Pm) + 1); lo = np.maximum(idx - w, 0)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]

def load(probs_dir, suffix, models):
    D = {n: ev.load(f"{probs_dir}/{n}_{suffix}.npz") for n in models}; b = D[models[0]]
    for n in models[1:]:
        assert np.array_equal(D[n]["call_idx"], b["call_idx"]) and np.array_equal(D[n]["step"], b["step"]), n
    ci, st = np.asarray(b["call_idx"]), np.asarray(b["step"])
    pr = np.mean([np.asarray(D[n]["probs"]) for n in models], axis=0)      # 확률 평균 앙상블
    G = np.asarray(b["gold"]) > 0.5
    o = np.lexsort((st, ci)); cs = ci[o]
    bd = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
    return [(cs[bd[k]], pr[o[bd[k]:bd[k + 1]]]) for k in range(len(bd) - 1)], G

def run(calls, G, m, k, w):
    tp = np.zeros(9); fp = np.zeros(9); fn = np.zeros(9); early = []
    for cid, Pm in calls:
        pm = smooth(Pm, w) >= 0.5; n = len(Pm); s = n; any_ = pm.any(1)
        for t in range(max(m - 1, k - 1), n):
            if any_[t] and all((pm[t - j] == pm[t]).all() for j in range(1, k)):
                s = t + 1; break
        p, g = pm[s - 1], G[cid]
        tp += p & g; fp += p & ~g; fn += ~p & g
        early.append(0.5 + 0.5 * (1 - min(max(s, 5), n) / n))
    f1 = float(np.mean(2 * tp / np.maximum(2 * tp + fp + fn, 1))); e = float(np.mean(early))
    return f1 * e, f1, e

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs_dir", required=True); ap.add_argument("--suffix", default="val")
    ap.add_argument("--models", required=True)
    ap.add_argument("--m", type=int, default=6); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--w", type=int, default=1); ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    calls, G = load(a.probs_dir, a.suffix, a.models.split(","))
    b = run(calls, G, 7, 1, 1)
    print(f"기준 (m=7,k=1,w=1): 4-2 {b[0]:.4f} | 멈춘 시점 macro F1 {b[1]:.4f} | 조기판단력 {b[2]:.4f}")
    if a.grid:
        res = sorted(((run(calls, G, m, k, w), (m, k, w)) for m in (5, 6, 7, 8, 9, 10, 12)
                      for k in (1, 2, 3) for w in (1, 2, 3)), key=lambda x: -x[0][0])
        for (sc, f1, e), (m, k, w) in res[:10]:
            print(f"m={m:2d} k={k} w={w} | 4-2 {sc:.4f} | macro F1 {f1:.4f} | 조기판단력 {e:.4f} | 기준 대비 {sc - b[0]:+.4f}")
    else:
        r = run(calls, G, a.m, a.k, a.w)
        print(f"규칙 (m={a.m},k={a.k},w={a.w}): 4-2 {r[0]:.4f} | 멈춘 시점 macro F1 {r[1]:.4f} | 조기판단력 {r[2]:.4f} | 기준 대비 {r[0] - b[0]:+.4f}")
