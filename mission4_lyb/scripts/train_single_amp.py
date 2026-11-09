"""Mission 4 증상별 모델 조합 선택 점검 (파일 13). GPU 필요 없음, numpy + scipy만 쓴다.

질문: 증상마다 잘하는 모델 조합이 따로 있다면, 증상별로 조합을 골라 쓰는 게 "모델 전부 평균"보다 나은가?
방법:
  1) 후보 = 모델의 모든 부분집합(비어 있지 않은 것). 합치는 방식은 로짓 평균이다.
  2) 증상마다 AUC(임계값과 무관한 점수)가 가장 높은 부분집합을 고른다.
     단, "전부 평균"보다 AUC가 --min_gain 이상 높을 때만 바꾼다. 작은 차이는 우연일 수 있어서다.
  3) 고른 조합으로 증상별 확률을 만들어 9열을 합치고, 임계값 하나와 top-1 규칙으로 A 점수를 잰다.
공정한 확인(교차 확인): dev 통화를 K조각으로 나눈다. 한 조각을 빼고 나머지로 "조합과 임계값"을 고른 뒤,
  빼 둔 조각의 점수를 잰다. 조합을 고른 데이터에서 점수를 재면 실제보다 높게 나오기 때문이다.
  조각마다 "전부 평균"과 점수를 비교해서 몇 조각에서 이득인지 센다 (per_class_thr.py와 같은 방식).
마지막으로 dev 전체로 조합을 고르고 Validation에 그대로 적용해서 점수를 잰다 (Validation은 고르는 데 쓰지 않는다).
점수: A = score.py/README 방식, B = PDF 문구를 읽은 방식(추정). 어느 쪽이 공식인지는 확정되지 않아 둘 다 계산한다.
--dev 와 --val 에는 같은 모델을 같은 순서로 적는다.
"""
import argparse
import itertools
import os

import numpy as np
from scipy.stats import rankdata

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
GRID = np.round(np.arange(0.10, 0.91, 0.05), 2)


# ---------------------------------------------------------------- 읽기 / 채점 (eval_val.py와 같은 식)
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
    """D 안에서 A 점수가 가장 높은 임계값 하나를 고른다."""
    scores = [metric_A(D, decode(probs, t, top1)) for t in GRID]
    return float(GRID[int(np.argmax(scores))])


def auc(score, pos):
    """순위 합(Mann-Whitney)으로 AUC를 구한다. 양성/음성이 없으면 0.5."""
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------- 통화 일부만 떼어 내기
def take_calls(D, call_mask):
    """call_mask가 True인 통화들만 남긴 데이터 사전과 행 마스크를 돌려준다."""
    row_mask = call_mask[D["call_idx"]]
    n = D["n"][call_mask]
    remap = np.cumsum(call_mask) - 1
    sub = dict(gold=D["gold"][call_mask], n=n, starts=np.concatenate([[0], np.cumsum(n)[:-1]]),
               call_idx=remap[D["call_idx"][row_mask]])
    return sub, row_mask


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------- 조합 선택
def subset_logits(logits_list, subsets):
    """부분집합마다 모델 로짓 평균을 미리 계산해 둔다. 반환: (부분집합 수, 행, 9) float32."""
    return np.stack([np.mean([logits_list[i] for i in s], axis=0) for s in subsets]).astype(np.float32)


def choose(SL, gold_rows, rows, full_idx, min_gain):
    """rows(행 번호)에서 증상마다 AUC가 가장 높은 부분집합을 고른다. 반환: 증상별 부분집합 번호, AUC 표."""
    S, C = SL.shape[0], SL.shape[2]
    T = np.zeros((S, C))
    for s in range(S):
        for c in range(C):
            T[s, c] = auc(SL[s, rows, c], gold_rows[rows, c])
    pick = []
    for c in range(C):
        best = int(np.argmax(T[:, c]))
        pick.append(best if T[best, c] >= T[full_idx, c] + min_gain else full_idx)   # 이득이 작으면 전부 평균 유지
    return pick, T


def assemble(SL, pick):
    """증상 c의 확률 = 고른 부분집합 pick[c]의 로짓 평균. 9열을 합쳐 (행, 9) 확률을 만든다."""
    return sigmoid(np.stack([SL[pick[c], :, c] for c in range(len(pick))], axis=1).astype(np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_gain", type=float, default=0.002)     # 전부 평균보다 AUC가 이만큼 높아야 조합을 바꾼다
    ap.add_argument("--auc_rows", choices=["last", "all"], default="last")   # AUC를 마지막 step 행으로 볼지, 모든 step 행으로 볼지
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
    M, C = len(dev), len(SYMPTOMS)
    subsets = [s for k in range(1, M + 1) for s in itertools.combinations(range(M), k)]
    full_idx = len(subsets) - 1                                   # 마지막 부분집합 = 모델 전부
    sname = lambda s: "+".join(names[i] for i in subsets[s])
    print(f"모델 {M}개 / 부분집합 {len(subsets)}개 / dev 통화 {len(d0['n'])}개 / Validation 통화 {len(v0['n'])}개 / "
          f"{args.folds}등분 교차 확인 / AUC 행 {args.auc_rows} / min_gain {args.min_gain} (top1 규칙 {'켬' if top1 else '끔'})")
    SLd = subset_logits([logit(D["probs"]) for D in dev], subsets)
    SLv = subset_logits([logit(V["probs"]) for V in val], subsets)
    gold_rows = d0["gold"][d0["call_idx"]]
    last_rows = np.zeros(len(gold_rows), dtype=bool)
    last_rows[d0["starts"] + d0["n"] - 1] = True

    def sel_rows(row_mask):
        return np.where(row_mask & last_rows)[0] if args.auc_rows == "last" else np.where(row_mask)[0]

    # ---- 1) dev 교차 확인: 조각 밖 통화에서 "증상별 선택"과 "전부 평균"을 비교
    C_n = len(d0["n"])
    perm = np.random.default_rng(args.seed).permutation(C_n)
    fold_of = np.zeros(C_n, dtype=np.int64)
    for k, part in enumerate(np.array_split(perm, args.folds)):
        fold_of[part] = k
    print(f"\n[1] dev 교차 확인 (조각 밖 통화의 A 점수)")
    print(f"{'조각':<5}{'전부 평균 A':>12}{'증상별 선택 A':>14}{'차이':>9}{'바뀐 증상 수':>12}")
    diffs, changed_all = [], np.zeros(C, dtype=int)
    for k in range(args.folds):
        tr_call, te_call = fold_of != k, fold_of == k
        tr_sub, tr_row = take_calls(d0, tr_call)
        te_sub, te_row = take_calls(d0, te_call)
        pick, _ = choose(SLd, gold_rows, sel_rows(tr_row), full_idx, args.min_gain)
        base_all, sel_all = sigmoid(SLd[full_idx].astype(np.float64)), assemble(SLd, pick)
        thr_b = pick_thr(tr_sub, base_all[tr_row], top1)
        thr_s = pick_thr(tr_sub, sel_all[tr_row], top1)
        a_b = metric_A(te_sub, decode(base_all[te_row], thr_b, top1))
        a_s = metric_A(te_sub, decode(sel_all[te_row], thr_s, top1))
        nch = sum(p != full_idx for p in pick)
        changed_all += np.array([p != full_idx for p in pick], dtype=int)
        diffs.append(a_s - a_b)
        print(f"{k:<5}{a_b:>12.4f}{a_s:>14.4f}{a_s - a_b:>+9.4f}{nch:>12}")
    plus = sum(d > 0 for d in diffs)
    print(f"조각 평균 차이 {np.mean(diffs):+.4f} (플러스 {plus}/{args.folds}조각)")
    print("증상별로 조합이 바뀐 조각 수: " + " ".join(f"{s}:{c}" for s, c in zip(SYMPTOMS, changed_all)))

    # ---- 2) dev 전체로 조합을 고르고 Validation에 적용
    pick, T = choose(SLd, gold_rows, sel_rows(np.ones(len(gold_rows), dtype=bool)), full_idx, args.min_gain)
    print(f"\n[2] dev 전체로 고른 조합 (AUC는 dev, {args.auc_rows} 행 기준)")
    print(f"{'증상':<8}{'전부 평균 AUC':>13}{'고른 조합 AUC':>14}  고른 조합")
    for c, s in enumerate(SYMPTOMS):
        label = "(전부 평균 유지)" if pick[c] == full_idx else sname(pick[c])
        print(f"{s:<8}{T[full_idx, c]:>13.4f}{T[pick[c], c]:>14.4f}  {label}")
    base_d, sel_d = sigmoid(SLd[full_idx].astype(np.float64)), assemble(SLd, pick)
    base_v, sel_v = sigmoid(SLv[full_idx].astype(np.float64)), assemble(SLv, pick)
    thr_b, thr_s = pick_thr(d0, base_d, top1), pick_thr(d0, sel_d, top1)
    out = {}
    for name, pv, thr in (("전부 평균", base_v, thr_b), ("증상별 선택", sel_v, thr_s)):
        pred = decode(pv, thr, top1)
        f1, micro, macro = last_step_f1(v0, pred)
        out[name] = dict(thr=thr, A=metric_A(v0, pred), B=metric_B(v0, pred), micro=micro, macro=macro, f1=f1)
    print(f"\n[3] Validation (임계값은 dev에서 정해 그대로 적용)")
    print(f"{'방법':<12}{'임계값':>6}{'Val A':>9}{'Val B':>9}{'micro F1':>10}{'macro F1':>10}")
    for name, r in out.items():
        print(f"{name:<12}{r['thr']:>6.2f}{r['A']:>9.4f}{r['B']:>9.4f}{r['micro']:>10.4f}{r['macro']:>10.4f}")
    print("\nValidation 마지막 step 증상별 F1")
    print(f"{'증상':<8}{'전부 평균':>10}{'증상별 선택':>12}")
    for c, s in enumerate(SYMPTOMS):
        print(f"{s:<8}{out['전부 평균']['f1'][c]:>10.4f}{out['증상별 선택']['f1'][c]:>12.4f}")
    print("\n주의: 차이가 0.002~0.005 안쪽이면 노이즈 수준일 수 있다. [1]에서 조각마다 플러스인지를 먼저 보라."
          " [3]은 Validation 한 번의 결과이고, Validation으로 조합을 다시 고르지 않았다.")


if __name__ == "__main__":
    main()
