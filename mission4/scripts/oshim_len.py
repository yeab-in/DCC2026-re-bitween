"""Mission 4 오심 오류 분석 (파일 9). GPU 필요 없음, numpy + scikit-learn만 쓴다.

make_probs.py가 만든 dev 확률(.npz) 여러 개와 dev.jsonl(원문)을 받아서
"오심이 왜 낮은가"를 숫자로 확인한다. 모델은 쓰지 않는다. 판단은 보는 사람이 한다.

기준은 마지막 step(통화를 끝까지 들은 시점)의 확률이다. 모델 여러 개는 로짓 평균으로 합친다.
--tail 을 주면 6번(놓친 통화 샘플)에서 통화의 앞쪽이 아니라 뒤쪽 발화를 보여 준다.
"""
import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
OSHIM = SYMPTOMS.index("오심")
TAG = {0: "[119]", 1: "[신고자]"}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def prf(pred, gold):
    """pred, gold: 불리언 배열 (통화마다 한 칸). 정밀도, 재현율, F1."""
    tp = float((pred & gold).sum())
    fp = float((pred & ~gold).sum())
    fn = float((~pred & gold).sum())
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return pr, rc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)   # dev npz 여러 개 (같은 순서)
    ap.add_argument("--jsonl", required=True)               # dev.jsonl
    ap.add_argument("--thr", type=float, default=0.35)      # 구토 유무별 재현율, 샘플 추출에 쓰는 임계값
    ap.add_argument("--keywords", nargs="+", default=["메스꺼", "울렁", "구역", "토할", "토하", "속이"])
    ap.add_argument("--n_show", type=int, default=8)        # 놓친 통화 샘플 수
    ap.add_argument("--n_utts", type=int, default=10)       # 샘플마다 몇 개 발화를 보여 줄지
    ap.add_argument("--tail", action="store_true")          # 앞이 아니라 뒤쪽 발화를 보여 준다
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---- 확률 읽기: 모델마다 마지막 step 행만 뽑아 로짓 평균
    Ds = [np.load(p, allow_pickle=False) for p in args.probs]
    base = Ds[0]
    n = base["n_utts"].astype(np.int64)
    last = np.concatenate([[0], np.cumsum(n)[:-1]]) + n - 1          # 통화마다 마지막 step 행
    for d in Ds[1:]:
        assert (d["call_files"] == base["call_files"]).all() and (d["step"] == base["step"]).all(), \
            "모델마다 통화/step 순서가 달라서 합칠 수 없다"
    z = np.mean([logit(d["probs"][last]) for d in Ds], axis=0)
    p = 1 / (1 + np.exp(-z))                                          # (통화 수, 9)
    gold = base["gold"].astype(bool)                                  # (통화 수, 9)
    files = [str(f) for f in base["call_files"]]
    C = len(files)
    pos = gold[:, OSHIM]
    print(f"통화 {C}개 / 오심 정답 {int(pos.sum())}개 ({pos.mean() * 100:.1f}%) / 모델 {len(Ds)}개 로짓 평균\n")

    # ---- 1. 함께 나타나는 증상
    print("1. 오심 정답 통화에서 다른 증상이 함께 있는 비율 (오심이 아닌 통화와 비교)")
    alone = (gold[pos].sum(1) == 1).mean()
    print(f"   오심 하나만 있는 통화: {alone * 100:.1f}%  (오심 정답 통화 평균 증상 수 {gold[pos].sum(1).mean():.2f})")
    print(f"   {'증상':<8}{'오심 통화':>10}{'다른 통화':>10}")
    for i, s in enumerate(SYMPTOMS):
        if i != OSHIM:
            print(f"   {s:<8}{gold[pos, i].mean() * 100:>9.1f}%{gold[~pos, i].mean() * 100:>9.1f}%")

    # ---- 2. 증상별 AUC (순위를 얼마나 잘 매기나. 임계값과 무관)
    print("\n2. 증상별 AUC (마지막 step 확률로 정답/오답을 얼마나 잘 가르는가)")
    for i, s in enumerate(SYMPTOMS):
        print(f"   {s:<8}{roc_auc_score(gold[:, i], p[:, i]):.4f}")

    # ---- 3. 오심만 임계값을 따로 바꿨을 때 (top1 규칙 없이, 오심 확률만 본다)
    print("\n3. 오심 확률만 임계값을 바꿨을 때 (마지막 step)")
    print(f"   {'임계값':>6}{'정밀도':>8}{'재현율':>8}{'F1':>8}{'낸 통화수':>10}")
    for t in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
        pr, rc, f1 = prf(p[:, OSHIM] >= t, pos)
        print(f"   {t:>6.2f}{pr:>8.3f}{rc:>8.3f}{f1:>8.3f}{int((p[:, OSHIM] >= t).sum()):>10}")

    # ---- 4. 구토가 함께 있는지에 따른 차이
    vomit = gold[:, SYMPTOMS.index("구토")]
    pred = p[:, OSHIM] >= args.thr
    print(f"\n4. 임계값 {args.thr}에서 구토 유무별 오심 재현율 / 오심을 낸 통화 중 구토 정답 비율")
    for name, m in [("오심+구토", pos & vomit), ("오심 (구토 없음)", pos & ~vomit)]:
        print(f"   {name:<14} 통화 {int(m.sum()):>4}개  재현율 {pred[m].mean():.3f}")
    fp = pred & ~pos
    print(f"   오심을 냈지만 정답이 아닌 통화 {int(fp.sum())}개 중 구토 정답: {vomit[fp].mean() * 100:.1f}%"
          f" (오심 정답 통화 중 구토 정답: {vomit[pos].mean() * 100:.1f}%)")

    # ---- 원문 읽기
    want = set(files)
    texts = {}
    with open(args.jsonl, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["label_file"] in want:
                texts[r["label_file"]] = [(u["speaker"], u["text"] or "") for u in r["utterances"]]

    # ---- 5. 키워드가 발화에 나오는 비율 (키워드는 내가 짐작한 것이다. --keywords로 바꿀 수 있다)
    print(f"\n5. 키워드가 한 발화라도 들어간 통화 비율 (키워드 목록은 임의로 정한 것: {args.keywords})")
    print(f"   {'키워드':<8}{'오심 정답 통화':>14}{'그 외 통화':>12}")
    for kw in args.keywords:
        has = np.array([any(kw in t for _, t in texts[fl]) for fl in files])
        print(f"   {kw:<8}{has[pos].mean() * 100:>13.1f}%{has[~pos].mean() * 100:>11.1f}%")

    # ---- 6. 놓친 통화 샘플 (--tail이면 뒤쪽 발화)
    miss = np.where(pos & ~pred)[0]
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(miss, size=min(args.n_show, len(miss)), replace=False)
    where = "뒤쪽" if args.tail else "앞쪽"
    print(f"\n6. 오심을 놓친 통화(오심 정답인데 오심 확률 < {args.thr}) {len(miss)}개 중 {len(pick)}개 무작위 샘플 ({where} 발화)")
    for i in pick:
        gs = [SYMPTOMS[j] for j in range(9) if gold[i, j]]
        print(f"\n   --- {files[i]} / 정답 {gs} / 오심 확률 {p[i, OSHIM]:.3f} / 발화 {n[i]}개")
        utts = texts[files[i]]
        shown = utts[-args.n_utts:] if args.tail else utts[:args.n_utts]
        for sp, t in shown:
            print(f"   {TAG.get(sp, '[기타]')} {t[:80]}")


if __name__ == "__main__":
    main()
