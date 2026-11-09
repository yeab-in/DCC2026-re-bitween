"""Mission 4 오심 정답 통화의 전체 발화 읽기 (파일 14). GPU 필요 없음, numpy만 쓴다.

앞의 분석(oshim_analysis.py)은 놓친 통화의 앞 10개와 뒤 15개 발화만 봤다. 가운데는 안 봤다.
여기서는 통화 전체 발화를 대상으로 아래를 본다.
  [1] 키워드별로 "오심 정답 통화 중 몇 %에 나오는가 / 오심이 아닌 통화 중 몇 %에 나오는가 / 키워드가 나온 통화 중 오심 정답 비율".
      키워드는 통화의 어느 발화에든 있으면 센다(앞/뒤만 보지 않는다).
  [2] 키워드가 나온 발화가 119 상담원 말인지 신고자 말인지, 통화의 어디쯤(앞 0 ~ 뒤 100%)에 처음 나오는지.
  [3] 오심 정답인데 모델이 놓친 통화 중 (a) 키워드가 전혀 없는 통화 (b) 키워드는 있는데 놓친 통화를 몇 개씩 전체 출력.
      (a)가 대부분이면 텍스트에 신호가 없다는 뜻이고, 라벨이 흔들리는 건지는 이것만으로 판단하지 못한다.
주의: 키워드는 내가 임의로 정한 목록(--keywords로 바꿀 수 있다)이라 오심 표현을 다 잡지 못한다.
      "놓쳤다"는 마지막 step 확률이 --thr 미만인 경우다. top1 규칙은 쓰지 않는다.
      --probs 를 여러 개 주면 로짓 평균을 쓴다. 척도가 다른 ASL 확률은 섞지 않는 게 좋다.
"""
import argparse
import os
import random

import numpy as np

import mission4_data as m

OSHIM = m.SYMPTOMS.index("오심")
DEFAULT_KW = ["메스꺼", "울렁", "구역", "토할", "토하", "속이"]


def last_probs(paths):
    """확률 파일(들)에서 통화마다 마지막 step의 오심 확률을 구한다. 여러 개면 로짓 평균."""
    zs, files = [], None
    for p in paths:
        d = np.load(p, allow_pickle=False)
        n = d["n_utts"].astype(np.int64)
        rows = np.concatenate([[0], np.cumsum(n)[:-1]]) + n - 1
        pr = np.clip(d["probs"].astype(np.float64)[rows][:, OSHIM], 1e-6, 1 - 1e-6)
        zs.append(np.log(pr / (1 - pr)))
        f = [str(x) for x in d["call_files"]]
        if files is not None and f != files:
            raise SystemExit("확률 파일들의 통화 순서가 서로 달라서 합칠 수 없다")
        files = f
    z = np.mean(zs, axis=0)
    return 1 / (1 + np.exp(-z)), files


def kw_positions(utts, kws):
    """통화에서 키워드가 처음 나오는 발화 번호(0부터)와 그 발화의 화자 태그. 없으면 None."""
    for i, u in enumerate(utts):
        if any(k in u for k in kws):
            return i, ("119" if u.startswith("[119]") else "신고자")
    return None


def show(call, prob, kws, max_chars):
    other = [s for s, v in zip(m.SYMPTOMS, call["labels"]) if v > 0 and s != "오심"]
    print(f"--- {call['label_file']} | 오심 확률 {prob:.3f} | 발화 {len(call['utts'])}개 | 오심과 같이 정답인 증상: {', '.join(other) or '없음'}")
    for i, u in enumerate(call["utts"]):
        mark = "*" if any(k in u for k in kws) else " "          # 키워드가 들어간 발화 표시
        print(f"{mark}{i + 1:>3} {u[:max_chars]}{'...' if len(u) > max_chars else ''}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/content/data/dev.jsonl")
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--excluded", default="/content/data/excluded_calls.csv")
    ap.add_argument("--thr", type=float, default=0.40)          # 이 값 미만이면 오심을 놓친 것으로 본다
    ap.add_argument("--keywords", nargs="+", default=DEFAULT_KW)
    ap.add_argument("--n_show", type=int, default=3)             # (a), (b) 각각 출력할 통화 수
    ap.add_argument("--max_chars", type=int, default=100)        # 발화 한 줄 최대 글자 수
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    excluded = m.load_excluded(args.excluded) if os.path.exists(args.excluded) else frozenset()
    calls = m.load_calls(args.jsonl, excluded)
    prob, files = last_probs(args.probs)
    if [c["label_file"] for c in calls] != files:
        raise SystemExit("jsonl 통화 순서/목록이 확률 파일과 달라서 짝지을 수 없다")
    gold = np.array([c["labels"][OSHIM] > 0 for c in calls])
    kws = args.keywords
    N, P = len(calls), int(gold.sum())
    print(f"통화 {N}개 / 오심 정답 {P}개 ({P / N * 100:.1f}%) / 놓침 기준: 오심 확률 < {args.thr}\n")

    # [1] 키워드별 통계 (통화 전체 발화 대상)
    print("[1] 키워드가 통화의 어느 발화에든 나오는 비율")
    print(f"{'키워드':<8}{'오심 정답 통화':>14}{'오심 아닌 통화':>14}{'나온 통화 중 오심 정답':>22}")
    for k in kws + ["(전체 키워드 중 하나)"]:
        kk = kws if k.startswith("(") else [k]
        hit = np.array([any(any(w in u for w in kk) for u in c["utts"]) for c in calls])
        a, b = int((hit & gold).sum()), int((hit & ~gold).sum())
        print(f"{k:<14}{a:>6}/{P} ({a / P * 100:4.1f}%){b:>7}/{N - P} ({b / (N - P) * 100:4.1f}%)"
              f"{(a / (a + b) * 100 if a + b else 0):>12.1f}%")

    # [2] 키워드가 나온 위치와 화자 (오심 정답 통화만)
    spk, rel = [], []
    for c, g in zip(calls, gold):
        if g:
            pos = kw_positions(c["utts"], kws)
            if pos:
                spk.append(pos[1])
                rel.append(pos[0] / max(len(c["utts"]) - 1, 1))
    print(f"\n[2] 키워드가 나온 오심 정답 통화 {len(spk)}개에서 처음 나온 발화")
    if spk:
        print(f"   화자: 신고자 {spk.count('신고자')}개 / 119 상담원 {spk.count('119')}개")
        print(f"   통화 안 위치(0=처음, 1=끝): 25% {np.percentile(rel, 25):.2f} / 중앙값 {np.median(rel):.2f} / 75% {np.percentile(rel, 75):.2f}")

    # [3] 놓친 통화 분류와 출력
    missed = [i for i in range(N) if gold[i] and prob[i] < args.thr]
    has_kw = [any(any(w in u for w in kws) for u in calls[i]["utts"]) for i in range(N)]
    a_idx = [i for i in missed if not has_kw[i]]
    b_idx = [i for i in missed if has_kw[i]]
    print(f"\n[3] 오심 정답인데 놓친 통화 {len(missed)}개 중 키워드가 전혀 없는 통화 {len(a_idx)}개 / 키워드는 있는 통화 {len(b_idx)}개")
    rng = random.Random(args.seed)
    for title, idx in (("(a) 키워드가 전혀 없는 놓친 통화", a_idx), ("(b) 키워드는 있는데 놓친 통화", b_idx)):
        pick = rng.sample(idx, min(args.n_show, len(idx)))
        print(f"\n===== {title} (무작위 {len(pick)}개, * 표시 = 키워드가 든 발화) =====\n")
        for i in pick:
            show(calls[i], prob[i], kws, args.max_chars)
    print("주의: 통화 전체 발화를 출력하므로 길다. 개인정보가 포함될 수 있어 외부에 그대로 붙이지 않는다.")


if __name__ == "__main__":
    main()
