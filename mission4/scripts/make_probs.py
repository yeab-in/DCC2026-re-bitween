"""Mission 4 구토/오심 라벨 혼재 확인 (파일 17). GPU 필요 없음, numpy만 쓴다. 모델 확률 파일은 필요 없다.

질문: 구토와 오심은 정답 라벨이 텍스트 표현과 일관되게 붙어 있는가?
앞의 놓친 통화 6개를 읽어 보니 "토하/토했다"는 말이 있는데 정답이 구토 없이 오심만인 통화가 있었다. 그게 흔한 일인지 센다.
통화마다 두 가지를 정한다.
  텍스트 신호: 구토 표현(토하, 토할, 토했, 토해, 구토)이 있는가 / 오심 표현(메스꺼, 울렁, 구역, 속이)이 있는가
  정답 라벨: 구토 있음/없음, 오심 있음/없음
[1] 구토 정답 x 오심 정답 동시 출현표
[2] 텍스트 신호 4종류별로 정답 라벨이 어떻게 분포하는가 (행 합 100%)
통화 본문은 출력하지 않는다. 키워드는 내가 임의로 정한 목록이라 표현을 다 잡지 못한다(--vomit_kw, --nausea_kw로 바꿀 수 있다).
--jsonl 에 여러 파일(train, dev, validation)을 줄 수 있고, 파일별 결과를 따로 출력한다.
"""
import argparse
import os

import numpy as np

import mission4_data as m

GUTO = m.SYMPTOMS.index("구토")
OSHIM = m.SYMPTOMS.index("오심")
VOMIT_KW = ["토하", "토할", "토했", "토해", "구토"]
NAUSEA_KW = ["메스꺼", "울렁", "구역", "속이"]


def has_kw(call, kws, caller_only):
    for u in call["utts"]:
        if caller_only and not u.startswith("[신고자]"):
            continue
        if any(k in u for k in kws):
            return True
    return False


def analyze(name, calls, vomit_kw, nausea_kw, caller_only):
    N = len(calls)
    g_v = np.array([c["labels"][GUTO] > 0 for c in calls])
    g_n = np.array([c["labels"][OSHIM] > 0 for c in calls])
    t_v = np.array([has_kw(c, vomit_kw, caller_only) for c in calls])
    t_n = np.array([has_kw(c, nausea_kw, caller_only) for c in calls])
    print(f"\n######## {name}: 통화 {N}개 {'(신고자 발화만)' if caller_only else '(전체 발화)'}")

    print("[1] 정답 라벨 동시 출현 (통화 수)")
    both, v_only, n_only = int((g_v & g_n).sum()), int((g_v & ~g_n).sum()), int((~g_v & g_n).sum())
    none = int((~g_v & ~g_n).sum())
    print(f"   구토만 {v_only} / 오심만 {n_only} / 둘 다 {both} / 둘 다 아님 {none}")
    print(f"   구토 정답 {int(g_v.sum())}개 중 오심도 정답: {both / max(g_v.sum(), 1) * 100:.1f}% "
          f"/ 오심 정답 {int(g_n.sum())}개 중 구토도 정답: {both / max(g_n.sum(), 1) * 100:.1f}%")
    print(f"   (참고) 구토 정답이 아닌 통화 중 오심 정답 비율 {n_only / max((~g_v).sum(), 1) * 100:.1f}% / "
          f"전체 중 오심 정답 비율 {g_n.mean() * 100:.1f}%")

    print("[2] 텍스트 신호별 정답 라벨 분포 (행 합 100%)")
    print(f"   {'텍스트 신호':<22}{'통화':>6}{'구토만':>9}{'오심만':>9}{'둘 다':>9}{'둘 다 아님':>11}")
    groups = [("구토 표현만 있음", t_v & ~t_n), ("오심 표현만 있음", ~t_v & t_n),
              ("둘 다 있음", t_v & t_n), ("둘 다 없음", ~t_v & ~t_n)]
    for label, sel in groups:
        n = int(sel.sum())
        if n == 0:
            print(f"   {label:<22}{0:>6}")
            continue
        cells = [int((sel & g_v & ~g_n).sum()), int((sel & ~g_v & g_n).sum()),
                 int((sel & g_v & g_n).sum()), int((sel & ~g_v & ~g_n).sum())]
        print(f"   {label:<22}{n:>6}" + "".join(f"{c / n * 100:>8.1f}%" if i < 3 else f"{c / n * 100:>10.1f}%"
                                              for i, c in enumerate(cells)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", default=["/content/data/train.jsonl", "/content/data/dev.jsonl"])
    ap.add_argument("--excluded", default="/content/data/excluded_calls.csv")
    ap.add_argument("--vomit_kw", nargs="+", default=VOMIT_KW)
    ap.add_argument("--nausea_kw", nargs="+", default=NAUSEA_KW)
    ap.add_argument("--caller_only", action="store_true")       # 신고자 발화에서만 키워드를 찾는다
    args = ap.parse_args()
    excluded = m.load_excluded(args.excluded) if os.path.exists(args.excluded) else frozenset()
    for p in args.jsonl:
        analyze(os.path.basename(p), m.load_calls(p, excluded), args.vomit_kw, args.nausea_kw, args.caller_only)
    print("\n주의: 키워드는 임의로 정한 목록이다. 행의 통화 수가 작으면 비율이 흔들린다."
          " 정답 라벨이 어떻게 만들어졌는지(통화 텍스트 기반인지 별도 기록인지)는 이 표로 알 수 없다.")


if __name__ == "__main__":
    main()
