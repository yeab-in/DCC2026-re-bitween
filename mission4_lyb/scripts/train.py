"""Mission 4 앙상블 확률 파일 만들기 (파일 10). GPU 필요 없음, numpy만 쓴다.

make_probs.py가 만든 .npz 여러 개를 받아서 모델들의 로짓을 평균낸 확률 하나로 합치고,
같은 형식의 .npz로 저장한다. (probs만 바뀌고 나머지 키는 첫 파일 것을 그대로 쓴다.)
이 파일을 per_class_thr.py 등 단일 npz를 받는 스크립트에 넣으면 앙상블 기준으로 분석할 수 있다.
"""
import argparse

import numpy as np


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


ap = argparse.ArgumentParser()
ap.add_argument("--probs", nargs="+", required=True)    # 합칠 npz들 (같은 데이터로 만든 것)
ap.add_argument("--out", required=True)                 # 저장할 npz 경로
args = ap.parse_args()

Ds = [np.load(p, allow_pickle=False) for p in args.probs]
first = Ds[0]
for d in Ds[1:]:        # 통화와 step 순서가 모델마다 같아야 행끼리 평균낼 수 있다
    assert (d["call_files"] == first["call_files"]).all() and (d["step"] == first["step"]).all() \
        and (d["call_idx"] == first["call_idx"]).all(), "모델마다 통화/step 순서가 달라서 합칠 수 없다"

z = np.mean([logit(d["probs"].astype(np.float64)) for d in Ds], axis=0)    # 로짓 평균
out = {k: first[k] for k in first.files}                                  # 나머지 키는 첫 파일 것
out["probs"] = (1 / (1 + np.exp(-z))).astype(np.float32)
np.savez_compressed(args.out, **out)
print(f"모델 {len(Ds)}개 로짓 평균 저장: {args.out}  (행 {len(out['probs'])}개)")
