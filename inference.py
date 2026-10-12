"""Mission 3 추론 진입점.

사용법:
  python inference.py --audio_dir {wav folder} --label_dir {json folder} \
                      --ckpt_path {checkpoint file} --output ./outputs/mission3.csv

- Mission 3은 전사 텍스트만 입력으로 쓰므로 --audio_dir 는 받기만 하고 사용하지 않는다.
- 출력 CSV: label_file, symptom  (symptom 은 "['두통', '복통']" 형태의 문자열, 없으면 "[]")
- 인터넷 없이 동작한다 (토크나이저/설정/가중치는 모두 체크포인트 안에 포함).
"""
import os
import sys
import time
import argparse

# 인터넷 없이 동작하도록 오프라인 모드 설정
# (transformers 를 불러오는 model_code import 보다 먼저 있어야 함)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd
import torch

# 같은 폴더에 있는 model_code.py 를 불러오기 위한 경로 설정
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_code import EnsembleModel, load_label_dir


def print_environment():
    """추론에 사용하는 장치(GPU/CPU)와 torch 버전을 출력한다."""
    if torch.cuda.is_available():
        print(f"[ENV] device = GPU : {torch.cuda.get_device_name(0)}")
    else:
        print(f"[ENV] device = CPU : threads={torch.get_num_threads()}")
    print(f"[ENV] torch = {torch.__version__}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", default=None, help="(미사용) Mission 3 은 텍스트만 사용")
    parser.add_argument("--label_dir", required=True, help="라벨링데이터(JSON) 폴더")
    parser.add_argument("--ckpt_path", required=True, help="앙상블 체크포인트 파일(.pt)")
    parser.add_argument("--output", required=True, help="결과 CSV 저장 경로")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--half", action="store_true", help="GPU에서 fp16 추론(선택, 속도용)")
    args = parser.parse_args()

    print_environment()

    # 1) JSON 폴더에서 파일명과 전사 텍스트를 읽는다
    names, texts = load_label_dir(args.label_dir)
    if not names:
        raise SystemExit(f"JSON 파일을 찾지 못했습니다: {args.label_dir}")
    print(f"입력 JSON {len(names)}개")

    # 2) 앙상블 모델 복원 (시간 측정에서 제외)
    ensemble = EnsembleModel(args.ckpt_path, half=args.half)

    # 3) 증상별 확률 계산 + 시간 측정
    #    모델 17개를 하나씩 불러와 추론하므로, 이 시간에는 모델 로딩이 포함된다.
    #    (체크포인트 파일을 여는 시간만 제외)
    t0 = time.time()
    probs, _ = ensemble.predict(texts, batch_size=args.batch_size)
    elapsed = time.time() - t0
    print(f"[TIME] 전체 추론 {elapsed:.1f}s | 샘플당 {elapsed / len(names):.3f}s "
          f"| batch_size={args.batch_size}")

    # 4) threshold 0.5 로 증상 목록 문자열 생성 후 CSV 저장
    symptoms = ensemble.to_symptom_strings(probs)
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"label_file": names, "symptom": symptoms}).to_csv(
        args.output, index=False, encoding="utf-8")
    print(f"저장 완료: {args.output}")


if __name__ == "__main__":
    main()
