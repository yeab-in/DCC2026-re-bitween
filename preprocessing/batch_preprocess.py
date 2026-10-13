"""Training 원천데이터 wav 전체에 고정 전처리(밴드패스+PII 비프음 notch)를
일괄 적용해 캐시 폴더에 저장하는 배치 스크립트.

적용 순서(고정, 라벨 조건부 아님): 300-3400Hz Butterworth 밴드패스(4차,
zero-phase; preprocessing/audio_filter.py) -> 660.2Hz Q=30 notch
(preprocessing/notch_filter.py). 모든 파일에 동일하게 적용한다.

주의(중요): 이 스크립트는 학습 시간을 줄이기 위한 오프라인 캐시 생성용이다.
평가 시 inference.py는 대회 측이 제공하는 raw wav 폴더를 입력받으므로,
inference.py 내부에도 동일한 apply_bandpass + remove_pii_beep(Q=30)을 반드시
자체적으로 적용해야 한다. 이 캐시 폴더(Training_prepro)를 만든다고 해서
inference.py의 전처리 구현이 필요 없어지는 것이 아니다.

저장 형식: WAV, subtype='FLOAT' (32-bit IEEE float)
----------------------------------------------------
원본은 16-bit PCM이지만 float32로 저장한다. 근거(실측):
- zero-phase 필터링(sosfiltfilt) 특성상 원신호가 진폭 상한(±1.0)에 가까운
  구간에서는 필터링 후 값이 원본보다 더 커질 수 있음을 실측으로 확인했다
  (무작위 30개 표본 중 2개 파일에서 필터링 후 최대진폭이 1.0164까지 상승).
- 이 값을 16-bit PCM으로 그대로 저장하면 해당 초과분이 클리핑되어 필터링
  결과가 왜곡된다. float32로 저장하면 클리핑 없이 필터링 결과를 정확히
  보존한다.
- 저장 용량은 약 2배로 늘어나지만(Training 원본 약 32GB -> 약 64GB 예상),
  여유 디스크 공간(수백 GB)을 고려하면 문제되지 않는다.
- 어차피 대부분의 오디오 로더(librosa, torchaudio, soundfile)는 float32로
  변환해 사용하므로, 학습 파이프라인에서 다시 캐스팅 비용이 들지 않는다.

사용 예
------
    python preprocessing/batch_preprocess.py \
        --src_dir ../Training/1.원천데이터 --dst_dir ../Training_prepro --workers 8
"""

import argparse
import os
import sys
import time
from multiprocessing import Pool

import soundfile as sf

# 제출 패키지에서는 같은 폴더에 둔다(원본은 preprocessing/ 패키지 하위였다).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from audio_filter import apply_bandpass       # 300-3400Hz 밴드패스 (고정 사양)
from notch_filter import remove_pii_beep, PII_BEEP_FREQ, DEFAULT_Q  # 660.2Hz, Q=30 (고정 사양)


def find_wav_files(src_dir: str) -> list:
    paths = []
    for root, _, files in os.walk(src_dir):
        for fn in files:
            if fn.lower().endswith(".wav"):
                paths.append(os.path.join(root, fn))
    return sorted(paths)


def process_one(job):
    """워커 프로세스에서 실행: 파일 하나를 읽어 고정 전처리 후 저장한다.
    라벨(gender/speaker 등)을 참조하지 않으며, 모든 파일에 동일한 절차를 적용한다."""
    src_path, dst_path = job
    try:
        x, sr = sf.read(src_path, dtype="float32", always_2d=False)
        x_bp = apply_bandpass(x, sr)
        x_notch = remove_pii_beep(x_bp, fs=sr)  # 고정: 660.2Hz, Q=30 (notch_filter.py 기본값)
        sf.write(dst_path, x_notch, sr, subtype="FLOAT")
        return (src_path, True, None)
    except Exception as e:
        return (src_path, False, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_dir", required=True, help="원본 wav 폴더 (재귀 탐색)")
    ap.add_argument("--dst_dir", required=True, help="전처리 결과를 저장할 폴더")
    ap.add_argument("--workers", type=int, default=8, help="병렬 프로세스 수")
    ap.add_argument("--overwrite", action="store_true", help="dst_dir에 이미 있는 파일도 다시 생성")
    args = ap.parse_args()

    os.makedirs(args.dst_dir, exist_ok=True)
    src_paths = find_wav_files(args.src_dir)
    if not src_paths:
        raise SystemExit(f"wav 파일을 찾지 못함: {args.src_dir}")
    print(f"입력 파일 {len(src_paths)}개 발견 (src={args.src_dir})")
    print(f"고정 사양: 밴드패스 300-3400Hz(4차, zero-phase) + notch {PII_BEEP_FREQ}Hz Q={DEFAULT_Q}, "
          f"저장 형식: WAV/FLOAT32")

    jobs = []
    n_skipped_existing = 0
    for src in src_paths:
        dst = os.path.join(args.dst_dir, os.path.basename(src))
        if (not args.overwrite) and os.path.exists(dst):
            n_skipped_existing += 1
            continue
        jobs.append((src, dst))
    print(f"이미 존재해 스킵: {n_skipped_existing}건, 처리 대상: {len(jobs)}건 (workers={args.workers})")

    if not jobs:
        print("처리할 파일이 없습니다.")
        return

    t0 = time.time()
    n_done = 0
    failed = []
    with Pool(processes=args.workers) as pool:
        for src_path, ok, err in pool.imap_unordered(process_one, jobs, chunksize=8):
            n_done += 1
            if not ok:
                failed.append((src_path, err))
                print(f"  실패: {os.path.basename(src_path)} - {err}")
            if n_done % 1000 == 0 or n_done == len(jobs):
                elapsed = time.time() - t0
                rate = n_done / elapsed if elapsed > 0 else 0.0
                eta_min = (len(jobs) - n_done) / rate / 60 if rate > 0 else float("nan")
                print(f"  ...{n_done}/{len(jobs)} 처리 ({rate:.1f} files/s, 예상 잔여 {eta_min:.1f}분)")

    elapsed = time.time() - t0
    print(f"\n완료: 성공 {n_done - len(failed)}/{len(jobs)}건, 실패 {len(failed)}건, 총 {elapsed / 60:.1f}분")
    if failed:
        fail_log = os.path.join(args.dst_dir, "_failed_files.txt")
        with open(fail_log, "w", encoding="utf-8") as f:
            for path, err in failed:
                f.write(f"{path}\t{err}\n")
        print(f"실패 목록 저장: {fail_log}")


if __name__ == "__main__":
    main()
