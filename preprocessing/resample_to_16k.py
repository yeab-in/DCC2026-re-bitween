"""8kHz Training_prepro/Validation_prepro 오디오를 16kHz로 업샘플링하는 스크립트.

AST(Audio Spectrogram Transformer) 등 16kHz 사전학습 모델에 넣기 위한 사전 준비 단계다.
전화망 대역(300-3400Hz) 안에만 에너지가 있는 8kHz 신호를 16kHz로 업샘플링해도 새로운
주파수 정보가 생기는 건 아니다 — 사전학습 모델이 기대하는 입력 sample rate에 맞추는
포맷 변환일 뿐이다. polyphase 리샘플링(scipy.signal.resample_poly, 정수비 2배라 왜곡이
거의 없다)을 사용한다.

manifest(mission2_train_manifest.csv / mission2_val_manifest.csv)의 audio_path 컬럼에서
통화 단위 고유 파일 목록을 뽑아, 통화당 한 번만 읽고 리샘플링해 새 폴더에 같은 파일명으로
저장한다(발화 조각이 아니라 원본 통화 전체 단위 — Training_prepro/Validation_prepro와 동일 구조).

사용 예
------
    python resample_to_16k.py \
        --manifest ../Mission2/mission2_train_manifest.csv --project_root .. \
        --out_dir ../Training_prepro_16k --workers 8

    python resample_to_16k.py \
        --manifest ../Mission2/mission2_val_manifest.csv --project_root .. \
        --out_dir ../Validation_prepro_16k --workers 8
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

SRC_SR = 8000
DST_SR = 16000


def resample_one(job):
    src_path, dst_path = job
    try:
        x, sr = sf.read(src_path, dtype="float32", always_2d=False)
        if sr != SRC_SR:
            return (src_path, f"예상치 못한 원본 sr={sr}(기대값 {SRC_SR}Hz)")
        y = resample_poly(x, DST_SR, SRC_SR).astype(np.float32)
        sf.write(dst_path, y, DST_SR, subtype="FLOAT")
        return (src_path, None)
    except Exception as e:
        return (src_path, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="audio_path를 뽑아올 manifest csv")
    ap.add_argument("--project_root", required=True, help="audio_path(상대경로) 기준 루트")
    ap.add_argument("--out_dir", required=True, help="16kHz wav 저장 폴더")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.manifest)
    unique_paths = df["audio_path"].drop_duplicates().tolist()
    jobs = []
    for audio_path in unique_paths:
        fname = os.path.basename(audio_path)
        src = os.path.join(args.project_root, audio_path)
        dst = os.path.join(args.out_dir, fname)
        jobs.append((src, dst))

    print(f"manifest: {args.manifest} | 통화 수: {len(jobs)} (workers={args.workers})")

    t0 = time.time()
    done = 0
    failed = []
    with Pool(processes=args.workers) as pool:
        for src_path, err in pool.imap_unordered(resample_one, jobs, chunksize=4):
            done += 1
            if err is not None:
                failed.append((src_path, err))
            if done % 2000 == 0 or done == len(jobs):
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta_min = (len(jobs) - done) / rate / 60 if rate > 0 else float("nan")
                print(f"  ...{done}/{len(jobs)} 처리 ({rate:.1f} files/s, 예상 잔여 {eta_min:.1f}분)")

    elapsed = time.time() - t0
    print(f"완료: {done}/{len(jobs)}건, 실패 {len(failed)}건, 총 {elapsed / 60:.1f}분 -> {args.out_dir}")

    if failed:
        fail_log = os.path.join(args.out_dir, "_failed_rows.txt")
        with open(fail_log, "w", encoding="utf-8") as f:
            for p, e in failed:
                f.write(f"{p}\t{e}\n")
        print(f"실패 목록 저장: {fail_log}")


if __name__ == "__main__":
    main()
