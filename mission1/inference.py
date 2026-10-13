"""미션 1: 음성과 허용된 시간·화자 정보로 신고자 성별 예측."""

import argparse
import csv
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from scipy.signal import resample_poly
from tqdm import tqdm

from model import load_model

TONE_THRESHOLD = 0.322637
MIN_DURATION_MS = 500


def index_files(folder, suffix):
    """하위 폴더까지 탐색하여 파일명으로 연결합니다."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)

    result = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() != suffix:
            continue
        if path.stem in result:
            raise ValueError(f"동일한 이름의 파일이 여러 개 있습니다: {path.stem}")
        result[path.stem] = path

    if not result:
        raise ValueError(f"입력 파일이 없습니다: {folder}")
    return result


def merge_intervals(intervals):
    """수보자 구간을 합칩니다."""
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def subtract_intervals(start, end, excluded):
    """신고자 구간에서 수보자와 겹치는 부분만 제거합니다."""
    parts = []
    cursor = start
    for excluded_start, excluded_end in excluded:
        if excluded_end <= cursor:
            continue
        if excluded_start >= end:
            break
        if excluded_start > cursor:
            parts.append((cursor, min(excluded_start, end)))
        cursor = max(cursor, excluded_end)
        if cursor >= end:
            break
    if cursor < end:
        parts.append((cursor, end))
    return parts


def read_intervals(json_path):
    """대화 내용이나 성별 정답은 예측에 사용하지 않습니다."""
    with open(json_path, "r", encoding="utf-8") as file:
        label = json.load(file)

    reporters = []
    receivers = []

    for utterance in label["utterances"]:
        start = float(utterance["startAt"])
        end = float(utterance["endAt"])
        speaker = int(utterance["speaker"])

        if not (np.isfinite(start) and np.isfinite(end)
                and 0 <= start < end):
            raise ValueError(f"잘못된 발화 시간: {json_path}")

        if speaker == 1:
            reporters.append((start, end))
        elif speaker == 0:
            receivers.append((start, end))
        else:
            raise ValueError(f"지원하지 않는 화자 번호: {speaker}")

    return reporters, merge_intervals(receivers)


def slice_audio(waveform, sr, start_ms, end_ms):
    start = int(start_ms * sr / 1000)
    end = int(end_ms * sr / 1000)
    if not (0 <= start < end <= len(waveform)):
        raise ValueError(f"음성 범위를 벗어난 구간: {start_ms}~{end_ms}")
    return waveform[start:end]


def tone_score(waveform, sr):
    """학습 데이터에 적용했던 동일한 주파수 점수입니다."""
    if len(waveform) < 256 or np.max(np.abs(waveform)) < 1e-5:
        return 0.0

    nperseg = min(512, len(waveform))
    freqs, _, zxx = signal.stft(
        waveform,
        fs=sr,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        boundary=None
    )
    power = (np.abs(zxx) ** 2).mean(axis=1)
    mask = (freqs >= 300) & (freqs <= 3400)
    band_freqs = freqs[mask]
    band_power = power[mask]

    if len(band_power) == 0 or band_power.sum() <= 0:
        return 0.0

    denominator = band_power.sum() + 1e-12
    peak_ratio = band_power.max() / denominator
    mean_freq = np.sum(band_freqs * band_power) / denominator
    freq_std = np.sqrt(
        np.sum((band_freqs - mean_freq) ** 2 * band_power)
        / denominator
    )
    score = float(peak_ratio / (1 + freq_std / 80))
    if not np.isfinite(score):
        raise ValueError("삐 소리 점수가 유효하지 않습니다.")
    return score


def prepare_input(waveform, sr, settings):
    target_sr = int(settings["sample_rate"])
    clip_samples = int(settings["clip_samples"])

    if sr != target_sr:
        divisor = math.gcd(sr, target_sr)
        waveform = resample_poly(
            waveform,
            up=target_sr // divisor,
            down=sr // divisor
        ).astype(np.float32)

    if len(waveform) == 0 or not np.isfinite(waveform).all():
        raise ValueError("유효하지 않은 음성입니다.")

    if len(waveform) > clip_samples:
        start = (len(waveform) - clip_samples) // 2
        waveform = waveform[start:start + clip_samples]

    waveform = (
        waveform - waveform.mean()
    ) / np.sqrt(waveform.var() + 1e-7)

    padded = np.zeros(clip_samples, dtype=np.float32)
    padded[:len(waveform)] = waveform
    return padded


def main():
    parser = argparse.ArgumentParser(description="미션 1 신고자 성별 예측")
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--label_dir", required=True)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("배치 크기는 1 이상이어야 합니다.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()

    model, settings = load_model(args.ckpt_path, device)

    if not settings.get("normalize_before_padding", False):
        raise ValueError("모델 입력 정규화 설정을 확인해 주세요.")

    audio_files = index_files(args.audio_dir, ".wav")
    label_files = index_files(args.label_dir, ".json")

    missing_labels = set(audio_files) - set(label_files)
    if missing_labels:
        raise ValueError(
            f"JSON이 없는 음성 파일: {sorted(missing_labels)[:5]}"
        )

    # 음성 파일 하나당 최종 성별 하나를 출력합니다.
    probability_sums = {
        record_id: np.zeros(2, dtype=np.float64)
        for record_id in audio_files
    }
    segment_counts = {record_id: 0 for record_id in audio_files}

    pending_inputs = []
    pending_ids = []
    fallback_calls = 0
    removed_beeps = 0

    def flush_batch():
        if not pending_inputs:
            return

        inputs = torch.from_numpy(
            np.stack(pending_inputs)
        ).to(device)

        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16
                ):
                    logits = model(input_values=inputs).logits
            else:
                logits = model(input_values=inputs).logits

            probabilities = logits.float().softmax(dim=1).cpu().numpy()

        if not np.isfinite(probabilities).all():
            raise ValueError("예측 확률에 잘못된 값이 있습니다.")

        for record_id, probability in zip(pending_ids, probabilities):
            probability_sums[record_id] += probability
            segment_counts[record_id] += 1

        pending_inputs.clear()
        pending_ids.clear()

    for record_id, audio_path in tqdm(
        sorted(audio_files.items()),
        desc="전처리·성별 예측",
        unit="통화"
    ):
        reporters, receivers = read_intervals(label_files[record_id])

        if not reporters:
            raise ValueError(
                f"신고자 발화가 없습니다: {audio_path.name}"
            )

        waveform, sr = sf.read(
            audio_path, dtype="float32", always_2d=True
        )
        waveform = waveform.mean(axis=1)

        if len(waveform) == 0 or not np.isfinite(waveform).all():
            raise ValueError(f"잘못된 WAV입니다: {audio_path}")

        candidates = []

        for start, end in reporters:
            if end - start < MIN_DURATION_MS:
                continue

            has_overlap = any(
                receiver_start < end and receiver_end > start
                for receiver_start, receiver_end in receivers
            )

            parts = (
                subtract_intervals(start, end, receivers)
                if has_overlap else [(start, end)]
            )

            candidates.extend(
                (part_start, part_end)
                for part_start, part_end in parts
                if part_end - part_start >= MIN_DURATION_MS
            )

        # 완전히 동일한 시간 구간만 제거하고 순서를 유지합니다.
        candidates = list(dict.fromkeys(candidates))
        selected = []

        for start, end in candidates:
            segment = slice_audio(waveform, sr, start, end)
            if tone_score(segment, sr) >= TONE_THRESHOLD:
                removed_beeps += 1
                continue
            selected.append((start, end))

        # 일반 규칙으로 입력이 남지 않은 모든 통화에 동일하게 적용합니다.
        # 수보자 대신 가장 긴 신고자 원래 발화를 보완 입력으로 사용합니다.
        if not selected:
            selected = [
                max(reporters, key=lambda interval: interval[1] - interval[0])
            ]
            fallback_calls += 1

        for start, end in selected:
            segment = slice_audio(waveform, sr, start, end)
            pending_inputs.append(prepare_input(segment, sr, settings))
            pending_ids.append(record_id)

            if len(pending_inputs) >= args.batch_size:
                flush_batch()

    flush_batch()

    results = []

    for record_id, audio_path in sorted(audio_files.items()):
        count = segment_counts[record_id]
        if count == 0:
            raise ValueError(f"예측이 누락됐습니다: {audio_path.name}")

        probability = probability_sums[record_id] / count
        probability /= probability.sum()

        # 최종 성별 결정 기준은 항상 0.5입니다.
        gender = "M" if probability[1] >= 0.5 else "F"
        results.append((audio_path.name, gender))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")

    with open(temporary, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["audio file name", "gender"])
        writer.writerows(results)

    os.replace(temporary, output)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    # 전체 실행 시간에는 모델 불러오기·전처리·추론·CSV 저장을 포함합니다.
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    summary = {
        "device": str(device),
        "hardware": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda" else platform.processor()
        ),
        "batch_size": args.batch_size,
        "total_parameters": total_parameters,
        "calls": len(results),
        "predicted_segments": sum(segment_counts.values()),
        "removed_beep_segments": removed_beeps,
        "fallback_calls": fallback_calls,
        "total_seconds": elapsed,
        "seconds_per_call": elapsed / len(results),
        "decision_threshold": 0.5,
    }

    with open(
        output.with_suffix(".run_info.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\n=== 추론 완료 ===")
    print("예측 통화:", len(results))
    print("예측 구간:", sum(segment_counts.values()))
    print("보완 처리 통화:", fallback_calls)
    print(f"전체 실행 시간: {elapsed:.1f}초")
    print("결과 CSV:", output)


if __name__ == "__main__":
    main()
