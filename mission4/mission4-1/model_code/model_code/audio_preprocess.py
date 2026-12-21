"""Mission 4 음성 전처리: 원본 통화 wav -> 16kHz mono float32 파형.

처리 순서 (모든 파일에 동일 적용, 라벨에 따른 분기 없음)
1. wav를 float32로 읽는다. 다채널이면 평균해 모노로 만든다.
2. Butterworth bandpass 300-3400Hz, 4차, zero-phase(sosfiltfilt).
3. notch 660.2Hz, Q=30, zero-phase(filtfilt). [개인정보] 구간 beep 제거.
4. float32로 변환한 뒤 resample_poly로 16kHz로 바꾼다.

사용 예
    from audio_preprocess import preprocess_call
    wave = preprocess_call("651e464d69a4f266f062680b_20220101.wav")
"""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

TARGET_SR = 16000
BANDPASS_HZ = (300.0, 3400.0)
BANDPASS_ORDER = 4
NOTCH_HZ = 660.2
NOTCH_Q = 30


def _bandpass(x: np.ndarray, sr: int) -> np.ndarray:
    sos = butter(BANDPASS_ORDER, [BANDPASS_HZ[0] / (sr / 2), BANDPASS_HZ[1] / (sr / 2)], btype="bandpass", output="sos")
    ntaps = 2 * sos.shape[0] + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    if len(x) < 2:
        return x.astype(np.float32)
    if len(x) - 1 > 3 * ntaps:
        return sosfiltfilt(sos, x).astype(np.float32)
    return sosfiltfilt(sos, x, padlen=max(0, len(x) - 2)).astype(np.float32)  # 짧은 신호는 padlen 축소


def _notch(x: np.ndarray, sr: int) -> np.ndarray:
    b, a = iirnotch(NOTCH_HZ, NOTCH_Q, sr)
    return filtfilt(b, a, x.astype(np.float64))


def preprocess_call(path: str) -> np.ndarray:
    """통화 wav 1개를 전처리해 16kHz mono float32 파형을 반환한다."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1).astype(np.float32)
    x = _notch(_bandpass(x, sr), sr).astype(np.float32)
    if sr != TARGET_SR:
        g = gcd(int(sr), TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
    return x
