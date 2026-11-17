"""660.2Hz PII beep음 및 60Hz 전원 험(hum) 제거용 notch filter.

라벨링데이터의 text에 '[개인정보]'가 등장하는 구간에 660.2Hz beep음이
삽입되어 있음을 파워 스펙트럼 분석으로 확인함 (남/여 표본 평균 대비 약 +12dB 협대역 피크).

60Hz(국내 상용 전원 주파수)는 예방 차원으로 추가. 단, 평균 스펙트럼 분석 결과
뚜렷한 피크가 관측되지 않았음 — 통화 음성이 이미 300Hz 이하 대역제한(telephone band)되어
있어 원천적으로 험 성분이 거의 없는 것으로 추정됨.
"""

import numpy as np
from scipy.signal import iirnotch, filtfilt

PII_BEEP_FREQ = 660.2   # Hz
POWERLINE_HUM_FREQ = 60.0  # Hz (국내 상용 전원 주파수)
DEFAULT_Q = 30           # bandwidth = freq/Q ~= 22Hz (660.2Hz 기준)
HUM_Q = 20               # bandwidth = freq/Q ~= 3Hz (60Hz 기준, 저주파는 더 좁게)


def _notch(x: np.ndarray, fs: int, freq: float, quality: float) -> np.ndarray:
    b, a = iirnotch(freq, quality, fs)
    x_f = x.astype(np.float64) if x.dtype != np.float64 else x
    return filtfilt(b, a, x_f)


def remove_pii_beep(x: np.ndarray, fs: int = 8000,
                     freq: float = PII_BEEP_FREQ, quality: float = DEFAULT_Q) -> np.ndarray:
    """660.2Hz 협대역 notch filter를 적용해 PII beep음을 제거한다."""
    return _notch(x, fs, freq, quality)


def remove_powerline_hum(x: np.ndarray, fs: int = 8000,
                          freq: float = POWERLINE_HUM_FREQ, quality: float = HUM_Q) -> np.ndarray:
    """60Hz 전원 험을 제거한다."""
    return _notch(x, fs, freq, quality)


def preprocess_audio(x: np.ndarray, fs: int = 8000) -> np.ndarray:
    """PII beep(660.2Hz) + 전원 험(60Hz) notch filter를 순차 적용한다."""
    x = remove_powerline_hum(x, fs)
    x = remove_pii_beep(x, fs)
    return x
