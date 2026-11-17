"""300-3400Hz 대역외 성분 제거용 고정 Butterworth 밴드패스 필터.

확정된 사실 (측정으로 검증됨, 이 모듈에서 재확인하지 않음)
--------------------------------------------------------
- 데이터는 협대역(narrowband) 전화 음성. 8000Hz로 저장되나 유효대역은 ~3400Hz
  이하다 (EDA/measure_bandwidth.py 결과: 99% roll-off 최댓값 3447Hz, 단봉 분포,
  mediaType 전량 Mobile).
- 통과대역 300-3400Hz는 실효 신호를 거의 손실 없이 보존하고, 대역 밖 코덱
  아티팩트·업샘플 이미징 성분을 제거한다.

필터 사양 (고정, 재설계 금지)
----------------------------
- Butterworth 밴드패스, 차수 4, 차단주파수 300Hz(고역통과)/3400Hz(저역통과).
- zero-phase 적용(sosfiltfilt)이므로 실효 감쇠 특성은 순방향+역방향으로
  4차가 곱해져 8차 상당이 된다 (forward-backward 필터링의 표준 특성;
  Oppenheim & Schafer, Discrete-Time Signal Processing, 3rd ed., Ch.6).
- 계수는 SOS(second-order sections)로 설계한다. 고차 전달함수(ba) 계수는
  근-계수 민감도로 인한 수치 불안정 위험이 있어(위 문헌 Ch.6; scipy.signal.butter
  문서의 sos 권고) SOS를 사용한다. 4차 자체는 ba로도 대체로 안정적이지만,
  SOS는 추가 비용 없이 안전 마진을 주므로 채택한다.
- 라벨(gender/speaker/sentiment)이나 개별 파일의 신호 내용에 따라 차단주파수·
  차수를 바꾸지 않는다. 유일한 조건부 분기는 파일의 실제 샘플레이트(sr)이며,
  이는 라벨과 무관한 파일 메타데이터이므로 허용된다 (동일 Hz 사양을 그 sr
  기준으로 재설계할 뿐, 사양 자체는 바뀌지 않는다).

사용 예
------
    from preprocessing.audio_filter import load_wav_float32, apply_bandpass

    x, sr = load_wav_float32("call.wav")
    x_filtered = apply_bandpass(x, sr)

검증(선택, 별도 실행)
--------------------
    python preprocessing/audio_filter.py --audio_dir ../Training/1.원천데이터 \
        --sample_n 5 --seed 42 --out_dir ../EDA/bandpass_verify
"""

import os
import warnings
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


# ---------------------------------------------------------------------------
# 고정 상수 (모든 파일에 동일 적용, 라벨 조건부 변경 금지)
# ---------------------------------------------------------------------------
LOW_HZ = 300.0      # 통과대역 하한 (고역통과 컷오프)
HIGH_HZ = 3400.0    # 통과대역 상한 (저역통과 컷오프) - 실측 99% roll-off 최댓값(3447Hz)에 근접, 유효대역 보존
ORDER = 4           # zero-phase 적용 시 실효 8차 상당 (위 모듈 docstring 근거 참조)
EXPECTED_SR = 8000  # 데이터셋의 저장 샘플레이트(참고값). 다른 sr 파일은 경고 후 해당 sr로 필터 재설계.

_warned_sr_values = set()  # 동일 비표준 sr 반복 경고 방지 (대량 배치 처리 시 로그 과다 방지용, 판단 로직과 무관)


def _warn_if_unexpected_sr(sr: int) -> None:
    if sr != EXPECTED_SR and sr not in _warned_sr_values:
        warnings.warn(
            f"예상 샘플레이트({EXPECTED_SR}Hz)와 다른 sr={sr}Hz 파일이 발견되었습니다. "
            f"차단주파수 사양(300/{HIGH_HZ:.0f}Hz)은 그대로 유지한 채 해당 sr 기준으로 "
            "필터를 재설계합니다 (라벨과 무관한 파일 메타데이터 기반 처리이며 사양 변경이 아님).",
            RuntimeWarning,
            stacklevel=3,
        )
        _warned_sr_values.add(sr)


@lru_cache(maxsize=None)
def build_bandpass_sos(sr: int, low: float = LOW_HZ, high: float = HIGH_HZ, order: int = ORDER):
    """sr에 대해 Butterworth 밴드패스 SOS 계수를 설계한다 (sr별 결과 캐싱).

    동일 sr에 대해서는 항상 동일한 계수를 반환하므로, 대량 배치 처리에서
    파일마다 필터를 반복 설계하는 비용을 제거한다. low/high/order는 함수
    시그니처상 존재하나, 운영 경로(apply_bandpass)는 항상 모듈 상수 기본값만
    사용한다 - 이 모듈 안에는 단 하나의 고정 필터 사양만 존재한다.
    """
    nyquist = sr / 2.0
    if high >= nyquist:
        raise ValueError(
            f"high({high}Hz)가 sr={sr}Hz의 나이퀴스트 주파수({nyquist}Hz) 이상입니다. "
            "이 sr에는 지정된 차단주파수 사양을 적용할 수 없습니다."
        )
    if low <= 0 or low >= high:
        raise ValueError(f"저역 차단주파수(low={low}Hz)가 유효 범위를 벗어났습니다 (0 < low < high 필요).")
    return butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")


def _sosfiltfilt_default_padlen(sos: np.ndarray) -> int:
    """scipy.signal.sosfiltfilt의 기본 padlen 계산식을 재현한다 (scipy 공식 문서에
    명시된 식: 3 * (2*len(sos) + 1 - min(zero_a, zero_b))). 짧은 신호에 대해
    기본 padlen을 초과하는지 사전에 판단하기 위해 필요하다."""
    n_sections = sos.shape[0]
    ntaps = 2 * n_sections + 1
    ntaps -= min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return int(3 * ntaps)


def _safe_sosfiltfilt(sos: np.ndarray, x: np.ndarray, axis: int = 0) -> np.ndarray:
    """sosfiltfilt를 기본 padtype/padlen으로 우선 시도한다. scipy 요구조건
    (padlen < x.shape[axis] - 1)을 만족하지 못할 만큼 신호가 짧으면 padlen을
    적용 가능한 최댓값으로 축소해 재시도하고, 그마저 불가능하면(길이<2) 필터링을
    스킵하고 원본을 그대로 반환한다. 두 경우 모두 경고 로그를 남긴다."""
    n = x.shape[axis]
    if n < 2:
        warnings.warn(
            f"신호 길이(len={n})가 너무 짧아 밴드패스 필터를 적용할 수 없습니다. "
            "원본 신호를 그대로 반환합니다 (필터 미적용, 스킵).",
            RuntimeWarning,
            stacklevel=3,
        )
        return np.asarray(x, dtype=np.float32).copy()

    default_padlen = _sosfiltfilt_default_padlen(sos)
    if n - 1 > default_padlen:
        return sosfiltfilt(sos, x, axis=axis).astype(np.float32)

    reduced_padlen = max(0, n - 2)
    warnings.warn(
        f"신호 길이(len={n})가 기본 padlen({default_padlen})을 초과하지 못해 "
        f"padlen을 {reduced_padlen}로 축소해 적용합니다.",
        RuntimeWarning,
        stacklevel=3,
    )
    return sosfiltfilt(sos, x, axis=axis, padlen=reduced_padlen).astype(np.float32)


def apply_bandpass(waveform: np.ndarray, sr: int) -> np.ndarray:
    """고정 사양(300-3400Hz, 4차 Butterworth, zero-phase)의 밴드패스 필터를 적용한다.

    waveform: shape (n_samples,) 모노 또는 (n_samples, n_channels) 다채널.
    다채널인 경우 시간축(axis=0)을 기준으로 채널마다 독립적으로 필터링된다
    (scipy가 axis 지정 시 다른 축에 대해 벡터화 처리하므로, 명시적 파이썬
    채널 루프 없이 채널별 처리와 동일한 결과를 얻는다).

    이 함수의 동작은 gender/speaker/sentiment 등 어떤 라벨에도 의존하지 않는다.
    유일한 분기는 sr(파일 메타데이터)이며, 동일 Hz 사양을 그 sr에 맞춰 재설계할 뿐이다.
    """
    _warn_if_unexpected_sr(sr)
    sos = build_bandpass_sos(sr)
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim not in (1, 2):
        raise ValueError(f"waveform은 1D(모노) 또는 2D(samples, channels)여야 합니다. ndim={x.ndim}")
    return _safe_sosfiltfilt(sos, x, axis=0)


def load_wav_float32(path: str):
    """wav 파일을 float32로 정규화해 로드한다.
    반환 shape: 모노는 (n_samples,), 다채널은 (n_samples, n_channels)."""
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    return x, sr


# ---------------------------------------------------------------------------
# 검증용 (선택 실행). matplotlib은 여기서만 필요하므로 지연 임포트해 운영
# 경로(apply_bandpass)의 의존성을 늘리지 않는다.
# ---------------------------------------------------------------------------

def plot_frequency_response(sr: int = EXPECTED_SR, out_path: str = "bandpass_frequency_response.png") -> None:
    """설계된 필터의 주파수 응답(magnitude, dB)을 그려 통과대역 평탄성과
    저지대역 감쇠(300Hz 이하, 3400Hz 이상)를 시각적으로 확인한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import sosfreqz

    sos = build_bandpass_sos(sr)
    w, h = sosfreqz(sos, worN=4096, fs=sr)
    mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(w, mag_db, color="#2a78d6", linewidth=1.4, label="single-pass response")
    for f0 in (LOW_HZ, HIGH_HZ):
        ax.axvline(f0, color="gray", linestyle="--", linewidth=1.0)
        ax.text(f0, -78, f"{f0:.0f}Hz", ha="left", va="bottom", fontsize=8, rotation=90, color="gray")
    ax.axhline(-3, color="#eb6834", linestyle=":", linewidth=1.0, label="-3dB")
    ax.set_xlim(0, sr / 2)
    ax.set_ylim(-80, 5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(f"Butterworth Bandpass order={ORDER}, sr={sr}Hz\n"
                 f"(single-pass response; production applies zero-phase filtfilt -> effectively order {2*ORDER})",
                 fontsize=10)
    fig.subplots_adjust(top=0.87)
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(True, color="#e1e0d9", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_before_after_psd(wav_paths, out_path: str = "bandpass_before_after_psd.png", max_files: int = 5) -> None:
    """표본 wav 몇 개에 대해 필터 전/후 PSD를 겹쳐 그려, 통과대역 보존과
    대역외(300Hz 이하/3400Hz 이상) 감쇠를 실제 신호로 시각 확인한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    paths = list(wav_paths)[:max_files]
    if not paths:
        raise ValueError("wav_paths가 비어 있습니다.")

    fig, axes = plt.subplots(len(paths), 1, figsize=(9, 3.2 * len(paths)), squeeze=False)

    for i, path in enumerate(paths):
        x, sr = load_wav_float32(path)
        if x.ndim > 1:
            x = x.mean(axis=1)  # PSD 시각화 목적의 모노 다운믹스 (필터 자체는 다채널 벡터화 지원)
        x_filt = apply_bandpass(x, sr)

        nperseg = min(4096, 1 << (max(len(x), 2).bit_length() - 1))
        f_before, p_before = welch(x, fs=sr, nperseg=nperseg)
        f_after, p_after = welch(x_filt, fs=sr, nperseg=nperseg)

        ax = axes[i][0]
        with np.errstate(divide="ignore"):
            ax.plot(f_before, 10 * np.log10(p_before + 1e-20), color="#898781", linewidth=1.0, label="before")
            ax.plot(f_after, 10 * np.log10(p_after + 1e-20), color="#2a78d6", linewidth=1.2, label="after")
        ax.axvline(LOW_HZ, color="#eb6834", linestyle="--", linewidth=0.8)
        ax.axvline(HIGH_HZ, color="#eb6834", linestyle="--", linewidth=0.8)
        ax.set_title(os.path.basename(path), fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power (dB)")
        ax.legend(fontsize=8)
        ax.grid(True, color="#e1e0d9", linewidth=0.6)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    import random

    ap = argparse.ArgumentParser(description="300-3400Hz 밴드패스 필터 검증 plot 생성 (선택 실행)")
    ap.add_argument("--audio_dir", default=None, help="필터 전/후 PSD 비교에 쓸 wav가 있는 폴더 (재귀 탐색)")
    ap.add_argument("--sample_n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    freq_resp_path = os.path.join(args.out_dir, "bandpass_frequency_response.png")
    plot_frequency_response(out_path=freq_resp_path)
    print(f"저장: {freq_resp_path}")

    if args.audio_dir:
        wav_paths = []
        for root, _, files in os.walk(args.audio_dir):
            for fn in files:
                if fn.lower().endswith(".wav"):
                    wav_paths.append(os.path.join(root, fn))
        random.Random(args.seed).shuffle(wav_paths)
        sample_paths = wav_paths[: args.sample_n]
        psd_path = os.path.join(args.out_dir, "bandpass_before_after_psd.png")
        plot_before_after_psd(sample_paths, out_path=psd_path, max_files=args.sample_n)
        print(f"저장: {psd_path}")
