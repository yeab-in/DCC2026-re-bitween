"""ERes2NetV2 멤버(`eres_pre`)의 입력 특징 추출 — 16kHz Kaldi fbank 80차.

학습(`analysis/fbank80_dataset.py`)과 같은 변환을 쓴다.

정규화는 **global_fixed**다(발화별 CMVN을 쓰지 않는다). 공식 3D-Speaker 레시피는 발화별
mean normalization이지만, 이 과제의 판별 신호가 회선·배경 특성이어서 발화별 평균 제거는
채널 절대 수준을 지운다. 상수는 학습 때 train 4,000조각 표본으로 구한 값이며
`fbank80_stats.json`에 그대로 보존돼 있다(학습·추론이 반드시 같은 값을 써야 한다).

Kaldi는 int16 스케일을 가정하므로 32768을 곱한다. 이 값을 빼먹으면 사전학습 가중치와
입력 분포가 어긋나 전이가 무너진다. `dither=0`으로 결정적이게 만든다.
"""

import json
import os

import numpy as np
import torch
import torchaudio.compliance.kaldi as Kaldi

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "fbank80_stats.json"), encoding="utf-8") as _f:
    _S = json.load(_f)

SR = _S["sample_rate"]                  # 16000
FEAT_DIM = _S["num_mel_bins"]           # 80
KALDI_SCALE = _S["kaldi_scale"]         # 32768 (int16 스케일)
GLOBAL_MEAN = _S["global_mean"]
GLOBAL_STD = _S["global_std"]
NORMALIZED_PAD = _S["normalized_pad"]   # 패딩 프레임에 넣는 값(fbank80_dataset.py)


def wav_to_fbank(x):
    """float32 [-1,1] 파형 -> (T, 80) global_fixed 정규화된 fbank."""
    w = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0) * KALDI_SCALE
    f = Kaldi.fbank(w, num_mel_bins=FEAT_DIM, sample_frequency=SR, dither=0.0)
    return (f - GLOBAL_MEAN) / GLOBAL_STD
