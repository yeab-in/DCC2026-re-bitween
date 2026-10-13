"""Mission 2(신고자/119대원 분류) ERes2NetV2 기반 모델 정의.

근거: Chen et al., "ERes2NetV2: Boosting Short-Duration Speaker Verification Performance
with Computational Efficiency" (Interspeech 2024, arXiv:2406.02167). 논문 Table 3은
Res2Net / MFA-Conformer / ResNet34 / ECAPA-TDNN / ERes2Net / ERes2NetV2를 모두 동일한
3D-Speaker 툴킷으로 재현해 짧은 발화 조건에서 비교했고, VoxCeleb1-O 기준 EER이
3초 0.98% / 2초 1.48%로 ERes2NetV2가 전 모델 중 가장 낮았다(ECAPA-TDNN 1.27% / 1.95%).
우리 데이터의 발화 길이 중앙값이 1.44초라 이 조건에 가장 가깝다.

백본 원본 코드는 3D-Speaker(Apache License 2.0)의 ERes2NetV2.py / fusion.py /
pooling_layers.py를 그대로 가져와 같은 폴더에 두었다. 수정한 것은 패키지 import 경로
두 줄뿐이다(speakerlab.models.eres2net.* -> 같은 폴더 모듈). 사전학습 가중치는 쓰지 않고
아키텍처만 가져와 AI-hub 데이터로 처음부터 학습한다 - 공개 가중치는 16kHz 광대역
(VoxCeleb/CN-Celeb)으로 학습된 것이라 300~3400Hz 협대역인 우리 데이터와 대역이 맞지 않고,
"외부 데이터 추가 금지" 규정 해석 논란도 피할 수 있다.

원본 대비 이 파일에서 추가한 것은 두 가지다.

1) 길이 마스킹 pooling (MaskedTSTP / MaskedASTP)
   원본 pooling_layers의 TSTP/ASTP는 배치 내 zero-padding된 프레임을 구분하지 못한다.
   우리 데이터는 발화의 51.9%가 1.5초 미만이라 배치 패딩 비율이 크고, 특히 statistics
   pooling의 표준편차(std)는 패딩 프레임에 민감하다. 실제 유효 프레임만으로 평균/표준편차를
   계산하도록 마스크를 받는 버전을 새로 구현했다.
   백본의 시간축 다운샘플링은 layer2/layer3/layer4의 stride=2 세 번뿐이고(conv1과 layer1은
   stride=1), 각 층이 kernel=3, stride=2, padding=1이므로 출력 길이는 ceil(입력/2)다.
   따라서 입력 T 프레임 -> 출력 ceil(T/8) 프레임으로 마스크를 축소한다.

2) 발화 길이(duration) 스칼라 피처 (선택, 기본 사용)
   RandomForest baseline(공식 Validation 발화 단위 Accuracy 83.51%)의 입력 피처에
   duration이 포함되어 있고, 실제로 두 클래스의 길이 분포가 다르다
   (수보자 평균 1.82초 / 신고자 평균 2.12초, 실측). startAt/endAt은 Mission 2가 명시적으로
   허용한 입력이므로 규정상 문제가 없다. 마스킹 pooling을 쓰면 패딩을 통해 길이 정보가
   우발적으로 새어 들어가는 경로가 막히므로, 쓸 것이면 이렇게 명시적으로 넣고
   use_duration=False로 언제든 ablation할 수 있게 두는 편이 낫다.

Mission 1의 Model/model.py와 같은 원칙으로, 학습 노트북(eres2netv2.ipynb)과 inference.py가
모두 이 파일의 build_eres2netv2_classifier를 가져다 쓴다 - 학습 때 만든 구조와 추론 때
만드는 구조가 어긋나지 않도록 정의를 한 곳에만 둔다.
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# ERes2NetV2.py가 같은 폴더의 pooling_layers/fusion을 import하므로 이 폴더를 경로에 넣는다.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from ERes2NetV2 import ERes2NetV2  # noqa: E402  (sys.path 설정 이후여야 한다)


# ---------------------------------------------------------------------------
# 전처리 상수 - 학습과 추론이 반드시 동일한 값을 써야 하므로 여기에만 정의한다.
# ---------------------------------------------------------------------------
# log-Mel 캐시(build_m1_logmel.py)의 파라미터: sr=8000, n_fft=256, win=200(25ms),
# hop=80(10ms), n_mels=64, fmin=300, fmax=3400, power_to_db(ref=1.0, amin=1e-10, top_db=80)
FEAT_DIM = 64
FRAMES_PER_SEC = 100.0  # hop_length=80 / sr=8000

# 백본의 시간축 총 스트라이드(layer2/3/4의 stride=2 세 번).
TIME_STRIDE = 8


def output_frames(n_frames: torch.Tensor) -> torch.Tensor:
    """입력 프레임 수 -> 백본 통과 후 시간축 프레임 수.

    각 다운샘플 층이 kernel=3, stride=2, padding=1이므로
    out = floor((T + 2*1 - 3) / 2) + 1 = ceil(T / 2)이고, 이것이 세 번 적용되어
    ceil(ceil(ceil(T/2)/2)/2) = ceil(T/8)이 된다(2의 거듭제곱이라 합성이 성립).
    """
    return torch.div(n_frames + TIME_STRIDE - 1, TIME_STRIDE, rounding_mode="floor").clamp(min=1)


def _flatten_time(x: torch.Tensor) -> torch.Tensor:
    """(B, C, F, T) -> (B, C*F, T). 원본 pooling_layers와 같은 방식."""
    if x.dim() == 4:
        return x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
    return x


class MaskedTSTP(nn.Module):
    """길이 마스크를 반영한 temporal statistics pooling(평균 + 표준편차).

    원본 TSTP와 계산식은 같지만 유효 프레임만으로 통계를 낸다.
    """

    def __init__(self, in_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = in_dim * 2

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T) 또는 (B, D, T) / mask: (B, 1, T) - 1=유효, 0=패딩
        x = _flatten_time(x)
        denom = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        mean = (x * mask).sum(dim=2, keepdim=True) / denom
        var = ((x - mean) ** 2 * mask).sum(dim=2, keepdim=True) / denom
        std = torch.sqrt(var.clamp(min=1e-8))
        return torch.cat([mean.squeeze(2), std.squeeze(2)], dim=1)


class MaskedASTP(nn.Module):
    """길이 마스크를 반영한 attentive statistics pooling.

    Okabe et al., "Attentive Statistics Pooling for Deep Speaker Embedding"
    (Interspeech 2018)의 구조를 3D-Speaker의 ASTP 구현과 동일하게 따르되,
    softmax 이전에 패딩 위치의 attention logit을 -inf로 만들어 배제한다.

    ERes2NetV2 논문의 기본 pooling은 TSTP지만, 여기서는 ASTP를 기본값으로 둔다.
    우리 데이터는 인접 발화 쌍의 21.1%가 시간상 겹치는 mono 단일채널 녹음이라
    발화 경계 부근에 상대 화자 음성이 섞여 들어온다(겹침 길이 중앙값 0.209초).
    프레임별 가중치를 학습하는 ASTP는 이런 오염 프레임의 기여를 스스로 낮출 수 있다.
    TSTP와의 비교는 pooling='TSTP'로 바꿔 ablation하면 된다.
    """

    def __init__(self, in_dim: int, bottleneck_dim: int = 128):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = in_dim * 2
        self.linear1 = nn.Conv1d(in_dim, bottleneck_dim, kernel_size=1)
        self.linear2 = nn.Conv1d(bottleneck_dim, in_dim, kernel_size=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = _flatten_time(x)
        # 원본 주석대로 ReLU가 아니라 tanh를 쓴다(ReLU는 수렴이 어렵다).
        alpha = torch.tanh(self.linear1(x))
        alpha = self.linear2(alpha)
        alpha = alpha.masked_fill(mask == 0, float("-inf"))
        alpha = torch.softmax(alpha, dim=2)

        mean = torch.sum(alpha * x, dim=2)
        var = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(var.clamp(min=1e-8))
        return torch.cat([mean, std], dim=1)


class ERes2NetV2Classifier(nn.Module):
    """ERes2NetV2 백본 + 마스킹 pooling + 2-class 분류 헤드.

    입력  : x (B, T, FEAT_DIM) 정규화된 log-Mel, n_frames (B,) 유효 프레임 수
    출력  : logits (B, n_classes) - softmax 미적용(CrossEntropyLoss가 내부 처리)
    """

    def __init__(self, n_classes: int = 2, feat_dim: int = FEAT_DIM,
                 embedding_size: int = 192, m_channels: int = 64,
                 pooling: str = "ASTP", use_duration: bool = True,
                 head_dropout: float = 0.1):
        super().__init__()
        assert feat_dim % 8 == 0, "feat_dim은 8의 배수여야 한다(주파수축 stride=2가 세 번 적용됨)."
        self.feat_dim = feat_dim
        self.use_duration = use_duration

        # 백본. 원본의 pool/seg_1은 여기서 쓰지 않고(마스킹 버전 + 아래 self.seg_1로 대체)
        # forward를 직접 구성한다. pooling_func='TAP'는 원본 __init__이 만드는 미사용 pool을
        # 가장 가볍게 하려는 것일 뿐이다(TAP은 파라미터가 없다).
        self.backbone = ERes2NetV2(
            feat_dim=feat_dim,
            embedding_size=embedding_size,
            m_channels=m_channels,
            pooling_func="TAP",
            two_emb_layer=False,
        )
        # 원본이 만들어 둔 미사용 모듈을 제거한다. 특히 backbone.seg_1은 Linear(8192, 192)로
        # 1.57M 파라미터를 차지하는데 forward에서 쓰이지 않아 optimizer 상태만 낭비한다.
        self.backbone.pool = nn.Identity()
        self.backbone.seg_1 = nn.Identity()

        # 백본 최종 특징 차원: (feat_dim/8) * m_channels*8 * expansion
        stats_dim = int(feat_dim / 8) * m_channels * 8
        pool_in_dim = stats_dim * self.backbone.expansion

        if pooling == "ASTP":
            self.pool = MaskedASTP(pool_in_dim)
        elif pooling == "TSTP":
            self.pool = MaskedTSTP(pool_in_dim)
        else:
            raise ValueError(f"지원하지 않는 pooling: {pooling} (ASTP 또는 TSTP)")
        self.pooling_name = pooling

        self.seg_1 = nn.Linear(self.pool.out_dim, embedding_size)
        self.embed_bn = nn.BatchNorm1d(embedding_size)

        head_in = embedding_size + (1 if use_duration else 0)
        self.head_dropout = nn.Dropout(head_dropout)
        self.fc_out = nn.Linear(head_in, n_classes)

    def _backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """원본 ERes2NetV2.forward에서 pooling 직전(fuse_out34)까지를 그대로 재현한다."""
        b = self.backbone
        x = x.permute(0, 2, 1)      # (B, T, F) -> (B, F, T)
        x = x.unsqueeze(1)          # -> (B, 1, F, T)
        out = F.relu(b.bn1(b.conv1(x)))
        out1 = b.layer1(out)
        out2 = b.layer2(out1)
        out3 = b.layer3(out2)
        out4 = b.layer4(out3)
        out3_ds = b.layer3_ds(out3)
        return b.fuse34(out4, out3_ds)   # (B, C, F/8, T/8)

    def embed(self, x: torch.Tensor, n_frames: torch.Tensor) -> torch.Tensor:
        feats = self._backbone_features(x)
        t_out = feats.shape[-1]

        valid = output_frames(n_frames).clamp(max=t_out)          # (B,)
        idx = torch.arange(t_out, device=x.device).unsqueeze(0)    # (1, T')
        mask = (idx < valid.unsqueeze(1)).unsqueeze(1).to(feats.dtype)  # (B, 1, T')

        stats = self.pool(feats, mask)
        return self.embed_bn(self.seg_1(stats))

    def forward(self, x: torch.Tensor, n_frames: torch.Tensor) -> torch.Tensor:
        emb = F.relu(self.embed(x, n_frames))
        if self.use_duration:
            # 초 단위 길이를 로그 스케일로 넣는다(분포가 오른쪽으로 길게 늘어져 있음:
            # 중앙값 1.44초, p90 4.18초, p99 7.98초).
            dur = (n_frames.to(x.dtype) / FRAMES_PER_SEC).clamp(min=1e-3).log().unsqueeze(1)
            emb = torch.cat([emb, dur], dim=1)
        return self.fc_out(self.head_dropout(emb))


def build_eres2netv2_classifier(n_classes: int = 2, feat_dim: int = FEAT_DIM,
                                embedding_size: int = 192, m_channels: int = 64,
                                pooling: str = "ASTP", use_duration: bool = True,
                                head_dropout: float = 0.1) -> nn.Module:
    return ERes2NetV2Classifier(
        n_classes=n_classes, feat_dim=feat_dim, embedding_size=embedding_size,
        m_channels=m_channels, pooling=pooling, use_duration=use_duration,
        head_dropout=head_dropout,
    )

