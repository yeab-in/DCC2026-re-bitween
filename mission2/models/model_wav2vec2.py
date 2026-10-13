"""Mission 2(신고자/119대원 분류) wav2vec2 기반 모델 정의.

근거: Guo et al., "A Comparative Study of Speaker Role Identification in Air Traffic
Communication Using Deep Learning Approaches" (ACM Transactions on Asian and Low-Resource
Language Information Processing, 2023, arXiv:2111.02041)의 Pretrained-S 모델을 재현한다.
논문은 관제사/조종사 화자 역할 이진분류(Speaker Role Identification, 우리 문제와 구조가
동일)에서 CRNN/X-vector/SincNet(모두 from scratch) 대비, 사전학습 Wav2vec 2.0[Baevski et al.
2020]을 파인튜닝한 Pretrained-S가 speech-based 방법 중 가장 높은 정확도(Test 98.13%,
Test-s 97.56%)와 압도적으로 높은 AUC(97.82%/97.23% — 다른 speech-based 방법은 68~72%대)를
기록했다고 보고한다.

다만 논문의 Pretrained-S는 RUD(비라벨 음성 2,600+시간, 289만 발화)로 사전학습한 wav2vec2를
ATCSpeech로 파인튜닝한 것이다. 그 사전학습 체크포인트는 공개 배포되지 않아 그대로 쓸 수
없다(논문은 코퍼스 상세를 저자들의 이전 연구[LIN 2021] 참조로 넘긴다). 대회 규정상
"별도 개발 없는 상용 AI API"는 금지되지만 "공개 오픈소스 라이브러리(pre-trained ResNet50 등)"는
허용되므로, 이 논문과 동일한 체크포인트 대신 HuggingFace에 공개된 사전학습 wav2vec2
체크포인트(기본값: kresnik/wav2vec2-large-xlsr-korean — facebook/wav2vec2-large-xlsr-53을
한국어 음성으로 추가 학습한 공개 모델, 16kHz, hidden_size=1024)를 가져와 우리 데이터로
파인튜닝한다. 이 대체는 논문과 동일한 "사전학습 wav2vec2 파인튜닝"이라는 방법론을 재현하되
사전학습 코퍼스만 공개 모델로 바뀐 것이며, 정확한 수치 재현을 주장하는 것이 아니다.

분류기 구조는 논문 Section 3.1(통일 프레임워크: feature encoder -> pooling -> FC 2개(hidden)
+ FC 1개(output), hidden 활성화 ReLU, 각 활성화 전 BatchNorm)과 Section 4.3(feature encoder
출력 임베딩 차원 512, 분류기 마지막 hidden 256, output 2)에 맞춰 구성한다. 논문은 Pretrained-S의
pooling 방식을 명시하지 않아, 여기서는 padding된 프레임을 제외한 평균 풀링(mean pooling)을
사용한다 — CRNN/BiLSTM의 self-attention pooling보다 단순하지만 wav2vec2 다운스트림
분류 과제에서 널리 쓰이는 표준적인 선택이다.
"""

import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model


class Wav2Vec2SRIClassifier(nn.Module):
    def __init__(self, pretrained_name: str, n_classes: int = 2, embed_dim: int = 512,
                 hidden_dim: int = 256, freeze_feature_encoder: bool = True):
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained(pretrained_name)
        if freeze_feature_encoder:
            # CNN feature encoder(파형 -> 프레임)만 동결하고 Transformer 24층은 파인튜닝한다.
            # HuggingFace가 wav2vec2 파인튜닝 시 표준적으로 권장하는 방식(학습 초기 불안정 방지).
            self.encoder.freeze_feature_encoder()

        hidden_size = self.encoder.config.hidden_size  # kresnik xlsr-large 기준 1024

        # feature encoder(backbone) 출력을 논문 Section 4.3의 공통 임베딩 차원(512)으로 투영
        self.embed_proj = nn.Linear(hidden_size, embed_dim)
        self.embed_bn = nn.BatchNorm1d(embed_dim)

        # 분류기: 논문 Section 3.1(hidden 2개 + output) / Section 4.3(마지막 hidden=256, output=2).
        # 논문은 첫 hidden layer의 폭을 명시하지 않아 임베딩(512) -> 256을 첫 hidden으로 삼는다.
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, n_classes)

    def forward(self, input_values, attention_mask=None):
        outputs = self.encoder(input_values, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (B, T, hidden_size)

        if attention_mask is not None:
            # 샘플 단위 attention_mask를 wav2vec2 다운샘플링 비율에 맞춰 프레임 단위로 변환
            # (CNN feature encoder가 파형을 약 1/320로 다운샘플링하므로 그대로 쓸 수 없다).
            feat_mask = self.encoder._get_feature_vector_attention_mask(
                hidden.shape[1], attention_mask
            )  # (B, T) 1=유효 프레임, 0=zero-padding으로 생긴 프레임
            mask = feat_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)

        z = F.relu(self.embed_bn(self.embed_proj(pooled)))
        h = F.relu(self.bn1(self.fc1(z)))
        return self.fc_out(h)  # raw logit(softmax 미적용) — CrossEntropyLoss가 내부에서 처리


def build_wav2vec2_classifier(pretrained_name: str = "kresnik/wav2vec2-large-xlsr-korean",
                               n_classes: int = 2, embed_dim: int = 512, hidden_dim: int = 256,
                               freeze_feature_encoder: bool = True) -> nn.Module:
    return Wav2Vec2SRIClassifier(pretrained_name, n_classes=n_classes, embed_dim=embed_dim,
                                  hidden_dim=hidden_dim, freeze_feature_encoder=freeze_feature_encoder)
