"""Mission 2(신고자/119대원 분류) WavLM Large 기반 모델 정의.

구조: WavLM 인코더(CNN 동결, Transformer 24층 파인튜닝) -> 25개 층 출력의 학습 가능 가중합(SUPERB 방식)
-> 패딩 제외 평균 풀링 -> wav2vec2(model_wav2vec2.py)와 같은 분류 헤드(512 -> 256 -> 2).
inference.py와 학습이 같은 정의를 쓰도록 이 파일 하나에만 둔다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import HubertModel, WavLMModel

# w2v 멤버는 별도 클래스를 쓴다(model_wav2vec2.py).
ENCODERS = {"wavlm": WavLMModel, "hubert": HubertModel}


class AttentiveStatsPooling(nn.Module):
    """어텐션 가중 평균 + 표준편차 풀링 (Okabe et al., Interspeech 2018).

    왜 바꾸는가: 기존 풀링은 마스킹된 평균 하나라 시간축 표준편차를 통째로 버린다. 그런데
    analysis/channel_probe·beep_probe의 특징 중요도에서 변동성 지표(res_db_std, bg_stationarity,
    밴드별 std)가 상위에 올랐다 - 버려지는 통계가 곧 신호였다. 원 논문은 프레임당 스칼라
    어텐션이지만 여기서는 ECAPA 방식의 채널별 어텐션을 쓴다(채널마다 중요한 프레임이 다르다).

    출력은 2*hidden 차원(평균 || 표준편차).
    """

    def __init__(self, hidden_size, bottleneck=128):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv1d(hidden_size, bottleneck, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(bottleneck, hidden_size, kernel_size=1),
        )

    def forward(self, x, feat_mask):
        # x: (B, T, H), feat_mask: (B, T) - 유효 프레임 1
        w = self.att(x.transpose(1, 2)).transpose(1, 2)            # (B, T, H)
        w = w.masked_fill(~feat_mask.bool().unsqueeze(-1), float("-inf"))
        w = torch.softmax(w, dim=1)
        mu = (w * x).sum(dim=1)
        # E[x^2] - E[x]^2. 수치오차로 음수가 될 수 있어 clamp 후 sqrt.
        var = (w * x * x).sum(dim=1) - mu * mu
        sigma = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mu, sigma], dim=-1)


class AAMSoftmaxHead(nn.Module):
    """통화x화자 신원에 대한 보조 AAM-softmax (SJTU SdSV 2021 설정: scale=32, margin=0.2).

    이진 분류에 직접 margin을 거는 건 의미가 없어서, "이 조각이 어느 통화의 어느 화자인가"라는
    58,400-way 보조 과제를 같이 풀린다. 학습 데이터만 쓰므로 규칙에 걸리지 않고, 추론 경로에도
    들어가지 않는다(학습 시에만 호출).
    """

    def __init__(self, embed_dim, n_classes, scale=32.0, margin=0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, embed_dim) * 0.01)
        self.scale = scale
        self.margin = margin

    def forward(self, embedding, targets):
        """조각별 손실 벡터를 돌려준다(reduction='none').

        학습 루프의 주 손실이 sum/REF_BATCH 규약이라(배치 크기가 가변이므로), 보조 손실도
        같은 방식으로 정규화해야 두 항의 비중이 배치 크기에 따라 흔들리지 않는다.
        """
        cos = F.linear(F.normalize(embedding.float()), F.normalize(self.weight.float()))
        cos = cos.clamp(-1 + 1e-7, 1 - 1e-7)
        target_cos = torch.cos(torch.acos(cos) + self.margin)
        onehot = torch.zeros_like(cos).scatter_(1, targets.view(-1, 1), 1.0)
        logits = self.scale * (onehot * target_cos + (1.0 - onehot) * cos)
        return F.cross_entropy(logits, targets, reduction="none")

    def set_margin(self, value):
        """margin 워밍업용. 58,400 클래스에서 처음부터 margin을 걸면 손실이 폭주해
        주 과제 학습을 방해한다. 초반 몇 epoch은 0에서 시작해 목표값까지 올린다."""
        self.margin = float(value)


class WavLMSRIClassifier(nn.Module):
    def __init__(self, pretrained_name="microsoft/wavlm-large", n_classes=2, embed_dim=512,
                 hidden_dim=256, freeze_feature_encoder=True, encoder_type="wavlm",
                 pooling="mean", aam_classes=0, aam_scale=32.0, aam_margin=0.2,
                 **config_overrides):
        super().__init__()
        self.encoder = ENCODERS[encoder_type].from_pretrained(pretrained_name, **config_overrides)
        if freeze_feature_encoder:
            # WavLMModel엔 freeze_feature_encoder가 있지만 HubertModel엔 없다(CTC 래퍼에만 있음).
            if hasattr(self.encoder, "freeze_feature_encoder"):
                self.encoder.freeze_feature_encoder()
            else:
                self.encoder.feature_extractor._freeze_parameters()

        hidden_size = self.encoder.config.hidden_size
        # hidden_states = Transformer 입력(CNN 투영 출력) 1개 + 24개 층 출력 = 25개. 0이면 softmax 후 균등 비중.
        self.layer_weights = nn.Parameter(torch.zeros(self.encoder.config.num_hidden_layers + 1))

        self.pooling = pooling
        if pooling == "asp":
            self.asp = AttentiveStatsPooling(hidden_size)
            pooled_dim = 2 * hidden_size
        elif pooling == "mean":
            pooled_dim = hidden_size
        else:
            raise ValueError(f"pooling은 'mean' 또는 'asp': {pooling}")

        self.aam = AAMSoftmaxHead(embed_dim, aam_classes, aam_scale, aam_margin) if aam_classes else None

        self.embed_proj = nn.Linear(pooled_dim, embed_dim)
        self.embed_bn = nn.BatchNorm1d(embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, n_classes)

    def layer_weight_probs(self):
        return torch.softmax(self.layer_weights.detach().float(), dim=0)

    def forward(self, input_values, attention_mask=None, return_embedding=False):
        out = self.encoder(input_values, attention_mask=attention_mask, output_hidden_states=True)
        # stable-layer-norm 구조라 중간 층 출력은 정규화 전 residual이고 깊을수록 값의 크기가 커진다.
        # 층마다 layer_norm으로 크기를 맞춰야 가중치가 값의 크기가 아니라 정보량을 반영한다.
        hs = torch.stack([F.layer_norm(h.float(), h.shape[-1:]) for h in out.hidden_states], dim=0)
        w = torch.softmax(self.layer_weights.float(), dim=0)
        hidden = (w[:, None, None, None] * hs).sum(dim=0)  # (B, T, hidden)

        if attention_mask is not None:
            feat_mask = self.encoder._get_feature_vector_attention_mask(hidden.shape[1], attention_mask)
        else:
            feat_mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)

        if self.pooling == "asp":
            pooled = self.asp(hidden, feat_mask)
        else:
            mask = feat_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        # AAM은 ReLU 이전 임베딩에 건다(코사인 마진은 부호가 살아 있어야 의미가 있다).
        e = self.embed_bn(self.embed_proj(pooled))
        z = F.relu(e)
        h = F.relu(self.bn1(self.fc1(z)))
        logits = self.fc_out(h)
        return (logits, e) if return_embedding else logits


def build_wavlm_classifier(pretrained_name="microsoft/wavlm-large", n_classes=2, embed_dim=512,
                           hidden_dim=256, freeze_feature_encoder=True, encoder_type="wavlm",
                           pooling="mean", aam_classes=0, aam_scale=32.0, aam_margin=0.2,
                           **config_overrides):
    """기본값은 기존 동작 그대로(wavlm + 평균 풀링 + AAM 없음)라 infer_probs.py는 영향 없다."""
    return WavLMSRIClassifier(pretrained_name, n_classes=n_classes, embed_dim=embed_dim,
                              hidden_dim=hidden_dim, freeze_feature_encoder=freeze_feature_encoder,
                              encoder_type=encoder_type, pooling=pooling, aam_classes=aam_classes,
                              aam_scale=aam_scale, aam_margin=aam_margin, **config_overrides)
