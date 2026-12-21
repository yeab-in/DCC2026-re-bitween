"""Mission 4 텍스트 분류 모델: 사전학습 인코더 + pooling 헤드 + 9-class logit.

입력은 text_preprocess.build_prefix가 만든 누적 prefix 토큰 시퀀스다.
출력은 클래스별 logit [B, 9]이며 sigmoid 후 0.5 임계값으로 판정한다.

헤드
- mean      : padding 제외 평균 pooling -> 선형 9-class (기존 실험 전부)
- label_attn: 클래스마다 query q_c로 토큰에 softmax 주의집중을 해 클래스별 표현을 만들고 클래스별 선형으로 logit을 낸다
  (Label-Specific Document Representation for Multi-Label Text Classification; PLM-ICD: Automatic ICD Coding with
  Pretrained Language Models). 한 통화에 흩어진 여러 증상 언급이 평균 pooling에서 희석되는 것을 줄이려는 목적이다.
  q_c는 0으로 시작하므로 초기 주의집중은 균등(= mean pooling)이다.
"""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

NUM_CLASSES = 9


class PrefixClassifier(nn.Module):
    def __init__(self, pretrained_dir: str, dropout: float = 0.1, load_weights: bool = True, head: str = "mean",
                 msd: int = 1):
        """msd: multi-sample dropout 표본 수 (Multi-Sample Dropout for Accelerated Training and Better Generalization).
        학습 때 헤드 입력에 dropout mask를 msd개 따로 적용한 logit을 평균한다. eval()에서는 dropout이 꺼져 출력이 같다."""
        super().__init__()
        cfg = AutoConfig.from_pretrained(pretrained_dir)
        attn = "sdpa"
        try:  # sdpa 미지원 구조(DeBERTa-v2 등)는 eager로 대체
            AutoModel.from_config(cfg, attn_implementation="sdpa")
        except (ValueError, NotImplementedError):
            attn = "eager"
        if load_weights:
            self.encoder = AutoModel.from_pretrained(pretrained_dir, attn_implementation=attn)
        else:  # 추론 시: 구조만 만들고 가중치는 학습 체크포인트에서 읽는다
            self.encoder = AutoModel.from_config(cfg, attn_implementation=attn)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head_type = head
        self.msd = msd
        if head == "mean":
            self.head = nn.Linear(hidden, NUM_CLASSES)
        elif head == "label_attn":
            self.label_q = nn.Parameter(torch.zeros(NUM_CLASSES, hidden))  # 클래스별 query
            self.label_w = nn.Parameter(torch.empty(NUM_CLASSES, hidden))  # 클래스별 출력 가중치
            self.label_b = nn.Parameter(torch.zeros(NUM_CLASSES))
            nn.init.normal_(self.label_w, std=hidden ** -0.5)
            self.scale = hidden ** -0.5
        else:
            raise ValueError(head)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.head_type == "mean":
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)  # padding 제외 평균
            k = self.msd if self.training else 1
            return torch.stack([self.head(self.dropout(pooled)) for _ in range(k)]).mean(0)
        s = torch.einsum("bld,cd->bcl", h, self.label_q.to(h.dtype)) * self.scale  # [B, 9, L]
        s = s.masked_fill(attention_mask[:, None, :] == 0, torch.finfo(s.dtype).min)
        pooled = torch.einsum("bcl,bld->bcd", s.softmax(-1), h)  # 클래스별 표현 [B, 9, d]
        k = self.msd if self.training else 1
        z = torch.stack([(self.dropout(pooled) * self.label_w.to(h.dtype)).sum(-1) for _ in range(k)]).mean(0)
        return z + self.label_b
