"""Mission 4 음성 모델: 발화조각별 HuBERT 층 평균 특징 -> 층 가중합 -> 단방향 GRU -> 9-class logit.

학습: notebooks/train_audio_probe.py (head linear 설정). 파라미터 이름이 같아 그 best.pt를 그대로 읽는다.
추론: encode_segment로 조각 1개를 인코딩하고, step으로 GRU 상태를 한 조각씩 이어 간다.
단방향 GRU이므로 step t 출력은 0..t 조각에만 의존한다.
"""
import math

import numpy as np
import torch
import torch.nn as nn

NUM_CLASSES = 9
SR = 16000
MIN_LEN = SR // 2   # 0.5초 미만 조각은 뒤를 0으로 채우고 attention mask로 평균에서 뺀다 (tools/extract_hubert_feats.py와 같다)
MAX_LEN = SR * 30   # 30초 초과 조각은 앞 30초만 쓴다 (같은 스크립트와 같다)


class AudioProbe(nn.Module):
    def __init__(self, n_layers=4, dim=1024, hidden=256, dropout=0.2):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))  # 층 가중치 (softmax)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, hidden)
        self.spk = nn.Embedding(2, hidden)                    # 0 = 119대원, 1 = 신고자
        self.dur = nn.Linear(1, hidden)                       # log(1 + 조각 길이[초])
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, NUM_CLASSES)

    def step(self, feat, speaker, dur_sec, state):
        """feat [1, n_layers, dim], speaker int, dur_sec float, state GRU hidden -> (logit [9], new state)."""
        h = self.norm((feat * torch.softmax(self.layer_w, 0)[None, :, None]).sum(1))
        spk = torch.tensor([speaker], device=feat.device)
        dur = torch.tensor([[math.log1p(max(0.0, dur_sec))]], device=feat.device)
        x = torch.relu(self.proj(h) + self.spk(spk) + self.dur(dur))
        y, state = self.gru(x[:, None], state)
        return self.head(y[:, 0]).squeeze(0), state


@torch.no_grad()
def encode_segment(encoder, wave: np.ndarray, layers, device):
    """조각 파형 1개 -> 지정 층 frame 평균 [1, len(layers), dim] (float16 값을 float32로).

    학습 특징 추출(tools/extract_hubert_feats.py)과 같게 bf16으로 계산하고 float16으로 저장한 값을 쓴다.
    """
    x = wave[:MAX_LEN]
    if len(x) == 0:
        x = np.zeros(1, dtype=np.float32)
    L = max(MIN_LEN, len(x))
    inp = torch.zeros(1, L)
    mask = torch.zeros(1, L, dtype=torch.long)
    inp[0, :len(x)] = torch.as_tensor(x)
    mask[0, :len(x)] = 1
    inp, mask = inp.to(device), mask.to(device)
    o = encoder(inp.to(torch.bfloat16), attention_mask=mask, output_hidden_states=True)
    fm = encoder._get_feature_vector_attention_mask(o.hidden_states[0].shape[1], mask).unsqueeze(-1).float()
    pooled = torch.stack([(o.hidden_states[l].float() * fm).sum(1) / fm.sum(1).clamp(min=1) for l in layers], 1)
    return pooled.half().float()
