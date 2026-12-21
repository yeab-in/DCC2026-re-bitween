"""Mission 4-1 추론용 앙상블 구성원 (inference.py Predictor가 쓴다).

모든 구성원은 reset()과 step(utt) -> 9개 증상 확률(np.float32 [9])을 제공한다.
step t의 출력은 0..t번째 발화조각에만 의존한다. 가중치·토크나이저는 로컬 폴더에서만 읽는다.

- CausalMember : Qwen 계열 인과 LM + LoRA (4bit NF4). 통화를 한 시퀀스로 이어 KV cache에 새 발화 토큰만 덧붙이고,
                 발화 끝 토큰의 hidden state로 판정한다 (학습: notebooks/train_causal.py, 한 번의 forward와 같은 계산).
- EncoderMember: 인코더 + label attention. 0..t 발화를 누적 prefix로 다시 인코딩한다 (학습: notebooks/train_text.py).
- AudioMember  : HuBERT 조각 특징 + 단방향 GRU (학습: notebooks/train_audio_probe.py).
"""
import numpy as np
import torch

from .audio_model import AudioProbe, encode_segment
from .audio_preprocess import _bandpass, _notch
from .causal_model import CausalStreamClassifier
from .text_model import PrefixClassifier
from .text_preprocess import build_prefix, encode_utterance, load_tokenizer

SR = 16000


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


class CausalMember:
    def __init__(self, weights, pretrained, device):
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        c = ck["config"]
        self.device = device
        self.tok = load_tokenizer(pretrained)
        self.bos, self.sep = int(c["bos_id"]), list(c["sep_ids"])
        self.model = CausalStreamClassifier(pretrained, c["lora_r"], c["lora_alpha"], c["lora_dropout"], c["head_dropout"],
                                            load_4bit=True, device=device).to(device)
        res = self.model.load_state_dict(ck["model"], strict=False)
        assert not res.unexpected_keys, res.unexpected_keys  # 학습한 LoRA·헤드는 모두 들어가야 한다
        self.model.eval()
        self.reset()

    def reset(self):
        self.cache = None

    @torch.no_grad()
    def step(self, utt):
        ids = encode_utterance(self.tok, utt.speaker, utt.text) + self.sep  # 발화 토큰 + 구분자 (끝 토큰에서 판정)
        if self.cache is None:
            ids = [self.bos] + ids
        x = torch.tensor([ids], device=self.device)
        with _autocast(self.device):
            out = self.model.backbone(input_ids=x, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        logit = self.model.head(out.last_hidden_state[:, -1].float())
        return torch.sigmoid(logit).squeeze(0).cpu().numpy()


class EncoderMember:
    def __init__(self, weights, pretrained, device):
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        c = ck["config"]
        self.device = device
        self.tok = load_tokenizer(pretrained)
        # KcELECTRA(BertTokenizer)는 bos/eos가 없어 cls/sep을 쓴다 (학습과 같다)
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.cls_token_id
        self.sep = self.tok.eos_token_id if self.tok.eos_token_id is not None else self.tok.sep_token_id
        self.max_len = int(c["max_len"])
        self.model = PrefixClassifier(pretrained, dropout=c["dropout"], load_weights=False, head=c["head"])
        self.model.load_state_dict(ck["model"], strict=True)
        self.model.to(device).eval()
        self.reset()

    def reset(self):
        self.history = []

    @torch.no_grad()
    def step(self, utt):
        self.history.append(encode_utterance(self.tok, utt.speaker, utt.text))
        x = torch.tensor([build_prefix(self.history, self.bos, self.sep, self.max_len)], device=self.device)
        with _autocast(self.device):
            logit = self.model(x, torch.ones_like(x))
        return torch.sigmoid(logit.float()).squeeze(0).cpu().numpy()


class AudioMember:
    def __init__(self, weights, pretrained, device):
        from transformers import HubertModel
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        c = ck["config"]
        self.device = device
        self.layers = list(c["layers"])
        self.encoder = HubertModel.from_pretrained(pretrained, local_files_only=True).to(device, torch.bfloat16).eval()
        self.model = AudioProbe(len(self.layers), c["dim"], c["hidden"], c["dropout"])
        self.model.load_state_dict(ck["model"], strict=True)
        self.model.to(device).eval()
        self.reset()

    def reset(self):
        self.state = None

    @torch.no_grad()
    def step(self, utt):
        wave = np.asarray(utt.audio, dtype=np.float32)[:SR * 30]
        # 학습 음성과 같은 대역통과·notch 필터를 현재 조각에만 적용한다 (미래 음성 미사용).
        # 학습 때는 통화 전체에 적용했으므로 조각 경계 부근 값은 학습과 조금 다르다.
        if len(wave) > 30:
            wave = _notch(_bandpass(wave, SR), SR).astype(np.float32)
        feat = encode_segment(self.encoder, wave, self.layers, self.device)
        speaker = 1 if int(utt.speaker) == 1 else 0  # 학습 데이터 speaker는 0/1뿐이다
        logit, self.state = self.model.step(feat, speaker, (utt.end_ms - utt.start_ms) / 1000.0, self.state)
        return torch.sigmoid(logit).cpu().numpy()


KINDS = {"causal": CausalMember, "encoder": EncoderMember, "audio": AudioMember}
