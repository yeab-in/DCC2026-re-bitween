"""미션 4-2 원본 발화 스트림 추론. 저장 확률과 정답은 읽지 않습니다."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import unicodedata

import numpy as np
import torch

from model_math import PrefixClassifier, features46, prefix_ids, probability_logit, sigmoid, stop_network

LABELS = ("고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란")
MEMBERS = (
    "klue_roberta_w3", "klue_roberta_asl_mc3f", "koelectra_small_sw2",
    "kcelectra_v2_asl", "klue_roberta_asl_s43", "lyb_large_early4",
)
BASE_MODELS = {
    "klue_roberta_w3": "klue/roberta-base",
    "klue_roberta_asl_mc3f": "klue/roberta-base",
    "koelectra_small_sw2": "monologg/koelectra-small-v3-discriminator",
    "kcelectra_v2_asl": "beomi/KcELECTRA-base-v2022",
    "klue_roberta_asl_s43": "klue/roberta-base",
    "lyb_large_early4": "klue/roberta-large",
}
RULES = ((1, 3, .40), (6, 2, .40), (7, 4, .45))
PACKAGE = Path(__file__).resolve().parent
STOPPER_HASH = "041962fcae8d624c5128fd1b53c380055b4e6bfa8335fe605db21f4f3c5f01fb"


class Decision:
    """현재 발화까지의 모델 확률만 받아 중단 여부와 증상 목록을 반환합니다."""

    def __init__(self, checkpoint):
        config = json.loads((PACKAGE / "config.json").read_text(encoding="utf-8-sig"))
        if tuple(config["members"]) != MEMBERS:
            raise ValueError("중단 모델의 앙상블 순서와 설정이 다릅니다.")
        self.temperature = config["T"]
        self.thresholds = config["c"]
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != STOPPER_HASH:
            raise ValueError("확인한 버전의 중단 가중치를 사용해 주세요.")
        self.pack = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.nets = []
        for state in self.pack["nets"]:
            net = stop_network().eval()
            net.load_state_dict(state, strict=True)
            self.nets.append(net)
        self.reset()

    def reset(self):
        self.history = []
        self.ensemble = []

    @torch.inference_mode()
    def step(self, raw):
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape != (6, 9) or not ((0 <= raw) & (raw <= 1)).all():
            raise ValueError("6개 모델의 9개 증상 확률이 필요합니다.")
        calibrated = np.stack([
            sigmoid(probability_logit(row) / self.temperature[name])
            for row, name in zip(raw, MEMBERS)
        ]).astype(np.float32)
        prob = sigmoid(probability_logit(calibrated).mean(axis=0))
        self.history.append(calibrated)
        self.ensemble.append(prob)

        original = prob >= .5
        chosen = original.copy()
        votes, avg, high = (raw >= .5).sum(0), raw.mean(0), raw.max(0)
        for j, count, floor in RULES:
            chosen[j] |= votes[j] >= count and avg[j] >= floor and high[j] >= .60
            chosen[j] &= not (original[j] and votes[j] <= 2 and high[j] < .60)
        labels = [name for name, bit in zip(LABELS, chosen) if bit]
        step, count = len(self.ensemble), int(original.sum())
        if step < 5 or count == 0:
            return False, labels

        features = features46(
            np.asarray(self.ensemble), np.stack(self.history, axis=1),
            np.arange(1, step + 1), np.array([0]),
        )[-1:]
        x = torch.from_numpy(((features - self.pack["mu"]) / self.pack["sd"]).astype(np.float32))
        gain = sum(float((net(x) * self.pack["YS"] / len(self.nets)).item()) for net in self.nets)
        return gain <= self.thresholds[min(count, 3) - 1], labels


class StreamingModel:
    """현재까지의 문장으로 6개 모델을 실행합니다."""

    def __init__(self, ckpt_path, device):
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        checkpoint = Path(ckpt_path)
        self.device = torch.device(device)
        self.amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        weight_root = Path(os.environ.get("MISSION4_WEIGHT_DIR", str(checkpoint.parent / "weights")))
        self.decision = Decision(checkpoint)
        self.models = {}
        self.tokenizers = {}
        for member in MEMBERS:
            original = "klue_roberta_asl" if member == "klue_roberta_asl_mc3f" else member
            weights = weight_root / original / "best.pt"
            if not weights.is_file():
                raise FileNotFoundError(f"가중치가 없습니다: {weights}")
            assets = weight_root / original / "assets"
            source = str(assets) if assets.is_dir() else BASE_MODELS[member]
            tokenizer = AutoTokenizer.from_pretrained(source)
            tokenizer.truncation_side = "left"
            config = AutoConfig.from_pretrained(source, num_labels=9, problem_type="multi_label_classification")
            state = torch.load(weights, map_location="cpu", weights_only=True)
            if member == "lyb_large_early4":
                if tuple(state["classes"]) != LABELS:
                    raise ValueError("대형 모델의 증상 순서가 다릅니다.")
                model = PrefixClassifier(AutoModel.from_config(config, attn_implementation="sdpa"),
                                         config.hidden_size, float(state["dropout"]))
                self.large_max_len = int(state["max_len"])
                state = state["model"]
            else:
                model = AutoModelForSequenceClassification.from_config(config)
            model.load_state_dict(state, strict=True)
            self.models[member] = model.to(self.device).eval()
            self.tokenizers[member] = tokenizer
        self.reset()

    def reset(self):
        self.decision.reset()
        self.utterances = []
        self.large_tokens = []
        self.last_symptoms = []

    def precision(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else nullcontext()

    def classify(self, member, text, seed=None):
        model = self.models[member]
        encoded = self.tokenizers[member](text, truncation=True, max_length=512,
                                          return_tensors="pt").to(self.device)
        if seed is None:
            with self.precision():
                return model(**encoded).logits[0].float().sigmoid().cpu().numpy()

        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            for layer in model.modules():
                if isinstance(layer, torch.nn.Dropout):
                    layer.train()
            try:
                with self.precision():
                    return model(**encoded).logits[0].float().sigmoid().cpu().numpy()
            finally:
                model.eval()

    @torch.inference_mode()
    def step(self, text, speaker):
        body = " ".join(unicodedata.normalize("NFC", text or "").split())
        tag = {0: "[119]", 1: "[신고자]"}.get(speaker, "[기타]")
        self.utterances.append(f"{tag} {body}".strip())
        current = " ".join(self.utterances)
        shortened = " ".join(self.utterances[1:]) if len(self.utterances) > 1 else current
        rows = []
        for member in MEMBERS:
            if member == "lyb_large_early4":
                tok = self.tokenizers[member]
                self.large_tokens.append(tok.encode(f"{speaker}: {body}", add_special_tokens=False))
                bos = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
                sep = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
                ids = prefix_ids(self.large_tokens, len(self.large_tokens), bos, sep, self.large_max_len)
                x = torch.tensor([ids], device=self.device)
                with self.precision():
                    prediction = self.models[member](x, torch.ones_like(x))[0].float().sigmoid().cpu().numpy()
            elif member == "klue_roberta_asl_mc3f":
                # 공유 설명으로 재구성한 방식입니다. 원래 배치 난수 순서는 별도로 검증합니다.
                runs = [self.classify(member, current), self.classify(member, shortened)]
                runs.extend(self.classify(member, current, seed) for seed in (0, 1, 2))
                prediction = np.mean(runs, axis=0)
            else:
                prediction = self.classify(member, current)
            rows.append(prediction)
        stop, self.last_symptoms = self.decision.step(np.stack(rows))
        return stop, self.last_symptoms

