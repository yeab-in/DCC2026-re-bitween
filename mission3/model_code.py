"""Mission 3 (환자 증상 인식) 앙상블 모델 코드. (지원 모델 종류: BERT 분류, Qwen LoRA, LWAN, 창분할(window))

- 입력 : 라벨링데이터(JSON) 폴더. 이 중 '전사 텍스트(utterances[*].text)'만 사용한다.
         (symptom 등 다른 라벨 필드는 읽지 않는다.)
- 모델 : 클래스(증상)별로 서로 다른 파인튜닝 모델 조합을 가중 평균하는 앙상블.
         모든 모델의 가중치/설정/토크나이저/앙상블 레시피는 체크포인트 파일 하나에 들어 있다.
         (Qwen 은 기본 가중치 + LoRA 어댑터를 담고, 추론 시 직접 합쳐서 쓴다. peft 불필요)
- 출력 : 통화(JSON)별 예측 증상 목록 (threshold 0.5 고정).

구현 메모 (모델 종류별)
  1) 'lwan'  모델 지원: KcELECTRA + 증상별 어텐션(Label-Wise Attention) 헤드
  2) 'window' 모델 지원: 긴 텍스트를 128토큰 창으로 나눠 창별 [CLS] 를 최대/평균으로 합치는 모델
  3) 빈 텍스트 안전 처리: 일반 LoRA Qwen 이 토큰 0개 입력으로 죽지 않도록 공백 한 칸으로 대체
     (비어 있지 않은 입력의 예측은 이 처리의 영향을 받지 않는다)
  * 최종 제출 체크포인트(ensemble_ckpt_t05.pt)에는 bert 분류 / lwan / qwen_lora 모델만 들어 있고,
    window 구현은 최종 앙상블에서 쓰이지 않는다 (이전 실험용 코드로 남겨 둠).
"""
import os
import json
import glob
import types
import tempfile

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer


# --------------------------------------------------------------------------- #
# 1) 입력 처리: JSON -> 텍스트   
# --------------------------------------------------------------------------- #
def build_text(data):
    """JSON 하나(dict)에서 전사 텍스트만 뽑아 하나의 문자열로 만든다.

    utterances를 startAt(발화 시작 시각) 순으로 정렬한 뒤, 각 발화의 text를
    공백 한 칸으로 이어 붙인다. 빈 발화는 건너뛴다.
    """
    utts = data.get("utterances", []) or []
    utts = sorted(utts, key=lambda u: u.get("startAt", 0))  # 같은 시각이면 원래 순서 유지
    texts = [str(u.get("text", "")).strip() for u in utts]
    return " ".join(t for t in texts if t)


def load_label_dir(label_dir):
    """label_dir 안의 모든 .json 파일을 (하위 폴더 포함) 읽어 (파일명 목록, 텍스트 목록)을 돌려준다."""
    paths = sorted(glob.glob(os.path.join(label_dir, "**", "*.json"), recursive=True))
    names, texts = [], []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                text = build_text(json.load(f))
        except Exception as e:  # 파일 하나가 깨져도 전체 실행은 계속 (빈 텍스트로 처리)
            print(f"[경고] {p} 읽기 실패: {e}")
            text = ""
        names.append(os.path.basename(p))
        texts.append(text)
    return names, texts


# --------------------------------------------------------------------------- #
# 2) Qwen 용 토크나이저 래퍼
#    EnsembleModel._predict_probs 는 tokenizer(texts, return_tensors=..., padding=...,
#    truncation=..., max_length=...) 형태로 부르므로, 같은 호출 방식을 지원하되
#    '프롬프트 모델'이면 학습 때와 똑같이 [앞 지시문] + [본문] + [뒤 지시문] 으로 만든다.
# --------------------------------------------------------------------------- #
class _QwenTokenizer:
    def __init__(self, tok, prefix=None, suffix=None, max_length=512):
        self.tok = tok
        self.use_prompt = prefix is not None
        if self.use_prompt:
            self.prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
            self.suffix_ids = tok(suffix, add_special_tokens=False)["input_ids"]
            # 학습 때와 동일: 본문 최대 길이 = 전체 최대 길이 - 앞뒤 지시문 토큰 수
            self.body_max = max_length - len(self.prefix_ids) - len(self.suffix_ids)

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=512):
        if not self.use_prompt:  # 일반 LoRA 모델: 본문만 512 토큰으로 자름 (학습 때와 동일)
            # 빈 텍스트는 토큰이 0개가 되어 새 transformers 에서 오류가 나므로
            # 공백 한 칸으로 바꾼다. 비어 있지 않은 텍스트는 그대로 둔다.
            texts = [t if str(t).strip() else " " for t in texts]
            return self.tok(texts, return_tensors=return_tensors, padding=padding,
                            truncation=truncation, max_length=max_length)
        ids = []
        for t in texts:  # 프롬프트 모델은 앞뒤 지시문이 항상 붙으므로 빈 텍스트여도 안전하다
            body = self.tok(str(t), add_special_tokens=False, truncation=True,
                            max_length=self.body_max)["input_ids"]
            ids.append(self.prefix_ids + body + self.suffix_ids)
        return self.tok.pad({"input_ids": ids}, return_tensors=return_tensors)


# --------------------------------------------------------------------------- #
# 3) LWAN 모델: KcELECTRA + Label-Wise Attention
#    학습 때 쓴 클래스와 '같은 이름의 층'을 만들어야 저장된 가중치가 그대로 들어간다.
#      encoder.*  : KcELECTRA 본체
#      proj       : 토큰 hidden(768) -> attention 공간(att_dim=256)
#      query      : attention 공간 -> 증상 수(9). 열 하나가 증상 하나의 query 벡터
#      cls_w/cls_b: 증상마다 독립적인 선형 분류기
#      pos_weight : 학습 손실에만 쓰던 값(추론에는 영향 없음). 가중치 파일에 들어 있어 자리만 만든다.
# --------------------------------------------------------------------------- #
class _LWANNet(nn.Module):
    def __init__(self, config, n_classes, att_dim):
        super().__init__()
        self.encoder = AutoModel.from_config(config)
        d = self.encoder.config.hidden_size
        self.proj = nn.Linear(d, att_dim)
        self.query = nn.Linear(att_dim, n_classes, bias=False)
        self.drop = nn.Dropout(0.1)
        self.cls_w = nn.Parameter(torch.zeros(n_classes, d))
        self.cls_b = nn.Parameter(torch.zeros(n_classes))
        self.register_buffer("pos_weight", torch.zeros(n_classes))

    def forward(self, input_ids=None, attention_mask=None, **kw):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (B, L, d)
        z = torch.tanh(self.proj(h))                                  # (B, L, att_dim)
        scores = self.query(z).float()                                # (B, L, C) 토큰 x 증상 점수
        scores = scores.masked_fill(~attention_mask.bool().unsqueeze(-1), -1e4)  # 패딩 토큰 무시
        attn = torch.softmax(scores, dim=1).to(h.dtype)               # 증상별 토큰 가중치(합=1)
        ctx = torch.einsum("blc,bld->bcd", attn, h)                   # (B, C, d) 증상별 context
        logits = (self.drop(ctx) * self.cls_w).sum(-1) + self.cls_b   # (B, C) 증상별 로짓 (eval 에서 dropout 꺼짐)
        return types.SimpleNamespace(logits=logits)                   # BERT 와 같은 .logits 인터페이스


# --------------------------------------------------------------------------- #
# 4) 창분할(window) 모델
#    텍스트를 토큰 128개씩(stride 64, 최대 12창) 잘라 창마다 [CLS]..[SEP] 를 붙여 인코딩하고,
#    창별 [CLS] 벡터를 '창 방향 최대'와 '창 방향 평균'으로 합쳐 이어 붙인 뒤(768+768=1536) 분류한다.
#    저장된 val 확률과 비교해 이 방식이 학습 때와 같음을 확인했다(평균절대오차 0.0004).
# --------------------------------------------------------------------------- #
class _WindowNet(nn.Module):
    def __init__(self, config, n_classes, win=128, stride=64, max_win=12):
        super().__init__()
        self.backbone = AutoModel.from_config(config)
        self.head = nn.Linear(2 * self.backbone.config.hidden_size, n_classes)
        self.win, self.stride, self.max_win = win, stride, max_win

    @torch.no_grad()
    def window_logits(self, texts, tok, device, chunk=48):
        """texts(문자열 목록) -> (N, 9) 로짓. 창을 모아 chunk 개씩 인코딩한다."""
        cls_id, sep_id, unk_id = tok.cls_token_id, tok.sep_token_id, tok.unk_token_id
        seqs, owner = [], []
        for i, t in enumerate(texts):
            ids = tok(str(t), add_special_tokens=False)["input_ids"] or [unk_id]  # 빈 텍스트 안전 처리
            L = len(ids)
            starts = list(range(0, max(L - self.win, 0) + 1, self.stride))
            if starts[-1] + self.win < L:          # 마지막 창은 끝에 맞춰 정렬(tailfix)
                starts.append(L - self.win)
            for s in starts[: self.max_win]:       # 최대 12창
                seqs.append([cls_id] + ids[s:s + self.win] + [sep_id])
                owner.append(i)

        cls_vecs = []
        for a in range(0, len(seqs), chunk):
            b = tok.pad({"input_ids": seqs[a:a + chunk]}, return_tensors="pt").to(device)
            h = self.backbone(**b).last_hidden_state
            cls_vecs.append(h[:, 0].float())       # 창별 [CLS]
        cls_vecs = torch.cat(cls_vecs)
        owner_t = torch.tensor(owner, device=cls_vecs.device)

        feats = []
        for i in range(len(texts)):
            c = cls_vecs[owner_t == i]             # 이 텍스트의 창들 (n_win, 768)
            feats.append(torch.cat([c.max(0).values, c.mean(0)]))   # [최대, 평균] 순서가 학습 때와 같다
        return self.head(torch.stack(feats))


# --------------------------------------------------------------------------- #
# 5) 앙상블 모델
# --------------------------------------------------------------------------- #
class EnsembleModel:
    """체크포인트 하나에서 여러 모델을 복원해 클래스별 가중 평균 앙상블로 예측한다."""

    def __init__(self, ckpt_path, device=None, half=False):
        # mmap: 큰 파일 전체를 RAM에 한 번에 올리지 않고 필요할 때 읽는다.
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.ckpt = ckpt
        self.class_names = ckpt["class_names"]   # 9개 증상 이름 (출력 순서)
        self.threshold = ckpt["threshold"]       # 0.5 고정
        self.max_length = ckpt["max_length"]     # 토큰 최대 길이 (512)
        self.recipe = ckpt["recipe"]             # {증상: {모델이름: 횟수(가중치)}}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = half and self.device == "cuda"   # BERT 계열 fp16 추론 (선택 사항)

    # ---- 공통 도우미: config/토크나이저 파일을 임시 폴더에 풀어 읽는다 ------ #
    @staticmethod
    def _config_and_tokenizer(config_dict, tokenizer_files):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump(config_dict, f, ensure_ascii=False)
            for fn, content in tokenizer_files.items():
                with open(os.path.join(tmp, fn), "wb") as f:
                    f.write(content)
            return AutoConfig.from_pretrained(tmp), AutoTokenizer.from_pretrained(tmp)

    # ---- BERT 계열  ------------------------------------------- #
    def _load_bert(self, name, info):
        config, tokenizer = self._config_and_tokenizer(info["config"], info["tokenizer_files"])
        model = AutoModelForSequenceClassification.from_config(config)
        missing, unexpected = model.load_state_dict(info["state_dict"], strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        unexpected = [k for k in unexpected if "position_ids" not in k]
        if missing or unexpected:
            raise RuntimeError(f"[{name}] 가중치 불일치 missing={missing[:3]} unexpected={unexpected[:3]}")

        model = model.half() if self.half else model.float()
        return model.to(self.device).eval(), tokenizer

    # ---- LWAN ---------------------------------------------------- #
    def _load_lwan(self, name, info):
        config, tokenizer = self._config_and_tokenizer(info["config"], info["tokenizer_files"])
        model = _LWANNet(config, len(self.class_names), info["att_dim"])
        missing, unexpected = model.load_state_dict(info["state_dict"], strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        unexpected = [k for k in unexpected if "position_ids" not in k]
        if missing or unexpected:
            raise RuntimeError(f"[{name}] 가중치 불일치 missing={missing[:3]} unexpected={unexpected[:3]}")
        return model.float().to(self.device).eval(), tokenizer

    # ---- 창분할(window) ------------------------------------------ #
    def _load_window(self, name, info):
        config, tokenizer = self._config_and_tokenizer(info["config"], info["tokenizer_files"])
        w = info["window"]
        model = _WindowNet(config, len(self.class_names), w["win"], w["stride"], w["max_win"])
        missing, unexpected = model.load_state_dict(info["state_dict"], strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        unexpected = [k for k in unexpected if "position_ids" not in k]
        if missing or unexpected:
            raise RuntimeError(f"[{name}] 가중치 불일치 missing={missing[:3]} unexpected={unexpected[:3]}")
        return model.float().to(self.device).eval(), tokenizer

    # ---- Qwen LoRA  -------------------------------------------- #
    def _load_qwen(self, name, info):
        """기본 가중치를 올리고 LoRA 를 직접 합쳐서(merge) 추론용 모델을 만든다."""
        base = self.ckpt["bases"][info["base"]]
        # GPU 에서는 fp16 (학습 때도 fp16 계산), CPU 점검용은 fp32
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        config, tok = self._config_and_tokenizer(base["config"], info["tokenizer_files"])
        if tok.pad_token is None:                      # 학습 때와 동일하게 eos 로 대체
            tok.pad_token = tok.eos_token
        config.pad_token_id = tok.pad_token_id         # 분류 헤드가 '마지막 실제 토큰'을 찾는 데 필요

        # 처음부터 목표 장치/정밀도로 만들어 메모리 낭비와 시간을 줄인다
        prev = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device(self.device):
                model = AutoModelForSequenceClassification.from_config(config)
        finally:
            torch.set_default_dtype(prev)
        model = model.to(dtype)

        # 1) 기본 가중치 로드 (분류 헤드 score 는 기본 가중치에 없는 것이 정상)
        missing, unexpected = model.load_state_dict(base["state_dict"], strict=False)
        missing = [k for k in missing if k != "score.weight"]
        if missing or unexpected:
            raise RuntimeError(f"[{name}] 기본 가중치 불일치 missing={missing[:3]} unexpected={unexpected[:3]}")

        with torch.no_grad():
            # 2) LoRA 합치기: W <- W + (alpha / r) * (B @ A)   (fp32 로 계산 후 원래 정밀도로 저장)
            scale = info["lora_alpha"] / info["r"]
            params = dict(model.named_parameters())
            ad = info["adapter"]
            for k_a in [k for k in ad if ".lora_A." in k]:
                k_b = k_a.replace(".lora_A.", ".lora_B.")
                target = k_a.split(".lora_A.")[0]
                if target.startswith("base_model.model."):
                    target = target[len("base_model.model."):]
                w = params[target + ".weight"]
                A = ad[k_a].to(w.device, torch.float32)
                B = ad[k_b].to(w.device, torch.float32)
                w.data.copy_((w.data.float() + scale * (B @ A)).to(w.dtype))
            # 3) 학습된 분류 헤드(score) 덮어쓰기
            model.score.weight.data.copy_(info["score"].to(model.score.weight.device, model.score.weight.dtype))

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        wrapped = _QwenTokenizer(tok, info.get("prefix"), info.get("suffix"), self.max_length)
        return model, wrapped

    def _load_one(self, name):
        """체크포인트 안의 모델 하나를 (모델, 토크나이저)로 복원한다. 종류(type)에 따라 분기."""
        info = self.ckpt["models"][name]
        kind = info.get("type")
        if kind == "qwen_lora":
            return self._load_qwen(name, info)
        if kind == "lwan":
            return self._load_lwan(name, info)
        if kind == "window":
            return self._load_window(name, info)
        return self._load_bert(name, info)

    @torch.no_grad()
    def _predict_probs(self, model, tokenizer, texts, batch_size):
        """모델 하나로 모든 텍스트의 9개 증상 확률(sigmoid)을 계산한다. 형태: (N, 9)"""
        order = np.argsort([len(t) for t in texts])   # 길이순으로 묶어 패딩 낭비를 줄인다
        probs = np.zeros((len(texts), len(self.class_names)), dtype=np.float32)
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            batch_texts = [texts[j] for j in idx]
            if isinstance(model, _WindowNet):          # 창분할 모델은 텍스트를 직접 받아 창으로 나눈다
                logits = model.window_logits(batch_texts, tokenizer, self.device).float()
            else:
                enc = tokenizer(batch_texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=self.max_length).to(self.device)
                logits = model(**enc).logits.float()
            probs[idx] = torch.sigmoid(logits).cpu().numpy()
        return probs

    def predict_per_model(self, texts, batch_size=16, verbose=True):
        """레시피에 쓰이는 모델을 하나씩 로드해 추론하고 {모델이름: (N,9) 확률}을 돌려준다."""
        needed = sorted({m for weights in self.recipe.values() for m in weights})
        per_model = {}
        for k, name in enumerate(needed, 1):
            if verbose:
                print(f"[{k}/{len(needed)}] {name} 추론 중...", flush=True)
            model, tokenizer = self._load_one(name)
            per_model[name] = self._predict_probs(model, tokenizer, texts, batch_size)
            del model, tokenizer                      # 다음 모델을 위해 메모리 반환
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return per_model

    def combine(self, per_model):
        """증상별 레시피(모델:횟수)로 가중 평균 확률을 만든다. 형태: (N, 9)"""
        n = next(iter(per_model.values())).shape[0]
        final = np.zeros((n, len(self.class_names)), dtype=np.float64)
        for c_idx, c_name in enumerate(self.class_names):
            weights = self.recipe[c_name]
            total = float(sum(weights.values()))
            final[:, c_idx] = sum(w * per_model[m][:, c_idx] for m, w in weights.items()) / total
        return final

    def predict(self, texts, batch_size=16, verbose=True):
        """(앙상블 확률 (N,9), 모델별 확률 dict)를 돌려준다."""
        per_model = self.predict_per_model(texts, batch_size, verbose)
        return self.combine(per_model), per_model

    def to_symptom_strings(self, probs):
        """확률 -> 대회 출력 형식의 문자열. 예: "['두통', '복통']", 없으면 "[]" """
        return [str([c for c, p in zip(self.class_names, row) if p >= self.threshold])
                for row in probs]
