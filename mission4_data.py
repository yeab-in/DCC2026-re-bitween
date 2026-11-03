"""Mission 4 데이터 모듈 (파일 1).

학습 코드와 inference.py(Predictor)가 같이 import해서 쓴다.
핵심은 "앞 k개 발화 -> 텍스트 한 줄" 변환을 한 곳에서만 정의하는 것이다.
학습 때와 추론 때 입력 문자열이 한 글자라도 다르면 성능이 조용히 떨어진다.
"""
import json
import random
import unicodedata

import torch
from torch.utils.data import Dataset

# 증상 9개. 순서는 PDF 표기 순서이고, 확률 벡터의 열 순서도 항상 이걸 따른다.
SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
CLASS2IDX = {c: i for i, c in enumerate(SYMPTOMS)}

# speaker: 0 = 119 상담원, 1 = 신고자 (템플릿 Utterance.speaker 규칙)
SPEAKER_TAG = {0: "[119]", 1: "[신고자]"}


def normalize_text(text):
    """서린 님 전처리(nfc_whitespace_v1)와 같은 규칙: NFC 정규화 + 공백 정리.

    train/dev/validation.jsonl의 text는 text_raw에 이 함수를 적용한 값과
    75만 발화 전부 일치하는 것을 확인했다. 추론 때는 템플릿이 주는 utt.text(원문)에
    이 함수를 먼저 적용해야 학습 입력과 같아진다.
    """
    if text is None:
        return ""
    return " ".join(unicodedata.normalize("NFC", text).split())


def format_utt(speaker, text):
    """발화 1개 -> '[신고자] 텍스트'. 화자 태그로 누가 말했는지 모델에 알려 준다."""
    tag = SPEAKER_TAG.get(speaker, "[기타]")
    return f"{tag} {normalize_text(text)}".strip()


def build_prefix_text(formatted_utts):
    """이미 format_utt를 거친 발화 리스트(앞 k개)를 한 문자열로 합친다."""
    return " ".join(formatted_utts)


def symptoms_to_multihot(symptoms):
    vec = [0.0] * len(SYMPTOMS)
    for s in symptoms:
        if s in CLASS2IDX:
            vec[CLASS2IDX[s]] = 1.0
    return vec


def load_excluded(csv_path):
    """excluded_calls.csv에서 제외할 label_file 집합을 읽는다."""
    import csv
    with open(csv_path, encoding="utf-8") as f:
        return {row["label_file"] for row in csv.DictReader(f)}


def load_calls(jsonl_path, excluded=frozenset()):
    """jsonl(통화 1건 = 1줄)을 읽어 모델에 필요한 것만 남긴다.

    반환: [{'label_file', 'labels'(멀티핫), 'utts'(format_utt를 거친 문자열 리스트)}, ...]
    utts[i]가 step i+1 시점에 들어오는 발화다. 빈 발화도 지우지 않는다(step이 밀리기 때문).
    """
    calls = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["label_file"] in excluded:
                continue
            utts = [format_utt(u["speaker"], u["text"]) for u in r["utterances"]]
            calls.append({
                "label_file": r["label_file"],
                "labels": symptoms_to_multihot(r["labels"]),
                "utts": utts,
            })
    return calls


def sample_prefixes(calls, per_call, seed):
    """학습용 (통화 번호, k) 목록을 만든다. 통화마다 k를 per_call개 뽑는다.

    - k = 앞에서부터 몇 개 발화를 보여 줄지 (1~n)
    - 전체 통화(k=n)는 항상 넣는다. 최종 시점 성능을 놓치지 않기 위해서다.
    - 나머지는 1~n-1 중 무작위. seed를 고정하면 모델 4개가 같은 샘플로 학습된다.
    """
    rng = random.Random(seed)
    samples = []
    for ci, c in enumerate(calls):
        n = len(c["utts"])
        ks = {n}
        others = list(range(1, n))
        rng.shuffle(others)
        ks.update(others[: max(0, per_call - 1)])
        samples.extend((ci, k) for k in sorted(ks))
    return samples


class PrefixDataset(Dataset):
    """(통화, k) 하나 = 학습 샘플 하나. 정답은 그 통화의 '최종 증상'이다."""

    def __init__(self, calls, samples):
        self.calls = calls
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ci, k = self.samples[i]
        c = self.calls[ci]
        return {"text": build_prefix_text(c["utts"][:k]), "labels": c["labels"]}


def iter_all_steps(calls):
    """평가용. 통화마다 step=1..n 전부를 (label_file, step, text, labels)로 낸다.

    step별 확률 파일을 만들 때 쓴다. step은 1부터 시작(템플릿 CSV의 step 규칙).
    """
    for c in calls:
        for k in range(1, len(c["utts"]) + 1):
            yield c["label_file"], k, build_prefix_text(c["utts"][:k]), c["labels"]


class Collator:
    """텍스트 리스트를 토큰으로 바꿔 배치로 묶는다. 토큰화는 여기서 배치마다 한다.

    truncation_side='left': 512토큰을 넘으면 앞쪽(오래된 발화)을 자르고 최근 발화를 남긴다.
    """

    def __init__(self, tokenizer, max_length=512):
        self.tok = tokenizer
        self.tok.truncation_side = "left"
        self.max_length = max_length

    def __call__(self, batch):
        enc = self.tok(
            [b["text"] for b in batch],
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.float32)
        return enc
