"""Mission 4 텍스트 전처리: 발화조각 -> 누적 prefix 토큰 시퀀스.

학습(notebooks/train_text.py)과 추론(inference.py Predictor)이 이 모듈을 함께 쓴다.

처리 순서 (모든 발화에 동일 적용, 라벨에 따른 분기 없음)
1. normalize_text: NFC 정규화, 연속 공백을 한 칸으로, 앞뒤 공백 제거.
   텍스트 팀 전처리(nfc_whitespace_v1)와 같은 결과를 낸다. 부정어·숫자·문장부호는 그대로 둔다.
2. encode_utterance: "{speaker}: {text}"를 특수 토큰 없이 토큰화한다.
3. build_prefix: [BOS] utt_0 [SEP] utt_1 [SEP] ... utt_t [SEP]
   길이가 max_len을 넘으면 BOS 뒤 앞쪽 토큰을 버리고 최근 토큰을 남긴다.
   (토크나이저 기본 pair 템플릿 <s> A </s> B </s>와 같은 구분 방식)
4. build_call_sequence (causal 모델용): 통화 전체를 한 시퀀스로 만들고 발화 끝 위치를 함께 반환한다.
"""
import re
import unicodedata
from typing import List, Sequence

_WS = re.compile(r"\s+")


def load_tokenizer(pretrained_dir: str):
    """AutoTokenizer로 읽고, 실패하면 tokenizer.json을 PreTrainedTokenizerFast로 직접 읽는다.

    team-lucid/deberta-v3-base-korean은 transformers 5.x의 DebertaV2Tokenizer 생성자에서 vocab 형식 오류가
    나지만 tokenizer.json(fast) 자체는 정상이다. 특수 토큰은 special_tokens_map.json에서 가져온다.
    """
    import json
    from pathlib import Path
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        return AutoTokenizer.from_pretrained(pretrained_dir)
    except (TypeError, ValueError):
        p = Path(pretrained_dir)
        special = json.loads((p / "special_tokens_map.json").read_text(encoding="utf-8"))
        special = {k: (v["content"] if isinstance(v, dict) else v) for k, v in special.items()}
        return PreTrainedTokenizerFast(tokenizer_file=str(p / "tokenizer.json"), **special)


def normalize_text(text: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFC", text or "")).strip()


def encode_utterance(tokenizer, speaker: int, text: str) -> List[int]:
    return tokenizer(f"{int(speaker)}: {normalize_text(text)}", add_special_tokens=False)["input_ids"]


def build_call_sequence(utt_ids: Sequence[Sequence[int]], bos_id: int, sep_ids: Sequence[int]):
    """causal 모델용: [BOS] utt_0 SEP utt_1 SEP ... 와 각 발화 끝(SEP 마지막 토큰) 위치를 반환한다.

    causal mask에서 i번째 끝 위치의 hidden state는 0~i번째 발화만 본다. 따라서 한 번의 forward로
    모든 step의 출력을 얻고, 추론 시에는 새 발화 토큰만 KV cache에 덧붙여 같은 값을 얻는다.
    """
    ids: List[int] = [bos_id]
    ends: List[int] = []
    for u in utt_ids:
        ids.extend(u)
        ids.extend(sep_ids)
        ends.append(len(ids) - 1)
    return ids, ends


def build_prefix(utt_ids: Sequence[Sequence[int]], bos_id: int, sep_id: int, max_len: int) -> List[int]:
    """utt_ids[0..t]를 이어 붙여 하나의 입력 시퀀스를 만든다."""
    body: List[int] = []
    for ids in utt_ids:
        body.extend(ids)
        body.append(sep_id)
    if len(body) > max_len - 1:
        body = body[len(body) - (max_len - 1):]  # 최근 발화 우선 보존
    return [bos_id] + body
