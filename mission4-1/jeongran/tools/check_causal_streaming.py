"""causal 모델의 '통화 전체 1회 forward'(학습·평가 방식)와 '발화조각을 1개씩 넣는 방식'(inference.py step 방식)의
출력이 같은지 CPU에서 확인한다.

비교하는 세 가지:
  full  : [BOS] 조각1 SEP ... 조각N SEP 를 한 번에 forward하고 각 조각 끝 위치의 hidden state를 읽는다 (train_causal.py)
  kv    : step마다 새 조각 토큰만 넣고 이전 KV cache를 이어 쓴다 (Predictor.step 구현 예정 방식)
  redo  : step t마다 조각 0..t만으로 처음부터 forward한다 (미래 조각이 원천적으로 없는 기준)
가중치는 실제 모델 config에서 층·크기만 줄인 무작위 초기화 모델이다 (구조의 인과성 확인용, fp32).
토큰은 실제 토크나이저와 src/m4/text_preprocess.py 함수로 dev 통화에서 만든다.

사용: python tools/check_causal_streaming.py --pretrained E:/Mission4_pretrained/Qwen2.5-14B --n_calls 5
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m4.text_preprocess import build_call_sequence, encode_utterance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--dev", default=str(ROOT / "prepared/text/dev.jsonl"))
    ap.add_argument("--n_calls", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(args.pretrained)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id  # train_causal.py와 같다
    sep = tok("\n", add_special_tokens=False)["input_ids"]
    cfg = AutoConfig.from_pretrained(args.pretrained)
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size = 2, 128, 256
    cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
    if getattr(cfg, "head_dim", None) is not None:
        cfg.head_dim = 32
    if hasattr(cfg, "layer_types") and cfg.layer_types is not None:
        cfg.layer_types = cfg.layer_types[:2]
    model = AutoModel.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa").eval()
    print(f"model_type {cfg.model_type} | 층 {cfg.num_hidden_layers} hidden {cfg.hidden_size} | bos {bos} sep {sep}")

    worst = {"kv": 0.0, "redo": 0.0}
    with open(args.dev, encoding="utf-8") as f:
        for _, line in zip(range(args.n_calls), f):
            d = json.loads(line)
            utts = [encode_utterance(tok, u["speaker"], u["text_raw"]) for u in d["utterances"]]
            ids, ends = build_call_sequence(utts, bos, sep)
            with torch.no_grad():
                h_full = model(input_ids=torch.tensor([ids])).last_hidden_state[0, ends]
                cache, h_kv, h_redo, pos = DynamicCache(config=cfg), [], [], 0
                for t, u in enumerate(utts):
                    new = ([bos] if t == 0 else []) + u + sep  # step t에 새로 들어오는 토큰만
                    out = model(input_ids=torch.tensor([new]), past_key_values=cache, use_cache=True,
                                position_ids=torch.arange(pos, pos + len(new))[None])
                    cache, pos = out.past_key_values, pos + len(new)
                    h_kv.append(out.last_hidden_state[0, -1])
                    p_ids, _ = build_call_sequence(utts[:t + 1], bos, sep)
                    h_redo.append(model(input_ids=torch.tensor([p_ids])).last_hidden_state[0, -1])
            dk = (h_full - torch.stack(h_kv)).abs().max().item()
            dr = (h_full - torch.stack(h_redo)).abs().max().item()
            worst["kv"], worst["redo"] = max(worst["kv"], dk), max(worst["redo"], dr)
            print(f"{d['label_file']} | 조각 {len(utts)} 토큰 {len(ids)} | max|full-kv| {dk:.2e} | max|full-redo| {dr:.2e}"
                  f" | hidden 크기 {h_full.abs().mean():.2e}")
    print(f"최대 차이: full vs kv {worst['kv']:.2e}, full vs redo {worst['redo']:.2e}")


if __name__ == "__main__":
    main()
