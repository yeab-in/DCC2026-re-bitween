"""Mission 4 단계별 확률 파일 만들기 (파일 3).

학습이 끝난 모델(best.pt)로 dev(또는 Validation)의 모든 통화, 모든 step에 대해
증상 9개의 확률을 한 번에 계산해 저장한다.
이 파일 하나가 있으면 GPU 없이 (1) 4-1 임계값/top-1 규칙, (2) 4-2 중단 정책,
(3) 모델 앙상블을 시뮬레이션할 수 있다.
"""
import argparse
import os
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import mission4_data as m


def batched_probs(texts, run_batch, bs, log_every=50):
    """texts 전체의 확률을 (N, 9)로 돌려준다.

    긴 텍스트끼리 묶어야 패딩이 줄어 빠르다. 그래서 길이순으로 정렬해 배치를 만들고,
    결과는 원래 순서(texts 순서)로 되돌려 놓는다.
    run_batch(텍스트 리스트) -> (len, 9) 배열
    """
    n = len(texts)
    order = np.argsort([-len(t) for t in texts], kind="stable")
    out = np.zeros((n, len(m.SYMPTOMS)), dtype=np.float32)
    t0 = time.time()
    for bi, i in enumerate(range(0, n, bs)):
        idx = order[i:i + bs]
        out[idx] = run_batch([texts[j] for j in idx])
        if (bi + 1) % log_every == 0:
            done = i + len(idx)
            print(f"{done}/{n} ({done / (time.time() - t0):.0f} 샘플/초)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)       # 학습 때 쓴 사전학습 모델 이름
    ap.add_argument("--ckpt", required=True)        # 예: .../kcelectra_v2/best.pt
    ap.add_argument("--jsonl", default="dev.jsonl")  # data_dir 안의 파일. dev.jsonl 또는 validation.jsonl
    ap.add_argument("--out", required=True)         # 저장할 .npz 경로
    ap.add_argument("--data_dir", default="/content/data")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--limit_calls", type=int, default=0)   # 0이면 전부. 시험 삼아 돌릴 때만 사용
    args = ap.parse_args()
    device = "cuda"

    # 1) 데이터: 통화마다 step=1..n 전부
    excluded = m.load_excluded(os.path.join(args.data_dir, "excluded_calls.csv"))
    calls = m.load_calls(os.path.join(args.data_dir, args.jsonl), excluded)
    if args.limit_calls:
        calls = calls[: args.limit_calls]
    call_idx, step, texts = [], [], []
    for ci, c in enumerate(calls):
        for k in range(1, len(c["utts"]) + 1):
            call_idx.append(ci)
            step.append(k)
            texts.append(m.build_prefix_text(c["utts"][:k]))
    print(f"통화 {len(calls)}개 / step 합계 {len(texts)}개")

    # 2) 모델: 학습된 가중치를 얹는다
    tok = AutoTokenizer.from_pretrained(args.model)
    collate = m.Collator(tok, args.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(m.SYMPTOMS), problem_type="multi_label_classification")
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.to(device).eval()

    @torch.no_grad()
    def run_batch(batch_texts):
        enc = collate([{"text": t, "labels": [0.0] * len(m.SYMPTOMS)} for t in batch_texts])
        enc.pop("labels")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits
        return torch.sigmoid(logits.float()).cpu().numpy()

    probs = batched_probs(texts, run_batch, args.bs)

    # 3) 저장: 확률 + 어느 통화/step인지 + 정답
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        probs=probs,                                                    # (N, 9) float32
        call_idx=np.array(call_idx, dtype=np.int32),                    # 각 행이 몇 번째 통화인지
        step=np.array(step, dtype=np.int16),                            # 1부터 시작
        call_files=np.array([c["label_file"] for c in calls]),          # 통화 이름 (call_idx로 찾음)
        gold=np.array([c["labels"] for c in calls], dtype=np.int8),     # (통화 수, 9) 최종 증상
        n_utts=np.array([len(c["utts"]) for c in calls], dtype=np.int16),
        symptoms=np.array(m.SYMPTOMS),
    )
    print("저장:", args.out, "| 평균 확률(증상별):", np.round(probs.mean(axis=0), 3))


if __name__ == "__main__":
    main()
