"""과제 적응 사전학습(TAPT): 학습 통화 텍스트로 인코더를 MLM 추가 학습한다
(Don't Stop Pretraining: Adapt Language Models to Domains and Tasks).

데이터
- --train에 준 JSONL의 발화 텍스트만 쓴다. 라벨은 읽지 않는다. Validation(테스트)은 쓰지 않는다.
- 16토큰 미만 창은 버리고, 짧은 마지막 창은 앞 창과 겹치는 끝 창으로 바꾼다 (마스킹 토큰 0개 배치의 NaN 방지).
- 통화마다 train_text.py와 같은 형식([BOS] "화자: 텍스트" [SEP] ...)으로 이어 붙이고, max_len을 넘으면
  BOS + 연속 (max_len-1) 토큰 창으로 자른다.
- 학습 통화의 holdout 비율만큼을 떼어 MLM 손실을 모니터링한다 (선택에는 쓰지 않고 마지막 가중치를 저장한다).

마스킹: 토큰의 15%를 고르고 그중 80% [MASK], 10% 임의 토큰, 10% 유지 (BERT, RoBERTa 방식). epoch마다 새로 마스킹한다.

출력 (--out_dir): HF 형식 가중치(config.json, model.safetensors), 토크나이저, tapt_log.txt.
train_text.py --pretrained {out_dir}로 바로 미세조정한다 (AutoModel이 lm_head를 버리고 인코더만 읽는다).

사용 예
    python notebooks/tapt_mlm.py --pretrained ckpt/pretrained/klue-roberta-large \
        --out_dir ckpt/pretrained/klue-roberta-large-tapt --device cuda:0
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m4.text_preprocess import encode_utterance, load_tokenizer  # noqa: E402


def call_chunks(path, tok, bos_id, sep_id, max_len, limit=0, min_tokens=16):
    """JSONL -> 통화별 토큰 창 목록 [[ids, ...], ...] (통화 단위로 묶어 holdout을 통화 단위로 나눈다)."""
    calls = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            body = []
            for u in r["utterances"]:
                body.extend(encode_utterance(tok, u["speaker"], u["text_raw"]))
                body.append(sep_id)
            w = max_len - 1
            starts = list(range(0, len(body), w))
            if len(starts) > 1 and len(body) - starts[-1] < min_tokens:
                starts[-1] = len(body) - w  # 짧은 마지막 창은 앞 창과 겹치게 끝 w토큰으로 바꾼다
            wins = [[bos_id] + body[i:i + w] for i in starts]
            wins = [x for x in wins if len(x) >= min_tokens]  # 아주 짧은 통화는 버린다 (마스킹 토큰 0개 배치 -> NaN 방지)
            if wins:
                calls.append(wins)
            if limit and len(calls) >= limit:
                break
    return calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, nargs="+", default=[ROOT / "prepared/text/train.jsonl"])
    ap.add_argument("--pretrained", type=str, default=str(ROOT / "ckpt/pretrained/klue-roberta-large"))
    ap.add_argument("--out_dir", type=Path, default=ROOT / "ckpt/pretrained/klue-roberta-large-tapt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--mlm_prob", type=float, default=0.15)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--holdout", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--limit_calls", type=int, default=0, help="점검용: 파일마다 통화 수 제한")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(args.out_dir / "tapt_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    from transformers import AutoModelForMaskedLM, DataCollatorForLanguageModeling, get_linear_schedule_with_warmup

    tok = load_tokenizer(args.pretrained)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    sep_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    log(f"args {json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False)}")

    calls = [c for p in args.train for c in call_chunks(p, tok, bos_id, sep_id, args.max_len, args.limit_calls)]
    random.Random(args.seed).shuffle(calls)
    n_ho = max(1, int(len(calls) * args.holdout))
    ho = [x for c in calls[:n_ho] for x in c]
    tr = [x for c in calls[n_ho:] for x in c]
    log(f"통화 {len(calls)} (holdout {n_ho}) | 학습 창 {len(tr)} 토큰 {sum(map(len, tr))} | holdout 창 {len(ho)}")

    collator = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=args.mlm_prob)
    collate = lambda b: collator([{"input_ids": x} for x in b])  # noqa: E731

    model = AutoModelForMaskedLM.from_pretrained(args.pretrained, attn_implementation="sdpa").to(device)
    no_decay = ("bias", "LayerNorm", "layer_norm")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps_per_epoch = math.ceil(math.ceil(len(tr) / args.batch_size) / args.grad_accum)
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup_ratio), total)
    log(f"optimizer step/epoch {steps_per_epoch} | 총 step {total}")

    @torch.no_grad()
    def eval_holdout():
        model.eval()
        state = torch.get_rng_state()
        torch.manual_seed(0)  # 매번 같은 마스킹으로 epoch 간 비교한다
        tot, n = 0.0, 0
        for b in DataLoader(ho, batch_size=args.batch_size, collate_fn=collate, shuffle=False):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b)
            k = (b["labels"] != -100).sum().item()
            if k:
                tot += out.loss.item() * k
            n += k
        torch.set_rng_state(state)
        model.train()
        return tot / max(n, 1)

    log(f"epoch 0 | holdout MLM loss {eval_holdout():.4f}")
    model.train()
    for epoch in range(1, args.epochs + 1):
        # 길이가 비슷한 창끼리 묶어 padding을 줄인다
        order = sorted(range(len(tr)), key=lambda i: (len(tr[i]), random.random()))
        batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        random.shuffle(batches)
        t0, run, n_tok, n_skip = time.time(), 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for it, bi in enumerate(batches, 1):
            b = {k: v.to(device, non_blocking=True) for k, v in collate([tr[i] for i in bi]).items()}
            k = (b["labels"] != -100).sum().item()
            if k == 0:  # 마스킹된 토큰이 없으면 손실이 NaN이 되므로 건너뛴다
                n_skip += 1
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b)
            if not torch.isfinite(out.loss):
                log("중단: 손실이 유한하지 않다")
                sys.exit(1)
            (out.loss / args.grad_accum).backward()
            run += out.loss.item() * k
            n_tok += k
            if it % args.grad_accum == 0 or it == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if it % 500 == 0:
                log(f"epoch {epoch} iter {it}/{len(batches)} mlm_loss {run / n_tok:.4f} lr {sched.get_last_lr()[0]:.2e}")
        log(f"epoch {epoch} | train MLM loss {run / max(n_tok, 1):.4f} | holdout MLM loss {eval_holdout():.4f} "
            f"| 건너뛴 배치 {n_skip} | {time.time() - t0:.0f}s")

    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    log(f"저장 {args.out_dir}")


if __name__ == "__main__":
    main()
