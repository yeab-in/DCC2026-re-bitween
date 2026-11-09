"""학습된 텍스트 모델(best.pt)로 모든 prefix의 pooled embedding과 logit을 추출한다.

임베딩 공간 오버샘플링(SMOTE, Borderline-SMOTE) 실험과 텍스트+음성 결합 헤드 학습에 쓴다.
encoder는 고정이며, 출력은 PrefixClassifier.forward의 mean pooling 결과(dropout·head 이전)다.

--unit prefix: 입력 = 0..t 조각 누적 prefix (기본)
--unit utt   : 입력 = t번째 조각 하나만. 인과적 집계기(GRU 등) 비교 실험용 (notebooks/train_aggregator.py)

출력 (out_dir, utt이면 파일 이름의 text가 utt가 된다)
  {name}_text_emb.npy   [n_prefix, hidden] float16   n_prefix = 발화조각 수 (prefix t = 1..N)
  {name}_text_logit.npy [n_prefix, 9] float32
  {name}_text_index.json  label_files, offsets(통화별 prefix 시작), labels, ckpt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from train_text import (Collator, PrefixClassifier, PrefixDataset, SYMPTOM_CLASSES,  # noqa: E402
                        load_calls, load_tokenizer, token_budget_batches)


class UttDataset(PrefixDataset):
    """항목 (call, t)의 입력을 t번째 조각 하나로 바꾼다: [BOS] utt_t [SEP]."""

    def utt_ids(self, call, t):
        i = int(self.d["call_ranges"][call][0]) + t - 1
        off = self.d["offsets"]
        return [self.d["flat"][off[i]:off[i + 1]].tolist()]

    def seq_len(self, call, t):
        i = int(self.d["call_ranges"][call][0]) + t - 1
        return min(2 + int(self.d["offsets"][i + 1] - self.d["offsets"][i]), self.max_len)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=Path, required=True)
    ap.add_argument("--pretrained", type=str, required=True)
    ap.add_argument("--split_jsonl", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "prepared/text_emb")
    ap.add_argument("--unit", choices=["prefix", "utt"], default="prefix")
    ap.add_argument("--max_tokens", type=int, default=32768)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ck = torch.load(args.ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    max_len = int(ck["max_len"])
    tok = load_tokenizer(args.pretrained)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    sep = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    d = load_calls(args.split_jsonl, tok)
    ds = (UttDataset if args.unit == "utt" else PrefixDataset)(d, bos, sep, max_len)
    kind = "utt" if args.unit == "utt" else "text"
    ds.items = [(c, t) for c, (s, e) in enumerate(d["call_ranges"]) for t in range(1, int(e - s) + 1)]

    device = torch.device(args.device)
    model = PrefixClassifier(args.pretrained, load_weights=False)
    model.load_state_dict(ck["model"])
    model.eval().to(device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hidden = model.encoder.config.hidden_size
    emb = np.lib.format.open_memmap(args.out_dir / f"{args.name}_{kind}_emb.npy", mode="w+", dtype=np.float16,
                                    shape=(len(ds), hidden))
    logit = np.zeros((len(ds), len(SYMPTOM_CLASSES)), dtype=np.float32)
    batches = token_budget_batches(ds, args.max_tokens)
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=Collator(tok.pad_token_id), num_workers=4)
    with torch.no_grad():
        for n, (b_idx, (x, m, _)) in enumerate(zip(batches, loader)):
            x, m = x.to(device), m.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.encoder(input_ids=x, attention_mask=m).last_hidden_state
            mm = m.unsqueeze(-1).float()
            pooled = (h.float() * mm).sum(1) / mm.sum(1).clamp(min=1.0)
            emb[b_idx] = pooled.cpu().numpy().astype(np.float16)
            logit[b_idx] = model.head(pooled).cpu().numpy()
            if n % 2000 == 0:
                print(f"[{args.name}] batch {n}/{len(batches)}", flush=True)
    emb.flush()
    np.save(args.out_dir / f"{args.name}_{kind}_logit.npy", logit)
    offsets = np.cumsum([0] + [int(e - s) for s, e in d["call_ranges"]]).tolist()
    json.dump({"label_files": d["names"], "offsets": offsets, "labels": d["labels"].astype(int).tolist(),
               "ckpt": str(args.ckpt_dir / "best.pt"), "max_len": max_len, "unit": args.unit},
              open(args.out_dir / f"{args.name}_{kind}_index.json", "w", encoding="utf-8"))
    print(f"[{args.name}] done {len(ds)} prefixes", flush=True)


if __name__ == "__main__":
    main()
