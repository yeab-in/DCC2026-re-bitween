"""train_text.py로 학습한 best.pt를 테스트셋(Validation)에서 한 번 평가한다.

학습이 테스트 단계 전에 끊긴 실행에 쓴다. 평가 절차와 산출물은 train_text.py 마지막 테스트 블록과 같다
(test_metrics.json, confusion/test.csv, mission4-1_test.csv, test_probs_best.csv). 결과는 모델 선택에 쓰지 않는다.

--tag train --test prepared/text/train.jsonl: 학습 통화 모든 prefix 확률만 train_probs_best.csv로 쓴다
(증류 교사용, train_text.py --soft_targets). 이때 test_metrics.json·confusion은 쓰지 않는다.

사용 예
    python tools/eval_text_test.py --ckpt_dir ckpt/klue_A_atleast1 --device cuda:1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from train_text import (Collator, PrefixDataset, evaluate, load_calls, write_confusion,  # noqa: E402
                        write_val_pred)
from m4.text_model import PrefixClassifier  # noqa: E402
from m4.text_preprocess import load_tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=Path, required=True)
    ap.add_argument("--test", type=Path, default=ROOT / "prepared/text/validation.jsonl")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--tag", type=str, default="test", help="산출물 이름 (test 또는 train)")
    args = ap.parse_args()

    log_f = open(args.ckpt_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    device = torch.device(args.device)
    ck = torch.load(args.ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    tok = load_tokenizer(a["pretrained"])
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    sep_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    model = PrefixClassifier(a["pretrained"], dropout=float(a["dropout"]), head=a.get("head", "mean")).to(device)
    model.load_state_dict(ck["model"])
    log(f"[eval_text_test] best.pt epoch {ck['epoch']} dev score {ck['val_score']:.4f} | test {args.test}")

    test_d = load_calls(args.test, tok)
    test_ds = PrefixDataset(test_d, bos_id, sep_id, int(a["max_len"]))
    test_ds.items = [(c, t) for c, (s, e) in enumerate(test_d["call_ranges"]) for t in range(1, int(e - s) + 1)]
    loader_kwargs = dict(collate_fn=Collator(tok.pad_token_id), num_workers=args.num_workers, pin_memory=True)
    tm, test_reports, probs, item_call, item_t = evaluate(model, test_ds, loader_kwargs, int(a["val_max_tokens"]), device)
    tm = {k.replace("val_", "test_", 1): v for k, v in tm.items()}
    if args.tag != "test":
        write_val_pred(args.ckpt_dir, test_d["names"], probs, item_call, item_t, tag=args.tag)
        log(f"{args.tag} 예측 저장 | 통화 {len(test_d['names'])} | prefix {len(item_t)} | score {tm['test_score']:.4f}")
        return
    with open(args.ckpt_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_epoch": ck["epoch"], "dev_score": ck["val_score"], **tm, "per_class": test_reports},
                  f, ensure_ascii=False, indent=2)
    write_confusion(args.ckpt_dir / "confusion" / "test.csv", test_reports)
    write_val_pred(args.ckpt_dir, test_d["names"], probs, item_call, item_t, tag="test")
    log(f"test (best epoch {ck['epoch']}) | 통화 {len(test_d['names'])} | loss {tm['test_loss']:.4f} acc {tm['test_acc']:.4f} "
        f"macroF1 {tm['test_macro_f1']:.4f} score {tm['test_score']:.4f} | last-step macroF1 {tm['test_last_macro_f1']:.4f} "
        f"score {tm['test_last_score']:.4f} | empty {tm['test_empty_rate']:.3f}")
    log("  test F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in test_reports["val_all"].items()))


if __name__ == "__main__":
    main()
