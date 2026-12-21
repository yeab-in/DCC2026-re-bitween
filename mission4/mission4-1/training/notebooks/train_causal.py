"""Mission 4-1 causal 스트리밍 모델 학습: Kanana-1.5-2.1B-base + LoRA, 발화 끝마다 9개 증상 multi-label 분류.

데이터·검증·지표·출력 파일은 train_text.py와 같다 (같은 함수를 import한다).
분할: 학습 train.jsonl, early stopping dev.jsonl, 테스트 validation.jsonl (학습 후 best.pt로 한 번만 평가, test_* 파일).
--load_4bit 1: 8B급 모델(예: llama-3-Korean-Bllossom-8B)을 NF4 4bit로 읽어 24GB GPU 한 장에서 LoRA 학습한다.
--predict_train 1: 학습 없이 out_dir/best.pt로 학습 통화 모든 step 확률을 train_probs_best.csv로 쓴다 (증류 교사용).
--evals_per_epoch k: epoch마다 k번 dev 평가 (train_text.py와 같다). patience는 평가 횟수 단위가 된다.
--ema d: LoRA·헤드 가중치 EMA (train_text.py WeightEMA). 평가·best.pt 저장은 EMA 가중치로 한다.
차이점
- 통화 전체를 한 번 forward하고, 각 발화 끝 위치의 출력을 그 step의 예측으로 쓴다.
  causal attention이므로 step t 출력은 0~t번째 발화에만 의존한다 (미래 발화·전체 길이 미사용).
- 학습에 모든 step을 쓴다. 통화 안의 step 손실은 1/N로 평균하고 통화끼리 평균한다
  (score.py 4-1의 순간 평균 -> 샘플 평균과 같은 가중). N은 손실 가중에만 쓰고 입력으로 쓰지 않는다.
- 사전학습 가중치는 고정하고 LoRA와 헤드만 학습한다. best.pt에는 학습한 가중치만 저장한다.

사용 예
    python notebooks/train_causal.py --loss bce_jaccard --out_dir ckpt/kanana_lora_bce_jaccard
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks"))
from m4.causal_model import CausalStreamClassifier, allow_explicit_head_dim  # noqa: E402
from m4.text_preprocess import build_call_sequence  # noqa: E402
from train_text import (SYMPTOM_CLASSES, WeightEMA, append_metrics_csv, compute_loss, load_calls, load_soft_targets,  # noqa: E402
                        moment_score, multilabel_report, names_of, val_metrics, write_confusion, write_val_pred)


def step_targets(y, calls, T, soft=None, alpha=0.0):
    """step별 학습 정답 [B, T, 9]. 기본은 통화 정답을 모든 step에 복제한다.
    soft가 있으면 지식 증류 (Distilling the Knowledge in a Neural Network): y' = (1 - alpha) * y + alpha * q_t.
    q_t는 train으로만 학습한 교사(다른 fold OOF)의 step t 확률이다 (train_text.py --soft_targets와 같다).
    패딩 step 값은 쓰이지 않는다 (손실에서 em 마스크로 빠진다)."""
    B, C = y.shape
    yy = y.unsqueeze(1).expand(B, T, C)
    if soft is None:
        return yy
    q = torch.zeros(B, T, C, dtype=y.dtype)
    for i, c in enumerate(calls.tolist()):
        s = torch.from_numpy(soft[c])
        q[i, :len(s)] = s
    return (1 - alpha) * yy + alpha * q.to(y.device)


# =============================================================================
# 데이터
# =============================================================================

class CallDataset(Dataset):
    """항목 = 통화 번호. 통화 전체 토큰 시퀀스, 발화 끝 위치, 정답을 반환한다."""

    def __init__(self, data, bos_id, sep_ids):
        self.d, self.bos, self.sep = data, bos_id, sep_ids
        self.lengths = []
        off = data["offsets"]
        for s, e in data["call_ranges"]:
            self.lengths.append(1 + int(off[e] - off[s]) + len(sep_ids) * int(e - s))

    def __len__(self):
        return len(self.d["call_ranges"])

    def __getitem__(self, call):
        s, e = self.d["call_ranges"][call]
        off, flat = self.d["offsets"], self.d["flat"]
        utts = [flat[off[i]:off[i + 1]].tolist() for i in range(s, e)]
        ids, ends = build_call_sequence(utts, self.bos, self.sep)
        return ids, ends, self.d["labels"][call], call


class CallCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        B = len(batch)
        L = max(len(b[0]) for b in batch)
        T = max(len(b[1]) for b in batch)
        x = torch.full((B, L), self.pad_id, dtype=torch.long)
        m = torch.zeros((B, L), dtype=torch.long)
        ep = torch.zeros((B, T), dtype=torch.long)
        em = torch.zeros((B, T), dtype=torch.bool)
        for i, (ids, ends, _, _) in enumerate(batch):
            x[i, :len(ids)] = torch.tensor(ids)  # 오른쪽 padding: causal 출력에 영향 없음
            m[i, :len(ids)] = 1
            ep[i, :len(ends)] = torch.tensor(ends)
            em[i, :len(ends)] = True
        y = torch.from_numpy(np.stack([b[2] for b in batch]))
        calls = torch.tensor([b[3] for b in batch])
        return x, m, ep, em, y, calls


def length_batches(lengths, max_calls, max_tokens, rng=None, chunk=64):
    """길이가 비슷한 통화끼리 묶는다. 배치당 통화 수 <= max_calls, (통화 수 x 최대 길이) <= max_tokens.
    rng가 있으면 섞은 뒤 chunk 단위로 정렬하고(학습), 없으면 전체를 길이순으로 묶는다(검증)."""
    idx = list(range(len(lengths)))
    if rng is not None:
        rng.shuffle(idx)
        groups = [sorted(idx[c:c + max_calls * chunk], key=lambda i: lengths[i])
                  for c in range(0, len(idx), max_calls * chunk)]
    else:
        groups = [sorted(idx, key=lambda i: lengths[i])]
    batches = []
    for g in groups:
        cur, cur_max = [], 0
        for i in g:
            nm = max(cur_max, lengths[i])
            if cur and (len(cur) >= max_calls or nm * (len(cur) + 1) > max_tokens):
                batches.append(cur)
                cur, nm = [], lengths[i]
            cur.append(i)
            cur_max = nm
        if cur:
            batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


# =============================================================================
# 검증
# =============================================================================

@torch.no_grad()
def evaluate(model, ds, loader_kwargs, max_tokens, device):
    """validation 통화마다 한 번 forward해 모든 step의 확률을 얻는다."""
    model.eval()
    batches = length_batches(ds.lengths, max_calls=64, max_tokens=max_tokens)
    loader = DataLoader(ds, batch_sampler=batches, **loader_kwargs)
    out = {}
    for x, m, ep, em, _, calls in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.to(device), m.to(device), ep.to(device))
        p = torch.sigmoid(logits.float()).cpu().numpy()
        for i, c in enumerate(calls.tolist()):
            out[c] = p[i, :int(em[i].sum())]
    item_call = np.concatenate([np.full(len(out[c]), c) for c in range(len(ds))])
    item_t = np.concatenate([np.arange(1, len(out[c]) + 1) for c in range(len(ds))])
    probs = np.concatenate([out[c] for c in range(len(ds))]).astype(np.float32)
    metrics, reports = val_metrics(probs, ds.d, item_call, item_t)
    return metrics, reports, probs, item_call, item_t


# =============================================================================
# 학습
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "prepared/text/train.jsonl")
    ap.add_argument("--val", type=Path, default=ROOT / "prepared/text/dev.jsonl", help="early stopping용 dev")
    ap.add_argument("--test", type=str, default=str(ROOT / "prepared/text/validation.jsonl"),
                    help="학습 후 best.pt로 한 번 평가할 테스트셋. 빈 문자열이면 건너뛴다")
    ap.add_argument("--load_4bit", type=int, default=0, help="1이면 사전학습 가중치를 NF4 4bit로 읽는다 (QLoRA)")
    ap.add_argument("--pretrained", type=str, default=str(ROOT / "ckpt/pretrained/kanana-1.5-2.1b-base"))
    ap.add_argument("--out_dir", type=Path, default=ROOT / "ckpt/kanana_lora_bce_jaccard")
    ap.add_argument("--loss", choices=["bce", "focal", "bce_jaccard"], default="bce_jaccard")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--jaccard_weight", type=float, default=0.5)
    ap.add_argument("--atleast1", type=float, default=0.0, help="최소 1개 양성 보조 손실 가중치 λ (0이면 끔)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--max_calls", type=int, default=8, help="학습 배치당 최대 통화 수")
    ap.add_argument("--max_tokens", type=int, default=4096, help="학습 배치당 (통화 수 x 최대 길이) 상한")
    ap.add_argument("--val_max_tokens", type=int, default=32768)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--head_dropout", type=float, default=0.1)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--evals_per_epoch", type=int, default=1,
                    help="epoch마다 dev 평가 횟수. 2 이상이면 patience는 평가 횟수 단위다")
    ap.add_argument("--predict_train", type=int, default=0, help="1이면 best.pt로 train 예측만 저장하고 끝낸다")
    ap.add_argument("--test_only", type=int, default=0,
                    help="1이면 학습 없이 out_dir의 best.pt로 --test만 평가한다 (학습이 중단돼 test 예측이 없을 때). "
                         "test_metrics.json의 best_epoch·dev_score는 best.pt에 저장된 값을 쓴다")
    ap.add_argument("--ema", type=float, default=0.0, help="LoRA·헤드 가중치 EMA decay (0이면 끔). 평가·저장은 EMA 가중치로 한다")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--limit_calls", type=int, default=0, help="디버그용: 학습·검증 통화 수 제한")
    ap.add_argument("--soft_targets", type=str, default="", help="증류 교사 json (train_text.py와 같은 형식, 교사 train_probs_best.csv)")
    ap.add_argument("--soft_alpha", type=float, default=0.5, help="정답 대신 교사 확률을 섞는 비율")
    ap.add_argument("--final_epoch", type=float, default=0.0,
                    help="최종 재학습 모드: dev 평가 없이 이 (소수) epoch 평가 지점까지 학습하고 그 가중치를 best.pt로 저장한다. "
                         "--train에 train+dev를 주고 --epochs·--evals_per_epoch는 원래 실행과 같게 둔다 (학습률 일정 유지)")
    args = ap.parse_args()
    final = args.final_epoch > 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(args.out_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    allow_explicit_head_dim()  # 토크나이저 로딩도 config를 읽으므로 먼저 호출
    tok = AutoTokenizer.from_pretrained(args.pretrained)
    sep_ids = tok("\n", add_special_tokens=False)["input_ids"]  # 발화 구분자. 마지막 토큰에서 출력을 읽는다
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id  # Qwen2.5는 BOS가 없어 <|endoftext|>를 시작 토큰으로 쓴다
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.time()
    train_d = load_calls(args.train, tok)
    val_d = train_d if final else load_calls(args.val, tok)  # 최종 모드: dev를 읽지 않는다 (val_d는 자리만 채운다)
    if args.limit_calls:
        for d in ((train_d,) if final else (train_d, val_d)):
            d["call_ranges"] = d["call_ranges"][:args.limit_calls]
            d["labels"] = d["labels"][:args.limit_calls]
            d["names"] = d["names"][:args.limit_calls]
    train_ds = CallDataset(train_d, bos_id, sep_ids)
    val_ds = CallDataset(val_d, bos_id, sep_ids)
    L = np.array(train_ds.lengths + val_ds.lengths)
    log(f"args {json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False)}")
    soft = None
    if args.soft_targets:
        soft = load_soft_targets(args.soft_targets, train_d)  # 통화 번호 -> [N, 9]
        for c, (s, e) in enumerate(train_d["call_ranges"]):
            assert len(soft[c]) == e - s
        q = np.concatenate(list(soft.values()))
        log(f"증류 교사 {args.soft_targets} | alpha {args.soft_alpha} | 교사 확률 평균 "
            f"{dict(zip(SYMPTOM_CLASSES, np.round(q.mean(0), 3).tolist()))}")
    log(f"토큰화 완료 {time.time() - t0:.0f}s | bos {bos_id} sep {sep_ids} pad {pad_id} | "
        f"train 통화 {len(train_ds)} | val 통화 {len(val_ds)} | val step {int(sum(e - s for s, e in val_d['call_ranges']))}")
    log(f"통화 토큰 수 mean {L.mean():.0f} p50 {np.median(L):.0f} p95 {np.quantile(L, .95):.0f} max {L.max()}")

    loader_kwargs = dict(collate_fn=CallCollator(pad_id), num_workers=args.num_workers, pin_memory=True)

    model = CausalStreamClassifier(args.pretrained, args.lora_r, args.lora_alpha, args.lora_dropout,
                                   args.head_dropout, grad_ckpt=bool(args.grad_ckpt),
                                   load_4bit=bool(args.load_4bit), device=device).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"학습 파라미터 {sum(p.numel() for p in params) / 1e6:.2f}M / 전체 {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    n_batches = len(length_batches(train_ds.lengths, args.max_calls, args.max_tokens, random.Random(0)))
    steps_per_epoch = math.ceil(n_batches / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup_ratio), total_steps)
    if args.predict_train:
        sd = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"]
        model.load_state_dict(sd, strict=False)
        _, _, probs, item_call, item_t = evaluate(model, train_ds, loader_kwargs, args.val_max_tokens, device)
        write_val_pred(args.out_dir, train_d["names"], probs, item_call, item_t, tag="train")
        log(f"train 예측 저장 | 통화 {len(train_d['names'])} | step {len(item_t)}")
        return
    ema = WeightEMA(model, args.ema) if args.ema > 0 else None
    log(f"batch/epoch 약 {n_batches} | optimizer step/epoch {steps_per_epoch} | 총 step {total_steps}")

    best, best_epoch, bad_epochs = -1.0, 0, 0
    if args.test_only:  # 학습 루프를 건너뛰고 아래 test 평가만 한다
        ck = torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=False)
        best, best_epoch = ck["val_score"], ck["epoch"]
        log(f"test_only: best.pt (epoch {best_epoch}, val_score {best}) 로 test만 평가")
        del ck
    stop = False
    for epoch in range(1, 0 if args.test_only else args.epochs + 1):
        model.train()
        batches = length_batches(train_ds.lengths, args.max_calls, args.max_tokens, rng)
        loader = DataLoader(train_ds, batch_sampler=batches, **loader_kwargs)
        # 평가 지점: epoch을 evals_per_epoch 등분한 위치 다음의 optimizer step 경계 (마지막은 epoch 끝)
        eval_its = {min(len(batches), math.ceil(len(batches) * k / args.evals_per_epoch / args.grad_accum) * args.grad_accum)
                    for k in range(1, args.evals_per_epoch)} | {len(batches)}
        t_ep, run_loss, run_bce, n_calls = time.time(), 0.0, 0.0, 0
        tr_pred, tr_gold, tr_call_score = [], [], []
        opt.zero_grad(set_to_none=True)
        for it, (x, m, ep, em, y, calls) in enumerate(loader, 1):
            x, m, ep, em, y = (t.to(device, non_blocking=True) for t in (x, m, ep, em, y))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, m, ep)  # [B, T, 9]
            B, T, C = logits.shape
            yy = step_targets(y, calls, T, soft, args.soft_alpha)
            per = compute_loss(logits.reshape(-1, C), yy.reshape(-1, C), args.loss,
                               args.focal_gamma, args.jaccard_weight, atleast1=args.atleast1).view(B, T)
            n_utt = em.sum(1).clamp(min=1)
            loss = ((per * em).sum(1) / n_utt).mean()  # 통화 안 1/N 평균 -> 통화 평균
            (loss / args.grad_accum).backward()
            if it % args.grad_accum == 0 or it == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if ema:
                    ema.update(model)

            with torch.no_grad():
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits.float(), yy, reduction="none").mean(-1)
                run_bce += ((bce * em).sum(1) / n_utt).sum().item()
                run_loss += loss.item() * B
                n_calls += B
                pr = (logits >= 0).cpu().numpy()
                gd = (y > 0.5).cpu().numpy()
                emc = em.cpu().numpy()
                for i in range(B):
                    k = int(emc[i].sum())
                    tr_pred.append(pr[i, :k])
                    tr_gold.append(np.repeat(gd[i:i + 1], k, 0))
                    g = names_of(gd[i])
                    tr_call_score.append(np.mean([moment_score(g, names_of(r)) for r in pr[i, :k]]))
            if it % 200 == 0:
                log(f"epoch {epoch} iter {it}/{len(batches)} train_loss {run_loss / n_calls:.4f} lr {sched.get_last_lr()[0]:.2e}")
            if it not in eval_its:
                continue

            # ---- dev 평가 (평가 지점마다) ----
            ep_pos = round(epoch - 1 + it / len(batches), 2)  # 소수 epoch
            if final:  # 최종 모드: 평가하지 않고 지정 지점에서 (EMA) 가중치를 저장하고 끝낸다
                log(f"epoch {ep_pos} | train_loss({args.loss}) {run_loss / max(n_calls, 1):.4f} bce {run_bce / max(n_calls, 1):.4f} "
                    f"train score {float(np.mean(tr_call_score)):.4f} | train {time.time() - t_ep:.0f}s")
                t_ep, run_loss, run_bce, n_calls = time.time(), 0.0, 0.0, 0
                tr_pred, tr_gold, tr_call_score = [], [], []
                if ep_pos >= args.final_epoch - 1e-6:
                    if ema:
                        ema.swap(model)
                    best_epoch = ep_pos
                    torch.save({"model": model.trainable_state_dict(), "epoch": ep_pos, "val_score": None, "final": True,
                                "pretrained": Path(args.pretrained).name, "sep_ids": sep_ids, "bos_id": bos_id,
                                "classes": SYMPTOM_CLASSES, "args": {k: str(v) for k, v in vars(args).items()}},
                               args.out_dir / "best.pt")
                    log(f"최종 모드: epoch {ep_pos} 가중치 저장 -> best.pt")
                    stop = True
                    break
                continue
            train_loss, train_bce = run_loss / max(n_calls, 1), run_bce / max(n_calls, 1)
            rep_tr = multilabel_report(np.concatenate(tr_pred), np.concatenate(tr_gold))
            train_score = float(np.mean(tr_call_score))  # 통화 균등 4-1 점수 (val과 같은 집계)
            t_val = time.time()
            if ema:
                ema.swap(model)  # 평가·저장은 EMA 가중치로 한다
            metrics, val_reports, probs, item_call, item_t = evaluate(model, val_ds, loader_kwargs, args.val_max_tokens, device)
            model.train()
            score = metrics["val_score"]
            improved = score > best
            if improved:
                best, best_epoch, bad_epochs = score, ep_pos, 0
            else:
                bad_epochs += 1

            rec = {"epoch": ep_pos, "lr": sched.get_last_lr()[0],
                   "train_loss": train_loss, "train_bce": train_bce, "train_acc": rep_tr["acc"],
                   "train_macro_f1": rep_tr["macro_f1"], "train_score": train_score, **metrics,
                   "train_sec": round(t_val - t_ep), "val_sec": round(time.time() - t_val),
                   "best": improved, "best_epoch": best_epoch}
            append_metrics_csv(args.out_dir / "metrics.csv", rec)
            reports = {"train": rep_tr["per_class"], **val_reports}
            with open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({**rec, "per_class": reports}, ensure_ascii=False) + "\n")
            write_confusion(args.out_dir / "confusion" / f"epoch_{ep_pos:05.2f}.csv", reports)

            log(f"epoch {ep_pos} | train_loss({args.loss}) {train_loss:.4f} bce {train_bce:.4f} acc {rep_tr['acc']:.4f} "
                f"macroF1 {rep_tr['macro_f1']:.4f} score {train_score:.4f} | val_loss {metrics['val_loss']:.4f} "
                f"acc {metrics['val_acc']:.4f} macroF1 {metrics['val_macro_f1']:.4f} score {score:.4f} "
                f"| last-step acc {metrics['val_last_acc']:.4f} "
                f"macroF1 {metrics['val_last_macro_f1']:.4f} score {metrics['val_last_score']:.4f} "
                f"| empty {metrics['val_empty_rate']:.3f} | train {rec['train_sec']}s val {rec['val_sec']}s "
                f"| peak mem {torch.cuda.max_memory_allocated(device) / 2**30:.1f}GB")
            log("  val F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in val_reports["val_all"].items()))

            if improved:
                torch.save({"model": model.trainable_state_dict(), "epoch": ep_pos, "val_score": score, "metrics": metrics,
                            "pretrained": Path(args.pretrained).name, "sep_ids": sep_ids, "bos_id": bos_id,
                            "classes": SYMPTOM_CLASSES, "args": {k: str(v) for k, v in vars(args).items()}},
                           args.out_dir / "best.pt")
                write_val_pred(args.out_dir, val_d["names"], probs, item_call, item_t)
                log(f"  best 갱신 (epoch {ep_pos}, val_score {score:.4f}) -> best.pt, mission4-1_val.csv, val_probs_best.csv 저장")
            if ema:
                ema.swap(model)  # 학습 가중치로 되돌린다
            # 다음 구간 train 지표는 새로 모은다
            t_ep, run_loss, run_bce, n_calls = time.time(), 0.0, 0.0, 0
            tr_pred, tr_gold, tr_call_score = [], [], []
            if not improved and bad_epochs >= args.patience:
                log(f"early stopping: {args.patience}회 연속 개선 없음 (best epoch {best_epoch}, val_score {best:.4f})")
                stop = True
                break
        if stop:
            break

    if args.test:
        # 테스트: best.pt의 LoRA·헤드를 다시 불러 한 번만 평가한다. 결과는 모델 선택에 쓰지 않는다.
        missing = model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"],
                                        strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        test_d = load_calls(Path(args.test), tok)
        if args.limit_calls:
            test_d["call_ranges"] = test_d["call_ranges"][:args.limit_calls]
            test_d["labels"] = test_d["labels"][:args.limit_calls]
            test_d["names"] = test_d["names"][:args.limit_calls]
        test_ds = CallDataset(test_d, bos_id, sep_ids)
        tm, test_reports, probs, item_call, item_t = evaluate(model, test_ds, loader_kwargs, args.val_max_tokens, device)
        tm = {k.replace("val_", "test_", 1): v for k, v in tm.items()}
        with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"best_epoch": best_epoch, "dev_score": None if final else best, "final": final, **tm, "per_class": test_reports}, f, ensure_ascii=False, indent=2)
        write_confusion(args.out_dir / "confusion" / "test.csv", test_reports)
        write_val_pred(args.out_dir, test_d["names"], probs, item_call, item_t, tag="test")
        log(f"test (best epoch {best_epoch}) | 통화 {len(test_d['names'])} | loss {tm['test_loss']:.4f} acc {tm['test_acc']:.4f} "
            f"macroF1 {tm['test_macro_f1']:.4f} score {tm['test_score']:.4f} | last-step macroF1 {tm['test_last_macro_f1']:.4f} "
            f"score {tm['test_last_score']:.4f} | empty {tm['test_empty_rate']:.3f}")
        log("  test F1 " + " ".join(f"{c}={v['f1']:.3f}" for c, v in test_reports["val_all"].items()))
    log(f"종료 | best epoch {best_epoch} | best val_score {best:.4f}")


if __name__ == "__main__":
    main()
