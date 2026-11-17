"""Mission 4 증상 하나만 따로 학습 (파일 15).

train.py와 같은 데이터(통화당 prefix 6개), 같은 모델, 같은 학습 설정(lr 3e-5, batch 32, 2 epoch, bf16)이지만
출력이 증상 1개(기본 오심)뿐인 모델을 학습한다. 다른 8개 증상은 이 모델에 없다.
목적: 9개를 같이 학습할 때 증상끼리 간섭해서 오심이 안 오르는 건지, 따로 학습해도 똑같은지 가려 낸다.
체크포인트 선택은 4-1 근사가 아니라 "그 증상의 dev AUC"(임계값과 무관)로 한다.
  dev 점검 샘플(통화당 3개, 마지막 발화까지 간 샘플 포함) 전체의 AUC라서, 앞에서 본 "마지막 step AUC"와 숫자가 다르다.
  기본 모델과의 공정한 비교는 학습 후 make_probs_single.py로 확률 파일을 만들어 oshim_analysis.py로 한다.
저장: best.pt (dev AUC 최고), run.json (점검 기록). 학습은 약 50분(9개 학습과 같은 비용이다).
"""
import argparse
import json
import os
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import mission4_data as m

USE_AMP = True


def auc(score, pos):
    """순위 합(Mann-Whitney)으로 AUC를 구한다. 양성/음성이 없으면 0.5."""
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_f1(p, y):
    """임계값 0.05~0.95 중 F1이 가장 높은 값. 참고 표시용이고 체크포인트 선택에는 쓰지 않는다."""
    best = (0.0, 0.5)
    for t in np.arange(0.05, 0.96, 0.05):
        pred = p >= t
        tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (float(f1), float(t))
    return best


@torch.no_grad()
def predict(model, loader, device, idx):
    """loader 전체의 (확률 1개짜리 벡터, 이 증상의 정답)을 돌려준다."""
    model.eval()
    ps, ys = [], []
    for batch in tqdm(loader, desc="dev 점검", leave=False, mininterval=10):
        y = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
            logits = model(**batch).logits
        ps.append(torch.sigmoid(logits.float())[:, 0].cpu().numpy())
        ys.append(y[:, idx].numpy() > 0.5)
    return np.concatenate(ps), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target", default="오심", choices=m.SYMPTOMS)     # 따로 학습할 증상
    ap.add_argument("--data_dir", default="/content/data")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--per_call", type=int, default=6)
    ap.add_argument("--dev_per_call", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=4)             # dev AUC가 이만큼 연속으로 안 오르면 멈춤
    ap.add_argument("--pos_weight", type=float, default=1.0)       # 1.0 = 기본 BCE (다른 값은 확률 척도를 바꾼다)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--amp", choices=["bf16", "none"], default="bf16")   # T4는 none(fp32)으로
    args = ap.parse_args()
    global USE_AMP
    USE_AMP = args.amp == "bf16"
    idx = m.SYMPTOMS.index(args.target)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"

    # 1) 데이터: train.py와 같은 샘플 (seed가 같으면 같은 통화/prefix가 뽑힌다)
    excluded = m.load_excluded(os.path.join(args.data_dir, "excluded_calls.csv"))
    train_calls = m.load_calls(os.path.join(args.data_dir, "train.jsonl"), excluded)
    dev_calls = m.load_calls(os.path.join(args.data_dir, "dev.jsonl"), excluded)
    train_ds = m.PrefixDataset(train_calls, m.sample_prefixes(train_calls, args.per_call, args.seed))
    dev_ds = m.PrefixDataset(dev_calls, m.sample_prefixes(dev_calls, args.dev_per_call, 0))
    npos = sum(train_calls[ci]["labels"][idx] > 0 for ci, k in train_ds.samples)
    print(f"대상 증상 {args.target} (열 {idx}) / train 샘플 {len(train_ds)} (정답 {int(npos)}개) / dev 점검 샘플 {len(dev_ds)}", flush=True)

    # 2) 모델: 출력이 1개
    tok = AutoTokenizer.from_pretrained(args.model)
    collate = m.Collator(tok, args.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, problem_type="multi_label_classification").to(device).float()
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True)
    dev_dl = DataLoader(dev_ds, batch_size=args.bs * 2, shuffle=False, collate_fn=collate, num_workers=2)

    # 3) 옵티마이저: train.py와 같다 (AdamW wd 0.01, 처음 6% warmup 후 선형 감소, grad clip 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.06), total)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    print(f"배치 {args.bs} / 총 갱신 {total}스텝 / pos_weight {args.pos_weight}", flush=True)

    state = {"best": -1.0, "bad": 0, "info": None}
    history = []

    def run_dev(step):
        p, y = predict(model, dev_dl, device, idx)
        a = auc(p, y)
        f1, thr = best_f1(p, y)
        history.append({"step": step, "auc": a, "best_f1": f1, "best_f1_thr": thr})
        print(f"[step{step}] dev {args.target} AUC {a:.4f} | 참고 최고 F1 {f1:.4f} (임계값 {thr:.2f}) | 정답 {int(y.sum())}/{len(y)}", flush=True)
        model.train()
        if a > state["best"]:
            state["best"], state["bad"] = a, 0
            state["info"] = {"step": step, "auc": a, "best_f1": f1, "best_f1_thr": thr}
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
            print("  -> best 갱신", flush=True)
        else:
            state["bad"] += 1
        return state["bad"] >= args.patience

    step, stop, t0 = 0, False, time.time()
    pbar = tqdm(total=total, desc="학습", unit="step", dynamic_ncols=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for batch in train_dl:
            y = batch.pop("labels")[:, idx:idx + 1].to(device)           # (배치, 1)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            pbar.update(1)
            if step % 20 == 0:
                pbar.set_postfix(ep=ep, loss=f"{loss.item():.4f}", best_auc=f"{state['best']:.4f}")
            if args.log_every > 0 and step % args.log_every == 0:
                lv = loss.item()
                print(f"  [진단] step{step} loss {lv:.4f} grad_norm {gnorm.item():.2f}", flush=True)
                if not np.isfinite(lv):
                    print(f"  !! step{step}에서 loss가 nan 또는 inf. 여기서 멈춘다.", flush=True)
                    return
            if args.eval_every > 0 and step % args.eval_every == 0 and run_dev(step):
                stop = True
                print(f"dev AUC가 {args.patience}번 연속 안 올라가서 학습을 멈춘다 (step {step})", flush=True)
                break
        if stop:
            break
    if not stop and (args.eval_every <= 0 or step % args.eval_every != 0):
        run_dev(step)
    pbar.close()

    info = state["info"]
    print("\n" + "=" * 60)
    print(f"모델 {args.model} / 대상 {args.target}")
    print(f"최고 시점: step {info['step']} / dev AUC {info['auc']:.4f} / 참고 최고 F1 {info['best_f1']:.4f} (임계값 {info['best_f1_thr']:.2f})")
    print("=" * 60)
    print("참고: dev 점검 샘플(통화당 3개) 전체의 AUC이고, 마지막 step만 본 AUC와 다르다.")
    with open(os.path.join(args.out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "best": state["best"], "best_info": info, "history": history}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
