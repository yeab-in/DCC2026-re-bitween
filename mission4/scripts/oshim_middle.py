"""Mission 4 학습 (파일 2).

한 번 실행하면 모델 1개를 학습한다. 모델 4개는 --model만 바꿔서 같은 설정으로 돌린다.
입력: 앞 k개 발화 텍스트, 정답: 그 통화의 최종 증상 9개(멀티라벨).

v6: 세 가지가 바뀌었다. --oshim_w 기본값(1.0)이면 학습 방식은 v5와 같다.
  - 모델을 읽은 뒤 .float()로 fp32로 바꾼다. (mdeberta-v3-base 체크포인트가 fp16이라
    AdamW가 NaN을 내던 문제의 수정. ELECTRA 계열은 원래 fp32라 영향이 없다.)
  - --oshim_w W : 오심이 정답인 샘플의 손실에 곱하는 가중치. 1.0이면 보통 학습과 같다.
    (BCEWithLogitsLoss의 pos_weight를 오심 칸만 W로, 나머지 증상은 1로 둔다.)
  - dev 점검 게이지가 10초에 한 번만 갱신된다 (Colab 출력이 길어지는 것을 줄이는 표시 변경).
v5: NaN 진단/대응용 옵션 추가. 기본값이면 v4와 학습 방식이 같다.
  --log_every N : N스텝마다 loss와 기울기 크기(grad norm)를 출력. loss가 nan/inf면 그 스텝에서 바로 멈춘다.
  --max_steps N : N스텝만 돌리고 dev 점검 없이 끝낸다 (진단용, 2~3분).
  --amp none    : bf16 혼합정밀도를 끄고 fp32로 계산한다 (느리고 메모리를 더 쓴다).
  --skip_nonfinite : 기울기가 nan/inf인 스텝은 갱신하지 않고 건너뛴다.
v4: --accum 옵션이 추가됐다. 기본값(1)이면 v2/v3와 학습 방식이 완전히 같다.
  메모리가 모자라는 큰 모델(mDeBERTa 등)은 --bs 8 --accum 4 처럼 쓰면
  작은 배치 4개의 기울기를 모아 한 번에 갱신하므로 실질 배치 32와 같은 조건이 된다.
v3: 화면 표시만 바뀌었다.
  - 진행 게이지(남은 시간 표시)
  - dev 점검 때 F1(micro, macro)과 증상별 F1을 같이 출력
  - 학습이 끝나면 최고 시점의 결과를 표로 한 번 더 출력하고 run.json에도 저장
  모델 선택 기준은 v2와 같은 4-1 근사(Jaccard)라서 v2로 돌린 모델과 그대로 비교된다.
"""
import argparse
import json
import os
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"   # 토크나이저 병렬 경고 방지

import numpy as np
import torch
from tqdm.auto import tqdm                       # 진행 게이지 (Colab에서 막대로 보임)
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

import mission4_data as m


def jaccard_4_1(probs, labels, thr):
    """4-1 점수와 비슷하게 계산한 개발용 점수 (공식 score.py의 근사).

    - 확률 >= thr 인 증상을 예측으로 본다.
    - 아무것도 안 넘으면 빈 예측이 0점이라서, 가장 높은 확률 1개는 항상 포함한다(top-1 보장).
    - 점수 = |정답 ∩ 예측| / |정답 ∪ 예측|, 샘플 평균.
    공식은 통화의 모든 step을 평균하지만, 여기서는 뽑아 둔 prefix 샘플만 평균한다.
    """
    pred = probs >= thr
    pred[np.arange(len(pred)), probs.argmax(axis=1)] = True
    gold = labels > 0.5
    inter = (pred & gold).sum(axis=1)
    union = (pred | gold).sum(axis=1)
    return float((inter / np.maximum(union, 1)).mean())


def f1_report(probs, labels, thr):
    """같은 예측 규칙(임계값 + top-1 보장)으로 F1을 계산한다. 모델 선택에는 쓰지 않는 참고 표시다.

    - 증상별 F1 = 2*TP / (2*TP + FP + FN). 샘플 전체를 한꺼번에 센 값이다.
    - macro F1 = 증상별 F1의 평균. 정답에도 예측에도 한 번도 없는 증상은 평균에서 뺀다
      (4-2 채점이 Macro-F1이라서 같은 방식으로 맞췄다).
    - micro F1 = 모든 증상의 TP/FP/FN을 합쳐서 한 번에 계산.
    """
    pred = probs >= thr
    pred[np.arange(len(pred)), probs.argmax(axis=1)] = True
    gold = labels > 0.5
    tp = (pred & gold).sum(axis=0).astype(np.float64)
    fp = (pred & ~gold).sum(axis=0).astype(np.float64)
    fn = (~pred & gold).sum(axis=0).astype(np.float64)
    denom = 2 * tp + fp + fn
    f1_c = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    micro = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
    macro = float(f1_c[denom > 0].mean())
    return {"micro": float(micro), "macro": macro,
            "per_class": [float(x) for x in f1_c], "support": [int(x) for x in gold.sum(axis=0)]}


@torch.no_grad()
def predict_probs(model, loader, device, amp=True):
    """loader의 모든 샘플에 대해 (확률, 정답) 배열을 돌려준다."""
    model.eval()
    all_p, all_y = [], []
    for batch in tqdm(loader, desc="dev 점검", leave=False, mininterval=10):   # 10초에 한 번만 갱신
        y = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(**batch).logits
        all_p.append(torch.sigmoid(logits.float()).cpu().numpy())
        all_y.append(y.numpy())
    return np.concatenate(all_p), np.concatenate(all_y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)                  # 예: beomi/KcELECTRA-base-v2022
    ap.add_argument("--out_dir", required=True)                # 체크포인트 저장 위치 (Drive 안으로)
    ap.add_argument("--data_dir", default="/content/data")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=32)              # 한 번에 GPU에 올리는 배치(메모리 기준)
    ap.add_argument("--accum", type=int, default=1)            # 기울기를 몇 번 모았다가 갱신할지. 실질 배치 = bs x accum
    ap.add_argument("--per_call", type=int, default=6)         # 통화당 prefix 샘플 수
    ap.add_argument("--dev_per_call", type=int, default=3)     # dev 점검용 샘플 수
    ap.add_argument("--extra_train", default="")
    ap.add_argument("--dev_file", default="dev.jsonl")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_every", type=int, default=1000)    # 몇 스텝마다 dev를 볼지
    ap.add_argument("--patience", type=int, default=4)         # dev가 이만큼 연속으로 안 오르면 멈춤
    ap.add_argument("--log_every", type=int, default=200)      # loss/grad norm 출력 간격(스텝)
    ap.add_argument("--max_steps", type=int, default=0)        # 0이면 끝까지. 진단할 때만 사용
    ap.add_argument("--amp", choices=["bf16", "none"], default="bf16")   # none = fp32
    ap.add_argument("--skip_nonfinite", action="store_true")   # nan/inf 기울기 스텝 건너뛰기
    ap.add_argument("--oshim_w", type=float, default=1.0)      # 오심 정답 샘플의 손실 가중치 (1.0 = 기본)
    ap.add_argument("--sym_w", default="")
    ap.add_argument("--loss", choices=["bce", "asl", "cb", "db"], default="bce")   # losses.py 참고
    ap.add_argument("--asl_gn", type=float, default=4.0)       # ASL gamma_neg (논문 기본값)
    ap.add_argument("--asl_gp", type=float, default=0.0)       # ASL gamma_pos
    ap.add_argument("--asl_m", type=float, default=0.05)       # ASL margin
    ap.add_argument("--cb_beta", type=float, default=0.99)     # Class-Balanced beta
    ap.add_argument("--cb_gamma", type=float, default=0.0)     # Class-Balanced focal gamma (0 = 사용 안 함)
    ap.add_argument("--db_alpha", type=float, default=0.1)     # Distribution-Balanced 논문 기본값(COCO-MLT)
    ap.add_argument("--db_beta", type=float, default=10.0)
    ap.add_argument("--db_mu", type=float, default=0.2)
    ap.add_argument("--db_lambda", type=float, default=2.0)
    ap.add_argument("--db_kappa", type=float, default=0.05)
    args = ap.parse_args()
    use_amp = args.amp == "bf16"

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"

    # 1) 데이터: train은 매 실행 같은 샘플(seed 고정), dev 점검 샘플은 seed를 따로 고정
    excluded = m.load_excluded(os.path.join(args.data_dir, "excluded_calls.csv"))
    train_calls = m.load_calls(os.path.join(args.data_dir, "train.jsonl"), excluded)
    if args.extra_train:
        for _f in args.extra_train.split(","):
            train_calls = list(train_calls) + list(m.load_calls(os.path.join(args.data_dir, _f), excluded))
        print("train 에 합친 파일:", args.extra_train, "→ 통화", len(train_calls))
    dev_calls = m.load_calls(os.path.join(args.data_dir, args.dev_file), excluded)
    train_ds = m.PrefixDataset(train_calls, m.sample_prefixes(train_calls, args.per_call, args.seed))
    dev_ds = m.PrefixDataset(dev_calls, m.sample_prefixes(dev_calls, args.dev_per_call, 0))
    print(f"train 샘플 {len(train_ds)} / dev 점검 샘플 {len(dev_ds)}")

    # 2) 모델, 토크나이저
    tok = AutoTokenizer.from_pretrained(args.model)
    collate = m.Collator(tok, args.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(m.SYMPTOMS), problem_type="multi_label_classification"
    ).to(device).float()        # .float(): 체크포인트가 fp16이어도 fp32로 학습한다 (mDeBERTa NaN 수정)

    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate,
                          num_workers=2, drop_last=True)
    dev_dl = DataLoader(dev_ds, batch_size=args.bs * 2, shuffle=False, collate_fn=collate, num_workers=2)

    # 3) 옵티마이저: 처음 6%는 학습률을 서서히 올리고(warmup) 이후 선형으로 줄인다
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(train_dl) // args.accum                 # 갱신(step) 횟수 기준
    total = steps_per_epoch * args.epochs
    print(f"배치 {args.bs} x 누적 {args.accum} = 실질 배치 {args.bs * args.accum} / 총 갱신 {total}스텝")
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.06), total)
    # pos_weight: 증상마다 "정답(1)인 칸의 손실에 곱하는 값". 기본 1. 오심 칸만 --oshim_w로 바꾼다.
    pos_w = torch.ones(len(m.SYMPTOMS), device=device)
    pos_w[m.SYMPTOMS.index("오심")] = args.oshim_w
    print(f"손실 가중치(pos_weight): " + " ".join(f"{s}:{w:.1f}" for s, w in zip(m.SYMPTOMS, pos_w.tolist())))
    if args.sym_w:
        _d = {k: float(v) for k, v in (x.split(":") for x in args.sym_w.split(","))}
        pos_w = torch.tensor([_d.get(c, 1.0) for c in m.SYMPTOMS], dtype=torch.float, device=device)
        print("sym_w 적용 pos_weight: " + " ".join(f"{s}:{w:.1f}" for s, w in zip(m.SYMPTOMS, pos_w.tolist())))
    if args.loss == "bce":
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    else:
        from losses import build_loss
        counts = np.zeros(len(m.SYMPTOMS))                       # 증상별 학습 샘플 수 n_i (cb, db가 쓴다)
        for ci, k in train_ds.samples:
            counts += np.array(train_calls[ci]["labels"])
        loss_fn = build_loss(args.loss, counts, len(train_ds), args, device)
        print(f"손실: {args.loss} (oshim_w는 무시된다) / 증상별 샘플 수 " + " ".join(f"{s}:{int(c)}" for s, c in zip(m.SYMPTOMS, counts)))

    THRS = (0.5,)
    state = {"best": -1.0, "bad": 0, "best_info": None}
    history = []

    def run_dev(step):
        """dev를 점검하고, 좋아지면 best.pt를 갱신한다. 더 안 올라가면 True(중단)를 돌려준다."""
        probs, gold = predict_probs(model, dev_dl, device, use_amp)
        scores = {thr: jaccard_4_1(probs, gold, thr) for thr in THRS}
        thr_best = max(scores, key=scores.get)
        cur = scores[thr_best]
        rep = f1_report(probs, gold, thr_best)           # 최고 임계값에서의 F1 (표시용)
        history.append({"step": step, "scores": scores, "thr_best": thr_best,
                        "micro_f1": rep["micro"], "macro_f1": rep["macro"]})
        tqdm.write(f"[step{step}] dev 4-1 근사 best {cur:.4f} (thr {thr_best}) | "
                   + " ".join(f"{t}:{s:.4f}" for t, s in scores.items()))
        tqdm.write(f"        F1 (thr {thr_best}): micro {rep['micro']:.4f} / macro {rep['macro']:.4f}")
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))   # 런타임 끊김 대비
        if cur > state["best"]:
            state["best"], state["bad"] = cur, 0
            state["best_info"] = {"step": step, "thr": thr_best, "jaccard_4_1": cur,
                                  "micro_f1": rep["micro"], "macro_f1": rep["macro"],
                                  "per_class_f1": dict(zip(m.SYMPTOMS, rep["per_class"])),
                                  "support": dict(zip(m.SYMPTOMS, rep["support"]))}
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
            tqdm.write(f"  -> best 갱신 {cur:.4f}")
        else:
            state["bad"] += 1
        model.train()
        return state["bad"] >= args.patience

    step, t0, stop, skipped = 0, time.time(), False, 0
    pbar = tqdm(total=total, desc="학습", unit="step", dynamic_ncols=True)   # 남은 시간(ETA)도 표시
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        micro = 0                                    # 이번 epoch에서 모은 작은 배치 수
        for batch in train_dl:
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)        # 손실은 float32로 계산
            (loss / args.accum).backward()           # 모은 만큼 나눠서 더하면 큰 배치의 평균과 같다
            micro += 1
            if micro % args.accum != 0:
                continue                             # 아직 덜 모았으면 갱신하지 않고 다음 배치로
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 클리핑 전 기울기 크기를 돌려준다
            if args.skip_nonfinite and not torch.isfinite(gnorm):
                skipped += 1
                tqdm.write(f"  ! step{step + 1} 기울기가 nan/inf라서 건너뜀 (누적 {skipped}번)")
                opt.zero_grad(set_to_none=True)
                continue
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            pbar.update(1)
            if args.log_every > 0 and step % args.log_every == 0:
                lv, gv = loss.item(), gnorm.item()
                tqdm.write(f"  [진단] step{step} loss {lv:.4f} grad_norm {gv:.2f} lr {sched.get_last_lr()[0]:.2e}")
                if not (np.isfinite(lv) and np.isfinite(gv)):
                    tqdm.write(f"  !! step{step}에서 loss/grad가 nan 또는 inf. 여기서 멈춘다.")
                    return
            if args.max_steps and step >= args.max_steps:
                tqdm.write(f"--max_steps {args.max_steps} 도달. 진단용이라 dev 점검 없이 끝낸다.")
                return
            if step % 20 == 0:                       # loss.item()은 GPU를 기다리게 하므로 가끔만
                pbar.set_postfix(ep=ep, loss=f"{loss.item():.4f}", best=f"{state['best']:.4f}")
            if args.log_every <= 0 and step % 200 == 0:   # (log_every를 쓰면 위 [진단] 줄이 대신한다)
                # 게이지는 덮어쓰기라서 기록용 줄을 따로 남긴다
                tqdm.write(f"ep{ep} step{step}/{total} loss {loss.item():.4f} "
                           f"{step / (time.time() - t0):.2f} it/s")
            if args.eval_every > 0 and step % args.eval_every == 0:
                if run_dev(step):
                    stop = True
                    tqdm.write(f"dev가 {args.patience}번 연속 안 올라가서 학습을 멈춘다 (step {step})")
                    break
        if stop:
            break
    if not stop and (args.eval_every <= 0 or step % args.eval_every != 0):
        run_dev(step)                                # 마지막 상태도 한 번 점검
    pbar.close()
    best = state["best"]
    info = state["best_info"]

    # 최고 시점 요약표 (이 부분만 복사해서 보여 주면 된다)
    print("\n" + "=" * 60)
    print(f"모델 {args.model}")
    print(f"최고 시점: step {info['step']} / 임계값 {info['thr']}")
    print(f"  4-1 근사(Jaccard) {info['jaccard_4_1']:.4f}")
    print(f"  micro F1          {info['micro_f1']:.4f}")
    print(f"  macro F1          {info['macro_f1']:.4f}")
    print("  증상별 F1 (정답 수)")
    for name in m.SYMPTOMS:
        print(f"    {name:<6} {info['per_class_f1'][name]:.4f}  ({info['support'][name]})")
    print("=" * 60)
    print("참고: dev 점검 샘플(통화당 3개)로 잰 값이고, 공식 점수가 아니다.")

    with open(os.path.join(args.out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "best": best, "best_info": info, "history": history},
                  f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
