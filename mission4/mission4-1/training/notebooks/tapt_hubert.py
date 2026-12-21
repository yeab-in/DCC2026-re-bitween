"""HuBERT 도메인 추가 사전학습 (TAPT, 음성판): 119 신고 통화 음성으로 hubert-large-korean의 masked prediction을 이어서 학습한다.

근거
  - 과제 도메인 데이터로 사전학습을 이어 하면 하류 과제 성능이 오른다 (Don't Stop Pretraining: Adapt Language Models to Domains and Tasks, ACL 2020).
    텍스트 모델(klue-roberta-large-tapt)에 쓴 것과 같은 발상이다.
  - 음성에서도 사전학습 데이터와 하류 데이터의 도메인이 같을수록 좋다 (Robust wav2vec 2.0: Analyzing Domain Shift in Self-Supervised Pre-Training, Interspeech 2021).
목적함수: HuBERT 2단계와 같은 방식 (HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units, IEEE/ACM TASLP 2021)
  1) 고정 교사(시작 가중치 그대로)의 12층 프레임(20ms)을 k-means(K=500)로 묶어 프레임별 목표 번호를 만든다.
  2) 학생의 입력 프레임 일부를 span 단위로 가리고(masked_spec_embed), 마지막 층 출력으로 가린 프레임의 목표 번호를 맞힌다.
     로짓 = cos(proj(h), 번호 임베딩) / 0.1, 가린 프레임만 cross-entropy.
데이터: prepared/text/train.jsonl 통화의 음성만 쓴다 (dev·Validation 음성은 쓰지 않는다. 라벨은 쓰지 않는다).
      발화조각 단위로 자르고(추출과 같은 단위) 조각당 최대 --max_sec초를 무작위 위치에서 잘라 쓴다.
CNN 특징 추출기는 고정한다 (wav2vec 2.0·HuBERT 미세조정 관례).
출력: --out_dir에 HF 형식(save_pretrained) 가중치, kmeans.npy, train_log.txt. tools/extract_hubert_feats.py --model로 바로 쓴다.

사용: python notebooks/tapt_hubert.py --out_dir ckpt/pretrained/hubert-large-korean-tapt --device cuda:0 --steps 20000
"""
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
ROOT = Path(__file__).resolve().parents[1]


def load_segments(jsonl, wav_dir, min_sec):
    """(wav 경로, 시작 샘플, 끝 샘플) 목록. min_sec 미만 조각은 뺀다."""
    out = []
    for line in open(jsonl, encoding="utf-8"):
        c = json.loads(line)
        for u in c["utterances"]:
            s, e = int(u["start_ms"] * SR / 1000), int(u["end_ms"] * SR / 1000)
            if e - s >= min_sec * SR:
                out.append((str(Path(wav_dir) / c["wav_file"]), s, e))
    return out


def read_seg(seg, max_len, rng):
    path, s, e = seg
    if e - s > max_len:
        s = rng.randint(s, e - max_len); e = s + max_len
    x, sr = sf.read(path, start=s, stop=e, dtype="float32")
    assert sr == SR
    return x if x.ndim == 1 else x.mean(1)


def make_batch(segs, max_len, max_samples, rng):
    """조각을 무작위로 골라 (최장 길이 x 개수) <= max_samples가 되도록 묶는다."""
    xs = []
    while True:
        x = read_seg(segs[rng.randrange(len(segs))], max_len, rng)
        if xs and max(len(x), max(map(len, xs))) * (len(xs) + 1) > max_samples:
            break
        xs.append(x)
    L = max(map(len, xs))
    wav = torch.zeros(len(xs), L)
    att = torch.zeros(len(xs), L, dtype=torch.long)
    for i, x in enumerate(xs):
        wav[i, :len(x)] = torch.from_numpy(x); att[i, :len(x)] = 1
    return wav, att


class Batcher(torch.utils.data.IterableDataset):
    def __init__(self, segs, max_len, max_samples, seed):
        self.segs, self.max_len, self.max_samples, self.seed = segs, max_len, max_samples, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (wi.id if wi else 0))
        while True:
            yield make_batch(self.segs, self.max_len, self.max_samples, rng)


@torch.no_grad()
def teacher_frames(teacher, wav, att, layer):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=wav.is_cuda):
        o = teacher(wav, attention_mask=att, output_hidden_states=True)
    h = o.hidden_states[layer].float()
    fm = teacher._get_feature_vector_attention_mask(h.shape[1], att).bool()
    return h, fm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "ckpt/pretrained/hubert-large-korean"))
    ap.add_argument("--train", default=str(ROOT / "prepared/text/train.jsonl"))
    ap.add_argument("--dev", default=str(ROOT / "prepared/text/dev.jsonl"), help="masked 정확도 모니터링용 (학습에 쓰지 않는다)")
    ap.add_argument("--wav_dir", default=str(ROOT.parent / "Model/Training_prepro_16k"))
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--init_from", type=Path, default=None,
                    help="이어서 학습: 이전 TAPT 출력 폴더. 학생 가중치·kmeans.npy·tapt_head.pt를 여기서 읽는다. 교사는 --model(원본) 그대로라 목표 번호가 같다")
    ap.add_argument("--target_layer", type=int, default=12)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--kmeans_batches", type=int, default=150, help="k-means용 교사 프레임을 모을 배치 수")
    ap.add_argument("--mask_prob", type=float, default=0.5, help="가릴 프레임 비율 (span 길이 10)")
    ap.add_argument("--mask_len", type=int, default=10)
    ap.add_argument("--min_sec", type=float, default=1.0)
    ap.add_argument("--max_sec", type=float, default=8.0)
    ap.add_argument("--max_samples", type=int, default=SR * 100, help="배치 (최장 길이 x 개수) 상한")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--layerdrop", type=float, default=0.05)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from transformers import HubertConfig, HubertModel
    from transformers.models.wav2vec2.modeling_wav2vec2 import _compute_mask_indices
    from sklearn.cluster import MiniBatchKMeans

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(args.out_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log("args " + json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False))
    dev_ = torch.device(args.device)
    cfg = HubertConfig.from_pretrained(args.model)
    cfg.layerdrop = args.layerdrop
    student = HubertModel.from_pretrained(args.init_from or args.model, config=cfg).to(dev_)
    student.feature_extractor._freeze_parameters()
    student.gradient_checkpointing_enable()
    teacher = HubertModel.from_pretrained(args.model).to(dev_, torch.bfloat16 if dev_.type == "cuda" else torch.float32).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    max_len = int(args.max_sec * SR)
    tr_segs = load_segments(args.train, args.wav_dir, args.min_sec)
    dv_segs = load_segments(args.dev, args.wav_dir, args.min_sec)
    log(f"train 조각 {len(tr_segs)} | dev 조각 {len(dv_segs)} (모니터링 전용)")

    # 1) k-means 목표: 고정 교사 12층 20ms 프레임
    km_path = args.out_dir / "kmeans.npy"
    if args.init_from and not km_path.exists():
        shutil.copy(args.init_from / "kmeans.npy", km_path)
    if km_path.exists():
        cent = np.load(km_path)
    else:
        rng = random.Random(args.seed + 999)
        buf = []
        for _ in range(args.kmeans_batches):
            wav, att = make_batch(tr_segs, max_len, args.max_samples, rng)
            h, fm = teacher_frames(teacher, wav.to(dev_), att.to(dev_), args.target_layer)
            buf.append(h[fm].cpu().numpy())
        X = np.concatenate(buf)
        X = X[np.random.default_rng(0).permutation(len(X))[:200000]]
        km = MiniBatchKMeans(args.k, batch_size=10000, n_init=3, random_state=0).fit(X)
        cent = km.cluster_centers_.astype(np.float32)
        np.save(km_path, cent)
        log(f"k-means K={args.k} | 프레임 {len(X)} | inertia/frame {km.inertia_ / len(X):.2f}")
    cent_t = torch.from_numpy(cent).to(dev_)
    c2 = (cent_t ** 2).sum(1)

    def targets(wav, att):
        h, fm = teacher_frames(teacher, wav, att, args.target_layer)
        d = c2[None, None] - 2 * h @ cent_t.T  # |h|^2는 argmin에 무관
        return d.argmin(-1), fm

    H = cfg.hidden_size
    proj = nn.Linear(H, 256).to(dev_)
    emb = nn.Parameter(torch.randn(args.k, 256, device=dev_) * 0.02)
    if args.init_from:
        hd = torch.load(args.init_from / "tapt_head.pt", map_location="cpu")
        proj.load_state_dict(hd["proj"]); emb.data.copy_(hd["emb"].to(dev_))
        log(f"이어서 학습: {args.init_from} (이전 step {hd['step']})")
    groups = [{"params": [p for p in student.parameters() if p.requires_grad], "lr": args.lr},
              {"params": list(proj.parameters()) + [emb], "lr": args.head_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(  # 선형 warmup 후 선형 감소
        opt, lambda s: min((s + 1) / args.warmup, max(0.0, (args.steps - s) / max(1, args.steps - args.warmup))))

    def step_loss(wav, att, train=True):
        tgt, fm = targets(wav, att)
        B, T = tgt.shape
        mask = _compute_mask_indices((B, T), args.mask_prob, args.mask_len, attention_mask=fm.long().cpu(), min_masks=2)
        mask = torch.from_numpy(mask).to(dev_) & fm
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=wav.is_cuda):
            h = student(wav, attention_mask=att, mask_time_indices=mask).last_hidden_state
        z = F.normalize(proj(h.float()[mask]), dim=-1)
        logits = z @ F.normalize(emb, dim=-1).T / 0.1
        y = tgt[mask]
        return F.cross_entropy(logits, y), (logits.argmax(-1) == y).float().mean().item(), int(mask.sum())

    rng_dev = random.Random(12345)
    dev_batches = [make_batch(dv_segs, max_len, args.max_samples, rng_dev) for _ in range(20)]

    @torch.no_grad()
    def evaluate():
        student.eval()
        torch.manual_seed(0)
        np.random.seed(0)
        tot = [step_loss(w.to(dev_), a.to(dev_), False) for w, a in dev_batches]
        student.train()
        n = sum(t[2] for t in tot)
        return sum(t[0].item() * t[2] for t in tot) / n, sum(t[1] * t[2] for t in tot) / n

    l0, a0 = evaluate()
    log(f"시작 | dev masked CE {l0:.4f} acc {a0:.4f}")
    loader = torch.utils.data.DataLoader(Batcher(tr_segs, max_len, args.max_samples, args.seed), batch_size=None,
                                         num_workers=args.num_workers, prefetch_factor=4 if args.num_workers else None)
    student.train()
    t0, run, run_acc, n_run, audio_sec = time.time(), 0.0, 0.0, 0, 0.0
    best = l0
    for step, (wav, att) in enumerate(loader, 1):
        wav, att = wav.to(dev_, non_blocking=True), att.to(dev_, non_blocking=True)
        loss, acc, _ = step_loss(wav, att)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step(); sched.step()
        run += loss.item(); run_acc += acc; n_run += 1
        audio_sec += float(att.sum()) / SR
        if step % 100 == 0:
            el = time.time() - t0
            log(f"step {step}/{args.steps} | loss {run / n_run:.4f} acc {run_acc / n_run:.4f} | lr {sched.get_last_lr()[0]:.2e} | "
                f"audio {audio_sec / 3600:.1f}h | {el / 60:.1f}min | x{audio_sec / max(el, 1):.1f} realtime")
            run, run_acc, n_run = 0.0, 0.0, 0
        if step % args.eval_every == 0 or step == args.steps:
            l, a = evaluate()
            log(f"평가 step {step} | dev masked CE {l:.4f} acc {a:.4f} (시작 {l0:.4f}/{a0:.4f})")
            student.save_pretrained(args.out_dir)  # 마지막 가중치를 쓴다 (dev CE는 모니터링만)
            torch.save({"proj": proj.state_dict(), "emb": emb.detach().cpu(), "step": step}, args.out_dir / "tapt_head.pt")
            if l < best:
                best = l
        if step >= args.steps:
            break
    for f in ("preprocessor_config.json",):
        if (Path(args.model) / f).exists():
            shutil.copy(Path(args.model) / f, args.out_dir / f)
    # 저장 config의 layerdrop은 원본 값으로 되돌린다 (특징 추출은 eval 모드라 영향 없지만 혼동 방지)
    c = json.load(open(args.out_dir / "config.json", encoding="utf-8"))
    o = json.load(open(Path(args.model) / "config.json", encoding="utf-8"))
    c.update({k: o[k] for k in ("layerdrop",)})
    json.dump(c, open(args.out_dir / "config.json", "w", encoding="utf-8"), indent=2)
    log(f"종료 | {args.steps} step | {(time.time() - t0) / 3600:.2f}h")


if __name__ == "__main__":
    main()
