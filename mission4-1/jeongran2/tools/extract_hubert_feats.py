"""발화조각별 HuBERT-large(한국어) 특징 추출: 발화 평균 벡터 + 80ms 프레임 (교차 주의집중 융합용).

인코더: team-lucid/hubert-large-korean (24층, 1024차원, Apache-2.0, AI Hub 한국어 음성 약 4,000시간 사전학습, 고정).
Whisper와 달리 30초 padding이 필요 없어 조각 실제 길이만 계산한다 (길이순 sub-batch, attention mask 사용).
파형 정규화는 하지 않는다 (모델 preprocessor_config: do_normalize false).
각 발화조각을 start_ms~end_ms로 잘라 독립적으로 인코딩한다 (다른 조각·미래 음성을 보지 않는다).

출력
  --out_dir   {name}_feats.npy   [n_utt, n_pool_layers, 1024] float16  지정 층 frame 평균 (train_audio_probe.py 호환)
              {name}_index.json  통화 순서, 통화별 조각 offset, 층 목록
  --frame_dir {name}_frames_L{l}.npy [n_frames, 1024] float16  층 l의 프레임을 --frame_pool개(20ms 단위)씩 평균
              {name}_frames_index.json  조각별 프레임 offset (조각 i = frames[off[i]:off[i+1]])

--arch w2vbert: facebook/w2v-bert-2.0 (Conformer 24층, 1024차원, MIT, 143개 이상 언어 450만 시간 사전학습).
  입력은 80차원 log-mel fbank(10ms) 2개를 쌓은 20ms 프레임이다 (SeamlessM4TFeatureExtractor, 조각마다 정규화).
  0.05초 미만 조각은 fbank를 만들 수 없어 뒤를 0으로 채워 800샘플로 맞춘다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

SR = 16000
MIN_LEN = SR // 2      # 0.5초 미만 조각은 0으로 뒤를 채운다 (attention mask로 평균에서 제외)
MAX_LEN = SR * 30      # 30초 초과 조각은 앞 30초만 쓴다 (Whisper 추출과 같은 상한)
ROOT = Path(__file__).resolve().parents[1]


class CallAudio(Dataset):
    def __init__(self, calls, wav_dir):
        self.calls, self.wav_dir = calls, Path(wav_dir)

    def __len__(self):
        return len(self.calls)

    def __getitem__(self, i):
        c = self.calls[i]
        wav, sr = sf.read(self.wav_dir / c["wav_file"], dtype="float32")
        assert sr == SR
        segs = []
        for u in c["utterances"]:
            s = max(0, int(u["start_ms"] * SR / 1000))
            e = min(len(wav), max(s + 1, int(u["end_ms"] * SR / 1000)))
            x = wav[s:e][:MAX_LEN]
            segs.append(x if len(x) else np.zeros(1, dtype=np.float32))
        return i, segs


W2V_MIN = 800  # w2v-BERT: fbank 25ms 창 + 2프레임 쌓기에 필요한 최소 길이


def n_frames(model, n_samples, pool, arch="hubert"):
    """조각 길이(샘플) -> 저장 프레임 수. 0.5초 미만도 실제 길이 기준 (최소 1)."""
    if arch == "w2vbert":
        L = (1 + (max(n_samples, W2V_MIN) - 400) // 160) // 2  # kaldi fbank 프레임 수 -> stride 2 (나머지 버림)
    else:
        L = int(model._get_feat_extract_output_lengths(torch.tensor(max(n_samples, 400))))
    return max(1, -(-L // pool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_jsonl", required=True)
    ap.add_argument("--wav_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--frame_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=str(ROOT / "ckpt/pretrained/hubert-large-korean"))
    ap.add_argument("--pool_layers", default="6,12,18,24")
    ap.add_argument("--frame_layers", default="12,18")
    ap.add_argument("--frame_pool", type=int, default=4, help="20ms 프레임 몇 개를 평균해 저장할지 (4 = 80ms)")
    ap.add_argument("--max_samples", type=int, default=SR * 240, help="sub-batch (최장 길이 x 개수) 상한")
    ap.add_argument("--limit_calls", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--arch", choices=["hubert", "w2vbert"], default="hubert")
    args = ap.parse_args()

    device = torch.device(args.device)
    fe = None
    if args.arch == "w2vbert":
        from transformers import AutoFeatureExtractor, Wav2Vec2BertModel
        fe = AutoFeatureExtractor.from_pretrained(args.model)
        model = Wav2Vec2BertModel.from_pretrained(args.model).to(device, torch.bfloat16).eval()
    else:
        from transformers import HubertModel
        model = HubertModel.from_pretrained(args.model).to(device, torch.bfloat16).eval()
    pool_layers = [int(x) for x in args.pool_layers.split(",")]
    frame_layers = [int(x) for x in args.frame_layers.split(",")]
    d = model.config.hidden_size

    calls = [json.loads(l) for l in open(args.split_jsonl, encoding="utf-8")]
    if args.limit_calls:
        calls = calls[:args.limit_calls]
    offsets = np.cumsum([0] + [len(c["utterances"]) for c in calls]).tolist()
    # 조각별 프레임 수는 길이만으로 정해지므로 미리 계산해 memmap을 한 번에 잡는다
    seg_len = []
    for c in calls:
        for u in c["utterances"]:
            s = max(0, int(u["start_ms"] * SR / 1000))
            e = max(s + 1, int(u["end_ms"] * SR / 1000))
            seg_len.append(min(e - s, MAX_LEN))
    fcount = [n_frames(model, n, args.frame_pool, args.arch) for n in seg_len]
    foff = np.cumsum([0] + fcount).astype(np.int64)

    out, fdir = Path(args.out_dir), Path(args.frame_dir)
    out.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(out / f"{args.name}_feats.npy", mode="w+", dtype=np.float16,
                                      shape=(offsets[-1], len(pool_layers), d))
    frames = {l: np.lib.format.open_memmap(fdir / f"{args.name}_frames_L{l}.npy", mode="w+", dtype=np.float16,
                                           shape=(int(foff[-1]), d)) for l in frame_layers}
    meta = {"label_files": [c["label_file"] for c in calls], "offsets": offsets, "model": args.model}
    json.dump({**meta, "layers": pool_layers}, open(out / f"{args.name}_index.json", "w", encoding="utf-8"))
    json.dump({**meta, "layers": frame_layers, "frame_pool": args.frame_pool, "frame_ms": 20 * args.frame_pool,
               "frame_offsets": foff.tolist()}, open(fdir / f"{args.name}_frames_index.json", "w", encoding="utf-8"))
    print(f"[{args.name}] 조각 {offsets[-1]} | 저장 프레임 {int(foff[-1])} "
          f"({int(foff[-1]) * d * 2 * len(frame_layers) / 1e9:.1f} GB, 층 {frame_layers})", flush=True)

    loader = DataLoader(CallAudio(calls, args.wav_dir), batch_size=None, shuffle=False,
                        num_workers=args.num_workers, prefetch_factor=4 if args.num_workers else None)
    t0, done_sec = time.time(), 0.0
    with torch.no_grad():
        for n, (ci, segs) in enumerate(loader):
            order = sorted(range(len(segs)), key=lambda j: len(segs[j]))
            k = 0
            while k < len(order):
                batch = [order[k]]; k += 1
                while k < len(order) and max(len(segs[order[k]]), MIN_LEN) * (len(batch) + 1) <= args.max_samples:
                    batch.append(order[k]); k += 1
                if args.arch == "w2vbert":
                    ws = [np.pad(segs[j], (0, max(0, W2V_MIN - len(segs[j])))) for j in batch]
                    f = fe(ws, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)
                    fm = f["attention_mask"].to(device)
                    o = model(f["input_features"].to(device, torch.bfloat16), attention_mask=fm, output_hidden_states=True)
                else:
                    L = max(MIN_LEN, max(len(segs[j]) for j in batch))
                    x = torch.zeros(len(batch), L)
                    m = torch.zeros(len(batch), L, dtype=torch.long)
                    for r, j in enumerate(batch):
                        x[r, :len(segs[j])] = torch.as_tensor(segs[j]); m[r, :len(segs[j])] = 1
                    x, m = x.to(device), m.to(device)
                    o = model(x.to(torch.bfloat16), attention_mask=m, output_hidden_states=True)
                    fm = model._get_feature_vector_attention_mask(o.hidden_states[0].shape[1], m)
                w = fm.unsqueeze(-1).float()
                pooled = torch.stack([(o.hidden_states[l].float() * w).sum(1) / w.sum(1).clamp(min=1) for l in pool_layers], 1)
                assert torch.isfinite(pooled).all(), f"non-finite feature: call {ci}"
                feats[[offsets[ci] + j for j in batch]] = pooled.cpu().numpy().astype(np.float16)
                valid = fm.sum(1).tolist()
                for l in frame_layers:
                    h = o.hidden_states[l].float()
                    for r, j in enumerate(batch):
                        g = offsets[ci] + j
                        nf, P = int(foff[g + 1] - foff[g]), args.frame_pool
                        v = h[r, :min(max(1, int(valid[r])), nf * P)]
                        # 묶음별로 실제 있는 프레임만 평균한다 (마지막 묶음, wav 끝에서 잘린 조각)
                        cnt = (v.shape[0] - torch.arange(nf, device=device) * P).clamp(0, P).float()
                        v = torch.cat([v, v.new_zeros(nf * P - v.shape[0], d)]).view(nf, P, d).sum(1) / cnt.clamp(min=1)[:, None]
                        frames[l][foff[g]:foff[g + 1]] = v.cpu().numpy().astype(np.float16)
                done_sec += sum(len(segs[j]) for j in batch) / SR
            if n % 500 == 0:
                el = time.time() - t0
                print(f"[{args.name}] {n + 1}/{len(calls)} calls | audio {done_sec / 3600:.1f}h | "
                      f"{el / 60:.1f}min | x{done_sec / max(el, 1):.0f} realtime", flush=True)
    feats.flush()
    for f in frames.values():
        f.flush()
    print(f"[{args.name}] done {len(calls)} calls, {offsets[-1]} utts, {(time.time() - t0) / 60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
