"""음성 정보 확인 실험: 발화조각별 Whisper encoder 임베딩 추출 (WavLM 다음 음성 인코더 후보).

WavLM-large는 영어 음성만으로 사전학습되었고, Whisper는 한국어를 포함한 다국어 음성 인식으로 학습되었다
(Robust Speech Recognition via Large-Scale Weak Supervision). encoder 출력에 한국어 어휘 정보가 더 담기는지 본다.

각 발화조각을 start_ms~end_ms로 잘라 독립적으로 인코딩한다 (다른 조각·미래 음성을 보지 않는다).
입력: WhisperFeatureExtractor log-mel (모델 기본 설정). 파형 정규화는 하지 않는다 (log-mel 단계에서 최대값 기준 정규화).
--mode pad30 : 모든 조각을 30초로 padding한다 (Whisper 학습 조건과 같다).
--mode trunc : batch 안 최장 조각 길이까지만 padding하고 위치 임베딩을 그 길이로 자른다 (계산량 절감).
               pad30과의 cosine 유사도를 표본으로 먼저 확인한 뒤 쓴다 (--compare).
풀링: 지정 층 hidden state를 조각의 유효 frame(20ms 단위)만 평균한다.
출력 (out_dir, train_audio_probe.py --feat_dir로 바로 쓴다)
  {name}_feats.npy  [n_utt, n_layers, d_model] float16
  {name}_index.json 통화 순서, 통화별 조각 offset, 층 목록, 모델, mode
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SR = 16000
MAX_LEN = SR * 30      # 30초 초과 조각은 앞 30초만 쓴다 (Whisper 입력 상한)
HOP = 160              # log-mel hop (10ms). encoder frame = 2 hop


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


class WhisperEmbedder:
    def __init__(self, model_dir, layers, device):
        from transformers import WhisperFeatureExtractor, WhisperModel
        self.fe = WhisperFeatureExtractor.from_pretrained(model_dir)
        self.enc = WhisperModel.from_pretrained(model_dir).encoder.to(device, torch.bfloat16).eval()
        self.full_pos = self.enc.embed_positions.weight.detach().clone()
        self.full_max = self.enc.config.max_source_positions
        self.layers, self.device = layers, device

    @torch.no_grad()
    def __call__(self, segs, mode):
        """segs: 파형 list -> [B, n_layers, d_model] float32."""
        if mode == "pad30":
            n_mel = 3000
        else:  # batch 최장 조각까지 (encoder 2배 downsample을 위해 짝수)
            n_mel = min(3000, int(np.ceil(max(len(s) for s in segs) / HOP / 2)) * 2 + 2)
        feats = self.fe([np.asarray(s, dtype=np.float32) for s in segs], sampling_rate=SR, padding="max_length", max_length=n_mel * HOP,
                        truncation=True, return_tensors="pt", device=str(self.device))["input_features"]
        feats = feats[..., :n_mel].to(self.device, torch.bfloat16)
        n_pos = n_mel // 2
        self.enc.config.max_source_positions = n_pos
        self.enc.embed_positions = nn.Embedding.from_pretrained(self.full_pos[:n_pos], freeze=True)
        try:
            out = self.enc(feats, output_hidden_states=True)
        finally:
            self.enc.config.max_source_positions = self.full_max
            self.enc.embed_positions = nn.Embedding.from_pretrained(self.full_pos, freeze=True)
        valid = torch.tensor([max(1, min(n_pos, int(np.ceil(len(s) / HOP / 2)))) for s in segs], device=self.device)
        w = (torch.arange(n_pos, device=self.device)[None] < valid[:, None]).float().unsqueeze(-1)
        return torch.stack([(out.hidden_states[l].float() * w).sum(1) / w.sum(1) for l in self.layers], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_jsonl", required=True)
    ap.add_argument("--wav_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "ckpt/pretrained/whisper-large-v3"))
    ap.add_argument("--layers", default="8,16,24,32")
    ap.add_argument("--mode", choices=["pad30", "trunc"], default="trunc")
    ap.add_argument("--max_samples", type=int, default=SR * 240, help="trunc: sub-batch (최장 길이 x 개수) 상한")
    ap.add_argument("--pad30_batch", type=int, default=16)
    ap.add_argument("--compare", type=int, default=0, help="N>0: 앞 통화들의 조각 N개로 pad30 대비 cosine만 계산하고 끝낸다")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    calls = [json.loads(l) for l in open(args.split_jsonl, encoding="utf-8")]
    device = torch.device(args.device)
    emb = WhisperEmbedder(args.model, layers, device)
    d_model = emb.enc.config.d_model
    loader = DataLoader(CallAudio(calls, args.wav_dir), batch_size=None, shuffle=False,
                        num_workers=args.num_workers, prefetch_factor=4 if args.num_workers else None)

    if args.compare:
        segs_all = []
        for _, segs in loader:
            segs_all.extend(segs)
            if len(segs_all) >= args.compare:
                break
        segs_all = segs_all[:args.compare]
        t0 = time.time(); a = torch.cat([emb(segs_all[k:k + 8], "pad30") for k in range(0, len(segs_all), 8)]); ta = time.time() - t0
        t0 = time.time(); b = torch.cat([emb(segs_all[k:k + 8], "trunc") for k in range(0, len(segs_all), 8)]); tb = time.time() - t0
        cos = nn.functional.cosine_similarity(a, b, dim=-1)  # [N, n_layers]
        dur = np.array([len(s) / SR for s in segs_all])
        print(f"조각 {len(segs_all)}개 | 평균 길이 {dur.mean():.2f}s | pad30 {ta:.1f}s, trunc {tb:.1f}s")
        for j, l in enumerate(layers):
            print(f"  layer {l}: cosine 평균 {cos[:, j].mean():.4f} 최소 {cos[:, j].min():.4f}")
        return

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    offsets = np.cumsum([0] + [len(c["utterances"]) for c in calls]).tolist()
    feats = np.lib.format.open_memmap(out / f"{args.name}_feats.npy", mode="w+", dtype=np.float16,
                                      shape=(offsets[-1], len(layers), d_model))
    json.dump({"label_files": [c["label_file"] for c in calls], "offsets": offsets, "layers": layers,
               "model": args.model, "mode": args.mode},
              open(out / f"{args.name}_index.json", "w", encoding="utf-8"))
    t0, done_sec = time.time(), 0.0
    for n, (ci, segs) in enumerate(loader):
        order = sorted(range(len(segs)), key=lambda j: len(segs[j]))
        k = 0
        while k < len(order):
            batch = [order[k]]; k += 1
            while k < len(order) and (len(batch) < args.pad30_batch if args.mode == "pad30"
                                      else len(segs[order[k]]) * (len(batch) + 1) <= args.max_samples):
                batch.append(order[k]); k += 1
            pooled = emb([segs[j] for j in batch], args.mode)
            assert torch.isfinite(pooled).all(), f"non-finite feature: call {ci}"
            feats[[offsets[ci] + j for j in batch]] = pooled.cpu().numpy().astype(np.float16)
            done_sec += sum(len(segs[j]) for j in batch) / SR
        if n % 500 == 0:
            el = time.time() - t0
            print(f"[{args.name}] {n + 1}/{len(calls)} calls | audio {done_sec / 3600:.1f}h | "
                  f"{el / 60:.1f}min | x{done_sec / max(el, 1):.0f} realtime", flush=True)
    feats.flush()
    print(f"[{args.name}] done {len(calls)} calls, {offsets[-1]} utts, {(time.time() - t0) / 60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
