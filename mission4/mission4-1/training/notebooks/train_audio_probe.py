"""음성 정보 확인 실험(2단계): 음성만으로 4-1 증상 예측 (텍스트 미사용).

입력: tools/extract_audio_feats.py가 만든 발화조각별 음성 임베딩 (조각 단위 독립 인코딩)
      --feat_kind wavlm : 사전학습 WavLM-large 4개 층 평균 [n, 4, 1024]
      --feat_kind bilstm: Mission 2 biLSTM_swa의 ASP 출력+embedding [n, 1536] (층 1개로 취급)
      + speaker, 조각 길이(end_ms - start_ms). 모두 RULES.md 허용 입력이다.
잔차 결합 (--offset_dirs, 제안 A): 최종 로짓 = 고정 텍스트 로짓 + g(음성). 음성 모델은 텍스트가 틀린 부분만 보정한다
      (Greedy Function Approximation: A Gradient Boosting Machine). 출력층을 0으로 시작해 첫 상태가 텍스트 모델과 같다.
      train 텍스트 로짓 = 증류 교사들의 OOF 예측(train_probs_best.csv, 통화마다 그 통화를 학습하지 않은 교사 하나),
      dev/test 텍스트 로짓 = 같은 교사들의 val/test 예측 로짓 평균.
앙상블 인지 학습 (--mix_train_dirs, --mix_w, 2026-11-15): 손실을 음성 단독 출력이 아니라 앙상블에서 쓸 결합 확률
      q = (1-w)·p_텍스트 + w·sigmoid(음성 로짓)에 건다. 텍스트는 고정이고 음성만 학습하므로, 텍스트가 이미 맞히는 곳은 기울기가 작고
      텍스트가 틀리는 곳에 학습이 몰린다 (Ensemble learning via negative correlation, Neural Networks 1999: λ=1이면 결합 출력 손실과 같다).
      train p_텍스트 = 증류 교사 OOF 확률(train_probs_best.csv, 위 잔차 결합과 같은 파일), dev/test p_텍스트 = --mix_val_dirs 모델들의
      val/test 확률 평균(같은 폴더를 반복하면 가중치). best 선택은 dev 결합 점수로 한다. 저장하는 확률은 음성 단독 출력이다.
특징 수준 결합 (--fuse_text_dirs, 2026-11-16, fusion v2): 텍스트 OOF 로짓 9개를 입력으로 받아 음성 GRU 출력과 시점마다 이어 붙이고
      MLP로 완전한 예측을 낸다 (MultiQT: Multimodal Learning for Real-Time Question Tracking in Speech, ACL 2020의 concat 결합).
      train 텍스트 = 교사 OOF 로짓(통화마다 그 통화를 학습하지 않은 교사), dev/test = 교사 로짓 평균 (--offset_dirs와 같은 로더).
      --swap_text p_s / --swap_audio p_a: 학습 때 통화마다 확률적으로 그 모달리티를 배치 안 다른 통화의 것으로 바꾼다 (라벨은 그대로).
      MultiQT는 시간 축을 섞어 정보를 지우지만, 이 과제는 라벨이 통화 단위라 같은 통화 안 섞기로는 정보가 지워지지 않아 통화 간 교체로 바꿨다.
      학습 후 best로 dev에서 음성(또는 텍스트)을 다른 통화 것으로 바꾼 점수를 함께 기록한다 (모델이 그 모달리티를 쓰는지 확인).
텍스트 모델 기법 이식 (2026-11-11): --pos_weight sqrt, --ema, --awp_lr/--awp_eps (train_text와 같은 구현),
      --head label_attn: 증상마다 지난 조각(현재 포함, 미래 제외)의 GRU 출력에 주의집중해 근거 조각을 따로 고른다
      (Explainable Prediction of Medical Codes from Clinical Text, NAACL 2018의 label-wise attention을 시간축에 적용).
모델: 층 가중합(softmax) -> LayerNorm -> Linear(1024,256) + speaker 임베딩 + 길이 특징
      -> 단방향 GRU (step t 출력은 0..t 조각에만 의존) -> Linear(256, 9)
손실: train_text.compute_loss (기본 bce_jaccard). 통화 안 step 평균 -> 통화 평균 (score.py 4-1 가중과 동일).
검증·출력: train_text와 같은 지표와 파일 (val_score = score.py moment_score, 임계값 0.5).
분할: 학습 train.jsonl, early stopping dev.jsonl (둘 다 train_full 특징 파일에서 골라 쓴다),
      테스트 validation.jsonl (학습 후 best.pt로 한 번만 평가, test_* 파일).

사용 예
    python notebooks/train_audio_probe.py --out_dir ckpt/audio_probe_wavlm
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
from score import SYMPTOM_CLASSES  # noqa: E402
from train_text import (AWP, WeightEMA, append_metrics_csv, compute_loss, multilabel_report,  # noqa: E402
                        val_metrics, write_confusion, write_val_pred)

CLS_IDX = {c: i for i, c in enumerate(SYMPTOM_CLASSES)}


def load_split(jsonl: Path, feat_dir: Path, name: str, kind: str, frame_dir: Path = None, frame_layers=(12,), extra_dirs=(),
               frame2_dir: Path = None):
    """통화별 조각 범위, 정답 multi-hot, speaker, log 길이(초)와 임베딩(RAM 적재).

    name: 특징 파일 이름 (train_full 또는 validation). jsonl의 통화가 특징 파일의 일부(train, dev)이면
    label_file로 해당 통화의 조각만 골라 jsonl 순서로 다시 쌓는다.
    """
    idx = json.load(open(feat_dir / f"{name}_index.json", encoding="utf-8"))
    feats = np.load(feat_dir / f"{name}_{'bilstm_' if kind == 'bilstm' else ''}feats.npy", mmap_mode="r")
    if feats.ndim == 2:
        feats = feats[:, None, :]
    jsonl_names = [json.loads(l)["label_file"] for l in open(jsonl, encoding="utf-8")]
    file_names = idx["label_files"]
    if jsonl_names != idx["label_files"]:
        pos = {n: i for i, n in enumerate(idx["label_files"])}
        missing = [n for n in jsonl_names if n not in pos]
        assert not missing, f"{name}: 특징 파일에 없는 통화 {len(missing)}개 (예: {missing[0]})"
        o = idx["offsets"]
        rows = np.concatenate([np.arange(o[pos[n]], o[pos[n] + 1]) for n in jsonl_names])
        lens = [o[pos[n] + 1] - o[pos[n]] for n in jsonl_names]
        if frame_dir is None:  # 학습형 풀링이면 조각 특징을 RAM에 올리지 않는다
            feats = feats[rows]
        idx = {"label_files": jsonl_names, "offsets": np.cumsum([0] + lens).tolist()}
    else:
        rows = np.arange(idx["offsets"][-1])
    labels, spk, dur, names, keys = [], [], [], [], []
    for line in open(jsonl, encoding="utf-8"):
        r = json.loads(line)
        y = np.zeros(len(SYMPTOM_CLASSES), dtype=np.float32)
        for c in r["labels"]:
            y[CLS_IDX[c]] = 1.0
        labels.append(y)
        names.append(r["label_file"])
        for u in r["utterances"]:
            spk.append(int(u["speaker"]))
            dur.append(np.log1p(max(0, u["end_ms"] - u["start_ms"]) / 1000.0))
            keys.append((r["label_file"], int(u["step"])))
    assert names == idx["label_files"], f"{name}: jsonl과 특징 파일의 통화 순서 불일치"
    off = np.asarray(idx["offsets"], dtype=np.int64)
    out = {"extra": []}
    for ed in extra_dirs:
        # 여러 인코더 결합 (--extra_feat_dirs): 같은 조각의 다른 인코더 특징을 함께 쓴다. 조각 순서가 같은지 확인한다.
        eidx = json.load(open(Path(ed) / f"{name}_index.json", encoding="utf-8"))
        assert eidx["label_files"] == file_names and eidx["offsets"][-1] == len(np.load(feat_dir / f"{name}_feats.npy", mmap_mode="r"))
        ef = np.load(Path(ed) / f"{name}_feats.npy", mmap_mode="r")
        out["extra"].append(torch.from_numpy(np.ascontiguousarray(ef[rows] if len(rows) != len(ef) else ef)))
    if frame_dir is not None:
        # 학습형 풀링 (--frame_dir): 조각별 80ms 프레임을 memmap으로 두고 배치마다 읽는다 (RAM에 올리지 않는다)
        fidx = json.load(open(frame_dir / f"{name}_frames_index.json", encoding="utf-8"))
        assert fidx["offsets"][-1] == len(fidx["frame_offsets"]) - 1
        out["frames"] = [np.load(frame_dir / f"{name}_frames_L{l}.npy", mmap_mode="r") for l in frame_layers]
        out["foff"] = np.asarray(fidx["frame_offsets"], dtype=np.int64)
        out["utt_rows"] = np.asarray(rows, dtype=np.int64)  # 이 split의 조각 -> 특징 파일 전체에서의 조각 번호
    if frame2_dir is not None:
        # 두 번째 프레임 흐름 (--frame2_dir, 예: log-mel 10ms). 조각 순서가 같은지 확인하고 따로 풀링한다
        f2 = json.load(open(frame2_dir / f"{name}_frames_index.json", encoding="utf-8"))
        assert f2["label_files"] == file_names
        out["frames2"] = [np.load(frame2_dir / f"{name}_frames_L{l}.npy", mmap_mode="r") for l in f2["layers"]]
        out["foff2"] = np.asarray(f2["frame_offsets"], dtype=np.int64)
        out["utt_rows"] = np.asarray(rows, dtype=np.int64)
    return {
        **out,
        "feats": None if frame_dir is not None else torch.from_numpy(np.ascontiguousarray(feats)),  # [n_utt, n_layer, 1024] float16
        "spk": torch.tensor(spk, dtype=torch.long),
        "dur": torch.tensor(dur, dtype=torch.float32),
        "call_ranges": np.stack([off[:-1], off[1:]], 1),
        "labels": np.stack(labels),
        "names": names,
        "keys": keys,
    }


def load_offsets(d, dirs, tag):
    """텍스트 로짓 [n_utt, 9]. tag=train: 교사 OOF 확률 합집합 (한 통화는 한 교사에만 있다). val/test: 교사 로짓 평균."""
    sys.path.insert(0, str(ROOT / "tools"))
    from ensemble_dev_test import load_probs
    acc, cnt = {}, {}
    for m in dirs:
        ks, P = load_probs(Path(m) / f"{tag}_probs_best.csv")
        z = np.log(np.clip(P, 1e-6, 1 - 1e-6) / np.clip(1 - P, 1e-6, 1))
        for k, v in zip(ks, z):
            k = (k[0], int(k[1]))
            acc[k] = acc.get(k, 0) + v; cnt[k] = cnt.get(k, 0) + 1
    if tag == "train":
        assert max(cnt.values()) == 1, "OOF 교사 예측이 한 통화에 둘 이상 있다"
    else:
        assert min(cnt.values()) == len(dirs)
    missing = [k for k in d["keys"] if k not in acc]
    assert not missing, f"텍스트 로짓 없는 step {len(missing)}개 (예: {missing[0]})"
    return torch.tensor(np.stack([acc[k] / cnt[k] for k in d["keys"]]), dtype=torch.float32)


def load_mix_probs(d, dirs, tag):
    """앙상블 인지 학습의 dev/test 텍스트 확률 [n_utt, 9]: dirs 모델들의 {tag}_probs_best.csv 확률 평균 (반복 = 가중치)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from ensemble_dev_test import load_probs
    acc = None
    for m in dirs:
        ks, P = load_probs(Path(m) / f"{tag}_probs_best.csv")
        pos = {(k[0], int(k[1])): i for i, k in enumerate(ks)}
        missing = [k for k in d["keys"] if k not in pos]
        assert not missing, f"{m}: 확률 없는 step {len(missing)}개 (예: {missing[0]})"
        P = P[[pos[k] for k in d["keys"]]]
        acc = P if acc is None else acc + P
    return (acc / len(dirs)).astype(np.float32)


def val_items(d):
    """조각 순서 그대로의 (통화 번호, step 1-based) 배열. evaluate 출력 순서와 같다."""
    n = d["call_ranges"][:, 1] - d["call_ranges"][:, 0]
    return np.repeat(np.arange(len(n)), n), np.concatenate([np.arange(1, k + 1) for k in n])


def mix_logit(audio_logit, p_text, w):
    """결합 확률 (1-w)·p_텍스트 + w·sigmoid(음성 로짓)의 로짓. 기존 손실 함수(로짓 입력)에 그대로 넣는다."""
    q = ((1 - w) * p_text + w * torch.sigmoid(audio_logit)).clamp(1e-6, 1 - 1e-6)
    return torch.log(q) - torch.log1p(-q)


class AttnStatsPool(nn.Module):
    """조각 안 프레임의 가중 평균·가중 표준편차 (Attentive Statistics Pooling for Deep Speaker Embedding, Interspeech 2018).
    프레임마다 중요도를 학습해, 숨소리·신음처럼 조각 일부에만 있는 소리가 단순 평균에 묻히지 않게 한다. 조각 자기 프레임만 본다."""

    def __init__(self, n_layers, dim, att_dim=128, conv=0, conv_dim=256, ln=True):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim) if ln else nn.Identity()  # log-mel은 이미 bin별 표준화돼 있고, 프레임 간 크기 차이가 정보다
        self.conv = conv
        if conv:
            # 풀링 전 조각 안 시간 변화 모델링 (--frame_conv): dilated 1D conv 잔차 블록 (ECAPA-TDNN, Interspeech 2020의 단순화).
            # 프레임 하나가 아니라 이웃 프레임에 걸친 변화(떨림, 숨 리듬, 끊김)를 특징으로 만든다. 조각 밖은 보지 않는다.
            self.inp = nn.Linear(dim, conv_dim)
            self.blocks = nn.ModuleList(nn.Conv1d(conv_dim, conv_dim, 3, dilation=d, padding=d) for d in (1, 2, 3, 4)[:conv])
            self.bnorms = nn.ModuleList(nn.LayerNorm(conv_dim) for _ in range(conv))
            dim = conv_dim
        self.att = nn.Sequential(nn.Linear(dim, att_dim), nn.Tanh(), nn.Linear(att_dim, 1))
        self.out_dim = 2 * dim

    def forward(self, fr, fm):
        """fr [N, F, L, D] float, fm [N, F] bool (유효 프레임) -> [N, out_dim]."""
        h = self.norm((fr * torch.softmax(self.layer_w, 0)[None, None, :, None]).sum(2))
        if self.conv:
            m = fm[..., None].to(h.dtype)
            h = self.inp(h) * m
            for conv, ln in zip(self.blocks, self.bnorms):
                h = ln(h + torch.relu(conv(h.transpose(1, 2)).transpose(1, 2))) * m  # 패딩 프레임은 0으로 유지
        a = torch.softmax(self.att(h).squeeze(-1).masked_fill(~fm, float("-inf")), -1)  # [N, F]
        mu = (a[..., None] * h).sum(1)
        sd = ((a[..., None] * (h - mu[:, None]) ** 2).sum(1)).clamp(min=1e-6).sqrt()
        return torch.cat([mu, sd], -1)


def pool_chunked(pool, fr, fm, budget=60000):
    """메모리 절약용 풀링: 조각을 길이순으로 묶어(묶음당 프레임 수 x 묶음 최대 길이 <= budget) 따로 풀링하고, 학습 때는
    gradient checkpointing으로 중간값을 저장하지 않는다. 묶음마다 뒤쪽 패딩만 잘라내므로 결과는 한 번에 계산한 것과 같다
    (패딩·가려진 프레임은 conv 입력에서 0이고 attention에서 제외된다)."""
    from torch.utils.checkpoint import checkpoint
    n_valid = torch.where(fm.any(1), fm.shape[1] - torch.argmax(fm.flip(1).int(), 1), torch.ones_like(fm[:, 0], dtype=torch.long))
    order = torch.argsort(n_valid)
    nv = n_valid[order].tolist()
    out, s = [], 0
    while s < len(nv):
        e = s + 1
        while e < len(nv) and (e + 1 - s) * nv[e] <= budget:
            e += 1
        idx, F = order[s:e], nv[e - 1]
        a, b = fr[idx, :F], fm[idx, :F]
        out.append(checkpoint(pool, a, b, use_reentrant=False) if torch.is_grad_enabled() else pool(a, b))
        s = e
    return torch.cat(out, 0)[torch.argsort(order)]  # 원래 조각 순서로 되돌린다


class AudioProbe(nn.Module):
    def __init__(self, n_layers, dim=1024, hidden=256, dropout=0.2, head="linear", frame_layers=0, frame_conv=0, spk_norm=False,
                 extra_shapes=(), frame2_dim=0, fuse=False):
        super().__init__()
        self.head_kind = head
        self.fuse = fuse
        if fuse:  # 텍스트 분기 (로짓 9개 -> hidden)와 결합 MLP
            self.tproj = nn.Linear(len(SYMPTOM_CLASSES), hidden)
            self.fuse_fc = nn.Linear(2 * hidden, hidden)
        self.pool = AttnStatsPool(frame_layers, dim, conv=frame_conv) if frame_layers else None
        self.pool2 = AttnStatsPool(1, frame2_dim, conv=frame_conv, conv_dim=128, ln=False) if frame2_dim else None
        if self.pool is not None:
            n_layers, dim = 1, self.pool.out_dim + (self.pool2.out_dim if self.pool2 is not None else 0)  # 풀링 출력을 층 1개 특징으로 받는다
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim)
        # 추가 인코더마다 층 가중합 + LayerNorm을 따로 두고 이어 붙인다 (--extra_feat_dirs)
        self.extra_w = nn.ParameterList(nn.Parameter(torch.zeros(l)) for l, _ in extra_shapes)
        self.extra_norm = nn.ModuleList(nn.LayerNorm(d) for _, d in extra_shapes)
        dim = dim + sum(d for _, d in extra_shapes)
        self.spk_norm = spk_norm
        self.proj = nn.Linear(2 * dim if spk_norm else dim, hidden)
        self.spk = nn.Embedding(2, hidden)
        self.dur = nn.Linear(1, hidden)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(SYMPTOM_CLASSES))
        if head == "label_attn":
            C = len(SYMPTOM_CLASSES)
            self.att_q = nn.Parameter(torch.randn(C, hidden) / hidden ** 0.5)  # 증상별 질의
            self.att_k = nn.Linear(hidden, hidden)
            self.att_v = nn.Linear(hidden, hidden)
            self.att_w = nn.Parameter(torch.zeros(C, hidden))  # 증상별 문맥 벡터 -> 로짓 (0으로 시작: 처음엔 GRU 헤드와 같다)

    def forward(self, x, spk, dur, lengths, offset=None, extra=(), text=None):
        """x [B, T, L, D], spk [B, T], dur [B, T], lengths [B], offset [B, T, 9] (텍스트 로짓) -> logits [B, T, 9].
        학습형 풀링이면 x = (프레임 [N, F, L, D], 프레임 마스크 [N, F], 조각 위치 (통화 i, step j) [N, 2])."""
        if self.pool is not None:
            fr, fm, pos = x[:3]
            u = pool_chunked(self.pool, fr, fm)
            if self.pool2 is not None:
                u = torch.cat([u, pool_chunked(self.pool2, x[3], x[4], budget=200000)], -1)
            x = torch.zeros(spk.shape[0], spk.shape[1], 1, u.shape[-1], device=u.device, dtype=u.dtype)
            x[pos[:, 0], pos[:, 1], 0] = u
        w = torch.softmax(self.layer_w, 0)
        h = self.norm((x * w[None, None, :, None]).sum(2))
        if len(self.extra_w):
            h = torch.cat([h] + [ln((e * torch.softmax(ew, 0)[None, None, :, None]).sum(2))
                                 for e, ew, ln in zip(extra, self.extra_w, self.extra_norm)], -1)
        if self.spk_norm:
            # 통화 안 화자 기준선 (--spk_norm): 같은 화자의 이전 조각(현재 제외) 평균을 빼 목소리 '변화'를 따로 준다.
            # 사람·회선마다 다른 고정 음색을 지우고, 통화 중 힘이 빠지거나 숨이 차는 변화를 드러낸다. 미래 조각은 쓰지 않는다.
            base = torch.zeros_like(h)
            for s in (0, 1):
                m = (spk == s).to(h.dtype)[..., None]                     # [B, T, 1]
                cs = torch.cumsum(h * m, 1) - h * m                       # 현재 제외 누적합
                cn = torch.cumsum(m, 1) - m
                base = base + m * torch.where(cn > 0, cs / cn.clamp(min=1), h)  # 화자의 첫 조각은 변화 0
            h = torch.cat([h, h - base], -1)
        h = self.drop(torch.relu(self.proj(h) + self.spk(spk) + self.dur(dur.unsqueeze(-1))))
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.gru(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=h.shape[1])
        o = self.drop(o)
        if self.fuse:  # 시점 t: [음성 GRU 출력, 텍스트 prefix t 로짓] 결합. 로짓 범위(±13.8)를 줄여 넣는다
            o = self.drop(torch.relu(self.fuse_fc(torch.cat([o, torch.relu(self.tproj(text / 4.0))], -1))))
        out = self.head(o)
        if self.head_kind == "label_attn":
            T = o.shape[1]
            k, v = self.att_k(o), self.att_v(o)                              # [B, T, H]
            sc = torch.einsum("ch,bsh->bcs", self.att_q, k) / k.shape[-1] ** 0.5  # [B, C, S]
            causal = torch.ones(T, T, dtype=torch.bool, device=o.device).tril()  # t는 0..t 조각만 본다
            sc = sc[:, :, None, :].expand(-1, -1, T, -1).masked_fill(~causal, float("-inf"))  # [B, C, T, S]
            ctx = torch.einsum("bcts,bsh->btch", torch.softmax(sc, -1), v)     # [B, T, C, H]
            out = out + (ctx * self.att_w).sum(-1)
        return out if offset is None else out + offset


def swap_rows(tensors, lens, rows, src):
    """tensors의 각 [B, T, ...]에서 통화 rows[k]의 값을 통화 src[k]의 값으로 바꾼다. 길이가 다르면 시점 t에 src의 min(t, 길이-1)을 쓴다
    (src가 짧으면 마지막 prefix 상태를 유지). 라벨·길이·다른 모달리티는 그대로다."""
    if len(rows) == 0:
        return tensors
    T = tensors[0].shape[1]
    t = torch.arange(T, device=lens.device)
    out = []
    for x in tensors:
        x = x.clone()
        for r, s in zip(rows.tolist(), src.tolist()):
            x[r] = x[s][torch.clamp(t, max=int(lens[s]) - 1)]
        out.append(x)
    return out


def swap_plan(B, p, rng, exclude=None):
    """확률 p로 바꿀 통화와 그 자리에 넣을 다른 통화(자기 자신 제외)를 고른다. exclude 통화는 고르지 않는다."""
    pick = rng.random(B) < p
    if exclude is not None:
        pick[exclude] = False
    rows = np.flatnonzero(pick)
    src = (rows + rng.integers(1, B, len(rows))) % B if B > 1 else rows
    return torch.as_tensor(rows), torch.as_tensor(src)


def make_frames(d, rng, frame_drop=0.0, key="frames", okey="foff"):
    """통화별 연속 구간을 한 번에 읽어 조각별 프레임으로 나눈다 -> (프레임 [N, F, L, D] fp16, 마스크 [N, F], 위치 [N, 2])."""
    foff, ur = d[okey], d["utt_rows"]
    utts, pos = [], []
    for i, (s, e) in enumerate(rng):
        g = ur[s:e]
        a, b = foff[g[0]], foff[g[-1] + 1]
        blk = np.stack([np.asarray(F[a:b]) for F in d[key]], 1)  # [nf, L, D]
        for j, r in enumerate(g):
            utts.append(blk[foff[r] - a:foff[r + 1] - a]); pos.append((i, j))
    Fm = max(1, max(len(u) for u in utts))
    L, D = utts[0].shape[1:]
    fr = np.zeros((len(utts), Fm, L, D), dtype=np.float16)
    fm = np.zeros((len(utts), Fm), dtype=bool)
    for n, u in enumerate(utts):
        fr[n, :len(u)] = u; fm[n, :len(u)] = True
    if frame_drop > 0:  # 학습 때만: 프레임 일부를 무작위로 가린다 (조각마다 최소 1프레임은 남긴다)
        keep = np.random.rand(*fm.shape) >= frame_drop
        keep[np.arange(len(fm)), np.argmax(fm, 1)] = True
        fm &= keep
    return torch.from_numpy(fr), torch.from_numpy(fm), torch.tensor(pos, dtype=torch.long)


def load_chunk(d, calls):
    """calls(파일에서 서로 가까운 통화들)가 차지하는 프레임 구간을 한 번의 순차 읽기로 RAM에 올린 d의 사본을 만든다.
    구간 안에 낀 다른 split 통화의 프레임도 같이 읽지만, 흩어진 작은 읽기보다 디스크에서 훨씬 빠르다."""
    dc = dict(d)
    rng = d["call_ranges"][calls]
    ur = d["utt_rows"]
    for key, okey in (("frames", "foff"), ("frames2", "foff2")):
        if d.get(key) is None:
            continue
        foff = d[okey]
        a = int(min(foff[ur[s]] for s, _ in rng))
        b = int(max(foff[ur[e - 1] + 1] for _, e in rng))
        dc[key] = [np.asarray(F[a:b]) for F in d[key]]
        dc[okey] = foff - a  # 읽어 온 구간 기준 offset
    return dc


def epoch_batches(d, batch_calls, chunk_calls):
    """한 epoch의 (데이터, 통화 묶음) 순서.
    프레임 memmap이 RAM보다 크면 무작위 통화 순서는 디스크를 흩어 읽어 느리다 (TAPT2 40ms 167GB: epoch 35~70분).
    chunk_calls > 0이면 통화를 파일 위치순으로 chunk_calls개씩 묶고, 묶음 순서와 묶음 안 순서를 매 epoch 섞는다
    (묶음 단위 섞기. 묶음 하나는 연속 구간 한 번으로 읽는다). 배치는 같은 묶음 안 통화로만 만든다."""
    if d.get("frames") is None or not chunk_calls:
        perm = np.random.permutation(len(d["names"]))
        for k in range(0, len(perm), batch_calls):
            yield d, perm[k:k + batch_calls]
        return
    fpos = d["foff"][d["utt_rows"][d["call_ranges"][:, 0]]]
    order = np.argsort(fpos, kind="stable")
    chunks = [order[i:i + chunk_calls] for i in range(0, len(order), chunk_calls)]
    for ci in np.random.permutation(len(chunks)):
        ch = np.random.permutation(chunks[ci])
        dc = load_chunk(d, ch)
        for k in range(0, len(ch), batch_calls):
            yield dc, ch[k:k + batch_calls]


def make_batch(d, calls, device, frame_drop=0.0):
    rng = d["call_ranges"][calls]
    lens = torch.tensor(rng[:, 1] - rng[:, 0])
    T = int(lens.max())
    if d.get("frames") is not None:
        fr, fm, pos = make_frames(d, rng, frame_drop)
        x = (fr.to(device).float(), fm.to(device), pos.to(device))
        if d.get("frames2") is not None:
            f2, m2, p2 = make_frames(d, rng, frame_drop, "frames2", "foff2")
            assert torch.equal(p2, pos)
            x = x + (f2.to(device).float(), m2.to(device))
    else:
        n_layer, D = d["feats"].shape[1:]
        x = torch.zeros(len(calls), T, n_layer, D, dtype=torch.float16)
    spk = torch.zeros(len(calls), T, dtype=torch.long)
    dur = torch.zeros(len(calls), T)
    off = torch.zeros(len(calls), T, len(SYMPTOM_CLASSES)) if "offset" in d else None
    for i, (s, e) in enumerate(rng):
        if off is not None:
            off[i, :e - s] = d["offset"][s:e]
        if not isinstance(x, tuple):
            x[i, :e - s] = d["feats"][s:e]
        spk[i, :e - s] = d["spk"][s:e]
        dur[i, :e - s] = d["dur"][s:e]
    y = torch.from_numpy(d["labels"][calls])
    off = None if off is None else off.to(device)
    mix = None
    if "mix" in d:  # 앙상블 인지 학습: 고정 텍스트 확률 [B, T, 9] (padding은 0, 손실 mask로 제외된다)
        mix = torch.zeros(len(calls), T, len(SYMPTOM_CLASSES))
        for i, (s, e) in enumerate(rng):
            mix[i, :e - s] = d["mix"][s:e]
        mix = mix.to(device)
    if not isinstance(x, tuple):
        x = x.to(device).float()
    ex = []
    for E in d.get("extra", []):
        t = torch.zeros(len(calls), T, *E.shape[1:], dtype=torch.float16)
        for i, (s, e) in enumerate(rng):
            t[i, :e - s] = E[s:e]
        ex.append(t.to(device).float())
    txt = None
    if "fuse" in d:  # 특징 수준 결합: 텍스트 로짓 [B, T, 9]
        txt = torch.zeros(len(calls), T, len(SYMPTOM_CLASSES))
        for i, (s, e) in enumerate(rng):
            txt[i, :e - s] = d["fuse"][s:e]
        txt = txt.to(device)
    return x, spk.to(device), dur.to(device), lens.to(device), y.to(device), off, ex, mix, txt


@torch.no_grad()
def evaluate(model, d, device, bs=32, chunk_calls=0, swap=None):
    """chunk_calls > 0이면 통화를 파일 위치순으로 처리해 디스크를 앞으로만 읽는다 (결과는 통화 순서 그대로, 값은 같다).
    평가 split(dev 등)은 파일 전체에 흩어져 있어 구간 통째 읽기(load_chunk)는 쓰지 않고 필요한 통화만 읽는다.
    swap='audio'|'text': 진단용. 배치 안 모든 통화의 그 모달리티를 다음 통화 것으로 바꿔(결정적) 평가한다."""
    model.eval()
    n = len(d["names"])
    out = [None] * n
    order = np.arange(n)
    if d.get("frames") is not None and chunk_calls:
        order = np.argsort(d["foff"][d["utt_rows"][d["call_ranges"][:, 0]]], kind="stable")
    for k in range(0, n, bs):
        calls = order[k:k + bs]
        x, spk, dur, lens, _, off, ex, _, txt = make_batch(d, calls, device)
        if swap is not None and len(calls) > 1:
            rows = torch.arange(len(calls)); src = (rows + 1) % len(calls)
            if swap == "text":
                (txt,) = swap_rows([txt], lens, rows, src)
            else:
                assert not isinstance(x, tuple) and not ex, "음성 교체 진단은 발화 평균 특징(--feat_dir)만 지원한다"
                x, spk, dur = swap_rows([x, spk, dur], lens, rows, src)
        p = torch.sigmoid(model(x, spk, dur, lens, off, ex, txt)).cpu().numpy()
        for i, c in enumerate(calls):
            out[c] = p[i, :int(lens[i])]
    item_call = np.concatenate([np.full(len(o), c) for c, o in enumerate(out)])
    item_t = np.concatenate([np.arange(1, len(o) + 1) for o in out])
    probs = np.concatenate(out).astype(np.float32)
    metrics, reports = val_metrics(probs, d, item_call, item_t)
    return metrics, reports, probs, item_call, item_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "prepared/text/train.jsonl")
    ap.add_argument("--val", type=Path, default=ROOT / "prepared/text/dev.jsonl", help="early stopping용 dev")
    ap.add_argument("--test", type=str, default=str(ROOT / "prepared/text/validation.jsonl"),
                    help="학습 후 best.pt로 한 번 평가할 테스트셋. 빈 문자열이면 건너뛴다")
    ap.add_argument("--feat_dir", type=Path, default=ROOT / "prepared/audio_feats")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "ckpt/audio_probe_wavlm")
    ap.add_argument("--feat_kind", choices=["wavlm", "bilstm"], default="wavlm")
    ap.add_argument("--loss", choices=["bce", "focal", "bce_jaccard"], default="bce_jaccard")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--jaccard_weight", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_calls", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pos_weight", choices=["none", "sqrt"], default="none", help="train_text와 같은 클래스별 양성 가중")
    ap.add_argument("--ema", type=float, default=0.0, help="가중치 EMA decay (0이면 끔). 평가·저장에 EMA 가중치를 쓴다")
    ap.add_argument("--awp_lr", type=float, default=0.0, help="AWP 상대 이동 크기 (0이면 끔)")
    ap.add_argument("--awp_eps", type=float, default=0.001)
    ap.add_argument("--head", choices=["linear", "label_attn"], default="linear")
    ap.add_argument("--atleast1", type=float, default=0.0, help="최소 1개 양성 보조 손실 가중치 (train_text와 같다)")
    ap.add_argument("--offset_dirs", default="", help="잔차 결합: 텍스트 교사 출력 폴더들 (쉼표 구분). 비우면 음성 단독")
    ap.add_argument("--mix_train_dirs", default="", help="앙상블 인지 학습: train 텍스트 확률용 OOF 교사 폴더들 (쉼표 구분, train_probs_best.csv)")
    ap.add_argument("--mix_val_dirs", default="", help="앙상블 인지 학습: dev/test 텍스트 앙상블 모델 폴더들 (쉼표 구분, 반복 = 가중치)")
    ap.add_argument("--mix_w", type=float, default=0.0, help="앙상블 인지 학습의 음성 가중치 w (앙상블에서 쓸 값과 같게 둔다)")
    ap.add_argument("--mix_lambda", type=float, default=1.0,
                    help="손실 = (1-λ)·음성 단독 + λ·결합. 1이면 결합만, 0이면 단독만(선택은 여전히 dev 결합 점수)")
    ap.add_argument("--err_weight", type=float, default=0.0,
                    help="텍스트 오차 가중 세기 α (0이면 끔). --mix_train_dirs의 OOF 텍스트 확률로 순간별 가중치를 만든다")
    ap.add_argument("--fuse_text_dirs", default="",
                    help="특징 수준 결합: 텍스트 교사 폴더들 (쉼표 구분). train은 OOF 로짓, dev/test는 교사 로짓 평균을 입력으로 쓴다")
    ap.add_argument("--swap_text", type=float, default=0.0, help="결합 학습 때 통화별 텍스트를 다른 통화 것으로 바꿀 확률 p_s")
    ap.add_argument("--swap_audio", type=float, default=0.0, help="결합 학습 때 통화별 음성(특징·speaker·길이)을 바꿀 확률 p_a")
    ap.add_argument("--threads", type=int, default=0, help="CPU 학습 시 torch 스레드 수 (0 = 기본)")
    ap.add_argument("--frame_dir", type=Path, default=None,
                    help="학습형 풀링: extract_hubert_feats.py --frame_dir 출력 (80ms 프레임). 주면 --feat_dir 특징 대신 프레임을 풀링한다")
    ap.add_argument("--frame_layers", default="12", help="풀링할 프레임 층 (쉼표 구분)")
    ap.add_argument("--frame_drop", type=float, default=0.0, help="학습 때 프레임을 가리는 비율")
    ap.add_argument("--frame_conv", type=int, default=0, help="학습형 풀링 전 dilated 1D conv 블록 수 (0이면 끔, 최대 4)")
    ap.add_argument("--spk_norm", action="store_true", help="통화 안 같은 화자의 이전 조각 평균을 뺀 변화 특징을 함께 쓴다")
    ap.add_argument("--extra_feat_dirs", default="", help="함께 쓸 다른 인코더 특징 폴더 (쉼표 구분)")
    ap.add_argument("--frame2_dir", type=Path, default=None, help="두 번째 프레임 흐름 (tools/extract_logmel_frames.py 출력). --frame_dir와 함께 쓴다")
    ap.add_argument("--read_chunk_calls", type=int, default=0,
                    help="학습형 풀링 학습 때 파일 위치순 통화 묶음 크기 (0이면 통화 단위 무작위 순서). 묶음 단위로 순차 읽기·섞기를 한다")
    ap.add_argument("--final_epoch", type=int, default=0,
                    help="최종 재학습 모드: dev 평가 없이 이 epoch까지 학습하고 그 (EMA) 가중치를 best.pt로 저장한다. --train에 train+dev를 준다")
    args = ap.parse_args()
    final = args.final_epoch > 0
    flayers =[int(v) for v in args.frame_layers.split(",")] if args.frame_dir else []
    xdirs = [Path(v) for v in args.extra_feat_dirs.split(",") if v]
    if args.threads:
        torch.set_num_threads(args.threads)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(args.out_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    log("args " + json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False))
    device = torch.device(args.device)
    tr = load_split(args.train, args.feat_dir, "train_full", args.feat_kind, args.frame_dir, flayers, xdirs, args.frame2_dir)
    va = None if final else load_split(args.val, args.feat_dir, "train_full", args.feat_kind, args.frame_dir, flayers, xdirs,
                                       args.frame2_dir)  # dev는 Training 특징 파일의 일부다. 최종 모드는 읽지 않는다
    log(f"train {len(tr['names'])} calls / {len(tr['spk'])} utts | "
        + (f"최종 모드: dev 평가 없음, epoch {args.final_epoch} 저장" if final else f"val {len(va['names'])} calls / {len(va['spk'])} utts"))
    odirs = [s for s in args.offset_dirs.split(",") if s]
    fdirs = [s for s in args.fuse_text_dirs.split(",") if s]
    assert (args.swap_text <= 0 and args.swap_audio <= 0) or fdirs, "--swap_text/--swap_audio는 --fuse_text_dirs와 함께 쓴다"
    assert not fdirs or not (odirs or args.mix_w > 0 or final or flayers or xdirs or args.head != "linear"), \
        "특징 수준 결합은 잔차 결합·앙상블 인지 학습·최종 모드·학습형 풀링·추가 인코더·label_attn과 함께 쓰지 않는다"
    if fdirs:
        tr["fuse"] = load_offsets(tr, fdirs, "train")  # OOF: 통화마다 그 통화를 학습하지 않은 교사 하나
        va["fuse"] = load_offsets(va, fdirs, "val")
        mt0, _ = val_metrics(torch.sigmoid(tr["fuse"]).numpy(), tr, *val_items(tr))
        mv0, _ = val_metrics(torch.sigmoid(va["fuse"]).numpy(), va, *val_items(va))
        log(f"특징 수준 결합 | 텍스트 교사 {fdirs} | 텍스트만 train(OOF) score {mt0['val_score']:.4f} dev score {mv0['val_score']:.4f} "
            f"| swap_text {args.swap_text} swap_audio {args.swap_audio}")

    if flayers:
        model = AudioProbe(1, tr["frames"][0].shape[1], args.hidden, args.dropout, args.head, len(flayers), args.frame_conv,
                           args.spk_norm, [tuple(e.shape[1:]) for e in tr["extra"]],
                           tr["frames2"][0].shape[1] if args.frame2_dir else 0).to(device)
    else:
        model = AudioProbe(tr["feats"].shape[1], tr["feats"].shape[2], args.hidden, args.dropout, args.head, 0, 0,
                           args.spk_norm, [tuple(e.shape[1:]) for e in tr["extra"]], fuse=bool(fdirs)).to(device)
    swap_rng = np.random.default_rng(args.seed + 1)
    pos_weight = None
    if args.pos_weight == "sqrt":
        n_pos = tr["labels"].sum(0)
        pw = np.sqrt((len(tr["labels"]) - n_pos) / n_pos)
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)
        log(f"pos_weight(sqrt) {dict(zip(SYMPTOM_CLASSES, np.round(pw, 3).tolist()))}")
    if odirs:
        tr["offset"] = load_offsets(tr, odirs, "train")
        va["offset"] = load_offsets(va, odirs, "val")
        nn.init.zeros_(model.head.weight); nn.init.zeros_(model.head.bias)  # 시작 = 텍스트 로짓 그대로
        m0, _, _, _, _ = evaluate(model, va, device, chunk_calls=args.read_chunk_calls)
        log(f"잔차 결합 | 텍스트 교사 {odirs} | 시작점(텍스트만) dev score {m0['val_score']:.4f}")
    mtr = [s for s in args.mix_train_dirs.split(",") if s]
    mva = [s for s in args.mix_val_dirs.split(",") if s]
    use_mix = args.mix_w > 0
    va_mix = None
    if use_mix:
        assert mtr and mva and not odirs and not final, "앙상블 인지 학습은 --mix_train_dirs, --mix_val_dirs가 필요하고 잔차 결합·최종 모드와 함께 쓰지 않는다"
        tr["mix"] = torch.sigmoid(load_offsets(tr, mtr, "train"))  # OOF: 통화마다 그 통화를 학습하지 않은 교사 하나
        va_mix = load_mix_probs(va, mva, "val")
        m0, _ = val_metrics(va_mix, va, *val_items(va))
        q0 = tr["mix"].numpy()
        m1, _ = val_metrics(q0, tr, *val_items(tr))
        log(f"앙상블 인지 학습 | w {args.mix_w} | λ {args.mix_lambda} | 텍스트 오차 가중 α {args.err_weight} | train 텍스트 {mtr} "
            f"(OOF train score {m1['val_score']:.4f}) | dev 텍스트 {len(mva)}개 (텍스트만 dev score {m0['val_score']:.4f})")
    assert args.err_weight <= 0 or use_mix, "--err_weight는 --mix_train_dirs·--mix_w와 함께 쓴다"
    err_mean = float((torch.from_numpy(tr["labels"]).float().repeat_interleave(
        torch.from_numpy(tr["call_ranges"][:, 1] - tr["call_ranges"][:, 0]), 0) - tr["mix"]).abs().mean()) if use_mix else 1.0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = WeightEMA(model, args.ema) if args.ema else None
    awp = AWP(model, args.awp_lr, args.awp_eps) if args.awp_lr else None
    log(f"head {args.head} | pos_weight {args.pos_weight} | EMA {args.ema} | AWP lr {args.awp_lr} eps {args.awp_eps} | "
        f"loss {args.loss} jaccard_w {args.jaccard_weight} atleast1 {args.atleast1}")
    best, best_epoch, bad = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        losses, bces, tr_pred, tr_gold = [], [], [], []
        for dtr, calls in epoch_batches(tr, args.batch_calls, args.read_chunk_calls):
            x, spk, dur, lens, y, off, ex, mix, txt = make_batch(dtr, calls, device, args.frame_drop)
            if fdirs and (args.swap_text > 0 or args.swap_audio > 0):
                # 모달리티 교체: 텍스트 먼저 고르고, 같은 통화의 두 모달리티를 함께 바꾸지는 않는다 (둘 다 바뀌면 정보가 전혀 없다)
                rs, ss = swap_plan(len(calls), args.swap_text, swap_rng)
                ra, sa = swap_plan(len(calls), args.swap_audio, swap_rng, exclude=rs.numpy())
                (txt,) = swap_rows([txt], lens, rs.to(device), ss.to(device))
                x, spk, dur = swap_rows([x, spk, dur], lens, ra.to(device), sa.to(device))
            logits = model(x, spk, dur, lens, off, ex, txt)
            B, T, C = logits.shape
            mask = torch.arange(T, device=device)[None] < lens[:, None]
            yy = y[:, None, :].expand(B, T, C)
            # 텍스트 오차 가중 (--err_weight α): 순간별 가중치 (1-α) + α·e/ē, e = 클래스 평균 |y - p_텍스트(OOF)|, ē = train 전체 평균.
            # 텍스트가 틀리는 순간에 학습을 더 싣는다 (부스팅의 표본 가중, A Decision-Theoretic Generalization of On-Line Learning...).
            sw = None
            if args.err_weight > 0:
                sw = (1 - args.err_weight) + args.err_weight * (yy - mix).abs().mean(2) / err_mean
            def call_loss(lg):
                def one(z):
                    row = compute_loss(z.reshape(-1, C), yy.reshape(-1, C), args.loss, args.focal_gamma,
                                       args.jaccard_weight, pos_weight, atleast1=args.atleast1).view(B, T)
                    if sw is not None:
                        row = row * sw
                    return ((row * mask).sum(1) / lens).mean()  # 통화 안 step 평균 -> 통화 평균
                if mix is None or args.mix_lambda <= 0:  # 음성 단독 손실
                    return one(lg)
                # 결합 손실(텍스트는 상수). --mix_lambda λ < 1이면 단독 손실을 섞는다: (1-λ)·단독 + λ·결합 (음의 상관 학습의 λ)
                lm = one(mix_logit(lg, mix, args.mix_w))
                return lm if args.mix_lambda >= 1 else (1 - args.mix_lambda) * one(lg) + args.mix_lambda * lm
            loss = call_loss(logits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if awp is not None:  # 교란된 가중치에서의 손실 기울기를 더한다
                awp.attack()
                call_loss(model(x, spk, dur, lens, off, ex, txt)).backward()
                awp.restore()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            with torch.no_grad():
                bce = nn.functional.binary_cross_entropy_with_logits(logits, yy, reduction="none").mean(2)
                bces.append(float(((bce * mask).sum(1) / lens).mean()))
                tr_pred.append((torch.sigmoid(logits[mask]) >= 0.5).cpu().numpy())
                tr_gold.append((yy[mask] > 0.5).cpu().numpy())
            losses.append(float(loss))
        rep_tr = multilabel_report(np.concatenate(tr_pred), np.concatenate(tr_gold))
        train_sec = int(time.time() - t0)
        if final:  # 최종 모드: 평가하지 않고 지정 epoch에서 (EMA) 가중치를 저장하고 끝낸다
            log(f"epoch {epoch} | train_loss({args.loss}) {np.mean(losses):.4f} bce {np.mean(bces):.4f} "
                f"score {rep_tr['moment_score']:.4f} | train {train_sec}s")
            append_metrics_csv(args.out_dir / "metrics.csv", {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_bce": float(np.mean(bces)),
                                                              "train_acc": rep_tr["acc"], "train_macro_f1": rep_tr["macro_f1"],
                                                              "train_score": rep_tr["moment_score"], "train_sec": train_sec})
            if epoch >= args.final_epoch:
                if ema is not None:
                    ema.swap(model)
                best_epoch = epoch
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "final": True},
                           args.out_dir / "best.pt")
                log(f"최종 모드: epoch {epoch} 가중치 저장 -> best.pt")
                break
            continue
        t1 = time.time()
        if ema is not None:
            ema.swap(model)  # 평가·저장은 EMA 가중치로 한다
        metrics, reports, probs, item_call, item_t = evaluate(model, va, device, chunk_calls=args.read_chunk_calls)
        reports = {"train": rep_tr["per_class"], **reports}
        score = metrics["val_score"]
        if use_mix:  # 선택 기준: 실제 텍스트 앙상블과 결합한 dev 점수. 음성 단독 점수는 audio_val_score로 남긴다
            mm, mrep = val_metrics((1 - args.mix_w) * va_mix + args.mix_w * probs, va, item_call, item_t)
            metrics = {**metrics, "audio_val_score": score, "mix_val_score": mm["val_score"], "mix_val_empty_rate": mm["val_empty_rate"]}
            reports = {**reports, "mix_val_all": mrep["val_all"]}
            score = mm["val_score"]
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_bce": float(np.mean(bces)),
               "train_acc": rep_tr["acc"], "train_macro_f1": rep_tr["macro_f1"],
               "train_score": rep_tr["moment_score"], **metrics,
               "train_sec": train_sec, "val_sec": int(time.time() - t1)}
        improved = score > best
        if improved:
            best, best_epoch, bad = score, epoch, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch},
                       args.out_dir / "best.pt")
            write_val_pred(args.out_dir, va["names"], probs, item_call, item_t)
        else:
            bad += 1
        if ema is not None:
            ema.swap(model)
        rec.update({"best": improved, "best_epoch": best_epoch,
                    "layer_w": [round(float(v), 4) for v in torch.softmax(model.layer_w, 0)]})
        append_metrics_csv(args.out_dir / "metrics.csv", {k: v for k, v in rec.items() if k != "layer_w"})
        with open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "per_class": reports}, ensure_ascii=False) + "\n")
        write_confusion(args.out_dir / "confusion" / f"epoch_{epoch:02d}.csv", reports)
        log(f"epoch {epoch} | train_loss({args.loss}) {rec['train_loss']:.4f} bce {rec['train_bce']:.4f} "
            f"acc {rep_tr['acc']:.4f} macroF1 {rep_tr['macro_f1']:.4f} score {rep_tr['moment_score']:.4f} "
            f"| val_loss {metrics['val_loss']:.4f} acc {metrics['val_acc']:.4f} macroF1 {metrics['val_macro_f1']:.4f} "
            f"score {metrics['val_score']:.4f} | last-step macroF1 {metrics['val_last_macro_f1']:.4f} score {metrics['val_last_score']:.4f} "
            f"| empty {metrics['val_empty_rate']:.3f} | layer_w {rec['layer_w']} | train {train_sec}s val {rec['val_sec']}s")
        if use_mix:
            log(f"  결합 dev score {metrics['mix_val_score']:.4f} (텍스트 + w {args.mix_w} 음성) | empty {metrics['mix_val_empty_rate']:.4f} | 음성 단독 {metrics['audio_val_score']:.4f}")
        if improved:
            log(f"  best 갱신 (epoch {epoch}, val_score {score:.4f}) -> best.pt, mission4-1_val.csv, val_probs_best.csv 저장")
        if bad >= args.patience:
            log(f"early stopping: {args.patience} epoch 연속 개선 없음 (best epoch {best_epoch}, val_score {best:.4f})")
            break

    if fdirs:
        # 진단: best로 dev에서 한 모달리티를 다른 통화 것으로 바꾼 점수. 음성을 바꿔도 점수가 같으면 음성을 쓰지 않는 것이다.
        model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"])
        sa_, _, _, _, _ = evaluate(model, va, device, swap="audio")
        st_, _, _, _, _ = evaluate(model, va, device, swap="text")
        log(f"모달리티 교체 진단 (dev, best epoch {best_epoch}) | 그대로 {best:.4f} | 음성 교체 {sa_['val_score']:.4f} "
            f"({sa_['val_score'] - best:+.4f}) | 텍스트 교체 {st_['val_score']:.4f} ({st_['val_score'] - best:+.4f})")
        with open(args.out_dir / "swap_diag.json", "w", encoding="utf-8") as f:
            json.dump({"best_epoch": best_epoch, "dev": best, "dev_swap_audio": sa_["val_score"], "dev_swap_text": st_["val_score"]}, f, indent=2)
    if args.test:
        # 테스트: best.pt를 다시 불러 한 번만 평가한다. 결과는 모델 선택에 쓰지 않는다.
        del tr, va
        model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)["model"])
        te = load_split(Path(args.test), args.feat_dir, "validation", args.feat_kind, args.frame_dir, flayers, xdirs, args.frame2_dir)
        if odirs:
            te["offset"] = load_offsets(te, odirs, "test")
        if fdirs:
            te["fuse"] = load_offsets(te, fdirs, "test")
        tm, test_reports, probs, item_call, item_t = evaluate(model, te, device, chunk_calls=args.read_chunk_calls)
        tm = {k.replace("val_", "test_", 1): v for k, v in tm.items()}
        if use_mix:  # 보고용: 같은 텍스트 앙상블의 test 확률과 결합한 점수 (선택에 쓰지 않는다)
            mt, _ = val_metrics((1 - args.mix_w) * load_mix_probs(te, mva, "test") + args.mix_w * probs, te, item_call, item_t)
            tm["test_mix_score"], tm["test_mix_empty_rate"] = mt["val_score"], mt["val_empty_rate"]
            log(f"test 결합 score {mt['val_score']:.4f} (텍스트 + w {args.mix_w} 음성) | empty {mt['val_empty_rate']:.4f}")
        with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"best_epoch": best_epoch, "dev_score": None if final else best, "final": final, **tm, "per_class": test_reports}, f, ensure_ascii=False, indent=2)
        write_confusion(args.out_dir / "confusion" / "test.csv", test_reports)
        write_val_pred(args.out_dir, te["names"], probs, item_call, item_t, tag="test")
        log(f"test (best epoch {best_epoch}) | 통화 {len(te['names'])} | loss {tm['test_loss']:.4f} acc {tm['test_acc']:.4f} "
            f"macroF1 {tm['test_macro_f1']:.4f} score {tm['test_score']:.4f} | last-step macroF1 {tm['test_last_macro_f1']:.4f} "
            f"score {tm['test_last_score']:.4f} | empty {tm['test_empty_rate']:.3f}")
    log(f"종료 | best epoch {best_epoch} | best val_score {best:.4f}")


if __name__ == "__main__":
    main()
