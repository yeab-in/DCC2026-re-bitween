"""Mission 2 추론 진입점.

사용법:
  python inference.py --audio_dir {wav folder} --label_dir {json folder} \
                      --ckpt_path mission2_ensemble.pt --output ./outputs/mission2.csv

- 라벨 JSON에서 `utterances[].startAt/endAt` 만 읽는다. `text`와 `speaker`는 쓰지 않고,
  각 조각을 독립적으로 분류한다(조각 간 관계 미사용).
- --audio_dir 는 원본 8kHz wav 폴더. 학습과 동일한 전처리 ①300-3400Hz 밴드패스
  ②660.2Hz notch ③16kHz 리샘플을 통화 단위로 여기서 재현한다(입력이 16kHz면 ③ 생략).
- 6개 모델(waveform 4 / window1.5 1 / fbank80 1)의 확률을 산술평균하고 임계 0.5로 판정한다.
- 출력 CSV: audio file name, startAt, endAt, speaker  (헤더 없음)
- 인터넷 없이 동작한다 (HF config/가중치는 모두 체크포인트 안에 포함).
- GPU 전용이다. CUDA가 없으면 즉시 중단한다.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

# 인터넷 없이 동작하도록 오프라인 모드 설정
# (transformers 를 불러오기 전에 있어야 함)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from transformers import AutoConfig, HubertModel, WavLMModel, Wav2Vec2Model

# 같은 폴더의 models/ · preprocessing/ 모듈을 불러오기 위한 경로 설정
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "models"))
sys.path.insert(0, os.path.join(HERE, "models", "eres2net"))
sys.path.insert(0, os.path.join(HERE, "preprocessing"))

from audio_filter import apply_bandpass                      # noqa: E402
from notch_filter import remove_pii_beep                      # noqa: E402
from fbank80 import FEAT_DIM, wav_to_fbank                    # noqa: E402
from model_eres2netv2 import build_eres2netv2_classifier      # noqa: E402
from model_wav2vec2 import Wav2Vec2SRIClassifier              # noqa: E402
from model_wavlm import (AAMSoftmaxHead, AttentiveStatsPooling,   # noqa: E402
                         WavLMSRIClassifier)

SRC_SR = 8000          # 원본 저장 샘플레이트
DST_SR = 16000         # 모델 입력 샘플레이트
NORM_EPS = 1e-7
MAX_EVAL_SEC = 20.0        # 학습 평가와 동일: 이보다 긴 조각은 앞부분만 쓴다
W2V_WIN_SEC, W2V_HOP_SEC = 1.5, 0.75
MIN_SAMPLES = 400          # conv 수용영역(25ms). 이보다 짧으면 프레임이 0개가 된다.
FBANK_FRAME_BUDGET = 32000  # fbank 경로 배치 상한(조각 수 x 프레임). 24GB GPU 기준.
FBANK_EMPTY_CACHE_EVERY = 200   # fbank 경로에서 이 배치 수마다 CUDA 캐시를 반환(아래 설명)


# ---------------------------------------------------------------- 전처리

def preprocess_call(path):
    """원본 통화 wav 한 개 -> 16kHz 모노 float32 파형.

    학습 캐시(`batch_preprocess.py` + `resample_to_16k.py`)와 동일한 순서·사양이다.
    """
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)                     # 다채널이면 모노로
    x = apply_bandpass(x, sr)                  # ① 300-3400Hz, 4차, zero-phase
    x = remove_pii_beep(x, fs=sr)              # ② 660.2Hz Q=30, zero-phase
    x = np.asarray(x, dtype=np.float32)
    if sr != DST_SR:                           # ③ 16kHz로 맞춘다
        if sr == SRC_SR:
            x = resample_poly(x, DST_SR, SRC_SR).astype(np.float32)
        else:
            from math import gcd
            g = gcd(int(DST_SR), int(sr))
            x = resample_poly(x, DST_SR // g, sr // g).astype(np.float32)
    return x


def norm(x):
    """조각 단위 정규화. 학습·평가 모두 이 규칙을 썼다."""
    if len(x) == 0:
        return x
    return (x - x.mean()) / (x.std() + NORM_EPS)


# ---------------------------------------------------------------- 모델 복원

def build_member(meta, device):
    """메타데이터로 모델 골격을 만들고 가중치를 올린다(다운로드 없음).

    골격은 `meta` 디바이스에 만든다 - 모양만 잡고 메모리를 할당하지 않는다. 이어서
    `assign=True`로 체크포인트 텐서를 그대로 파라미터에 붙이므로, 랜덤 초기화 가중치를
    CPU에 만들었다가 덮어쓰는 낭비(멤버당 약 1.3GB)가 없다. 결과는 동일하다
    (실측 확률 최대 절대차 0).

    주의: 이 컨텍스트 안에서 모듈을 임포트하면 그 모듈의 최상위 텐서가 meta로 만들어져
    나중에 터진다. 임포트는 모두 파일 상단에 둔다.
    """
    enc = meta["encoder_type"]
    with torch.device("meta"):
        if enc == "eres2netv2":
            # 학습(train_eres2net_pretrained.py CFG)과 동일한 구성이어야 키가 맞는다.
            m = build_eres2netv2_classifier(
                n_classes=2, feat_dim=FEAT_DIM, embedding_size=192, m_channels=64,
                pooling="ASTP", use_duration=True, head_dropout=0.1)
        elif enc == "wav2vec2":
            cfg = AutoConfig.for_model(**meta["hf_config"])
            m = Wav2Vec2SRIClassifier.__new__(Wav2Vec2SRIClassifier)
            torch.nn.Module.__init__(m)
            m.encoder = Wav2Vec2Model(cfg)
            hid = cfg.hidden_size
            m.embed_proj = torch.nn.Linear(hid, 512)
            m.embed_bn = torch.nn.BatchNorm1d(512)
            m.fc1 = torch.nn.Linear(512, 256)
            m.bn1 = torch.nn.BatchNorm1d(256)
            m.fc_out = torch.nn.Linear(256, 2)
        else:                                       # wavlm / hubert
            cfg = AutoConfig.for_model(**meta["hf_config"])
            m = WavLMSRIClassifier.__new__(WavLMSRIClassifier)
            torch.nn.Module.__init__(m)
            _attach_wavlm_modules(m, cfg, enc, meta)
    # strict=False로 받아 직접 검사한다. assign=True에서 빠진 키는 meta로 남으므로
    # 이 검사를 통과하지 못한 모델은 쓸 수 없다.
    missing, unexpected = m.load_state_dict(meta["_state_dict"], strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"{meta['name']}: 키 불일치 missing={missing[:4]} "
                           f"unexpected={unexpected[:4]}")
    return m.to(device).eval()


def _attach_wavlm_modules(m, cfg, enc, meta):
    """WavLMSRIClassifier의 서브모듈을 __init__ 없이 구성한다(가중치 다운로드 회피)."""
    m.encoder = (WavLMModel(cfg) if enc == "wavlm" else HubertModel(cfg))
    hid = cfg.hidden_size
    m.layer_weights = torch.nn.Parameter(torch.zeros(cfg.num_hidden_layers + 1))
    m.pooling = meta["pooling"]
    if m.pooling == "asp":
        m.asp = AttentiveStatsPooling(hid)
        pooled = 2 * hid
    else:
        pooled = hid
    m.aam = (AAMSoftmaxHead(512, meta["aam_classes"], 32.0, 0.2)
             if meta["aam_classes"] else None)
    m.embed_proj = torch.nn.Linear(pooled, 512)
    m.embed_bn = torch.nn.BatchNorm1d(512)
    m.fc1 = torch.nn.Linear(512, 256)
    m.bn1 = torch.nn.BatchNorm1d(256)
    m.fc_out = torch.nn.Linear(256, 2)


# ---------------------------------------------------------------- 조각 추론

@torch.no_grad()
def predict_waveform(model, segs, device, amp, max_batch_sec=120.0):
    """조각 파형 전체를 넣는 경로. 길이가 비슷한 것끼리 묶어 패딩 낭비를 줄인다."""
    order = np.argsort([len(s) for s in segs], kind="stable")
    out = np.zeros(len(segs), dtype=np.float64)
    budget = int(max_batch_sec * DST_SR)
    i = 0
    while i < len(order):
        # 길이 오름차순이므로 묶음의 최대 길이는 j 위치의 조각 길이다.
        # (묶음 크기 x 최대 길이) 가 패딩 포함 예산을 넘으면 거기서 끊는다.
        j = i
        while j < len(order) and (j == i or
                                  (j - i + 1) * len(segs[order[j]]) <= budget):
            j += 1
        idx = order[i:j]
        T = max(len(segs[k]) for k in idx)
        xb = torch.zeros(len(idx), T)
        mb = torch.zeros(len(idx), T, dtype=torch.long)
        for r, k in enumerate(idx):
            s = segs[k]
            xb[r, :len(s)] = torch.from_numpy(s)
            mb[r, :len(s)] = 1
        xb, mb = xb.to(device), mb.to(device)
        with torch.autocast("cuda", dtype=amp):
            lg = model(xb, attention_mask=mb)
        out[idx] = F.softmax(lg.float(), 1)[:, 1].cpu().numpy()
        i = j
    return out


@torch.no_grad()
def predict_window(model, segs, device, amp):
    """1.5초 윈도우로 쪼개 확률을 평균하는 경로(w2v). 학습 때와 같은 윈도우/hop을 쓴다."""
    W, H = int(W2V_WIN_SEC * DST_SR), int(W2V_HOP_SEC * DST_SR)
    wins, owner = [], []
    for si, s in enumerate(segs):
        n = len(s)
        if n <= W:
            wins.append(s); owner.append(si); continue
        off = 0
        while True:
            w = s[off:off + W]
            if len(w) >= MIN_SAMPLES:
                wins.append(w); owner.append(si)
            if off + W >= n:
                break
            off += H
        if owner.count(si) == 0:
            wins.append(s); owner.append(si)
    p = predict_waveform(model, [norm(w) for w in wins], device, amp)
    owner = np.asarray(owner)
    out = np.zeros(len(segs))
    for si in range(len(segs)):
        m = owner == si
        out[si] = p[m].mean() if m.any() else 0.5
    return out


@torch.no_grad()
def predict_fbank(model, segs_raw, device, amp, max_frames=1200):
    # max_frames=1200 은 학습 시 max_eval_frames 와 동일(12초 상한).
    """Kaldi fbank 80차 경로(eres_pre). 정규화는 global_fixed(발화별 CMVN 아님)."""
    feats = []
    for s in segs_raw:                      # 주의: 정규화 전 원시 파형을 넣는다
        x = s if len(s) >= MIN_SAMPLES else np.pad(s, (0, MIN_SAMPLES - len(s)))
        f = wav_to_fbank(x)
        feats.append(f[:max_frames])
    # 프레임 수가 같은 조각만 묶어 패딩을 0으로 만든다. ERes2NetV2는 시간축 2D CNN이라
    # 패딩 구간이 컨볼루션을 통해 유효 구간으로 번지고(pooling의 길이 마스크로는 막지
    # 못한다), 짧은 조각일수록 수용영역 대비 패딩 비중이 커서 확률이 크게 흔들린다.
    # 실측으로 50프레임 미만 조각의 중앙 절대차가 400프레임 이상 조각의 130배였다.
    groups = {}
    for i, f in enumerate(feats):
        groups.setdefault(int(f.shape[0]), []).append(i)
    out = np.zeros(len(feats))
    nb = 0
    for T in sorted(groups):                      # 정렬해 두어 실행마다 배치가 같다
        ids = groups[T]
        # 긴 조각이 한 그룹에 몰리면 배치가 커져 메모리가 넘친다. 프레임 예산으로 묶는
        # 개수를 제한한다(T에만 의존하므로 실행마다 같은 배치가 나온다).
        B = max(1, min(64, FBANK_FRAME_BUDGET // T))
        for i in range(0, len(ids), B):
            idx = ids[i:i + B]
            xb = torch.stack([feats[k] for k in idx]).to(device)
            ns = torch.full((len(idx),), T, dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=amp):
                lg = model(xb, ns)
            out[idx] = F.softmax(lg.float(), 1)[:, 1].cpu().numpy()
            # 프레임 수가 1,000종 넘게 흩어져 배치 모양이 매번 달라지므로 캐싱 할당자가
            # 블록을 재사용하지 못하고 예약량만 쌓인다(실측: 실사용 2.66 GiB / 예약 11.66 GiB).
            # cuDNN은 그 할당자 바깥에서 워크스페이스를 잡으므로, 앞선 멤버들이 남긴 예약과
            # 겹치면 드라이버 가용 메모리가 모자라 raw `CUDA error: out of memory`가 난다.
            # 주기적으로 캐시를 드라이버에 돌려준다(결과값은 바뀌지 않는다).
            nb += 1
            if nb % FBANK_EMPTY_CACHE_EVERY == 0:
                torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- 메인

def find_files(root, ext):
    """root 바로 아래에서 ext 파일을 찾고, 없으면 하위 폴더까지 뒤진다(확장자 대소문자 무시).

    채점 환경이 `1.원천데이터/` 같은 하위 폴더를 가진 상위 폴더를 넘겨도 동작해야 한다.
    한 개도 없으면 빈 결과를 쓰고 끝내지 않고 즉시 중단한다.
    """
    if not os.path.isdir(root):
        raise SystemExit(f"폴더가 없습니다: {root}")
    hits = [p for p in sorted(glob.glob(os.path.join(root, "*")))
            if os.path.isfile(p) and os.path.splitext(p)[1].lower() == ext]
    if not hits:
        hits = [p for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True))
                if os.path.isfile(p) and os.path.splitext(p)[1].lower() == ext]
    if not hits:
        raise SystemExit(f"{ext} 파일을 찾지 못했습니다: {root}")
    return hits


def read_segments(label_dir):
    """JSON에서 (file_id, startAt, endAt)만 뽑는다. text/speaker는 읽지 않는다."""
    rows = []
    for p in find_files(label_dir, ".json"):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        fid = os.path.splitext(os.path.basename(p))[0]
        for u in d.get("utterances", []):
            rows.append((fid, int(u["startAt"]), int(u["endAt"])))
    if not rows:
        raise SystemExit(f"JSON에서 발화 구간을 읽지 못했습니다: {label_dir}")
    return rows


def print_environment(device, amp):
    """추론에 사용하는 장치와 버전을 출력한다."""
    print(f"[ENV] device = GPU : {torch.cuda.get_device_name(device)}")
    print(f"[ENV] torch = {torch.__version__} | autocast = {str(amp).split('.')[-1]}")


def main():
    parser = argparse.ArgumentParser(description="Mission 2 추론 (신고자/119대원 분류)")
    parser.add_argument("--audio_dir", required=True, help="원본 wav 폴더")
    parser.add_argument("--label_dir", required=True, help="라벨링데이터(JSON) 폴더 (startAt/endAt만 사용)")
    parser.add_argument("--ckpt_path", required=True, help="앙상블 체크포인트 파일(mission2_ensemble.pt)")
    parser.add_argument("--output", required=True, help="결과 CSV 저장 경로")
    parser.add_argument("--device", default="cuda",
                        help="GPU 전용. 특정 GPU를 쓰려면 cuda:1 처럼 지정한다.")
    args = parser.parse_args()

    t_all = time.time()

    # 1) 장치 확인 (GPU 전용) + autocast dtype 결정
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit(f"GPU 전용입니다 (--device {args.device}). CUDA 장치를 지정하세요.")
    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA를 사용할 수 없습니다 (torch {torch.__version__}). GPU가 있는 환경에서 실행하세요.\n"
            "torch가 CPU 전용 빌드이면(Windows의 PyPI 기본 휠이 그렇습니다) 아래로 CUDA 빌드를 설치하세요:\n"
            "  pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 "
            "--extra-index-url https://download.pytorch.org/whl/cu124")
    # 검증은 bfloat16으로 했다. bf16은 Ampere(compute 8.0) 이상에서만 하드웨어로 지원되므로
    # 그 이전 GPU에서는 float16으로 내린다. 0.5 근처 조각의 라벨이 드물게 달라질 수 있다.
    if torch.cuda.is_bf16_supported():
        amp = torch.bfloat16
    else:
        amp = torch.float16
        print(f"주의: {torch.cuda.get_device_name(device)} 는 bfloat16 미지원 -> "
              f"float16으로 실행합니다.", flush=True)
    print_environment(device, amp)

    # 2) JSON 폴더에서 조각 경계(startAt/endAt)를 읽는다
    rows = read_segments(args.label_dir)
    files = sorted({r[0] for r in rows})
    print(f"조각 {len(rows):,}개 / 통화 {len(files):,}개", flush=True)

    # 3) 체크포인트 열기 (각 멤버는 아래 루프에서 하나씩 복원된다)
    #    mmap=True: 전체를 한 번에 RAM으로 올리지 않고 텐서를 접근할 때 읽는다. 멤버를
    #    만든 뒤 바로 해제하므로, 동시에 메모리에 있는 것은 멤버 1개분뿐이다.
    ck = torch.load(args.ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    print(f"멤버 {len(ck['members'])}개 / 결합 {ck['ensemble']['rule']} "
          f"/ 임계 {ck['ensemble']['threshold']}", flush=True)

    # 4) 통화 단위로 전처리하고 조각을 잘라낸다(파일을 한 번만 읽는다)
    t0 = time.time()
    segs_raw, meta_rows = [], []
    wav_map = {}
    for p in find_files(args.audio_dir, ".wav"):
        fid = os.path.splitext(os.path.basename(p))[0]
        if fid in wav_map:
            raise SystemExit(f"같은 이름의 wav가 여러 개 있습니다: {fid}")
        wav_map[fid] = p
    by_file = {}
    for fid, s, e in rows:
        by_file.setdefault(fid, []).append((s, e))
    for n, fid in enumerate(files, 1):
        if fid not in wav_map:
            raise FileNotFoundError(f"wav 없음: {fid}.wav in {args.audio_dir}")
        y = preprocess_call(wav_map[fid])
        for s, e in by_file[fid]:
            a = int(round(s / 1000.0 * DST_SR))
            b = min(int(round(e / 1000.0 * DST_SR)), a + int(MAX_EVAL_SEC * DST_SR))
            seg = y[a:max(b, a + 1)]
            segs_raw.append(np.ascontiguousarray(seg))
            meta_rows.append((fid, s, e))
        if n % 200 == 0 or n == len(files):
            print(f"  전처리 {n}/{len(files)} 통화 | {time.time()-t0:.0f}s", flush=True)
    t_pre = time.time() - t0
    segs_norm = [norm(s) for s in segs_raw]

    # 5) 멤버별 복원 + 조각별 확률 계산
    probs = np.zeros((len(ck["members"]), len(segs_raw)))
    for mi, m in enumerate(ck["members"]):
        t1 = time.time()
        m["_state_dict"] = ck["state_dicts"][m["name"]]
        model = build_member(m, device)
        del m["_state_dict"]                 # 가중치는 모델로 복사됐다
        ck["state_dicts"].pop(m["name"])
        pipe = m["pipeline"]
        if pipe == "waveform":
            probs[mi] = predict_waveform(model, segs_norm, device, amp)
        elif pipe == "window1.5":
            probs[mi] = predict_window(model, segs_raw, device, amp)
        elif pipe == "fbank80":
            probs[mi] = predict_fbank(model, segs_raw, device, amp)
        else:
            raise ValueError(f"알 수 없는 pipeline: {pipe}")
        del model
        torch.cuda.empty_cache()
        print(f"  [{mi+1}/{len(ck['members'])}] {m['name']:12} {pipe:10} "
              f"{time.time()-t1:6.0f}s", flush=True)

    # 6) 확률 산술평균 -> 임계 0.5로 판정 후 CSV 저장 (헤더 없음)
    p = probs.mean(axis=0)
    pred = (p >= ck["ensemble"]["threshold"]).astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for (fid, s, e), y_ in zip(meta_rows, pred):
            w.writerow([f"{fid}.wav", s, e, int(y_)])

    el = time.time() - t_all
    print(f"\n저장 완료: {args.output}  ({len(pred):,}행)")
    print(f"예측 분포: 신고자(1) {pred.mean():.4f} / 119대원(0) {1-pred.mean():.4f}")
    print(f"[TIME] 전체 {el:.1f}s (전처리 {t_pre:.1f}s) | 조각당 {el/len(pred)*1000:.1f}ms")


if __name__ == "__main__":
    main()
