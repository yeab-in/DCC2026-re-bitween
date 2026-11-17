"""16kHz wav에서 Kaldi 80-dim fbank를 계산하는 Dataset (사전학습 ERes2NetV2 파인튜닝용).

사전학습 ERes2NetV2는 16kHz 80-dim fbank로 학습됐으므로 입력을 맞춘다. 전처리된 16kHz
사본(`Training_prepro_16k`)에서 wav를 직접 읽어 계산하므로 별도 특징 캐시가 필요없다.

정규화는 **global_fixed**를 쓴다(발화별 CMVN 금지). 공식 3D-Speaker 레시피는 발화별 mean
normalization이지만, 이 과제의 주 단서가 회선·배경 특성이어서 발화별 평균 제거는
채널 절대 수준을 지운다. 그래서 사전학습은 초기화로만 쓰고 정규화는
과제에 맞춘다. 상수는 `fbank80_stats.json`(train 4,000조각 표본).

Windows DataLoader(num_workers>0) 워커가 클래스를 재구성하려면 실제 .py 모듈이어야 하므로
노트북 셀이 아니라 여기에 둔다(프로젝트의 다른 dataset 모듈과 같은 이유).
"""

import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

# 특징 추출과 정규화 상수는 추론과 같은 것을 써야 하므로 fbank80.py 하나에만 둔다.
from fbank80 import FEAT_DIM, NORMALIZED_PAD, SR, wav_to_fbank

FRAMES_PER_SEC = 100  # frame_shift 10ms


def to_16k_path(audio_path, audio_root):
    top, name = audio_path.split("/", 1)
    return os.path.join(audio_root, f"{top}_16k", name)


class M2Fbank80Dataset(Dataset):
    """manifest 한 행(startAt~endAt) = 샘플 1개. 16k wav를 읽어 fbank로 변환한다."""

    MIN_SAMPLES = 400  # Kaldi frame_length 25ms = 400 sample. 이보다 짧으면 프레임이 0개다.

    def __init__(self, manifest_csv, audio_root, max_frames, random_crop,
                 min_duration_sec=0.05, file_ids=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["duration"] > min_duration_sec]
        if file_ids is not None:
            df = df[df["file_id"].isin(file_ids)]
        df = df.reset_index(drop=True)

        path_codes, path_uniques = pd.factorize(df["audio_path"])
        fid_codes, fid_uniques = pd.factorize(df["file_id"])
        self.files = [to_16k_path(p, audio_root) for p in path_uniques]
        self.file_ids = [str(f) for f in fid_uniques]
        self.path_idx = path_codes.astype(np.int32)
        self.fid_idx = fid_codes.astype(np.int32)

        self.start_ms = df["startAt"].to_numpy(np.int64)
        self.end_ms = df["endAt"].to_numpy(np.int64)
        self.seg_start = np.rint(self.start_ms / 1000.0 * SR).astype(np.int64)
        self.n_samples = np.rint(self.end_ms / 1000.0 * SR).astype(np.int64) - self.seg_start
        self.labels = df["speaker"].to_numpy(np.int64)

        self.max_frames = int(max_frames)
        self.max_samples = self.max_frames * SR // FRAMES_PER_SEC
        self.random_crop = bool(random_crop)
        # 샘플러가 쓰는 길이는 '프레임 수'다. Kaldi snip_edges=True -> floor((n-400)/160)+1
        eff = np.minimum(self.n_samples, self.max_samples)
        self.lengths = np.maximum((eff - 400) // 160 + 1, 1).astype(np.int64)

    def __len__(self):
        return len(self.labels)

    def utt_key(self, idx):
        return f"{self.file_ids[self.fid_idx[idx]]}__{self.start_ms[idx]}_{self.end_ms[idx]}"

    def __getitem__(self, idx):
        n = int(self.n_samples[idx])
        L = min(n, self.max_samples)
        offset = int(torch.randint(0, n - L + 1, (1,)).item()) if (self.random_crop and n > L) else 0
        x, _ = sf.read(self.files[self.path_idx[idx]],
                       start=int(self.seg_start[idx]) + offset, frames=L,
                       dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        if len(x) < self.MIN_SAMPLES:  # 너무 짧으면 0으로 채워 최소 1프레임을 만든다
            x = np.pad(x, (0, self.MIN_SAMPLES - len(x)))
        f = wav_to_fbank(x)
        return f, f.shape[0], int(self.labels[idx]), self.utt_key(idx)


def collate_fbank80(batch):
    """배치 내 최대 프레임까지 NORMALIZED_PAD로 패딩하고 실제 프레임 수를 함께 준다."""
    fs, ns, ys, ks = zip(*batch)
    T = max(ns)
    out = torch.full((len(fs), T, FEAT_DIM), NORMALIZED_PAD, dtype=torch.float32)
    for i, (f, n) in enumerate(zip(fs, ns)):
        out[i, :n] = f
    return out, torch.tensor(ns, dtype=torch.long), torch.tensor(ys, dtype=torch.long), list(ks)


class LengthBucketBatchSampler(Sampler):
    """길이가 비슷한 샘플끼리 묶어 '총 프레임 예산'으로 배치를 만든다.

    eres2net_dataset.py의 것과 같은 방침이다(패딩 낭비를 줄이고 GPU 메모리를 일정하게 유지).
    """

    def __init__(self, lengths, max_frames_per_batch, max_batch_size,
                 shuffle=True, seed=0, chunk_batches=64, min_batch_size=2):
        self.lengths = np.asarray(lengths)
        self.max_frames_per_batch = int(max_frames_per_batch)
        self.max_batch_size = int(max_batch_size)
        # 분류 헤드의 BatchNorm1d는 배치 1을 받으면 터진다. 프레임 예산제라 아주 긴 조각
        # 하나가 예산을 다 먹으면 배치 1이 생길 수 있어 하한을 둔다(학습 시 2 이상).
        self.min_batch_size = int(min_batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.chunk = int(chunk_batches) * self.max_batch_size
        self.epoch = 0
        self._build()

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        if self.shuffle:
            self._build()

    def _build(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        idx = np.arange(len(self.lengths))
        if self.shuffle:
            rng.shuffle(idx)
        else:
            idx = idx[np.argsort(self.lengths[idx], kind="stable")]
        batches, cur, cur_max = [], [], 0
        for s in range(0, len(idx), self.chunk):
            chunk = idx[s:s + self.chunk]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            for i in chunk:
                L = int(self.lengths[i])
                new_max = max(cur_max, L)
                if cur and ((len(cur) + 1) * new_max > self.max_frames_per_batch
                            or len(cur) >= self.max_batch_size):
                    batches.append(cur)
                    cur, new_max = [], L
                cur.append(int(i))
                cur_max = new_max
        if cur:
            batches.append(cur)
        # 하한 미달 배치는 버리지 않고 이전 배치에 붙인다(조각을 빠뜨리지 않기 위함).
        if self.min_batch_size > 1:
            fixed = []
            for b in batches:
                if len(b) < self.min_batch_size and fixed:
                    fixed[-1].extend(b)
                else:
                    fixed.append(b)
            batches = [b for b in fixed if len(b) >= self.min_batch_size] or batches
        if self.shuffle:
            rng.shuffle(batches)
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
