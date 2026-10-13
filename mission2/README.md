# DCC 2026 대학부 예선 - Mission 2
119 신고 통화의 발화 조각을 신고자(`speaker=1`) / 119대원(`speaker=0`)으로 이진 분류 (조각 단위 Accuracy)

## 실행 방법

이 폴더에서 아래 두 줄을 실행하면 끝입니다. **Linux + NVIDIA GPU 환경이 필요합니다.**

```bash
pip install -r requirements.txt

python inference.py --audio_dir {wav_folder} --label_dir {json_folder} --ckpt_path mission2_ensemble.pt --output ./outputs/mission2.csv
```

- `{wav_folder}` : **원본 8kHz wav** 폴더. 대역통과·notch·16kHz 리샘플을 `inference.py`가 내부에서 수행하므로 별도 전처리가 필요 없습니다.
- `{json_folder}` : 라벨링데이터(JSON) 폴더. `startAt`, `endAt`만 읽습니다.
- 두 폴더 모두 **하위 폴더까지 재귀 탐색**하므로 `1.원천데이터/`·`2.라벨링데이터/`를 가진 상위 폴더를 그대로 넘겨도 됩니다.
- `./outputs/` 는 없으면 자동 생성됩니다.
- 위 명령 그대로 공식 Validation 3,640통화 / 111,947조각을 실행해 완주를 확인했습니다(아래 「검증 내역」).

## 결과 (공식 Validation 111,906조각 · 3,639통화, threshold 0.5 고정)

**Accuracy = 0.93756** (inference.py 실제 실행 기준) · 오답 6,987

앙상블: WavLM-large 3 + HuBERT-large 1 + wav2vec2-XLSR-Korean 1 + ERes2NetV2 1 = **6개 모델**, 확률 산술평균 후 `>= 0.5`

| 멤버 | 백본 | pooling | 입력 단위 | 파라미터 | 단독 Acc |
|---|---|---|---|---|---|
| `aspaam_swa` | WavLM-large | ASP + AAM | 조각 전체 | 346.8M | 0.93586 |
| `wavlmA_swa` | WavLM-large | mean | 조각 전체 | 316.1M | 0.93450 |
| `aspaam_r` | WavLM-large | ASP + AAM | 조각 전체 | 346.8M | 0.93237 |
| `hubert` | HuBERT-large | ASP | 조각 전체 | 316.9M | 0.93223 |
| `w2v` | wav2vec2-XLSR-Korean | mean | 1.5초 윈도우 | 316.1M | 0.92683 |
| `eres_pre` | ERes2NetV2 | ASTP | fbank 80차 | 20.5M | 0.92512 |
| **앙상블** | | 확률평균 | | **1,663.2M** | **0.93756** |

앙상블 효과: 최고 단일 `aspaam_swa` 대비 **+0.00171**(191조각), 95% CI [+0.00113, +0.00228], McNemar p = 5.3e-09

**평가에서 제외한 통화 1개** — `651e4aaacb7c8f4a6a1ff901_20220501`(41조각)은 3번째 조각부터 화자 배정이 통째로 밀린 주석 오류입니다. 6개 멤버 모두 41조각 중 4~6개만 맞히고, 라벨을 뒤집으면 0.0976 → 0.9024가 됩니다. 주최 측 확인 후 제외했습니다. 포함하면 111,947조각 기준 0.93726이며, 제외 효과는 멤버별 +0.00029 ~ +0.00031로 모델 간 순위를 바꾸지 않습니다.

## 실행 관련 참고

- **GPU 전용**입니다. `--device` 기본값이 `cuda`라 위 명령에 아무것도 붙이지 않으면 GPU 0을 씁니다. 다른 GPU를 쓰려면 `--device cuda:1`을 추가합니다. CUDA가 없으면 해결 명령을 출력하고 즉시 중단합니다(조용히 CPU로 느리게 돌지 않습니다).
- Windows는 PyPI 기본 torch 휠이 CPU 전용이라 `pip install -r requirements.txt` 만으로는 실행되지 않습니다(「설치 주의」 참조). Linux에서는 그대로 됩니다.
- 혼합정밀도는 `bfloat16`이며, Ampere 이전 GPU에서는 `float16`으로 자동 전환하고 그 사실을 출력합니다(확률이 0.5에 근접한 일부 조각의 라벨이 달라질 수 있음).
- GPU 메모리가 부족하면 `inference.py`의 `FBANK_FRAME_BUDGET`(기본 32000)과 `max_batch_sec`(기본 120초)을 낮추면 됩니다. 실측 피크가 3.92 GiB라 8GB 이상에서는 조정이 필요 없습니다.

## 출력 형식

헤더 없이 `[audio file name], [startAt], [endAt], [speaker]`. 입력 JSON의 모든 조각에 한 행씩 생성합니다.

```
651e464d69a4f266f0626837_20220101.wav,299,949,0
651e464d69a4f266f0626837_20220101.wav,2256,3074,1
```

## 체크포인트

`mission2_ensemble.pt` (6.2GB). 6개 모델 가중치 + HuggingFace config + 전처리 사양 포함 단일 파일, **인터넷 불필요**. 이 폴더에 그대로 들어 있습니다.

`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 과 빈 `HF_HOME`으로 실행해 다운로드 없이 완주하는 것을 확인했습니다(HF 캐시 디렉터리가 생성조차 되지 않음). `models/*.py`의 `from_pretrained`는 학습 경로 전용이며 추론에서 호출되지 않습니다 — `inference.py`의 `build_member`가 `__new__`로 골격만 만들고 내장 config로 복원합니다.

## 실행 시간 (Validation 111,947조각, RTX A5000 1장)

원본 wav 입력으로 `inference.py`를 **한 번 실행한 전 구간**(전처리 + 6멤버 추론 + CSV 저장) 실측입니다.

**전체 2,479초 = 41.3분, 조각당 평균 22.1ms.** 이 중 전처리가 113.6초입니다.

| 단계 | 경로 | 소요 | 피크 GPU |
|---|---|---|---|
| 전처리 (3,640통화) | — | 113.6s | — |
| `w2v` | window1.5 | 746s | 3.77 GiB |
| `eres_pre` | fbank80 | 286s | 2.66 GiB |
| `wavlmA_swa` | waveform | 344s | 3.77 GiB |
| `aspaam_r` | waveform | 348s | 3.92 GiB |
| `aspaam_swa` | waveform | 348s | 3.92 GiB |
| `hubert` | waveform | 263s | 3.81 GiB |
| **전체** | | **2,479s (41.3분)** | 최대 3.92 GiB |

체크포인트 로드와 CSV 저장도 전체 시간에 포함됩니다. 작은 입력에서는 체크포인트 로드(6.2GB)가 지배적이라 조각당 시간이 올라갑니다 — 통화 5개 158조각 기준 조각당 84ms였습니다.

`eres_pre`는 fbank 경로에서 200배치마다 CUDA 캐시를 반환합니다(`FBANK_EMPTY_CACHE_EVERY`). 프레임 수가 1,000종 넘게 흩어져 배치 모양이 매번 달라지는 탓에 캐싱 할당자 예약이 쌓이는데(실사용 2.66 GiB / 예약 11.66 GiB), cuDNN은 그 할당자 바깥에서 워크스페이스를 잡으므로 앞선 멤버들이 남긴 예약과 겹치면 raw `CUDA error: out of memory`가 납니다. 캐시를 주기적으로 돌려주면 예약이 5.07 GiB로 줄고(드라이버 가용 17.6 GiB) 속도도 457s → 286s로 빨라집니다. 결과값은 바뀌지 않습니다.

## 계산 효율성

**(1) 파라미터** — Total **1,663.2M** / Active **1,603.4M**. 차이 59.8M은 AAM-softmax 화자 분류 헤드로, 학습 보조 손실 전용이며 추론 forward에서 쓰지 않습니다. 모든 조각에 6멤버를 전부 실행하며 조건부 분기는 없습니다.

**(2) 컴퓨팅 환경** — 학습 RTX A5000 24GB × 2(멤버별 1장), 추론 측정 RTX A5000 24GB × 1. 피크 GPU 메모리 3.92 GiB(모델 사용분) / 8.55 GiB(프로세스 전체), 시스템 메모리 7.60 GiB.

**(3) Validation batch size** — 고정이 아니라 **길이 기반 동적 배치**입니다. 조각 길이가 0.05~20초로 퍼져 있어 고정 배치는 패딩이 대부분을 차지합니다.

| 경로 | 멤버 | 배치 수 | 중앙 / 평균 / 최소~최대 | 상한 규칙 |
|---|---|---|---|---|
| waveform | 4개 | 1,868 | 42 / 59.9 / 6~472 조각 | 묶음크기 × 최대길이 ≤ 120초 |
| window1.5 | `w2v` | 2,771 | 80 / 93.8 / 21~472 윈도우 | 동일 (입력은 윈도우 260,027개) |
| fbank80 | `eres_pre` | 2,471 | 64 / 45.3 / 1~64 조각 | 프레임 수가 같은 조각만 묶고 조각수 × 프레임 ≤ 32,000 |

`fbank80`에서 프레임 수를 맞추는 것은 패딩을 0으로 만들기 위함입니다. ERes2NetV2는 2D CNN이라 패딩이 컨볼루션을 타고 새고 짧은 조각일수록 영향이 큽니다(50프레임 미만 확률차 중앙값 1.4e-03, 800프레임 이상 4.4e-06).

**(4) 추론 시간** — 위 「실행 시간」 참조.

## 전처리

원본 8kHz wav에 아래 3단계를 고정 적용합니다(라벨 조건부 처리 없음). `inference.py`가 내부에서 수행합니다.

| | 단계 | 사양 |
|---|---|---|
| ① | 대역통과 | 300-3400Hz Butterworth 4차, zero-phase(`sosfiltfilt`) |
| ② | notch | 660.2Hz, Q=30, zero-phase(`filtfilt`) — 개인정보 구간 비프음, 원본 실측 notch 깊이 46.1dB |
| ③ | 리샘플링 | 8kHz → 16kHz (`resample_poly`), 입력이 이미 16kHz면 건너뜀 |

특징 정규화는 멤버별로 다릅니다. 파형 입력은 조각 단위 평균 0/분산 1, `w2v`는 윈도우 단위, `eres_pre`는 Kaldi fbank 80차에 **전역 고정(global_fixed)** 정규화를 씁니다. `eres_pre`에 발화별 CMVN을 쓰지 않는 이유는 판별 신호에 회선의 절대 에너지 수준이 포함돼 있어(실측 noise floor 차이 3.11dB) 발화별 평균 제거가 그 신호를 지우기 때문입니다.

## 멤버 선택 근거

규칙상 사용 가능한 체크포인트 17개로 조합 131,071개를 전수 탐색했습니다. val 전역 최적은 0.93777이었으나, 통화 단위로 반을 나눠 한쪽에서 조합을 고르고 반대쪽에서만 평가하는 방식을 10회 반복하자 평균 **-0.00014**(표준오차 0.00008)로 이득이 재현되지 않았습니다. 제출 조합보다 높은 조합이 621개로 상위가 촘촘해 argmax가 노이즈를 뽑는 지형이라, 조합을 val 최고치로 바꾸지 않았습니다.

`_swa` 멤버는 같은 학습 궤적의 best와 resume 체크포인트 가중치를 단순 평균한 것입니다. 추가 학습 없이 시도한 세 런 모두 best를 상회했고(+0.0009 ~ +0.0027), 그중 둘이 멤버로 들어갔습니다.

## 검증 내역

| 항목 | 방법 | 결과 |
|---|---|---|
| 전처리 동등성 | 합성 신호·실측 음성·16kHz 입력 3종을 학습 캐시 생성 체인과 비교 | 최대 절대차 0.000 |
| 조각 인덱싱 / 윈도우 생성 | 학습 Dataset의 `seg_start`/`n_samples`, `sliding_window_starts`와 대조 | 일치 |
| 멤버별 확률 | 학습 평가 산출 확률과 전체 조각 비교 | 전부 ±0.0003 이내 |
| 앙상블 | 동일 비교 | 0.93756 vs 0.93758 (p = 0.86) |
| 출력 형식 | 라벨 JSON의 전 조각에 1행씩 생성되는지 확인 | 통과 |
| 실행 결정성 | 같은 입력 2회, GPU 2장, 폴더 위치 변경, 상대·절대 경로 | 결과 바이트 동일 |
| 오프라인 실행 | `HF_HUB_OFFLINE=1`, 빈 `HF_HOME` | 정상 완주, 캐시 미생성 |
| 출력 폴더 생성 | `./outputs/` 없는 상태로 규격 명령 실행 | 자동 생성 후 정상 종료 |
| 하위 폴더 입력 | `1.원천데이터/`·`2.라벨링데이터/`를 가진 상위 폴더를 그대로 지정 | 재귀 탐색으로 동일 결과 |
| 빈·잘못된 폴더 | 파일이 없는 폴더 지정 | 빈 CSV를 쓰지 않고 즉시 중단 (exit 1) |
| 의존성 완전성 | 새 venv에 `requirements.txt`만 설치 후 전체 import | 통과 (추가 패키지 불필요) |
| 전체 실행 (깨끗한 환경) | 새 venv + 원본 8kHz wav 3,640통화 / 111,947조각, 1회 실행 | 완주, acc 0.93756 (제외 전 0.93726), 2,479s |

## 규칙 준수

- 라벨링데이터에서 **`startAt`, `endAt`만** 사용. `text`와 `speaker`는 사용하지 않았습니다(`read_segments`가 두 필드만 읽음).
- 발화 순서·홀짝 정보를 사용하지 않습니다.
- **각 조각을 독립적으로 분류**합니다. 조각 간 겹침 관계나 문맥을 예측에 쓰지 않습니다.
- Decision Threshold는 전 구간 **0.5 고정**. 조건별·클래스별 임계값 없음.
- Validation은 학습에 사용하지 않았습니다. 매 epoch 평가와 best 체크포인트 선정에만 사용했습니다.
- 사전학습 가중치는 공개 오픈소스(microsoft/wavlm-large, facebook/hubert-large-ll60k, kresnik/wav2vec2-large-xlsr-korean, 3D-Speaker ERes2NetV2)이며 채점 시점에 다운로드가 발생하지 않습니다. 상용 API 미사용.

## 폴더

```
inference.py                     추론 단일 진입점
mission2_ensemble.pt             6멤버 가중치 + HF config + 전처리 사양 (6.2GB)
requirements.txt                 필요 패키지
Mission2_training_log.ipynb      학습 코드 + 학습 로그 (출력 포함)
Mission2_training_log.html       위 노트북 렌더링 사본 (열람용)

models/                          모델 정의
  model_wavlm.py                 WavLM / HuBERT 분류기 (ASP, AAM 헤드)
  model_wav2vec2.py              wav2vec2 분류기
  fbank80.py                     Kaldi fbank 80차 추출 + 정규화
  fbank80_dataset.py             학습용 Dataset / 길이 버킷 샘플러
  fbank80_stats.json             global_fixed 정규화 상수
  eres2net/                      ERes2NetV2 백본과 마스킹 pooling

preprocessing/                   학습 캐시 생성 스크립트 (추론에는 불필요)
  audio_filter.py                300-3400Hz 대역통과
  notch_filter.py                660.2Hz 비프음 notch
  batch_preprocess.py            ①+② 일괄 적용
  resample_to_16k.py             ③ 16kHz 변환

logs/                            런별 epoch 지표 CSV 5개 (노트북이 읽어 표·그래프 생성)
probs/                           멤버별 official_val 확률 CSV 6개 (노트북의 앙상블 재현용)
```

### 노트북에 대하여

`Mission2_training_log.ipynb`(및 렌더링 사본 `.html`)은 **학습 과정 기록용이며 추론과는 무관합니다.** `inference.py` 실행에 필요하지 않고, 채점을 위해 열어볼 필요도 없습니다.

노트북은 두 부분으로 나뉩니다.

- **학습 로그·앙상블 절(뒤쪽)** — 동봉된 `logs/`와 `probs/`**만** 읽으므로 학습 데이터 없이 그대로 재실행됩니다. 멤버별 학습 곡선과 6멤버 확률평균 0.93758(제외 전 0.93727)을 재현합니다. 실행에는 `requirements.txt`에 없는 `pandas==2.3.3`과 `matplotlib==3.9.4`가 추가로 필요합니다.
- **학습 코드 절(앞쪽)** — 학습 당시 코드를 그대로 옮긴 기록이라 **제출물만으로는 재실행되지 않습니다.** 학습 데이터(manifest CSV, 전처리된 16kHz wav)와 ERes2NetV2 사전학습 가중치(`pretrained_eres2netv2.ckpt`)가 필요한데 용량 때문에 포함하지 않았습니다. 재현하려면 맨 위 경로 셀에서 `M2_DATA_ROOT`와 `M2_AUDIO_ROOT`를 지정해야 합니다.

`probs/`의 CSV 6개는 **학습 당시 평가 코드가 산출한 멤버별 확률**이며 위 앙상블 재현에만 쓰입니다. `inference.py`는 이 파일들을 읽지 않고 매번 모델을 실행해 확률을 새로 계산합니다. `logs/`도 마찬가지로 노트북 전용입니다.

## 설치 주의

**권장 실행 환경: Linux x86_64 + NVIDIA GPU (CUDA 12.x), Python 3.9 이상.**

`requirements.txt`는 `torch==2.6.0` / `torchaudio==2.6.0`으로 핀합니다. 개발 환경은 `+cu124` 빌드이지만 그 로컬 태그는 PyPI에 없어 그대로 핀하면 `pip install -r`가 실패합니다(PyTorch 전용 인덱스에만 있음). 그래서 플랫폼에 따라 받는 빌드가 달라집니다.

| 플랫폼 | PyPI 기본 휠 | CUDA | `pip install -r` 만으로 실행 |
|---|---|---|---|
| **Linux x86_64** | 731MB (`nvidia-*` 동반) | **CUDA 12.4 포함** | **가능** |
| Windows | 195MB | CPU 전용 | 불가 — 아래 명령 추가 필요 |

Windows에서 실행해야 한다면 CUDA 빌드를 명시로 덮어씁니다(새 환경에서 `--dry-run`으로 해결 확인).

```bash
pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
```

이 경우 `inference.py`가 CUDA 미사용을 감지하면 위 명령을 그대로 출력하고 중단하므로, 조용히 CPU로 느리게 돌거나 잘못된 결과를 내는 일은 없습니다.

개발·검증은 Python 3.9.13 / Windows 11 / RTX A5000 × 2 / CUDA 12.4에서 수행했고, 제출 코드는 위 Linux 조합을 기준으로 정리했습니다.

torch가 이미 설치된 환경(예: Colab)이라면 `torch`/`torchaudio` 두 줄을 빼고 나머지만 설치하는 편이 빠릅니다. 단 `transformers` 버전은 맞추는 것이 안전합니다 — 체크포인트에 내장한 HuggingFace config로 모델 골격을 복원하기 때문입니다.
