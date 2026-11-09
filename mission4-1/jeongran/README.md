# DCC 2026 본선 Mission 4-1 — 텍스트 모델 (jeongran)

발화조각을 시간순으로 누적하며 매 step 9개 증상(고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란)을 예측한다.
이 폴더에는 다음 두 결과의 코드·학습 로그·결과를 올린다. 가중치(best.pt)는 저장소에 포함하지 않는다.

1. **앙상블 `ens_family_tapt`** — 사전학습 모델이 서로 다른 5개 모델의 확률 가중 평균 (현재 최고 점수)
2. 단일 모델 `klue_tapt_labelattn_ema_awp` — KLUE-RoBERTa-large + TAPT (PR #13)

## 결과 요약 (판정 임계값 0.5 고정)
| 구분 | dev 4-1 점수 (선택 기준) | test 4-1 점수 (최종 보고) | test 빈 예측 비율 |
|---|---|---|---|
| **앙상블 `ens_family_tapt`** | **0.5421** | **0.5332** | 0.016 |
| 단일 1위 `qwen25_14b_a1_ema` | 0.5376 | 0.5285 | 0.032 |
| 단일 `klue_tapt_labelattn_ema_awp` | 0.5357 | 0.5272 | 0.005 |

- dev = Training을 통화 단위로 나눈 자체 검증셋 4,402통화. test = 공식 Validation 3,638통화.
- 모델 선택·early stopping·앙상블 가중치는 dev로만 정했다. test는 정한 설정으로 한 번만 평가했다.
- 출처: `results/{모델}/test_metrics.json`, `results/ens_family_tapt/test_metrics.json`.

## 1. 앙상블 `ens_family_tapt`
### 구성 원칙
- 사전학습 모델 계열마다 dev 점수가 가장 높은 모델 하나만 후보로 둔다 (같은 사전학습 모델을 중복으로 넣지 않는다).
- 후보 7개: Qwen2.5-14B, KLUE-RoBERTa-large(TAPT), Llama-3-Bllossom-8B, bge-m3, multilingual-e5-large, KcELECTRA, DeBERTa-v3-base-korean.

### 선택 방법 (`tools/ensemble_greedy.py`)
- 각 모델의 step별 확률(dev: `val_probs_best.csv`, test: `test_probs_best.csv`)을 입력으로 쓴다.
- 빈 앙상블에서 시작해 dev 4-1 점수를 가장 많이 올리는 모델을 하나씩 더한다. 같은 모델의 중복 선택을 허용하며, 뽑힌 횟수가 가중치가 된다 (Ensemble Selection from Libraries of Models, ICML 2004).
- 25회까지 더한 뒤 dev 점수가 가장 높은 시점까지를 앙상블로 쓴다.
- 확률 평균과 로짓 평균을 모두 계산하고 dev 점수가 높은 쪽(확률 평균)을 고른다. 판정은 평균 확률 ≥ 0.5.
- 점수 계산은 `score.py`의 `moment_score`와 같으며, 스크립트 안에서 첫 모델로 일치를 확인한다 (`tools/ensemble_dev_test.py` `Scorer`).

### 선택된 구성
| 모델 | 사전학습 | 가중치 | dev | test |
|---|---|---|---|---|
| `qwen25_14b_a1_ema` | Qwen2.5-14B (base) | 0.500 | 0.5376 | 0.5285 |
| `klue_tapt_labelattn_ema_awp` | klue/roberta-large + TAPT | 0.214 | 0.5357 | 0.5272 |
| `e5_large_labelattn_ema_awp_pw` | intfloat/multilingual-e5-large | 0.143 | 0.5258 | 0.5217 |
| `fusion_bge_m3_a1_text_a1` | BAAI/bge-m3 | 0.071 | 0.5246 | 0.5162 |
| `deberta_base_labelattn_ema_awp_pw` | deberta-v3-base-korean | 0.071 | 0.5254 | 0.5162 |

- 선택되지 않은 후보: `llama3_bllossom_a1_ema`(dev 0.5298), `kcelectra_labelattn_ema_awp_pw`(dev 0.5281). 로그는 `results/`에 함께 둔다.
- dev 점수 변화: Qwen 단독 0.5376 → +KLUE-TAPT 0.5404 → 0.5414 → … → 14회째 0.5421 (`test_metrics.json`의 `dev_curve`).
- test 예측 CSV: `results/ens_family_tapt/mission4-1_test.csv` (`label_file,step,symptom`).

### 재현
```bash
python tools/ensemble_greedy.py --out_dir ckpt/ens_family_tapt --max_iter 25 \
  ckpt/klue_tapt_labelattn_ema_awp ckpt/qwen25_14b_a1_ema ckpt/llama3_bllossom_a1_ema ckpt/fusion_bge_m3_a1_text_a1 \
  ckpt/e5_large_labelattn_ema_awp_pw ckpt/kcelectra_labelattn_ema_awp_pw ckpt/deberta_base_labelattn_ema_awp_pw
```
각 모델 폴더에 학습 스크립트가 저장하는 `val_probs_best.csv`, `test_probs_best.csv`가 있어야 한다 (용량 문제로 저장소에는 넣지 않았다).

## 2. 구성 모델 학습 방식
공통: train.jsonl(24,797통화) 학습, dev.jsonl(4,402통화)로 best 시점·early stopping 선택, 학습 종료 후 best 가중치로 test 1회 평가.
손실 = BCE + soft Jaccard(가중치 1.0) + atleast1(1.0) (`notebooks/train_text.py` `compute_loss`). weight decay 0.01, warmup 6%, seed 42.
전체 인자는 각 `results/{모델}/train_log.txt` 첫 줄(args)에 있다.

### A. Decoder LLM + LoRA (`notebooks/train_causal.py`, `src/m4/causal_model.py`) — `qwen25_14b_a1_ema`
- Qwen2.5-14B base를 NF4 4bit로 읽고 고정, LoRA(r 16, alpha 32, dropout 0.05, attention·MLP 전체)와 분류 헤드만 학습한다 (QLoRA: Efficient Finetuning of Quantized LLMs).
- 입력: `[BOS] 화자: 발화1 \n 화자: 발화2 \n …`. 각 발화 끝(`\n`) 위치의 마지막 층 hidden state → 선형 헤드 → 9개 logit.
- 학습·평가는 통화 전체를 한 번에 forward하지만 causal attention이므로 step t 출력은 0~t번째 조각에만 의존한다.
  조각을 하나씩 넣는 방식(KV cache, 매 step 재계산)과 출력이 같은지 `tools/check_causal_streaming.py`로 확인했다 (최대 차이 1.5e-6, fp32, 축소 무작위 모델).
- 통화 안 step 손실은 1/N 평균 후 통화끼리 평균한다 (4-1 채점과 같은 가중).
- lr 1e-4, 배치 최대 8통화·4,096토큰, grad accum 4, EMA 0.999, gradient checkpointing, 최대 5 epoch, patience 2. best epoch 2.0.

### B. Encoder 전체 미세조정 (`notebooks/train_text.py`, `src/m4/text_model.py`)
- 입력: step t까지의 발화를 이어 붙인 prefix (최대 512토큰, 넘으면 최근 발화 유지). 통화당 prefix 4개 샘플링.
- 헤드: label-wise attention. EMA 0.999, AWP(lr 1.0, eps 0.001) (Adversarial Weight Perturbation Helps Robust Generalization).
- 배치 8, grad accum 4, 헤드 lr 1e-4, 최대 30 epoch, dev 평가 epoch당 4회, patience 6회.

| 모델 | 사전학습 | lr | pos_weight | best epoch |
|---|---|---|---|---|
| `klue_tapt_labelattn_ema_awp` | klue-roberta-large + TAPT | 1e-5 | 없음 | 1.5 |
| `e5_large_labelattn_ema_awp_pw` | multilingual-e5-large | 1e-5 | sqrt | 3.25 |
| `deberta_base_labelattn_ema_awp_pw` | deberta-v3-base-korean | 5e-5 | sqrt | 3.0 |

- TAPT: klue-roberta-large를 train.jsonl 발화 텍스트로 MLM 추가 학습 (Don't Stop Pretraining: Adapt Language Models to Domains and Tasks). 라벨·Validation 미사용 (`results/tapt/tapt_log.txt`).
- pos_weight sqrt: 클래스별 양성 손실 가중치 = sqrt(음성 수 / 양성 수). 판정 임계값(0.5)과는 무관하다.

### C. 2단계: 고정 임베딩 + 작은 헤드 (`notebooks/train_fusion.py`) — `fusion_bge_m3_a1_text_a1`
1. `bge_m3_a1`: bge-m3를 B와 같은 방식으로 미세조정 (max_len 1536, 배치 4 × accum 8, EMA·AWP·label-attention 없음, best epoch 2, `results/bge_m3_a1/`).
2. `tools/extract_text_emb.py`로 1단계 모델의 prefix 임베딩·logit을 추출해 고정한다.
3. 선형 헤드(1단계 헤드로 초기화) + 보정 MLP(hidden 256, dropout 0.2)만 학습 (lr 1e-3, 배치 32통화, best epoch 1).
- `--modalities text`로 학습했으므로 음성 특징은 모델 입력에 쓰지 않는다. 다만 데이터 로더(`train_audio_probe.load_split`)가 통화별 조각 offset·speaker를 음성 특징 폴더(`--feat_dir`, `tools/extract_whisper_feats.py` 산출물)에서 읽으므로 재현 시 이 파일이 필요하다.
- 임베딩·음성 특징 추출 명령줄 인자는 로그에 기록되지 않았다. 출력 파일의 메타데이터(`*_index.json`)에는 원본 체크포인트(`ckpt/bge_m3_a1/best.pt`), max_len 1536, unit prefix가 기록돼 있다.

### 학습 재현 예 (전체 인자는 각 train_log.txt 첫 줄)
```bash
pip install -r requirements.txt
python tools/build_text_data.py --src {텍스트 팀 data 폴더} --exclude ../../excluded_calls.csv --out prepared/text
# B: KLUE-TAPT
python notebooks/tapt_mlm.py --pretrained ckpt/pretrained/klue-roberta-large --out_dir ckpt/pretrained/klue-roberta-large-tapt --epochs 10 --batch_size 16 --grad_accum 8 --lr 1e-4 --device cuda:0
python notebooks/train_text.py --train prepared/text/train.jsonl --val prepared/text/dev.jsonl --test prepared/text/validation.jsonl \
  --pretrained ckpt/pretrained/klue-roberta-large-tapt --out_dir ckpt/klue_tapt_labelattn_ema_awp \
  --epochs 30 --patience 6 --batch_size 8 --grad_accum 4 --prefixes_per_call 4 --loss bce_jaccard --jaccard_weight 1.0 \
  --lr 1e-5 --weight_decay 0.01 --warmup_ratio 0.06 --dropout 0.1 --head label_attn --head_lr 1e-4 --max_len 512 \
  --atleast1 1.0 --select_metric score --evals_per_epoch 4 --ema 0.999 --awp_lr 1.0 --awp_eps 0.001 --awp_start 0.0 --seed 42 --device cuda:0
# A: Qwen2.5-14B + LoRA
python notebooks/train_causal.py --train prepared/text/train.jsonl --val prepared/text/dev.jsonl --test prepared/text/validation.jsonl \
  --load_4bit 1 --pretrained {Qwen2.5-14B 경로} --out_dir ckpt/qwen25_14b_a1_ema --loss bce_jaccard --jaccard_weight 1.0 --atleast1 1.0 \
  --epochs 5 --patience 2 --max_calls 8 --max_tokens 4096 --grad_accum 4 --lr 1e-4 --weight_decay 0.01 --warmup_ratio 0.06 \
  --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 --head_dropout 0.1 --grad_ckpt 1 --evals_per_epoch 1 --ema 0.999 --seed 42 --device cuda:0
```
- 올린 코드는 각 모델 학습 이후 옵션이 추가된 최신 버전이며, 추가 옵션의 기본값은 기존 동작과 같다. 비트 단위 재현은 확인하지 않았다.

## 데이터 규정
- 학습: Training(서울)만 사용. 통화 단위로 train 24,797 / dev 4,402로 나눴다 (`tools/build_text_data.py`).
- early stopping·모델 선택·앙상블 가중치는 dev로만 정한다. 공식 Validation은 최종 점수 보고에만 쓴다.
- 판정 임계값은 0.5 고정. 클래스별 임계값을 쓰지 않는다.
- 데이터 파일은 저장소에 올리지 않는다.

## 한계
- 추론용 `inference.py`(Predictor)는 아직 구현하지 않았다. 위 점수는 학습 스크립트의 평가 함수로 계산한 값이며, 조각을 하나씩 넣는 실제 추론으로 다시 계산하지 않았다. GPU 4bit·bf16 연산에서는 반올림 차이로 0.5 근처 step의 판정이 드물게 바뀔 수 있다.
- 가중치·확률 파일은 용량 때문에 포함하지 않았다.

## 폴더
```
score.py                    주최측 채점 코드 (원본)
src/m4/                     전처리·모델 (text_model, text_preprocess, causal_model)
notebooks/train_text.py     Encoder 미세조정
notebooks/train_causal.py   Decoder LLM + LoRA
notebooks/train_fusion.py   고정 임베딩 + 헤드 (train_audio_probe.py의 load_split 사용)
notebooks/tapt_mlm.py       TAPT
tools/ensemble_greedy.py    앙상블 선택 (ensemble_dev_test.py의 로더·채점 사용)
tools/check_causal_streaming.py  통화 전체 forward와 조각별 입력의 출력 일치 확인
tools/extract_text_emb.py, extract_whisper_feats.py  C 모델 입력 추출
tools/build_text_data.py, eval_text_test.py  데이터 구성, test 재평가
results/{모델}/             train_log, metrics(csv/jsonl), test_metrics, confusion, stdout
results/ens_family_tapt/    앙상블 선택 결과(test_metrics.json), 로그, test 예측 CSV
```
