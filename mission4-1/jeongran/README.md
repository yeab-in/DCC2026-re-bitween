# DCC 2026 본선 Mission 4-1 — 텍스트 단일 모델 (jeongran)

발화조각을 시간순으로 누적하며 매 step 9개 증상(고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란)을 예측한다.
현재까지 단일 모델 중 dev·test 점수가 가장 높은 `klue_tapt_labelattn_ema_awp`의 코드·학습 로그·결과를 올린다. 가중치(best.pt, 1.35 GB)는 저장소에 포함하지 않는다.

## 결과 (판정 임계값 0.5 고정)
| 구분 | 데이터 | 4-1 점수 | Macro-F1 | 마지막 step 점수 | 빈 예측 비율 |
|---|---|---|---|---|---|
| dev (모델 선택) | Training 분할 dev 4,402통화 | 0.5357 | – | – | – |
| test (최종 보고) | 공식 Validation | **0.5272** | 0.5217 | 0.6337 | 0.0047 |

- 출처: `results/klue_tapt_labelattn_ema_awp/test_metrics.json`. 점수는 `score.py`의 `moment_score`와 같은 함수로 계산한다.
- best 시점: epoch 1.5 (dev 평가 epoch당 4회, patience 6회).
- 클래스별 test F1: 열상 0.764, 복통 0.622, 고열 0.617, 호흡곤란 0.585, 어지러움 0.528, 전신쇠약 0.518, 구토 0.464, 두통 0.420, 오심 0.178 (`results/.../confusion/test.csv`).

## 모델
- 사전학습: `klue/roberta-large`에 TAPT(학습 통화 텍스트로 MLM 추가 학습, Don't Stop Pretraining: Adapt Language Models to Domains and Tasks)를 적용했다. TAPT는 `train.jsonl` 발화 텍스트만 쓰고 라벨·Validation은 쓰지 않는다 (`results/tapt/tapt_log.txt`).
- 입력: step t까지의 발화를 `[BOS] 발화1 [SEP] … 발화t`로 이어 붙인다. 512 토큰을 넘으면 최근 발화를 남긴다 (`src/m4/text_preprocess.py` `build_prefix`).
- 헤드: 클래스별 label-wise attention (`src/m4/text_model.py` `PrefixClassifier`, `head=label_attn`).
- 손실: BCE + soft Jaccard (`bce_jaccard`) + atleast1 항.
- 학습 안정화: EMA(decay 0.999), AWP(lr 1.0, eps 0.001).

## 데이터 규정
- 학습: Training(서울)만 사용한다. 통화 단위로 train 24,797 / dev 4,402로 나눴다 (`tools/build_text_data.py`).
- early stopping·모델 선택은 dev로 한다. 공식 Validation은 최종 점수 보고에만 쓴다.
- 데이터 파일은 저장소에 올리지 않는다.

## 재현
```bash
pip install -r requirements.txt
# 1) 데이터 구성 → prepared/text/{train,dev,validation}.jsonl
#    --src: 텍스트 팀 JSONL 폴더, --exclude: 저장소 루트의 excluded_calls.csv
python tools/build_text_data.py --src {텍스트 팀 data 폴더} --exclude ../../excluded_calls.csv --out prepared/text
# 2) TAPT
python notebooks/tapt_mlm.py --pretrained ckpt/pretrained/klue-roberta-large --out_dir ckpt/pretrained/klue-roberta-large-tapt --epochs 10 --batch_size 16 --grad_accum 8 --lr 1e-4 --device cuda:0
# 3) 미세조정 (+ 종료 시 test 평가)
python notebooks/train_text.py --train prepared/text/train.jsonl --val prepared/text/dev.jsonl --test prepared/text/validation.jsonl \
  --pretrained ckpt/pretrained/klue-roberta-large-tapt --out_dir ckpt/klue_tapt_labelattn_ema_awp \
  --epochs 30 --patience 6 --batch_size 8 --grad_accum 4 --prefixes_per_call 4 --loss bce_jaccard --jaccard_weight 1.0 \
  --lr 1e-5 --weight_decay 0.01 --warmup_ratio 0.06 --dropout 0.1 --head label_attn --head_lr 1e-4 --max_len 512 \
  --atleast1 1.0 --select_metric score --evals_per_epoch 4 --ema 0.999 --awp_lr 1.0 --awp_eps 0.001 --awp_start 0.0 --seed 42 --device cuda:0
```
- 전체 인자는 `results/klue_tapt_labelattn_ema_awp/train_log.txt` 첫 줄(args)에 있다.
- 이 실행은 2026-11-06 시점의 `train_text.py`로 학습했다. 올린 코드는 그 뒤 옵션(snapshot, SWA, LLRD, multi-sample dropout, 지식 증류 등)을 추가한 버전이고, 추가 옵션의 기본값은 기존 동작과 같다. 비트 단위 재현은 확인하지 않았다.
- `score.py`는 주최측 원본(수정 없음)이며 학습 중 검증 점수 계산에 import한다.
- 추론용 `inference.py`(Predictor)는 아직 이 모델로 구현하지 않았다.

## 폴더
```
score.py                 주최측 채점 코드 (원본)
src/m4/                  전처리·모델 (학습·추론 공용)
notebooks/train_text.py  미세조정
notebooks/tapt_mlm.py    TAPT
tools/                   데이터 구성, test 재평가
results/klue_tapt_labelattn_ema_awp/  train_log, metrics(csv/jsonl), test_metrics, confusion, test 예측 CSV(mission4-1_test.csv), stdout
results/tapt/            TAPT 로그
```
