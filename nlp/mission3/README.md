# Mission 3: Kc-ELECTRA Multilabel Classification

119 신고 전사문에서 9개 증상을 예측하는 멀티라벨 분류 모델입니다. 긴 전사문을 겹치는
토큰 청크로 나누고 `beomi/KcELECTRA-base-v2022`를 직접 파인튜닝합니다. 청크별 확률은
문서 단위 max pooling으로 결합합니다.

- 단일 Kc-ELECTRA 공식 Validation Macro F1: **0.6298**
- rank ensemble 내부 dev Macro F1: **0.6487**
- rank ensemble 공식 Validation Macro F1: **0.6413**
- 야간 7-model rank ensemble 내부 dev Macro F1: **0.6557**
- 최적 epoch: 2

## 학습

Colab GPU 런타임에서 저장소 루트를 현재 경로로 두고 실행합니다.

```bash
pip install -r nlp/mission3/requirements.txt
python nlp/mission3/train_transformer.py \
  --train_csv data/train.csv \
  --model_name beomi/KcELECTRA-base-v2022 \
  --output_dir nlp/mission3/artifacts/kcelectra_full \
  --max_length 256 \
  --stride 64 \
  --batch_size 8 \
  --epochs 3 \
  --device cuda
```

모델 선택과 증상별 임계값 결정에는 Training 내부 8:2 multilabel-stratified 분할만
사용합니다. 최적 epoch를 고른 뒤에는 전체 Training 데이터로 모델을 다시 학습해 저장합니다.
또한 긴 전사문이 청크 수만큼 과대 반영되지 않도록 각 청크 손실을 문서의 청크 수 역수로
가중합니다. 이전 동작이 필요하면 `--no-refit_full --no-balance_documents`를 사용합니다.
저장된 체크포인트는 `evaluate_transformer.py`로 평가합니다.

### 약한 증상 야간 튜닝

현재 F1이 낮은 `오심`, `두통`, `전신쇠약`의 loss 비중과 불균형 보정 강도를 여러 seed로
탐색합니다. 완료된 실행은 자동으로 건너뛰며 결과는 `leaderboard.csv`에 누적됩니다.

```bash
python nlp/mission3/tune_weak_symptoms.py \
  --train_csv data/train.csv \
  --output_dir nlp/mission3/artifacts/weak_symptom_sweep \
  --batch_size 8 \
  --epochs 4 \
  --device cuda
```

Colab 메모리가 부족하면 `--batch_size 4`로 낮춥니다. 탐색 단계에서는 공정한 비교를 위해
전체 데이터 재학습을 생략하며, 최종 후보를 고른 뒤 해당 설정으로 `train_transformer.py`의
`--refit_full` 학습을 한 번 더 수행합니다.

이 탐색은 서울 Training 데이터의 `text`와 9개 `symptom` 정답만 사용합니다. 공식
Validation은 학습·임계값·후보 선택에 사용하지 않으며, 증상별 가중치는 모든 샘플에 동일하게
적용하므로 샘플별 정답 기반 전처리를 하지 않습니다. 공개 사전학습 모델 사용은 문제지 5쪽의
오픈소스 라이브러리 허용 조항에 따릅니다.

### 약한 증상 전용 모델

가중치 탐색으로 개선되지 않으면 `오심`, `두통`, `전신쇠약` 전용 binary 모델을 학습합니다.

```bash
python nlp/mission3/train_specialists.py \
  --train_csv data/train.csv \
  --output_dir nlp/mission3/artifacts/specialists \
  --device cuda
```

전용 모델을 기존 앙상블 후보에 추가합니다. 각 모델은 지정 증상에만 사용되며, 내부 dev
5-fold 점수가 낮으면 자동으로 선택되지 않습니다.

```bash
python nlp/mission3/build_ensemble.py \
  --train_csv data/train.csv \
  --artifacts_dir nlp/mission3/artifacts \
  --output_dir nlp/mission3/artifacts/ensemble_specialist \
  --specialist 오심=specialists/오심 \
  --specialist 두통=specialists/두통 \
  --specialist 전신쇠약=specialists/전신쇠약
```

## 앙상블 생성

### 7~8시간 야간 학습

6개의 Transformer 후보를 Training 내부 dev로만 선택하고, 앙상블을 완전히 고정한 뒤
공식 Validation을 한 번만 평가합니다. 중단 후 같은 명령을 다시 실행하면 완료 모델은
자동으로 건너뜁니다.

```bash
python nlp/mission3/run_overnight.py \
  --train_csv data/train.csv \
  --val_csv data/val.csv \
  --output_dir artifacts/overnight_v1 \
  --epochs 4 --batch_size 8 --device cuda
```

입력은 전사 `text`만 사용하며, 공식 Validation은 모델·가중치·임계값 선택에 사용하지
않습니다. 공개 사전학습 모델 외 외부 데이터도 사용하지 않습니다.

기본 BCE, ASL, freeze-9 체크포인트의 내부 dev 확률을 준비한 뒤 NB-SVM과 함께
5-fold로 가중치와 임계값을 선택합니다. 공식 Validation 라벨은 선택에 사용하지 않습니다.

```bash
python nlp/mission3/build_ensemble.py \
  --train_csv data/train.csv \
  --artifacts_dir nlp/mission3/artifacts \
  --output_dir nlp/mission3/artifacts/ensemble_v1
```

```bash
python nlp/mission3/evaluate_transformer.py \
  --csv data/val.csv \
  --checkpoint_dir nlp/mission3/artifacts/kcelectra_full \
  --output nlp/mission3/artifacts/kcelectra_full/val_predictions.csv \
  --device cuda
```

## 공식 추론

```bash
python nlp/mission3/inference.py \
  --audio_dir /path/to/wav \
  --label_dir /path/to/json \
  --ckpt_path nlp/mission3/artifacts/ensemble_v1 \
  --output outputs/mission3.csv \
  --device cuda
```

Mission 3 규정에 따라 음성은 사용하지 않고 JSON의 전사 `text`만 입력으로 사용합니다.
출력 컬럼은 공식 형식인 `label file name`, `symptom`입니다. 데이터, 체크포인트 및 예측
결과는 Git에 올리지 않습니다.

## 주요 설정

- 모델: `beomi/KcELECTRA-base-v2022`
- 토큰 길이: 256, stride: 64
- 문서 결합: chunk probability max pooling
- 손실 함수: class-weighted BCEWithLogitsLoss
- 청크 손실: 문서별 합이 동일하도록 역청크 수 가중
- 최종 학습: 선택된 epoch만큼 전체 Training 데이터 재학습
- 증상별 임계값: Training 내부 dev에서 선택
- random seed: 42
