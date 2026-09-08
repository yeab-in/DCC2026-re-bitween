# Mission 3: Kc-ELECTRA Multilabel Classification

119 신고 전사문에서 9개 증상을 예측하는 멀티라벨 분류 모델입니다. 긴 전사문을 겹치는
토큰 청크로 나누고 `beomi/KcELECTRA-base-v2022`를 직접 파인튜닝합니다. 청크별 확률은
문서 단위 max pooling으로 결합합니다.

- 내부 dev Macro F1: **0.6308**
- 공식 Validation Macro F1: **0.6298**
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
사용합니다. 설정 확정 후 저장된 체크포인트는 `evaluate_transformer.py`로 평가합니다.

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
  --ckpt_path nlp/mission3/artifacts/kcelectra_full \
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
- 증상별 임계값: Training 내부 dev에서 선택
- random seed: 42
