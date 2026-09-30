# Mission 3 experiments

| 실험 | 입력 모델 | Pooling | 분류 방식 | 내부 dev Macro F1 | 공식 val Macro F1 | 비고 |
|---|---|---|---|---:|---:|---|
| baseline-01 | paraphrase-multilingual-MiniLM-L12-v2 | mean+max | 500 trees, leaf=2 | 0.4333 | 0.4344 | seed=42, 2026-09-02 전체 실행 |
| baseline-02 | paraphrase-multilingual-MiniLM-L12-v2 | mean+max | 증상별 Logistic Regression | 0.4636 | 0.4638 | 클래스별 C/임계값 선택 |
| baseline-03 | paraphrase-multilingual-MiniLM-L12-v2 | mean+max | MLP 768-256-9 | 0.4728 | **0.4741** | epoch 28, 전체 train 재학습 |
| experiment-04 | jhgan/ko-sroberta-multitask | mean+max | MLP 1536-256-9 | **0.5451** | **0.5570** | epoch 33, 전체 train 재학습 |
| experiment-06 | beomi/KcELECTRA-base-v2022 | token chunk max | Transformer multilabel fine-tuning | **0.6308** | **0.6298** | max_length=256, stride=64, best epoch=2 |
| experiment-07 | Kc-ELECTRA 3종 + char NB-SVM | calibrated rank | 5-fold class-wise pair blend | **0.6487** | **0.6413** | Validation 라벨 미사용 |
| experiment-08 | Transformer 6종 + char NB-SVM | calibrated rank | 5-fold class-wise pair blend | **0.6557** | - | 야간 탐색 완료, Validation 라벨 미사용 |

## experiment-07 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.6701 | 0.5868 | 0.5273 | 0.8164 | 0.6519 | 0.8730 | 0.4050 | 0.5783 | 0.6632 |

## baseline-01 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4907 | 0.3212 | 0.3275 | 0.5409 | 0.4070 | 0.6467 | 0.2547 | 0.4287 | 0.4919 |

## 모델 비교 결론

- 동일 임베딩에서 Logistic Regression은 RF보다 Macro F1이 0.0294 높았다.
- 멀티라벨 MLP는 RF보다 0.0397, Logistic Regression보다 0.0103 높았다.
- 한국어 특화 Ko-SRoBERTa로 임베딩을 교체하자 Macro F1이 0.0829 향상됐다.
- 전체 Training 내부 분할로 Kc-ELECTRA를 직접 파인튜닝한 `experiment-06`이 기존 최고보다
  공식 val Macro F1을 0.0728 향상시켜 새로운 최종 후보가 됐다.
## experiment-06 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.6492 | 0.5913 | 0.5031 | 0.8137 | 0.6453 | 0.8593 | 0.4058 | 0.5478 | 0.6525 |

## experiment-04 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5979 | 0.4740 | 0.3846 | 0.7224 | 0.5706 | 0.8053 | 0.3519 | 0.5244 | 0.5816 |

## baseline-03 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5277 | 0.3536 | 0.3794 | 0.5912 | 0.4440 | 0.7236 | 0.2829 | 0.4434 | 0.5212 |
