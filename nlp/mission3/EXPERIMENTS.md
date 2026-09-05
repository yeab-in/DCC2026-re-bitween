# Mission 3 experiments

| 실험 | 임베딩 | Pooling | RF 설정 | 내부 dev Macro F1 | 공식 val Macro F1 | 비고 |
|---|---|---|---|---:|---:|---|
| baseline-01 | paraphrase-multilingual-MiniLM-L12-v2 | mean+max | 500 trees, leaf=2 | 0.4333 | 0.4344 | seed=42, 2026-09-02 전체 실행 |
| baseline-02 | paraphrase-multilingual-MiniLM-L12-v2 | mean+max | 증상별 Logistic Regression | 0.4636 | 0.4638 | 클래스별 C/임계값 선택 |
| baseline-03 | paraphrase-multilingual-MiniLM-L12-v2 | mean+max | MLP 768-256-9 | 0.4728 | **0.4741** | epoch 28, 전체 train 재학습 |
| experiment-04 | jhgan/ko-sroberta-multitask | mean+max | MLP 1536-256-9 | **0.5451** | **0.5570** | epoch 33, 전체 train 재학습 |

## baseline-01 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4907 | 0.3212 | 0.3275 | 0.5409 | 0.4070 | 0.6467 | 0.2547 | 0.4287 | 0.4919 |

## 모델 비교 결론

- 동일 임베딩에서 Logistic Regression은 RF보다 Macro F1이 0.0294 높았다.
- 멀티라벨 MLP는 RF보다 0.0397, Logistic Regression보다 0.0103 높았다.
- 한국어 특화 Ko-SRoBERTa로 임베딩을 교체하자 Macro F1이 0.0829 향상됐다.
- 현재 최종 후보는 `experiment-04` Ko-SRoBERTa + MLP이다.

## experiment-04 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5979 | 0.4740 | 0.3846 | 0.7224 | 0.5706 | 0.8053 | 0.3519 | 0.5244 | 0.5816 |

## baseline-03 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5277 | 0.3536 | 0.3794 | 0.5912 | 0.4440 | 0.7236 | 0.2829 | 0.4434 | 0.5212 |
