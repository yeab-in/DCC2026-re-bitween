# Mission 3 experiments

| 실험 | 임베딩 | Pooling | RF 설정 | 내부 dev Macro F1 | 공식 val Macro F1 | 비고 |
|---|---|---|---|---:|---:|---|
| baseline-01 | paraphrase-multilingual-MiniLM-L12-v2 | mean+max | 500 trees, leaf=2 | 0.4333 | 0.4344 | seed=42, 2026-09-02 전체 실행 |

## baseline-01 공식 Validation 클래스별 F1

| 고열 | 구토 | 두통 | 복통 | 어지러움 | 열상 | 오심 | 전신쇠약 | 호흡곤란 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4907 | 0.3212 | 0.3275 | 0.5409 | 0.4070 | 0.6467 | 0.2547 | 0.4287 | 0.4919 |
