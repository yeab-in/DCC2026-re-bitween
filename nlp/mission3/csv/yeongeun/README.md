# Yeongeun Validation Probability Files

- 모든 확률 배열 shape: `(3640, 9)`
- 행 순서: 제공된 `val.csv` 행 순서와 동일
- 라벨 순서:
  `고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란`
- 최종 예측 기준: 모든 클래스 Decision Threshold 0.5 고정

## 성능 참고

- R-Drop seed7: Validation Macro F1 0.6389
- R-Drop seed42: Validation Macro F1 0.6383
- Greedy seed42 ensemble: Validation Macro F1 0.6462
