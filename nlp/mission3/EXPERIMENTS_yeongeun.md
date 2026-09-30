# Mission 3 실험 기록

작성자: yeongeun

## 평가 규정

- 최종 Decision Threshold는 모든 클래스에서 0.5로 고정
- 클래스별 Threshold Tuning은 사용하지 않음
- 모델과 앙상블 설정은 Train 내부 dev에서 선택
- Validation 정답은 최종 평가에만 사용
- 주요 평가 지표는 Validation Macro F1

## 규정 준수 최종 실험

| 모델 | Validation Macro F1 | Validation Micro F1 | 비고 |
|---|---:|---:|---|
| TF-IDF + LinearSVC | 0.5888 | 0.5977 | 전통적 머신러닝 기준 모델 |
| KLUE-RoBERTa-small + Weighted BCE | 0.6327 | 0.6407 | 기본 문맥 모델 |
| KLUE-RoBERTa-small + R-Drop | 0.6379 | 0.6439 | 규정 준수 단독 모델 최고 |
| KLUE + SVC + Hard Selection + Greedy Ensemble | 0.6441 | 0.6524 | 최종 최고 모델 |

## 최종 앙상블

내부 dev에서 Greedy Ensemble Selection을 적용했습니다.

- KLUE-small: 0.1481
- R-Drop: 0.0370
- Hybrid Loss: 0.0000
- LinearSVC: 0.4815
- Hard Selection: 0.3333

Hard Selection에서는 증상별로 다음 모델을 선택했습니다.

| 증상 | 선택 모델 |
|---|---|
| 고열 | KLUE-small |
| 구토 | R-Drop |
| 두통 | R-Drop |
| 복통 | R-Drop |
| 어지러움 | LinearSVC |
| 열상 | R-Drop |
| 오심 | KLUE-small |
| 전신쇠약 | KLUE-small |
| 호흡곤란 | Hybrid Loss |

Hybrid Loss의 직접 가중치는 0이지만, Hard Selection의 호흡곤란 예측에 사용되므로 최종 추론에 포함됩니다.

## 추가 실험

| 실험 | 결과 및 판단 |
|---|---|
| TF-IDF + Logistic Regression | 초기 기준 모델로 사용했으나 Threshold Tuning이 포함된 과거 결과는 공식 비교에서 제외 |
| KLUE-RoBERTa-base | 규정 준수 Validation Macro F1 0.6332였으나 저장 공간 문제로 가중치가 완전하게 보존되지 않아 최종 모델에서 제외 |
| KLUE Weighted Sampling | 희소 클래스 비율은 증가했지만 전체 Macro F1이 하락하여 제외 |
| KLUE ASL | Validation 성능이 기본 Weighted BCE보다 낮아 제외 |
| KoELECTRA-base-v3 | KLUE-RoBERTa보다 성능이 낮아 제외 |
| BCE + Soft F1 Hybrid Loss | 단독 성능 향상은 없었지만 호흡곤란 클래스의 Hard Selection 후보로 사용 |
| Probability Calibration | Log Loss는 감소했지만 Macro F1이 하락하여 제외 |
| 이전 LinearSVC 앙상블 | Threshold Tuning으로 선택된 LinearSVC가 포함되어 공식 결과에서 제외 |
| 텍스트 정제 실험 | 불필요한 표현과 문장부호 제거 후 Macro F1이 하락하여 원문 사용 |
| 단어/문자 TF-IDF 비중 조절 | 유의미한 향상이 없어 기본 Word + Character 설정 유지 |

## 최종 결론

R-Drop은 기본 KLUE-small보다 Validation Macro F1을 0.0052 높였습니다.

최종적으로 규정 준수 LinearSVC, KLUE 계열 모델, 클래스별 Hard Selection 및 Greedy Ensemble을 결합하여 Validation Macro F1 0.6441을 기록했습니다.

단독 성능이 낮은 LinearSVC도 KLUE 모델과 다른 오류 패턴을 보여 앙상블 성능 향상에 기여했습니다.
