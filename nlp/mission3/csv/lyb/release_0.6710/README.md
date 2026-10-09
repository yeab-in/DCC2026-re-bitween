# 앙상블 후보 v4 (정규화 greedy) - val.csv macro F1 0.6710

- 기준(v3 12개 모델, 클래스별 greedy): 0.6694
- 후보(v4, MIN_GAIN=0.002, MAX_COUNT=2): 0.6710 (val.csv에서 선택한 값이라 낙관적. 최종 채택 전 검증 필요)
- 임계값 0.5 고정, 확률은 원시값(0~1), 임계값 미적용

## 파일
- ensemble_v4reg_candidate_val_probs.npy : 레시피대로 섞은 확률 (3640, 9)
- ensemble_recipe_v4_regularized_candidate.json : 클래스별 {모델: 횟수}
- ensemble_recipe_v3.json : 기준 레시피
- probs/ : 레시피에 쓰인 모델별 확률 (3640, 9)

## 형식
- 행 순서: val.csv 순서
- 열 순서: 고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란
- 섞는 방법: 클래스별로 횟수를 가중치로 한 확률 평균
