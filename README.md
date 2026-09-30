# DCC 2026 미션3 - 증상 분류 (하이브리드 앙상블)

## 성능
공식 검증셋(val.csv) 기준 macro F1 = 0.6632 (Greedy Ensemble Selection)

## 모델 다운로드
아래 9개 모델을 Google Drive에서 받아 `models/` 폴더에 각 폴더명 그대로 넣어주세요.

| 모델명 | 폴더명 | Drive 링크 |
|---|---|---|
| SupCon-ft v4 | v4 | (링크 채우기) |
| SupCon-ft v6 | v6 | (링크 채우기) |
| SupCon-ft v9 | v9 | (링크 채우기) |
| SupCon-ft v10 | v10 | (링크 채우기) |
| SupCon-ft v11 | v11 | (링크 채우기) |
| KLUE-RoBERTa v1 | klue_v1 | (링크 채우기) |
| SupCon-ft v13 | v13 | (링크 채우기) |
| KLUE-RoBERTa v2 | klue_v2 | (링크 채우기) |
| KcELECTRA v1 | kcelectra_v1 | (링크 채우기) |

## 실행 방법
```bash
pip install -r requirements.txt
python inference.py --models_root ./models --ensemble_config ensemble_config.json --input_csv test.csv --output_csv predictions.csv
```

## 방법론 요약
- 9개 개별 파인튜닝 모델(SupCon-ft 계열 5종 + KLUE-RoBERTa 2종 + KcELECTRA 1종)의 확률을 클래스별로 Greedy Ensemble Selection으로 조합
- Decision threshold = 0.5 고정
