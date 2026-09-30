# Mission 3 - 다중 라벨 증상 분류

## 작성자

yeongeun

## 모델 개요

119 신고 통화 전사 텍스트에서 다음 9개 증상을 예측합니다.

고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란

최종 모델은 다음 모델을 결합한 앙상블입니다.

- KLUE-RoBERTa-small + Weighted BCE
- KLUE-RoBERTa-small + R-Drop
- KLUE-RoBERTa-small + BCE/Soft F1 Hybrid Loss
- Word/Character TF-IDF + LinearSVC
- 클래스별 Hard Selection
- Greedy Ensemble Selection

앙상블 구성과 가중치는 Train 내부 dev에서만 선택했고, Validation 정답은 최종 평가에만 사용했습니다.

## Decision Threshold

대회 규정에 따라 모든 클래스에 Decision Threshold 0.5를 적용합니다.

- probability >= 0.5: 1
- probability < 0.5: 0
- 클래스별 Threshold Tuning: 사용하지 않음

## Validation 성능

- Macro F1: 0.6441
- Micro F1: 0.6524
- Decision Threshold: 0.5 고정

## 패키지 설치

pip install -r requirements.txt

## 추론 실행

python inference.py --audio_dir /path/to/audio --label_dir /path/to/label_json --ckpt_path /path/to/mission3_models --output /path/to/prediction.csv

Mission 3에서는 audio_dir의 음성 파일을 사용하지 않지만 공통 실행 형식을 위해 인자를 받을 수 있습니다.

## 모델 폴더 구조

mission3_models/
- klue_roberta_small_fixed05_yeongeun_best/
- klue_roberta_small_rdrop_yeongeun_best/
- klue_roberta_small_bce_softf1_v4_best/
- tfidf_linearsvc_fixed05_yeongeun/
- ensemble_fixed05_yeongeun/
  - ensemble_info.json
  - hard_selection_models.json

## 주요 파일

- inference.py: 최종 추론 코드
- requirements.txt: 실행 환경
- EXPERIMENTS.md: 모델별 실험 결과
- notebooks/: 학습 및 앙상블 실험 노트북

## 주의사항

- 추론 시 인터넷 다운로드를 사용하지 않습니다.
- tokenizer, config, model weight는 최종 제출 모델 폴더에 포함합니다.
- 원천 데이터와 모델 가중치는 GitHub에 업로드하지 않습니다.
- 모델 가중치는 대회 최종 제출물에 별도로 포함합니다.
