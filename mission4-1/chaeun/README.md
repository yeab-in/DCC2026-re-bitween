# 미션 4-1 증상별 앙상블

## 방법
정란님이 제공한 원본 다섯 모델의 저장된 예측 확률을 사용했습니다.
증상마다 모델 비중을 다르게 적용했습니다.
최종 판정 임계값은 모든 증상에서 0.5입니다.
추가 학습한 모델은 최종 조합에 사용하지 않았습니다.

## 검증 결과
- Validation A: 0.542413
- 대회 제공 score.py 출력: 0.5424
- 평가 대상: 3,638통화 / 111,875개 발화
- 기존 공통 비중 점수: 0.539250

검증 데이터에서 점수를 확인하며 비중을 선택한 결과입니다.
팀원의 3,640통화 평가와는 대상 수가 다릅니다.
실제 모델을 처음부터 실행하는 전체 추론 재현은 아직 미확인입니다.

## 포함 파일
- make_predictions.py: 최종 비중을 적용해 예측 CSV 생성
- search_class_weights.py: 증상별 비중 탐색
- class_weights.json: 코랩에서 저장한 최종 비중
- official_score.txt: 공식 채점 실행 기록
- requirements.txt: 실행에 필요한 패키지

파이썬 파일은 코랩 실험을 공유용으로 정리한 코드입니다.
정리한 독립 실행 파일의 전체 데이터 재실행은 아직 미확인입니다.
모델 가중치, 원본 데이터, 예측 확률 파일은 포함하지 않습니다.

## 준비
정란님 공유 파일 4-1ensemble.zip을 별도로 준비합니다.
압축 내부 jeongran2/probs 아래의 test_probs_best.csv를 사용합니다.

```bash
pip install -r requirements.txt
```

## 최종 예측 생성
```bash
python make_predictions.py --bundle "/경로/4-1ensemble.zip" --weights class_weights.json --output "/결과/mission4-1.csv"
```

## 비중 탐색 재실행
기존 최종 비중을 사용할 때는 탐색을 다시 실행할 필요가 없습니다.
검증 JSONL에는 label_file, labels, utterances가 필요합니다.

```bash
python search_class_weights.py --bundle "/경로/4-1ensemble.zip" --labels "/경로/validation.jsonl" --output-dir "/결과/새탐색"
```

## 공식 채점
score.py와 원본 라벨 JSON 폴더를 별도로 준비합니다.
기존 결과와 비교할 때는 동일한 3,638통화를 사용합니다.

```bash
python "/경로/score.py" --mission 4-1 --pred "/결과/mission4-1.csv" --label_dir "/경로/검증라벨"
```

## 제출용 코드
이 코드는 저장된 확률을 이용하는 실험 재현용입니다.
최종 제출에는 실제 모델 추론의 출력에 증상별 비중을 연결해야 합니다.
