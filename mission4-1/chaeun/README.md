# 미션 4-1 고정 비중 성능 재현

이 공유본의 목적은 **정란님이 저장한 최종 모델의 예측 확률에 채은의 고정 비중을 적용해 점수를 확인**하는 것입니다.
실제 모델 추론, 학습, 비중 탐색은 실행하지 않습니다. GPU가 필요하지 않습니다.

## 포함한 파일

- `verify_score.py`: 확률 정렬·고정 비중 결합·대회 제공 채점 함수 실행
- `class_weights.json`: 증상별 비중, 사용한 최종 모델 폴더, 선택 과정 기록
- `requirements.txt`: 필요한 패키지
- `colab_verify.ipynb`: 드라이브를 연결해 실행하는 미실행 예제 노트북

## 별도로 준비할 파일

| 파일 | 어디서 가져오나요? | 사용하는 내용 |
| --- | --- | --- |
| `4-1ensemble.zip` | 정란님이 공유한 드라이브 파일 | `jeongran2/probs/`의 최종 모델별 `test_probs_best.csv` |
| `mission4_text_data.zip` | 팀 공통 전처리 데이터 | `data/mission4/validation.jsonl`의 정답과 발화 수 |
| `참가자 공개용.zip` | 대회 운영사무국 제공 자료 | 원본 `score.py` |

세 ZIP은 압축을 풀지 않아도 됩니다. 모델 가중치나 큐웬 기본 모델을 다운로드할 필요도 없습니다.
기존 개인 드라이브 구성에서는 세 파일이 모두 `내 드라이브/DCC/mission4/input/`에 있습니다.
데이터와 채점 파일은 각 팀원이 별도로 준비하고 경로를 지정합니다.

정란님·서린님의 기존 코드 전체를 이 공유본에 중복 포함하지 않습니다.
실제 추론 코드가 필요한 경우 저장소 PR #19의 `mission4-1/seolin_53997/raw_cli/`,
원본 모델 구조는 `mission4-1/jeongran2/src/m4/`를 참고하십시오.
원본 학습 코드·기록은 `mission4-1/jeongran2/notebooks/`와 `mission4-1/jeongran2/results/`에 있습니다.
이 참고 경로들은 현재 점수 재현 스크립트 실행에는 필요하지 않습니다.

## 실행

이 폴더에서 다음과 같이 실행합니다.

```bash
pip install -r requirements.txt
python verify_score.py --bundle "/경로/4-1ensemble.zip" --data-zip "/경로/mission4_text_data.zip" --official-zip "/경로/참가자 공개용.zip" --output-dir outputs/score_verification
```

코랩에서는 `colab_verify.ipynb`를 열고, 코드 폴더와 입력 ZIP의 위치를 맞춰 실행합니다.

## 평가와 해석

- 대상: 공식 Validation 중 3,638통화 / 111,875발화
- 기대 점수: 약 **0.543062**
- 공식 네 자리 출력: **0.5431**
- 증상 판정 임계값: 전부 **0.5**
- 최종 모델: 큐웬2.5, 큐웬3, 케이씨일렉트라, 로버타, 음성 모델
- 제외 통화: `651e4f2166d8da7dcba97202_20220806.json`, `651e4aaacb7c8f4a6a1ff901_20220501.json`

공통 JSONL의 정답·발화 수로 대회 `GoldSample`을 구성하고, 제공된 `score_single` 함수를 수정 없이 사용합니다.
정답은 채점에만 사용하며, 확률 결합에는 입력하지 않습니다.
결과는 예측 CSV와 `evaluation.json`으로 저장합니다. 공식 채점 코드의 해시도 남깁니다.


## 공유 범위

이 파일들은 팀원의 **성능 재현 확인용**입니다. 새 통화를 예측하는 제출용 `inference.py`를 대신하지 않습니다.
앞서 만든 실제 추론 패키지는 별도로 보관합니다.
