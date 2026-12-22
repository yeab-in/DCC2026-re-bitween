# Mission 4-2 학습 코드와 기록

이 폴더는 미션 4-2 제출 추론(`inference.py --mission 4-2`)에 쓰인 모델의 학습 코드와 학습 기록입니다.

## 파일

| 파일 | 내용 |
|---|---|
| `mission4_2_training_code_and_logs.ipynb` | 학습 코드, 학습 실행 기록(로그), 점수 그래프 |
| `README.md` | 이 안내 |

## 노트북 구성

노트북은 위에서 아래로 다음 순서입니다.

| 순서 | 내용 |
|---|---|
| 1 | 개요 |
| 2 | 증상 분류 모델 5개의 학습 기록(`records`, 학습 단계별 dev 점수)과 그래프 1 |
| 3 | 증상 분류 학습 소스 4개(`train_base_asl.py`, `train_symptom_weights.py`, `mission4_data.py`, `losses.py`)와 SHA-256 |
| 4 | RoBERTa-large: 학습 스크립트, 실행 명령, 전체 학습 로그, 학습·dev 곡선(그래프 2), 학습 실행 셀 |
| 5 | 중단 모델: 학습 셀, 시드 묶음 6개의 결과표와 그래프 3, 학습 당시 콘솔 출력, 재실행 로그 |
| 6 | 최종 결과 파일 안내 |

## 모델과 기록 위치

| 모델 | 사전학습 모델 | 노트북 위치 |
|---|---|---|
| `klue_roberta_w3` | klue/roberta-base | 순서 2, 3 |
| `klue_roberta_asl` | klue/roberta-base | 순서 2, 3 |
| `klue_roberta_asl_s43` | klue/roberta-base | 순서 2, 3 |
| `kcelectra_v2_asl` | beomi/KcELECTRA-base-v2022 | 순서 2, 3 |
| `koelectra_small_sw2` | monologg/koelectra-small-v3-discriminator | 순서 2, 3 |
| `lyb_large_early4` (추론에서의 이름 `klue_roberta_large_early4`) | klue/roberta-large | 순서 4 |
| `stopper_lag23_seed678.pt` (중단 모델) | 해당 없음(MLP 3개) | 순서 5 |

`klue_roberta_asl`은 추론에서 원문과 앞 발화를 뺀 입력, 그리고 dropout을 켠 세 번의 추론까지 합쳐 5개 확률을 평균해 씁니다.

## 노트북 사용 안내

- `%%writefile` 셀은 소스를 파일로 저장할 뿐 학습을 시작하지 않습니다.
- 학습 실행 셀의 `drive.mount`와 경로는 학습 당시 Colab 환경 기준입니다.
- 각 가중치를 만든 당시의 실행 파일 버전은 따로 기록되어 있지 않아서, 저장된 학습 인자를 지원하는 스크립트를 짝지어 두었습니다.
- RoBERTa-large 학습 스크립트(`train_text_early.py`)는 모델·전처리 모듈(`m4.text_model`, `m4.text_preprocess`)과 평가 모듈(`score`)을 가져옵니다. 이 모듈의 소스는 이 폴더에 포함하지 않았습니다.
- 중단 모델 "재실행 로그"는 같은 입력과 설정으로 다시 실행한 기록이며, 학습 당시 기록(순서 5의 콘솔 출력)과 점수가 조금 다릅니다.

## 데이터 사용

- 학습에는 AI-hub 제공 train·dev 데이터만 사용했고 외부 데이터는 쓰지 않았습니다.
- 사전학습 모델은 공개 오픈소스 모델(Hugging Face)입니다.
- 공식 Validation 데이터는 학습에 쓰지 않았습니다. 점수 확인과 중단 모델 시드 묶음 선택에 사용했습니다.
- 증상은 9개 클래스(고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란)만 다룹니다.

## 최종 점수

제출 추론 코드를 원본 발화부터 순서대로 돌려 공식 `score.py`로 채점한 Validation 3,640통화 점수는 0.508790636(Macro F1 0.6198 × 평균 조기판단력 0.8209)입니다. 이 값은 학습 로그가 아니라 추론 채점에서 나온 것이어서 학습 기록에는 나타나지 않으며, 결과 정리 PPT에 정리했습니다.
