# DCC 2026 Mission 3 - 119 신고 전사문 증상 다중 라벨 분류 (Re:bitween)

119 구급 신고 전사문(transcript)으로부터 9개 증상을 다중 라벨로 분류합니다.
- 클래스: 고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란
- 평가: macro F1, 모든 클래스 결정 임계값 0.5 고정

## 모델 개요
- 한국어 BERT 계열(KcELECTRA 등), LWAN, 윈도우 모델, Qwen3 LoRA 총 17개 모델 앙상블
- 클래스별 모델 구성(recipe)에 따라 sigmoid 확률을 가중 평균한 뒤 임계값 0.5로 이진화
- 입력은 라벨 JSON의 `utterances[*].text` 만 사용 (라벨 필드는 사용하지 않음)
- 학습에는 organizer Validation 데이터를 사용하지 않음

## 파일 구성
| 파일 | 설명 |
|---|---|
| inference.py | 추론 실행 스크립트 |
| model_code.py | 앙상블 모델 정의 및 로딩/추론 코드 |
| requirements.txt | 필요 패키지 |

체크포인트(`ensemble_ckpt_v6.pt`, 약 19.4GB)는 용량 문제로 저장소에 포함하지 않습니다.

## 실행 방법
```bash
pip install -r requirements.txt
python inference.py --audio_dir {wav 폴더} --label_dir {json 폴더} \
    --ckpt_path {ensemble_ckpt_v6.pt} --output ./outputs/mission3.csv
```
- `--label_dir` 아래를 하위 폴더까지 재귀적으로 탐색합니다.
- 출력 CSV 컬럼: `label_file,symptom`

## 성능 (organizer Validation, 실제 inference.py 실행 기준)
| 버전 | macro F1 |
|---|---|
| v4 | 0.6705 |
| v5 (15 모델) | 0.6754 |
| v6 (17 모델, 최종) | 0.6763 |

## 환경
Python 3.13, torch 2.11 (CUDA), transformers 5.x, GPU NVIDIA L4 기준 약 20분(3,640건).

## 팀
Re:bitween
