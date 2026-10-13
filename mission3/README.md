# DCC 2026 대학부 예선 - Mission 3 (Re:bitween)
통화 스크립트 119 신고 텍스트의 다중 라벨 증상 분류 (9 클래스, macro F1)

## 결과 (공식 Validation 3,640건, threshold 0.5 고정)
- macro F1 = 0.6727  (inference.py 실제 실행 기준)
- 앙상블: KcELECTRA 3 + KLUE-RoBERTa 2 + Qwen 4 = 9개 모델, 클래스별 정수 가중 평균 후 >= 0.5
- 클래스별 결과: results/per_class_f1.csv

## 실행 (한 줄)
    pip install -r requirements.txt
    python inference.py --audio_dir <오디오 폴더> --label_dir <라벨 JSON 폴더> --ckpt_path ./ensemble_ckpt_t05.pt --output ./outputs/mission3.csv

- GPU 메모리가 부족하면 --batch_size 를 줄이세요 (기본 16, 예: --batch_size 4).

## 출력 형식
CSV 두 열: label_file, symptom. symptom 은 파이썬 리스트 문자열이며, 증상이 없으면 []
    651e464d69a4f266f0626837_20220101.json,"['복통', '전신쇠약']"

## 체크포인트
- ensemble_ckpt_t05.pt (약 13.0GB). 9개 모델 가중치 + 레시피 + 토크나이저/설정 포함 단일 파일, 인터넷 불필요
- 이 폴더(mission3/)에 그대로 포함되어 있습니다. 별도 다운로드는 필요 없습니다.

## 실행 시간 (Validation 3,640건, Colab T4 1장)
- 추론 34.8분 (모델 복원 시간 포함), 전체 37.8분 (프로세스 시작·체크포인트 열기 포함)
- 자세한 내용: docs/efficiency.md

## 규칙 준수
- Decision Threshold: 모든 클래스 0.5 고정 (클래스별 임계값 없음)
- 앙상블 가중치(클래스별 모델 조합)는 공식 Validation으로 선택했습니다 (규정상 허용).
- Validation은 학습에 사용하지 않음. 대회 Drive 데이터와 오픈소스 사전학습 모델(KcELECTRA, KLUE-RoBERTa, Qwen)만 사용. 상용 API 미사용.

## 폴더
- inference.py, model_code.py, requirements.txt : 추론 코드
- logs/<모델명>/ : trainer_state.json 등 학습 로그 (최종 9개 모델)
- training/ : 학습 노트북 (출력 포함)
- results/ : 검증 예측, 클래스별 F1, 최종 레시피
- docs/ : model_map.csv (최종 모델-학습 폴더-사전학습 모델), env_check.txt, efficiency.md, params_per_model.csv
