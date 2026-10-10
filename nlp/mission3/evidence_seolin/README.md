# 서린 Evidence 앙상블 — 공식 Macro F1 0.65204

> **2026-10-10 정정:** 기존 0.65204는 rank blending 및 클래스별 threshold 튜닝을 사용한 과거 점수이며, threshold 0.5 고정 규정을 충족한 제출 성능이 아닙니다. 기존 코드는 실험 기록이며 그대로 제출하면 안 됩니다.
>
> 팀 앙상블 결합용 `seolin_ensemble_val_probabilities.npy`는 신경망 6개의 원시 sigmoid 확률을 동일 가중 평균한 별도 결과입니다. 순위 변환·확률 보정·threshold 적용을 하지 않았으며 NB-SVM은 제외했습니다. shape `(3640, 9)`, dtype `float32`, 로컬 `val.csv` 행 순서 그대로입니다. 열 순서는 **고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란**입니다. 이 배열의 **0.5 고정 공식 Validation Macro F1은 0.6407684811**입니다. 상세 메타데이터는 동명의 `.json`을 참고하세요.


2026-10-05 실행을 기록한 독립 실험 폴더입니다. 기존 Mission3 코드와 팀원의 앙상블 설정을 덮어쓰지 않습니다.

| 항목 | 값 |
| --- | --- |
| 공식 Validation Macro F1 | 0.6520414700766997 |
| 공식 평가 행 수 | 3,640 |
| 내부 dev Macro F1 | 0.6613748731180054 |
| 이전 공식 baseline | 0.6413323436142311 |
| 공식 baseline 대비 | +0.010709126462468577 |

## 구성

KcELECTRA 512-token label-specific attention, KcELECTRA CLS control, KLUE RoBERTa 512-token attention을 기존 KcELECTRA BCE/ASL/freeze9 모델 및 문자 NB-SVM과 결합합니다. 문서의 겹치는 청크를 사용하고, 증상별 rank blending과 임계값을 Training 내부 dev로 선택합니다. Evidence 학습 설정은 `training_configs.json`, 확정 조합은 `ensemble_recipe.json`, 클래스별 공식 점수는 `official_validation_report.json`에 있습니다.

서울 Training의 전사 text와 9개 증상 라벨만 학습에 사용했습니다. 공식 Validation은 최종 평가에 사용했으며 후보 선택이나 임계값 조정에 사용하지 않았습니다. 내부 dev 점수는 선택에 사용된 데이터의 점수로 독립적인 성능 추정치가 아닙니다. 이 실험에는 이후 실험의 별도 audit 분할이 적용되지 않았습니다.

## 실행

이 폴더의 Python 스크립트는 같은 폴더에 있는 모듈을 사용합니다. `requirements.txt`는 필요한 패키지 목록이며 실행 당시 환경을 완전히 고정한 lockfile은 아닙니다. GPU 환경과 라이브러리 버전에 따른 재학습 점수 차이가 있을 수 있습니다.

```bash
pip install -r nlp/mission3/evidence_seolin/requirements.txt
python nlp/mission3/evidence_seolin/evidence_queue.py \
  --train_csv data/train.csv --output_dir artifacts/evidence_seolin --device cuda
```

Evidence 3개 모델 학습은 완료 실험을 건너뛰고 저장된 체크포인트에서 재개합니다. KcELECTRA BCE/ASL/freeze9 기존 체크포인트와 각 `dev_scores.npz`도 별도 필요합니다. 여섯 모델 폴더를 다음 이름으로 `artifacts/evidence_seolin/` 아래에 배치한 뒤 앙상블을 생성합니다.

```bash
python nlp/mission3/evidence_seolin/build_ensemble.py \
  --train_csv data/train.csv --artifacts_dir artifacts/evidence_seolin \
  --transformer_dirs kcelectra_full kcelectra_asl_full kcelectra_freeze9_full \
    kc512_attention kc512_cls_control klue512_attention \
  --output_dir artifacts/evidence_seolin/ensemble
```

`ensemble_recipe.json`은 당시 고정된 설정의 기록입니다. 학습을 다시 수행하면 앙상블 생성 결과가 다를 수 있습니다. 당시 가중치로 추론하려면 별도 보관된 여섯 체크포인트, NB-SVM `nbsvm.joblib`, `calibration_scores.npz`가 필요합니다. 당시 `ensemble/metadata.json`과 함께 보관하거나, 동일한 아티팩트 배치에서 이 recipe를 `ensemble/metadata.json`으로 복사합니다. 이 PR만으로 가중치를 다운로드하거나 동일 점수를 재현할 수 있는 것은 아닙니다.

```bash
python nlp/mission3/evidence_seolin/inference.py \
  --label_dir /path/to/json --ckpt_path artifacts/evidence_seolin/ensemble \
  --output outputs/mission3_evidence.csv --device cuda
```

음성 입력은 사용하지 않습니다. 원천 데이터, 샘플별 예측 CSV, 모델 가중치와 calibration 배열은 이 PR에 포함하지 않았습니다.

## 검증

- Python 소스 구문 및 import 확인
- 저장된 공식 예측 3,640행을 라벨 ID로 정렬해 Macro F1을 독립 재계산
- 최종 recipe의 9개 증상과 모델 source 인덱스 확인
- 가중치 저장소와 학습 데이터는 로컬에 보존; 새 전체 학습이나 공식 평가 재실행은 하지 않음

학습 코드는 당시 `code.zip`의 Mission3 소스를 사용합니다. `evidence_inference.py`에는 현재 로컬의 체크포인트/토크나이저 무결성 확인을 포함했습니다.

독립 폴더 실행을 위해 당시 preprocess.py 사본을 함께 보관하고 inference.py의 import 경로를 이 폴더로 맞췄습니다.
