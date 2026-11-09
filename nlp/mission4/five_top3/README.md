# Mission 4-1 · 5모델 앙상블과 세 증상 보정

2026-11-09 실험. 공식 Validation 3,640통화의 저장 예측을 보정하고 주최측 `score.py`로 채점한 4-1 A는 **0.501574**였다. 같은 저장 예측 기준의 5모델 앙상블은 0.459216이었다. 보정기를 포함한 전체 WAV 추론 경로의 점수 재현은 별도 검증 항목이다.

KcELECTRA, KoELECTRA v3, kykim ELECTRA, mDeBERTa, RoBERTa-large의 로짓을 동일 비중으로 평균한다. 전신쇠약·어지러움·복통은 앙상블 로짓과 관측된 발화의 표현·화자·부정 단서, 경과 발화 수를 사용하는 로지스틱 회귀 출력으로 판정한다. 보정기는 Training/dev에서 통화 그룹을 나누어 학습하고 선택했다. 선택된 설정은 L2 로지스틱 회귀 `C=0.1`, 양성 가중치 3배, 보정 로짓 비중 100%였다. 판정 임계값은 0.5다.

## 실행

`members.json`에 기존 미세조정 체크포인트의 식별 정보와 SHA256이 있다. 아래의 준비 명령은 실험 당시 보관한 artifacts 폴더에서 가중치와 토크나이저를 복원한다. 체크포인트가 있는 팀원은 같은 디렉터리 구조로 배치해 실행할 수 있다.

```text
checkpoints/
  roberta/model.pt
  roberta/tokenizer/
  members/{kc,ko,kykim,md}/best.pt
  members/{kc,ko,kykim,md}/config.json
  members/{kc,ko,kykim,md}/tokenizer/
```

```bash
pip install -r requirements.txt
python prepare_checkpoints.py --artifacts /path/to/mission4/artifacts --output ./checkpoints
python inference.py --mission 4-1 --device cuda \
  --audio_dir /path/to/wav --label_dir /path/to/labels \
  --ckpt_path ./checkpoints/roberta/model.pt --output ./prediction_4-1.csv
python ../official/score.py --help
```

공식 추론 템플릿의 참가자 구현 영역인 `Predictor`에서 발화별 텍스트 추론을 연결한다. 이 패키지의 실행 대상은 4-1이다. 저장 예측 평가 결과는 `validation_result.json`에 있다. 데이터와 미세조정 가중치는 Git 브랜치 외부에서 제공한다.
