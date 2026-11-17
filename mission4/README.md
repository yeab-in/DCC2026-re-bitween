## 구성

- 입력: 통화의 앞쪽 k개 발화에 `[119]`, `[신고자]` 태그를 붙여 이어 붙이고 `max_len` 512로 자른다(왼쪽을 자른다. kobigbird만 1024).
- 증상 라벨 9개, 결정 임계값 0.5 고정(증상별 임계값 없음), 추론 때 통화 전체 길이는 쓰지 않는다.
- 앙상블은 모델별 확률의 단순 평균이다.
- 평가에 쓴 데이터는 공식 Validation 3,638통화다. Validation은 학습에 쓰지 않았고 점수 확인과 `best.pt`, 앙상블 선택에만 썼다.

## 최종 앙상블 (10개)

| 모델 | 베이스 | 학습 데이터 | 비고 |
| --- | --- | --- | --- |
| `klue_roberta_w3` | klue/roberta-base | train | |
| `klue_roberta_asl` | klue/roberta-base | train | ASL |
| `kcelectra_v2_sw3_full` | KcELECTRA v2 | train+dev | sw3 가중치 |
| `koelectra_small_sw2` | KoELECTRA small | train | |
| `kcelectra_v2_asl` | KcELECTRA v2 | train | ASL |
| `klue_roberta_asl_s43` | klue/roberta-base | train | seed 43 |
| `klue_roberta_large_sw3_full` | klue/roberta-large | train+dev | lr 1.5e-5, 배치 16 x 누적 2 |
| `kf_deberta_sw3_full` | kakaobank/kf-deberta-base | train+dev | lr 3e-5, 배치 16 x 누적 2 |
| `klue_bert_sw3_lite` | klue/bert-base | train | 1 epoch, per_call 3 |
| `mdeberta_sw3_full` | microsoft/mdeberta-v3-base | train+dev | lr 3e-5, 배치 16 x 누적 2 |

학습 인자의 정확한 값은 `configs/<모델 이름>.json`(`run.json`)에 있다. `_full`은 train+dev로 학습한 모델이다. sw3 가중치는 `오심:2.5,두통:2.5,구토:1.5,고열:1.3,어지러움:1.3,복통:1.3,호흡곤란:1.3,전신쇠약:1.3`이다.

## 점수 (Validation, 임계값 0.5, top1 끔, min_step 7)

| 조합 | 4-2 |
| --- | --- |
| 10개 | 0.4764 |
| 7개 (위 표의 앞 7개) | 0.4736 |
| sel5 (5개) | 0.4736 |

- 4-2: 멈춘 시점 macro F1 x 조기판단력. 조기판단력은 `0.5 + 0.5 x (1 - max(멈춘 step, 5) / 전체 step)`
- sel5: `klue_roberta_large_sw3_full`, `klue_roberta_asl`, `kcelectra_v2_sw3_full`, `kcelectra_v2_asl`, `mdeberta_sw3_full`. Validation으로 골라서 선택 효과가 섞여 있다.
- 모델을 더 넣었을 때의 차이는 대부분 0.003\~0.005 안쪽이라 노이즈 범위로 본다.

## 정지 규칙 (4-2)

기본 규칙은 "증상 하나라도 0.5 이상이면 멈춘다, 최소 7번째 step부터"이다(위 표의 4-2).

개선 후보로 "예측한 증상 목록이 연속 3번 같으면 멈춘다, 최소 6번째 step부터"(m 6, k 3, w 1)를 확인했다.

| 데이터 | 앙상블 | 기준 4-2 | m 6, k 3 | 차이 |
| --- | --- | --- | --- | --- |
| Validation | 7개 | 0.4730 | 0.4872 | +0.0142 |
| dev | 비-full 6개 | 0.4755 | 0.4844 | +0.0089 |

- 규칙은 Validation에서 골랐고 dev에서 확인했다. dev에서도 1위였고 상위 조합이 k 2\~3으로 모였다. dev는 `_full` 모델의 학습에 쓰였기 때문에 비-full 6개(`klue_roberta_w3`, `klue_roberta_asl`, `kcelectra_v2_sw3`, `koelectra_small_sw2`, `kcelectra_v2_asl`, `klue_roberta_asl_s43`)만 사용했다.
- 이 점수는 `scripts/stop_rule.py`로 계산했다. `eval_both.py`와 기준값이 0.0006 정도 다르다(원인 미확인).
- 위 규칙을 10개 조합에 적용한 점수는 아직 계산하지 않았다.

## 재현

```bash
# 1) 학습 (train_patched.py 를 train.py 로 복사해서 쓴다. data_dir 기본값은 /content/data)
python train.py --out_dir OUT --model klue/roberta-base ...   # 인자는 configs/<모델>.json 참고

# 2) 확률 파일 만들기 (Validation). 학습 때와 같은 --max_len 을 준다. kobigbird 는 1024.
python make_probs.py --model MODEL --ckpt OUT/best.pt --jsonl validation.jsonl \
    --out PROBS_DIR/NAME_val.npz --data_dir /content

# 3) 앙상블 점수 (4-1, 4-2)
python eval_both.py --probs_dir PROBS_DIR --group name:m1,m2,... --top1 off --min_step 7

# 4) 정지 규칙 (4-2)
python stop_rule.py --probs_dir PROBS_DIR --suffix val --models m1,m2,... --m 6 --k 3 --w 1
python stop_rule.py --probs_dir PROBS_DIR --suffix val --models m1,m2,... --grid
```

확률 파일 `{모델}_{val|dev}.npz`에는 `call_idx`, `step`, `probs`, `gold`가 들어 있다. `_full` 모델은 dev를 학습에 썼기 때문에 `_val.npz`만 있다.

## 환경 메모

- Colab에서 런타임이 초기화되면 `/content`가 비어서 패치와 데이터가 사라진다. `train_patched.py`를 `train.py`로 복사하고 데이터와 `excluded_calls.csv`를 `/content/data`에 다시 넣어야 한다.
- `train.py`와 `make_probs.py`는 `--data_dir`의 `excluded_calls.csv`를 읽는다.
- T4(약 14.5GB)는 base 모델도 배치 16 x 누적 2에서 OOM이 날 수 있어 8 x 4로 낮췄다.
- 점수는 Validation으로 앙상블과 `best.pt`를 골랐기 때문에 선택 효과가 섞여 있다.
- 텍스트만 사용한다. 오심처럼 정답 통화의 대부분에 텍스트 단서가 없는 증상이 점수를 낮춘다.