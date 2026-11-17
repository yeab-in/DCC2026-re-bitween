# DCC 2026 본선 Mission 4-1 — 최종 앙상블 (jeongran2)

발화조각을 시간순으로 누적하며 매 step 9개 증상(고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란)을 예측한다.
이 폴더는 `mission4-1/jeongran` 이후의 최종 구성을 담는다. 텍스트 4개 모델과 음성 1개 모델의 확률 평균이며, 텍스트 모델은 train+dev로 최종 재학습했다.
가중치(`best.pt`)와 step별 확률 CSV는 용량 문제로 저장소에 넣지 않았다.

## 결과 요약 (판정 임계값 0.5 고정)
| 구분 | dev 4-1 (선택 기준) | test 4-1 (최종 보고) |
|---|---|---|
| **최종 앙상블 (텍스트 4개 train+dev 재학습)** | — (dev를 학습에 사용) | **0.5387** |
| 같은 구성, train만 학습한 모델 | 0.5458 | 0.5372 |
| 이전 앙상블 `jeongran/ens_family_tapt` | 0.5421 | 0.5332 |

- dev = Training을 통화 단위로 나눈 자체 검증셋 4,402통화. test = 공식 Validation 3,638통화.
- 구성·가중치·epoch는 train 학습 + dev 선택으로 정했다. 최종 모델은 같은 설정으로 train+dev(29,199통화)를 학습했다. test는 정한 설정으로 한 번만 평가했다.
- 출처: `results/ens_final/test_metrics.json` (`tools/eval_adopted_ensemble.py`), 각 `results/{모델}/train_log.txt` 마지막 줄.

## 1. 앙상블 구성 (`tools/ensemble_adopted.json`)
결합: 확률 평균, 가중치 = 뽑힌 횟수 / 6, 판정은 평균 확률 ≥ 0.5.
후보는 사전학습 모델 계열마다 dev 최고 모델 하나로 두고, dev 4-1을 가장 많이 올리는 모델을 중복 허용으로 하나씩 더해 정했다 (Ensemble Selection from Libraries of Models, ICML 2004; `tools/ensemble_family_greedy.py`).

| 모델 | 사전학습 | 가중치 | 고정 epoch | dev (train만 학습) | test (train만 학습) | test (최종) |
|---|---|---|---|---|---|---|
| `qwen25_14b_a1_ema_ev4` | Qwen2.5-14B base | 2/6 | 1.75 | 0.5393 | 0.5304 | 0.5344 |
| `qwen3_14b_a1_ema_ev4` | Qwen3-14B-Base | 1/6 | 2.25 | 0.5380 | 0.5294 | 0.5292 |
| `klue_tapt_labelattn_ema_awp_kd05_rdrop1` | klue/roberta-large + TAPT | 1/6 | 2.75 | 0.5397 | 0.5288 | 0.5291 |
| `kcelectra_labelattn_ema_awp_pw_kd05` | KcELECTRA-base-v2022 | 1/6 | 1.5 | 0.5332 | 0.5252 | 0.5274 |
| `audio_probe_hubert_tapt2_r2_ema` (음성) | hubert-large-korean + 음성 TAPT | 1/6 | 10 (재학습 안 함) | 0.4401 | 0.4369 | 0.4369 |

- "train만 학습" 결과는 `results/{모델}/`, 최종 결과는 `results/final_{모델}/`에 있다.
- HuBERT probe는 재학습하지 않고 train 학습 가중치를 그대로 쓴다.
- test 예측 CSV: `results/ens_final/mission4-1_test.csv` (`label_file,step,symptom`).

## 2. 최종 재학습 (`tools/run_final_retrain.ps1`)
- 원래 실행과 인자가 같고 다음만 다르다: `--train train_full.jsonl`(train+dev), `--final_epoch`(원래 실행의 dev best 지점).
- `--epochs`·`--evals_per_epoch`를 원래와 같게 두어 학습률 일정이 같다. 지정 epoch에 도달하면 그 시점(EMA) 가중치를 `best.pt`로 저장하고 멈춘다. dev를 평가하지 않으므로 로그의 `best val_score`는 −1이다.
- KLUE·KcELECTRA의 증류 교사 파일만 train+dev용으로 바꿨다 (아래 3절).

## 3. 지식 증류 (KLUE·KcELECTRA, `kd05`)
학습 정답을 y' = 0.5·y + 0.5·q로 바꾼다. q는 교사 확률이다 (Distilling the Knowledge in a Neural Network; Born-Again Neural Networks).
이 설정은 train만 학습한 원래 모델에도 이미 들어 있었다. Qwen 두 모델은 증류를 쓰지 않는다.

1. 분할 (`tools/make_folds.py --k 2 --seed 0`): train을 통화 단위로 2개로 나눈다. 라벨을 보지 않는다.
2. 교사 (`tools/kd_pipeline.ps1 -Stage teacher`): KLUE-TAPT 레시피로 fold k를 뺀 절반을 학습하고(dev로 early stopping), fold k의 모든 step 확률을 만든다(OOF). 통화마다 그 통화를 학습하지 않은 교사의 확률만 쓴다.
   - `kd_teacher_klue_f0`: dev 0.5344 / test 0.5221, `kd_teacher_klue_f1`: dev 0.5337 / test 0.5229
3. 학생 (train만 학습): `--soft_targets kd_teacher_klue_spec.json --soft_alpha 0.5`
4. 최종 재학습용 교사 (`tools/build_kd_teacher_full.py`): train 통화는 위 OOF 확률을 그대로 쓰고, dev 통화는 두 교사 모두 학습하지 않았으므로 두 교사의 dev 예측 평균을 쓴다. 교사를 새로 학습하지 않는다 (`results/kd_teacher_klue_full/spec.json`).

## 4. 모델별 학습 방식
공통: 손실 = BCE + soft Jaccard(1.0) + atleast1(1.0) (`notebooks/train_text.py` `compute_loss`), EMA 0.999, weight decay 0.01, warmup 6%, seed 42. 전체 인자는 각 `train_log.txt` 첫 줄(args)에 있다.

### A. Decoder LLM + LoRA (`notebooks/train_causal.py`, `src/m4/causal_model.py`) — Qwen2.5, Qwen3
- NF4 4bit로 읽어 고정하고 LoRA(r 16, alpha 32, dropout 0.05)와 분류 헤드만 학습한다 (QLoRA: Efficient Finetuning of Quantized LLMs). lr 1e-4, epoch당 dev 평가 4회.
- 통화 전체를 한 번 forward하고 각 발화 끝 위치의 출력을 그 step 예측으로 쓴다. causal attention이므로 step t 출력은 0~t번째 발화에만 의존한다. 통화 전체 1회 forward와 조각을 1개씩 넣는 방식의 출력이 같은지는 `tools/check_causal_streaming.py`로 확인한다.

### B. Encoder + label attention (`notebooks/train_text.py`, `src/m4/text_model.py`) — KLUE-TAPT, KcELECTRA
- 입력: 현재까지의 발화 prefix(최대 512 토큰). 학습 때 통화마다 prefix 4개를 무작위로 뽑는다 (미래 발화 미사용).
- 헤드: 증상별 label attention (Explainable Prediction of Medical Codes from Clinical Text, NAACL 2018).
- AWP (Adversarial Weight Perturbation Helps Robust Generalization, NeurIPS 2020), KLUE는 R-Drop 1.0 (R-Drop: Regularized Dropout for Neural Networks, NeurIPS 2021), KcELECTRA는 pos_weight sqrt.
- KLUE-TAPT: klue/roberta-large에 train 통화 텍스트(24,797통화)로 MLM 추가 사전학습 (Don't Stop Pretraining, ACL 2020; `notebooks/tapt_mlm.py`, `results/tapt/klue_tapt_log.txt`).

### C. 음성 probe (`notebooks/train_audio_probe.py`) — HuBERT
1. 음성 TAPT (`notebooks/tapt_hubert.py`, `tools/run_tapt_cont.ps1`): hubert-large-korean을 train 통화 음성으로 HuBERT masked prediction 방식으로 이어서 학습했다 (HuBERT, IEEE/ACM TASLP 2021). dev masked CE 2.8247 → 2.7088 (`results/tapt/hubert_tapt2_log.txt`).
2. 특징 추출 (`tools/extract_hubert_feats.py`): 발화조각마다 독립 인코딩하고 지정 층 프레임을 평균한다 (인코더 고정).
3. probe (`tools/run_tapt2_probes.ps1`): 층 가중합 → Linear(1024, 256) + speaker·길이 특징 → 단방향 GRU → 9개 logit. pos_weight sqrt, EMA 0.999.

## 재현 순서
```bash
python tools/build_text_data.py                     # prepared/text/{train,dev,validation}.jsonl
python tools/make_folds.py --k 2 --seed 0           # 증류 교사용 분할
powershell tools/kd_pipeline.ps1 -Stage teacher -Fold 0 -Device cuda:1   # Fold 1도 같은 방식
python tools/build_kd_teacher_full.py --spec <kd_teacher_klue_spec.json> --out_dir <kd_teacher_klue_full>
powershell tools/run_final_retrain.ps1              # 텍스트 4개 train+dev 재학습
python tools/eval_adopted_ensemble.py --spec tools/ensemble_adopted.json --out_dir ckpt/ens_final
```
스크립트 안의 경로(`D:/`, `E:/`)는 학습 환경 기준이므로 환경에 맞게 바꿔야 한다.
