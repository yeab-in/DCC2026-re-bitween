# Mission 4-1 최종 앙상블 (jeongran2)

텍스트 4개 + 음성 1개 모델의 step별 확률 평균, 판정 임계값 0.5. **test(Validation) 4-1 = 0.5387**

| 모델 | 사전학습 | 가중치 | epoch | test |
|---|---|---|---|---|
| Qwen2.5-14B + LoRA | `Qwen/Qwen2.5-14B` | 2/6 | 1.75 | 0.5344 |
| Qwen3-14B + LoRA | `Qwen/Qwen3-14B-Base` | 1/6 | 2.25 | 0.5292 |
| KLUE-RoBERTa-large TAPT + 증류 + R-Drop | `klue/roberta-large` + TAPT | 1/6 | 2.75 | 0.5291 |
| KcELECTRA + 증류 | `beomi/KcELECTRA-base-v2022` | 1/6 | 1.5 | 0.5274 |
| HuBERT probe (음성) | `team-lucid/hubert-large-korean` + 음성 TAPT | 1/6 | 10 | 0.4369 |

- 구성·epoch는 train 학습 + dev 선택으로 정했고(dev 앙상블 0.5458), 텍스트 4개는 같은 설정으로 train+dev를 재학습했다. HuBERT probe는 재학습하지 않았다.
- 증류(KLUE·KcELECTRA): 정답 = 0.5·y + 0.5·교사 확률. 교사는 train 2-fold OOF KLUE-TAPT, dev 구간은 두 교사 예측 평균.

## 가중치·확률 파일 (외부 공유)
GitHub 100MB 제한으로 저장소에 넣지 않았다. 1GB 넘는 파일은 파일별 `.zip`이다. 무결성은 `MANIFEST.tsv`의 sha256으로 확인한다.
위치: NAS `\\imsnas\homes\개인공간\강정란\Mission4\jeongran2` (28개, 4.66GB)

```
weights/{모델}/best.pt            최종 앙상블 5개 (KLUE는 best.pt.zip)
pretrained/klue-roberta-large-tapt     KLUE 로드에 필요 (model.safetensors.zip)
pretrained/hubert-large-korean-tapt2   HuBERT 특징 추출에 필요 (model.safetensors.zip)
probs/final_*/test_probs_best.csv      최종 모델 test 확률
probs/{원래 모델}/{val,test}_probs_best.csv   train만 학습한 모델 dev/test 확률 (dev 실험용)
probs/kd_teacher_klue_full/train_probs_best.csv   train+dev 증류 교사 확률
```
Qwen·KcELECTRA 사전학습 가중치는 Hugging Face에서 받는다.

## 폴더
- `notebooks/` 학습: `train_causal.py`(Qwen), `train_text.py`(KLUE·KcELECTRA), `train_audio_probe.py`(HuBERT), `tapt_mlm.py`·`tapt_hubert.py`(TAPT)
- `tools/` `run_final_retrain.ps1`(최종 재학습 인자), `kd_pipeline.ps1`·`build_kd_teacher_full.py`(증류 교사), `extract_hubert_feats.py`(음성 특징), `ensemble_adopted.json`·`eval_adopted_ensemble.py`(앙상블 평가)
- `results/` 학습 로그(`train_log.txt` 첫 줄 = 전체 인자)와 지표. `final_*` = 최종, 나머지 = train만 학습

```bash
python tools/eval_adopted_ensemble.py --spec tools/ensemble_adopted.json --out_dir ckpt/ens_final
```
스크립트 안의 경로(`D:/`, `E:/`)는 학습 환경 기준이다.
