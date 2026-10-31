# Mission 4 공통 모델 실험 파이프라인

**팀원은 같은 전처리 데이터를 받고 `--model_name`과 본인 `--output_dir`만 바꿔 실행합니다.** 미션3처럼 저장소 루트에서 학습/평가 스크립트를 실행하는 구조입니다.

```bash
pip install -r nlp/mission4/requirements.txt
python nlp/mission4/run_pipeline.py \
  --data_dir data/mission4 \
  --model_name klue/roberta-base \
  --output_dir nlp/mission4/artifacts/seolin_roberta \
  --device cuda
```

다른 사람은 `--model_name beomi/KcELECTRA-base-v2022`와 본인 결과 폴더로 바꿉니다. `klue/bert-base`, `klue/roberta-large`, ELECTRA 계열 등 Hugging Face `AutoModel` + fast tokenizer를 지원하는 **텍스트 인코더**를 대상으로 합니다. 커스텀 원격 코드가 필요한 모델, T5 같은 encoder-decoder, 음성/멀티모달, LLM의 LoRA 학습에는 별도 어댑터가 필요합니다. 모델마다 자동으로 다른 모델링 방법을 고르지는 않습니다.

## 팀 전체가 같이 쓰는 흐름

1. 한 번 만든 `train/dev/validation.jsonl`과 `split_manifest.csv`를 모두 동일하게 사용합니다.
2. 학습에서는 통화당 최대 6개 누적 발화 prefix를 골라 증상 9개를 학습합니다. prefix별 전체 관측 텍스트를 겹치는 토큰 청크로 나누므로 긴 입력도 보존합니다.
3. 공통 head: 각 청크의 attention-mask mean pooling → 9개 선형 출력 → 같은 prefix 청크들의 logit max pooling. `--pooling mean` 비교도 가능합니다. 학습/배치 평가/온라인 추론 모두 같습니다.
4. 통화별 기여도를 보정한 weighted BCE를 사용합니다. 클래스 가중치는 Training/train만으로 계산합니다. 기본값은 3 epoch, batch 4, 길이 256, stride 64, learning rate 2e-5, seed 42입니다.
5. **Training/dev의 모든 순간**에 대한 4-1 점수(고정 0.5)로 최적 epoch를 선택합니다.
6. 선택된 모델의 dev 확률을 저장하고, 4-1 임계값과 4-2 중단 정책을 동일 탐색 조건으로 결정합니다.
7. 정책을 고정한 뒤 공식 Validation을 평가하고 공식 형식 CSV·공식 채점 결과·추론 실행 폴더를 만듭니다.

GPU 메모리가 부족하면 `--batch_size 1 --gradient_checkpointing`을 사용합니다. `batch_size`는 발화 prefix 개수이며 실제 토큰 청크 수가 많을 수 있습니다. 모델 비교 때 split, seed, epoch, prefix 수, 길이, stride, pooling을 동일하게 유지하고 변경 사항을 기록합니다.

## 공통 전처리: 담당자만 한 번

```bash
python nlp/mission4/preprocess.py \
  --train_source /path/to/Train_labels.zip \
  --validation_source /path/to/Validation_labels.zip \
  --output_dir artifacts/mission4_shared
```

생성된 `artifacts/mission4_shared/data/` 전체를 팀원에게 전달합니다. 받는 사람은 그 폴더를 `data/mission4`에 놓거나 `--data_dir`로 지정합니다. 원본 ZIP 대신 JSON 디렉터리도 가능합니다.

팀 배포본은 [Drive DCC/mission4/text_preprocessing](https://drive.google.com/drive/folders/1JmVgdXloGF2supT0gpWlXyOHcbxJHqbX)의 `mission4_text_data.zip`입니다. 저장소 루트에 압축을 풀면 `data/mission4/`가 생깁니다. Colab에서는 `/content`에 풀고 `--data_dir /content/data/mission4`를 사용합니다. 실행 데이터(특히 WAV)는 공식 안내에 따라 로컬 디스크에 두고, Drive는 전달/백업 용도로 사용합니다.

공유본은 train 24,797통화, dev 4,402통화, 공식 Validation 3,640통화입니다. Validation과 중복된 Training 1건은 제외했습니다. JSONL 3개 외에 `split_manifest.csv`, `utterance_alignment.csv`, `excluded_calls.csv`, `audit.json`, 공식 채점용 `labels/dev`, `labels/validation`이 들어 있습니다. 모델 가중치와 음성 WAV는 포함하지 않습니다.

- 서울 구급 데이터, 지정 9개 증상만 사용하고 대상 증상이 없는 통화는 제외합니다.
- `(startAt,endAt)` 안정 정렬, 동률이면 원본 순서를 유지합니다. 공식 템플릿과 같습니다.
- Unicode NFC와 공백만 정리합니다. 부정어·숫자·문장부호·익명화 표기·빈 발화를 유지하고 `text_raw`에 원문을 남깁니다.
- 동일 recordId·전체 대화·파일명으로 이어진 통화를 같은 그룹으로 묶어 Training을 약 85:15로 분리합니다. Validation과 중복된 Training은 격리합니다.
- **오디오 팀도 같은 `split_manifest.csv`, `utterance_alignment.csv`를 사용**합니다. 결합 키는 `label_file + index`; index는 0부터, CSV step은 1부터, 시간은 밀리초입니다. `wav_file`은 배포 파일명이며 `audio_path`는 AI-hub 내부 경로입니다.
- JSONL은 통화당 한 줄이며 `labels`는 학습 타깃입니다. 모델에 넣는 것은 현재까지의 `utterances[].text/speaker`뿐입니다. 파일명·전체 발화 수·전체 시간·정답 등 관리용 필드를 입력에 추가하지 않습니다.

## 미션3처럼 단계별로 실행

```bash
python nlp/mission4/train_transformer.py --data_dir data/mission4 --model_name klue/roberta-base --output_dir nlp/mission4/artifacts/my_model --device cuda
python nlp/mission4/evaluate_transformer.py --data_dir data/mission4 --checkpoint_dir nlp/mission4/artifacts/my_model --split dev --device cuda
python nlp/mission4/tune_policy.py --data_dir data/mission4 --checkpoint_dir nlp/mission4/artifacts/my_model
python nlp/mission4/evaluate_transformer.py --data_dir data/mission4 --checkpoint_dir nlp/mission4/artifacts/my_model --split validation --device cuda
python nlp/mission4/evaluate.py --data_dir data/mission4 --checkpoint_dir nlp/mission4/artifacts/my_model --split validation
```

`run_pipeline.py`가 위 단계와 dev 채점·실행 파일 모으기를 모두 수행합니다. 기존 실행 폴더를 덮어쓰지 않습니다. 동일 설정으로 `--resume`을 지정하면 `last_training.pt`에 저장한 모델·optimizer·scheduler·난수 상태와 배치 위치에서 재개합니다. 다른 설정의 실험은 새 폴더를 사용하세요. 학습 이후 평가/패키징 도중 중단되면 재개할 때 학습은 건너뛰고 후처리를 다시 실행합니다.

## 서린 모델 실험 준비 / 명시적 시작

`configs/seolin_text.json`은 KF-DeBERTa → KLUE-RoBERTa-large 순서의 설정입니다. 두 공개 모델의 버전을 commit SHA로 고정합니다. 공통 설정은 3 epoch, seed 42, 배치 1 × 그래디언트 누적 4, 길이 256, stride 64, gradient checkpointing입니다. 메모리를 줄이기 위한 초기 설정이며 실제 장치에서 시간과 최대 메모리는 첫 실행 때 확인합니다.

```bash
# 이 명령은 환경·공유 데이터 해시와 실행 명령만 확인합니다. 모델 다운로드/학습 없음.
python nlp/mission4/run_experiments.py

# 학습 시작을 명시적으로 결정한 뒤에만 실행합니다.
python nlp/mission4/run_experiments.py --start

# KF-DeBERTa만 먼저 시작하거나 같은 명령으로 재개할 수 있습니다.
python nlp/mission4/run_experiments.py --only kf_deberta --start
```

공유 ZIP을 저장소의 `data/mission4/`에 풀고 실행합니다. 개인 경로가 다르면 Git에서 제외되는 `nlp/mission4/config.local.json`에 `data_dir`, `output_root`, `device`를 지정합니다. 상대 경로는 저장소 루트 기준입니다. `device: auto`는 CUDA → MPS → CPU 순으로 선택합니다. 개인 추가 라이브러리 경로가 필요할 때만 `pythonpath` 배열을 사용합니다.

- 출력은 기본적으로 `nlp/mission4/artifacts/seolin_text_v1/{kf_deberta,roberta_large}/`에 분리됩니다.
- 15분 또는 optimizer 업데이트 1,000회 중 먼저 도달한 시점의 다음 업데이트 경계, dev 평가 직전 및 epoch 종료 시 재개 파일을 원자적으로 교체합니다. 큰 optimizer 파일을 매 배치 저장하지 않습니다. 갑자기 종료되면 **마지막 저장 이후 작업만** 다시 진행합니다. 학습 중 누적하던 미완료 gradient는 재개하지 않습니다.
- 두 모델을 동시에 돌리지 않습니다. 중복 실행은 잠금으로 차단하고 완료한 모델은 재실행하지 않습니다.
- `console.log`, `history.jsonl`, `launch.json`, `source_snapshot/`에 실제 로그·설정·실행 코드를 보관합니다. 재개 시 데이터/학습 설정이 바뀌면 거부합니다. 이 실행기로 시작한 경우 소스 변경도 확인합니다.
- 전원 종료/절전 중에는 학습이 진행되지 않습니다. 다음에 같은 시작 명령을 실행해야 재개됩니다. 자동 예약 실행은 없습니다.
- 준비 단계의 학습 없는 검사 15개에 더해, 시작 허가 후 소형 모델 전체 파이프라인 및 중단/재개 검사를 실행했습니다(총 17개 통과). CPU의 작은 BERT로 optimizer 업데이트 직후와 epoch 학습 직후 중단을 재현했고, 재개 후 가중치·손실·dev 점수가 연속 학습과 정확히 같았습니다. 실제 대형 모델의 장치별 재개 재현성은 별도 확인 대상입니다.

학습 없이 검사하려면 다음 명령만 사용하세요. 아래 두 테스트 클래스는 optimizer 업데이트를 실행하지 않습니다.

```bash
PYTHONPATH=nlp/mission4/tests python -m unittest test_preparation.PreparationTests test_common_pipeline.CommonContractTests -v
```

Colab용 `mission4_experiments_seolin.ipynb` 역시 `START_TRAINING = False`가 기본입니다. 실행 출력을 저장한 노트북을 최종 제출 학습 기록으로 사용합니다.

## 공통 출력

| 파일 | 의미 |
| --- | --- |
| `model.pt`, `tokenizer/` | 선택된 epoch의 가중치와 로컬 tokenizer |
| `run_config.json`, `provenance.json` | 모델/학습 설정, 데이터·공통 split 해시 |
| `history.jsonl`, `training_summary.json` | 실제 학습 로그와 선택 결과 |
| `probabilities/dev.npz`, `validation.npz` | 모든 순간의 9개 증상 확률 |
| `policy.json` | 4-1/4-2 임계값과 4-2 중단 정책 |
| `predictions/{dev,validation}/mission4-{1,2}.csv` | 공식 CSV 형식 |
| `reports/` | 정책 비교 결과와 공식 `score.py` 점수 |
| `submission/` | 공식 추론 실행 코드·가중치·tokenizer·학습 소스와 로그 |

확률 NPZ는 `probabilities[N,9]`, `offsets[통화 수+1]`, `label_files`, `gold[통화 수,9]`, `classes`를 갖습니다. 각 통화의 모든 순간은 `probabilities[offsets[i]:offsets[i+1]]`입니다. 클래스 순서는 `고열,구토,두통,복통,어지러움,열상,오심,전신쇠약,호흡곤란`입니다. `.meta.json`의 데이터/모델 SHA256이 달라지면 재사용을 거부합니다. 향후 앙상블도 이 공통 확률 규격을 사용하면 됩니다.

4-1 점수는 배포 코드의 실제 계산식에 따라 순간별 교집합/합집합을 통화 안에서 평균한 뒤 전체 통화 평균을 냅니다. 4-2는 전체 통화 Macro F1 × 평균 조기판단력입니다. 중단 정책은 끝까지 듣기, 고정 발화 수, 확신도, 연속 예측 안정성을 비교합니다. 전체 길이는 채점 및 학습 샘플링에만 사용하며 추론/중단 판단에는 사용하지 않습니다.

## 공식 추론

```bash
python nlp/mission4/inference.py \
  --mission 4-1 --audio_dir /path/to/wav --label_dir /path/to/json \
  --ckpt_path nlp/mission4/artifacts/my_model/model.pt --output outputs/mission4-1.csv --device cuda
```

4-2는 `--mission 4-2`로 바꿉니다. `model.pt` 옆에 `policy.json`과 `tokenizer/`가 있어야 하며 추론은 모델/토크나이저를 네트워크에서 내려받지 않습니다. `inference.py`는 주최측 코드 중 Predictor만 변경했습니다. 배포된 WAV가 있어야 공식 CLI를 실행할 수 있습니다. 텍스트 경로의 공식 점수 검증과 실제 데이터 WAV I/O 검증을 구분해 기록합니다.

원천 데이터·가중치·확률·개별 통화 예측은 Git에 올리지 않습니다. 최종 대회 제출 시 학습 로그가 포함된 노트북/텍스트와 결과 PPT 등 공지의 제출물을 추가 확인하세요.

## 본선 주의사항 반영 및 검증 범위

- AI-hub 제공 서울 구급 데이터만 사용하며 외부 데이터나 상용 AI API를 호출하지 않습니다. 공개 사전학습 모델은 학습 시작 시 받을 수 있습니다.
- 모든 split에 같은 텍스트 정규화를 적용합니다. 증상별로 다른 정규화 규칙을 적용하지 않습니다.
- 공식 Validation은 학습·epoch 선택·임계값·중단 정책 탐색에서 제외합니다. Training 내부 dev에서 선택한 설정으로만 평가합니다.
- 온라인 입력은 현재까지 받은 텍스트와 화자뿐입니다. 총 발화 수·전체 통화 시간·파일명·정답을 모델이나 중단 정책에 넣지 않습니다.
- 공식 `inference.py`는 `Predictor`만 변경했고 공식 채점기는 그대로 사용합니다. 제출 패키지는 로컬 가중치와 tokenizer로 동작합니다.
- 자동 테스트 8개가 통과했습니다. 소형 무작위 초기화 BERT/ELECTRA/RoBERTa로 학습부터 패키징까지, 합성 WAV로 두 미션 공식 CLI와 배치/온라인 출력 일치를 확인했습니다. 테스트는 실제 사전학습 모델의 성능 측정이 아닙니다.
- 전체 사전학습 Transformer 학습과 실제 배포 WAV를 이용한 최종 검증은 아직 수행하지 않았습니다. 학습 노트북은 실행 전 템플릿이며, 최종 제출에는 실제 실행 로그가 있는 노트북을 저장해야 합니다.

## 빠른 실행 검사

`--max_train_rows 12 --max_eval_rows 4 --epochs 1`은 연결 확인용이며 보고서에 `subset: true`가 표시됩니다. 이 점수를 모델 성능으로 비교하지 않습니다. 정식 비교에는 두 제한 옵션을 제거합니다.

```bash
python -m unittest discover -s nlp/mission4/tests -v
```

`mission4_common_seolin.ipynb`는 Colab용 공통 실행 노트북입니다. 팀원별 학습 출력이 충돌하지 않도록 복사본 파일명에 본인 이름을 넣어 사용합니다.
