# Mission 3: Sentence Embedding + RandomForest

통화 전사문을 공개 한국어 SentenceTransformer로 임베딩하고, 9개 증상마다 독립적인
RandomForest를 학습하는 멀티라벨 모델입니다. 공식 Validation은 학습이나 임계값 조정에
사용하지 않습니다. 임계값은 `train.csv`의 내부 multilabel-stratified dev split에서 정합니다.

## 학습과 평가

Colab GPU 런타임에서 저장소 루트를 현재 경로로 둔 뒤 실행합니다.

```bash
pip install -r nlp/mission3/requirements.txt
python nlp/mission3/train.py \
  --train_csv data/train.csv \
  --val_csv data/val.csv \
  --output_dir nlp/mission3/artifacts/sentence_rf \
  --cache_dir nlp/mission3/cache \
  --device cuda
```

생성물:

- `random_forest.ckpt`: 학습된 9개 RandomForest와 임계값
- `metadata.json`: 임베딩/청크/pooling/클래스 설정
- `val_predictions.csv`: 공통 평가 스크립트 형식 (`label_file`, `symptom_str`)

## 공식 추론

```bash
python nlp/mission3/inference.py \
  --audio_dir /path/to/wav \
  --label_dir /path/to/json \
  --ckpt_path nlp/mission3/artifacts/sentence_rf \
  --output outputs/mission3.csv \
  --device cuda
```

Mission 3 규정에 따라 `--audio_dir`은 실제로 사용하지 않으며, JSON의 전사 `text`만 입력으로
사용합니다. 공식 PDF 형식에 맞춰 결과 컬럼은 `label file name`, `symptom`으로 저장합니다.

## 설계 메모

- 기본 임베딩: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- 700자 청크, 100자 overlap
- 청크 임베딩의 mean과 max를 연결한 문서 벡터
- 클래스 불균형 대응: `balanced_subsample`
- 모델 및 데이터 seed: 42
- 대용량 데이터, 임베딩 캐시, 체크포인트는 Git에 올리지 않습니다.
