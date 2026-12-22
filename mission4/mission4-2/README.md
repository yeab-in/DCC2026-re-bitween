# **DCC 2026 미션 4-2 추론 (환자 증상 조기예측: 중단 시스템)**

통화의 발화조각을 하나씩 받아 증상 9개의 확률을 계산하고, 더 들을지 지금 멈출지를 정하는 추론 코드입니다. 성능은 `Macro F1 × 평균 조기판단력`으로 계산됩니다.

## **폴더 구성**

```
Mission4-2/
├─ inference.py                  추론 템플릿 (Predictor 클래스만 구현)
├─ model_code.py                 증상 모델 6개 실행과 중단 판단
├─ model_math.py                 확률 변환, 입력 특징 46개, 중단 네트워크
├─ config.json                   앙상블 순서, 모델별 온도, 중단 기준
├─ requirements.txt              필요한 패키지와 버전
├─ stopper_lag23_seed678.pt      중단 모델 가중치 (--ckpt_path 로 지정)
├─ weights/                      증상 분류 모델 6개의 가중치와 설정
│   └─ <모델 이름>/best.pt
└─ train/                        학습 코드와 학습 기록 (노트북, README)
```

`inference.py`, `model_code.py`, `model_math.py`, `config.json`은 같은 폴더에 두어야 하고, `weights/`는 중단 모델 가중치 파일 바로 옆에 있어야 합니다. 폴더 구조를 바꾸지 마십시오. 다른 위치의 가중치를 쓰려면 환경변수 `MISSION4_WEIGHT_DIR`에 `weights` 폴더 경로를 지정합니다.

## **실행**

압축을 푼 폴더에서 실행합니다.

```sh
pip install -r requirements.txt

python inference.py --mission 4-2 \
    --audio_dir {wav 폴더} --label_dir {json 폴더} \
    --ckpt_path ./stopper_lag23_seed678.pt \
    --output ./outputs/mission4-2.csv --device cuda
```

`--device cuda|cpu`를 지정할 수 있습니다. 속도를 위해 `--device cuda`로 GPU(A100 권장)에서 실행하는 것을 권장합니다. CPU로도 실행되지만 시간이 오래 걸립니다. `--limit N`으로 앞 N건만 돌려 볼 수 있습니다.

출력은 `label_file,halt_step,symptom` 형식의 CSV이며 통화마다 한 행입니다. 증상이 여러 개면 세미콜론(`;`)으로 잇습니다.

## **환경**

* Python 3.11 이상 (테스트: Python 3.13)  
* 패키지: numpy 2.4.6, torch 2.14.1, transformers 5.22.1, tokenizers 0.23.3, huggingface-hub 1.33.0, soundfile 0.14.0, scipy 1.16.3, tqdm 4.67.3  
* 증상 모델의 토크나이저와 설정은 `weights/<모델 이름>/assets`가 있으면 그것을 쓰고, 없으면 Hugging Face에서 가져옵니다.

## **동작 방식**

1. 매 발화마다 현재까지의 텍스트와 화자(`[119]`, `[신고자]`)를 이어 붙여 증상 분류 모델 6개에 입력합니다. 오디오는 사용하지 않습니다.  
   1. 모델: `klue_roberta_w3`, `klue_roberta_asl`, `klue_roberta_asl_s43`, `kcelectra_v2_asl`, `koelectra_small_sw2`, `lyb_large_early4`(klue/roberta-large)  
   2. `klue_roberta_asl`은 원문, 첫 발화를 뺀 입력, dropout을 켠 추론 3회까지 5개 확률을 평균합니다.  
2. 모델별 확률을 온도로 보정한 로짓으로 바꿔 평균하고, 기본 판정 기준 0.5로 증상을 정합니다.  
3. 5번째 발화부터 현재 확률과 직전 1\~3발화 대비 변화, 모델 간 편차 등 46개 특징을 중단 네트워크(MLP 3개 평균)에 넣어 "더 들었을 때의 기대 이득"을 예측합니다.  
4. 기대 이득이 기준 이하이면 중단합니다. 기준은 기본 증상 수에 따라 1개 0.084, 2개 0.088, 3개 이상 0.096입니다.  
5. 중단할 때 구토·오심·전신쇠약은 모델별 확률을 보고 한 번 더 보완합니다.  
6. 끝까지 중단하지 않으면 마지막 발화에서 현재 증상 목록을 냅니다.

대화의 전체 길이는 어디에서도 사용하지 않습니다. 중단 모델 파일은 해시(SHA-256)를 확인한 뒤 읽습니다.

## **결과**

원본 발화부터 순서대로 추론하고 공식 `score.py`로 채점한 Validation 3,640통화의 점수는 0.508790636입니다(Macro F1 0.6198 × 평균 조기판단력 0.8209). 자세한 결과는 결과 정리 PPT에 있습니다.

새 가상환경에 `requirements.txt`만 설치하고 인터넷 없이 실제 Validation 20통화로 위 명령을 실행해, 오류 없이 끝나고 모든 통화에 증상이 출력되는 것을 확인했습니다(GPU).

## **학습 기록**

학습 코드와 실행 기록은 `train/`의 노트북과 `train/README.md`에 있습니다.

&nbsp;