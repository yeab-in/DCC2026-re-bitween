# 효율 정보 (Mission 3)

| 항목 | 값 |
|---|---|
| 앙상블 구성 | KcELECTRA 3 + KLUE-RoBERTa 2 (large 1, base 1) + Qwen2.5 LoRA 4 (3B 2, 1.5B 2) |
| 체크포인트에 저장된 총 파라미터 | 5.56 B (Qwen base는 3B/1.5B 각 1벌 공유) |
| 추론 시 활성 파라미터 (9개 모델 합) | 10.19 B |
| 체크포인트 크기 | 13.03 GB |
| Validation 3,640건 전체 실행 시간 (T4) | 37.8 분 (약 0.62 초/건). 프로세스 시작·체크포인트 열기 포함, 체크포인트를 Drive에서 직접 로딩 |
| 그중 inference.py가 출력하는 [TIME] (T4) | 34.8 분 (2085.1 초). 모델별 복원 시간 포함 |
| Validation 3,640건 실행 시간 (L4) | 20.8 분 (약 0.34 초/건). [TIME] 15.5 분 (928.7 초, 모델 복원 포함), macro F1 0.6727, NVIDIA L4 |
| GPU 종류에 따른 차이 | T4와 L4의 예측은 3,640건 중 1건이 다르며(Qwen fp16 계산 차이), macro F1은 두 GPU 모두 0.6727입니다. results/ 의 예측과 클래스별 F1은 T4 실행 기준입니다. |
| 측정에 쓴 GPU | Tesla T4 (15360 MiB), NVIDIA L4 |
| 배치 크기 / 정밀도 | batch_size 16 (기본값) / 인코더: fp32 (--half 미사용) / Qwen: GPU fp16, CPU fp32 |
| max_length | 512 |
| Decision Threshold | 0.5 (모든 클래스 고정) |
