"""저장된 모델 확률에 증상별 비중을 적용해 제출 규격 CSV를 생성합니다."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

CLASSES = [
    "고열", "구토", "두통", "복통", "어지러움",
    "열상", "오심", "전신쇠약", "호흡곤란"
]
MODELS = {
    "큐웬2.5": "final_qwen25_14b_a1_ema_ev4",
    "큐웬3": "final_qwen3_14b_a1_ema_ev4",
    "케이씨일렉트라": "final_kcelectra_labelattn_ema_awp_pw_kd05",
    "로버타": "final_klue_tapt_labelattn_ema_awp_kd05_rdrop1",
    "음성모델": "audio_probe_hubert_tapt2_r2_ema",
}

def load_bank(bundle):
    reference = None
    reference_index = None
    arrays = []
    with ZipFile(bundle) as archive:
        for name, folder in MODELS.items():
            member = f"jeongran2/probs/{folder}/test_probs_best.csv"
            with archive.open(member) as stream:
                frame = pd.read_csv(stream)

            index = pd.MultiIndex.from_frame(frame[["label_file", "step"]])
            if not index.is_unique:
                raise ValueError(f"{name}: 통화·발화 번호가 중복됩니다.")

            if reference is None:
                reference = frame[["label_file", "step"]].copy()
                reference_index = index

            if (
                len(index) != len(reference_index)
                or not reference_index.isin(index).all()
            ):
                raise ValueError(f"{name}: 평가 대상이 일치하지 않습니다.")

            values = (
                frame.set_index(["label_file", "step"])
                .reindex(reference_index)[["p_" + c for c in CLASSES]]
                .to_numpy(dtype=np.float64)
            )
            if (
                not np.isfinite(values).all()
                or ((values < 0) | (values > 1)).any()
            ):
                raise ValueError(f"{name}: 확률 값이 올바르지 않습니다.")
            arrays.append(values)
            print(f"{name} 확률 확인 완료", flush=True)

    return reference, np.stack(arrays)

def load_weights(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if float(config["임계값"]) != 0.5:
        raise ValueError("판정 임계값은 0.5여야 합니다.")
    weights = np.array([
        [config["증상별비중"][c].get(m, 0.0) for m in MODELS]
        for c in CLASSES
    ], dtype=np.float64)
    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(axis=1), 1.0)
    ):
        raise ValueError("증상별 비중이 올바르지 않습니다.")
    return config, weights

def blend(bank, weights):
    # 기존 실험과 같은 계산 순서로 확률을 합침
    return np.einsum("cm,mnc->nc", weights, bank)

def save_predictions(reference, probabilities, output):
    bits = probabilities >= 0.5
    frame = reference.copy()
    frame["symptom"] = [
        ";".join(c for c, selected in zip(CLASSES, row) if selected)
        for row in bits
    ]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8")
    print(f"예측 저장 완료: {len(frame):,}행 / {output}")

def main():
    parser = argparse.ArgumentParser(description="증상별 앙상블 예측 생성")
    parser.add_argument("--bundle", required=True, help="정란님 공유 압축 파일")
    parser.add_argument(
        "--weights",
        default=str(Path(__file__).with_name("class_weights.json"))
    )
    parser.add_argument("--output", required=True, help="결과 CSV 경로")
    args = parser.parse_args()

    reference, bank = load_bank(args.bundle)
    _, weights = load_weights(args.weights)
    save_predictions(reference, blend(bank, weights), args.output)

if __name__ == "__main__":
    main()
