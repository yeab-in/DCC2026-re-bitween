"""정답이 있는 JSONL에서 전체 미션 점수 기준으로 증상별 비중을 탐색합니다."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_predictions import CLASSES, MODELS, load_bank, blend, save_predictions

def main():
    parser = argparse.ArgumentParser(description="증상별 모델 비중 탐색")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--labels", required=True, help="검증 JSONL 파일")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    reference, bank = load_bank(args.bundle)

    labels = {}
    with open(args.labels, encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                key = item["label_file"]
                if key in labels:
                    raise ValueError(f"정답 통화가 중복됩니다: {key}")
                labels[key] = item

    call_index, call_names = pd.factorize(reference["label_file"], sort=False)
    lengths = np.bincount(call_index)
    call_truth = []
    expected_names, expected_steps = [], []

    for name in call_names:
        item = labels[name]
        count = len(item["utterances"])
        call_truth.append([c in item["labels"] for c in CLASSES])
        expected_names.extend([name] * count)
        expected_steps.extend(range(1, count + 1))

    expected = pd.MultiIndex.from_arrays(
        [expected_names, expected_steps], names=["label_file", "step"]
    )
    actual = pd.MultiIndex.from_frame(reference[["label_file", "step"]])
    if not actual.equals(expected):
        raise ValueError("정답과 확률 파일의 통화·발화 순서가 다릅니다.")

    truth = np.asarray(call_truth, dtype=bool)[call_index]
    row_weights = 1.0 / lengths[call_index] / len(call_names)

    def score(hits, unions):
        ratios = np.divide(
            hits, unions, out=np.zeros(len(unions), dtype=np.float64),
            where=unions != 0
        )
        return float(np.dot(ratios, row_weights))

    weights = np.tile(np.array([32, 29, 39, 0, 0]), (len(CLASSES), 1))
    prediction = blend(bank, weights / 100) >= 0.5
    hits = (prediction & truth).sum(axis=1)
    unions = (prediction | truth).sum(axis=1)
    start_score = current_score = score(hits, unions)

    print(f"탐색 시작 점수: {start_score:.6f}", flush=True)

    for amount in [10, 5, 2, 1]:
        for sweep in range(1, 4):
            sweep_start = current_score

            for column, symptom in enumerate(CLASSES):
                old_weights = weights[column].copy()
                old_bits = prediction[:, column].copy()
                target = truth[:, column]
                other_hits = hits - (old_bits & target).astype(int)
                other_unions = unions - (old_bits | target).astype(int)

                candidates = {tuple(old_weights)}
                for donor in range(len(MODELS)):
                    if old_weights[donor] < amount:
                        continue
                    for receiver in range(len(MODELS)):
                        if donor == receiver:
                            continue
                        candidate = old_weights.copy()
                        candidate[donor] -= amount
                        candidate[receiver] += amount
                        candidates.add(tuple(candidate))

                for member in range(len(MODELS)):
                    candidate = np.zeros(len(MODELS), dtype=int)
                    candidate[member] = 100
                    candidates.add(tuple(candidate))

                best_score = current_score
                best_weights, best_bits = old_weights, old_bits

                for candidate in sorted(candidates):
                    probability = np.zeros(len(reference), dtype=np.float64)
                    for member, value in enumerate(candidate):
                        if value:
                            probability += (
                                value / 100 * bank[member, :, column]
                            )
                    bits = probability >= 0.5
                    value = score(
                        other_hits + (bits & target).astype(int),
                        other_unions + (bits | target).astype(int)
                    )
                    if value > best_score + 1e-12:
                        best_score = value
                        best_weights = np.array(candidate)
                        best_bits = bits.copy()

                weights[column] = best_weights
                prediction[:, column] = best_bits
                hits = other_hits + (best_bits & target).astype(int)
                unions = other_unions + (best_bits | target).astype(int)
                current_score = best_score
                print(
                    f"{amount}% 이동 / {sweep}회 / {symptom}"
                    f" → {current_score:.6f}", flush=True
                )

            if current_score <= sweep_start + 1e-12:
                break

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "평가데이터": "사용자가 지정한 정답 JSONL",
        "임계값": 0.5,
        "시작점수": start_score,
        "현재점수": current_score,
        "증상별비중": {
            c: {m: int(v) / 100 for m, v in zip(MODELS, row)}
            for c, row in zip(CLASSES, weights)
        }
    }
    (output / "class_weights.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 탐색에서 확정된 판정을 그대로 저장
    frame = reference.copy()
    frame["symptom"] = [
        ";".join(c for c, selected in zip(CLASSES, row) if selected)
        for row in prediction
    ]
    frame.to_csv(output / "mission4-1.csv", index=False, encoding="utf-8")
    print(f"탐색 종료: {current_score:.6f}", flush=True)

if __name__ == "__main__":
    main()
