"""최종 모델의 저장 확률에 고정 비중을 적용하고 대회 제공 코드로 채점합니다."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


EXCLUDED = {
    "651e4f2166d8da7dcba97202_20220806.json",
    "651e4aaacb7c8f4a6a1ff901_20220501.json",
}


def existing_path(value):
    path = Path(value).expanduser()
    if path.exists():
        return path
    if path.parent.is_dir():
        matches = [p for p in path.parent.iterdir()
                   if unicodedata.normalize("NFC", p.name)
                   == unicodedata.normalize("NFC", path.name)]
        if len(matches) == 1:
            return matches[0]
    raise FileNotFoundError(f"파일을 찾지 못했습니다: {path}")


def load_bank(bundle, config):
    reference, key, bank = None, None, []
    columns = ["p_" + name for name in config["classes"]]
    with ZipFile(bundle) as archive:
        for name, folder in config["models"].items():
            member = f"jeongran2/probs/{folder}/test_probs_best.csv"
            with archive.open(member) as stream:
                frame = pd.read_csv(stream)
            index = pd.MultiIndex.from_frame(frame[["label_file", "step"]])
            if not index.is_unique:
                raise ValueError(f"{name}: 통화·발화 번호 중복")
            if reference is None:
                reference = frame[["label_file", "step"]].copy()
                key = index
            if len(index) != len(key) or not key.isin(index).all():
                raise ValueError(f"{name}: 다른 모델과 평가 대상이 다릅니다.")
            values = frame.set_index(["label_file", "step"]).reindex(key)[columns].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f"{name}: 확률 값 오류")
            bank.append(values)
            print(f"{name}: 최종 모델 저장 확률 확인 완료", flush=True)
    return reference, np.stack(bank)


def load_labels(data_zip):
    labels = {}
    with ZipFile(data_zip) as archive:
        with archive.open("data/mission4/validation.jsonl") as stream:
            for raw in stream:
                if not raw.strip():
                    continue
                item = json.loads(raw.decode("utf-8-sig"))
                name = item["label_file"]
                if name in labels:
                    raise ValueError(f"정답 통화 중복: {name}")
                labels[name] = item
    return labels


def load_official(official_zip, directory):
    with ZipFile(official_zip) as archive:
        candidates = [n for n in archive.namelist()
                      if n.replace("\\", "/").split("/")[-1] == "score.py"
                      and not n.startswith("__MACOSX/")]
        if len(candidates) != 1:
            raise ValueError("대회 ZIP에서 score.py를 하나로 확인하지 못했습니다.")
        source = archive.read(candidates[0])
    path = Path(directory) / "score.py"
    path.write_bytes(source)
    module_name = "dcc_official_score_verification"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module, hashlib.sha256(source).hexdigest()


def evaluate(reference, probabilities, labels, classes, official, prediction_path):
    if set(classes) != set(official.SYMPTOM_CLASSES) or list(classes) != list(official.SYMPTOM_CLASSES):
        raise ValueError("대회 코드와 증상 순서가 다릅니다.")
    eligible = {name: row for name, row in labels.items()
                if name not in EXCLUDED and row["utterances"]
                and any(c in row["labels"] for c in classes)}
    if set(reference["label_file"]) != set(eligible):
        raise ValueError("제외 목록 적용 후 정답과 확률의 통화 목록이 다릅니다.")
    gold = {}
    for name, frame in reference.groupby("label_file", sort=False):
        row = eligible[name]
        utterances = row["utterances"]
        if not np.array_equal(np.sort(frame["step"].to_numpy()), np.arange(1, len(utterances) + 1)):
            raise ValueError(f"발화 누락 또는 번호 오류: {name}")
        gold[name] = official.GoldSample(
            name, [c for c in classes if c in row["labels"]], len(utterances),
            [str(u["text"]) for u in utterances],
            [int(u["speaker"]) for u in utterances]
        )
    result_frame = reference.copy()
    result_frame["symptom"] = [";".join(c for c, bit in zip(classes, row) if bit)
                               for row in probabilities >= 0.5]
    result_frame.to_csv(prediction_path, index=False, encoding="utf-8")
    # 채점식을 수정하지 않고 대회에서 제공한 함수를 호출합니다.
    result = official.score_single("4-1", str(prediction_path), gold)
    if result["warnings"]:
        raise ValueError("공식 채점 경고: " + json.dumps(result["warnings"], ensure_ascii=False))
    return result, len(gold)


def main():
    parser = argparse.ArgumentParser(description="고정된 증상별 비중의 Validation 점수 재현")
    parser.add_argument("--bundle", required=True, help="정란님 4-1ensemble.zip")
    parser.add_argument("--data-zip", required=True, help="공통 mission4_text_data.zip")
    parser.add_argument("--official-zip", required=True, help="대회 참가자 공개용.zip")
    parser.add_argument("--weights", default=str(Path(__file__).with_name("class_weights.json")))
    parser.add_argument("--output-dir", default="outputs/score_verification")
    args = parser.parse_args()
    config = json.loads(existing_path(args.weights).read_text(encoding="utf-8"))
    weights = np.asarray(config["class_weights"], dtype=np.float64)
    if (float(config["threshold"]) != 0.5 or weights.shape != (9, 5)
            or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.allclose(weights.sum(1), 1)):
        raise ValueError("비중 또는 임계값 설정이 올바르지 않습니다.")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference, bank = load_bank(existing_path(args.bundle), config)
    probabilities = np.einsum("cm,mnc->nc", weights, bank)
    labels = load_labels(existing_path(args.data_zip))
    with tempfile.TemporaryDirectory(prefix="dcc_score_") as directory:
        official, digest = load_official(existing_path(args.official_zip), directory)
        result, calls = evaluate(reference, probabilities, labels, config["classes"],
                                 official, output / "mission4-1.csv")
    report = {
        "평가방식": "최종 모델의 저장 확률 결합, 실제 모델 추론 아님",
        "평가데이터": "공식 Validation",
        "비중선택데이터": config["selection_data"],
        "score": result["score"], "통화수": calls, "발화수": len(reference),
        "판정임계값": 0.5, "비중탐색": False,
        "제외통화": sorted(set(labels) & EXCLUDED),
        "공식채점코드sha256": digest,
        "기대점수": config["expected_score"],
        "기대점수재현": abs(result["score"] - config["expected_score"]) < 0.000002,
        "모델폴더": config["models"], "warnings": result["warnings"]
    }
    (output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n평가 대상: {calls:,}통화 / {len(reference):,}발화")
    print(f"Validation A: {result['score']:.8f}")
    print(f"공식 출력 형식: {result['score']:.4f}")
    print("추가 학습·모델 추론·비중 탐색 없이 고정 설정으로 평가했습니다.")
    print(f"기대점수 재현 여부: {report['기대점수재현']}")
    print(f"결과 위치: {output.resolve()}")


if __name__ == "__main__":
    main()
