import argparse
import gc
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch

from scipy.special import expit
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer
)


LABEL_NAMES = [
    "고열",
    "구토",
    "두통",
    "복통",
    "어지러움",
    "열상",
    "오심",
    "전신쇠약",
    "호흡곤란"
]

DECISION_THRESHOLD = 0.5


def build_dialogue_text(label_data):
    """JSON 발화를 시간순으로 정렬해 하나의 텍스트로 만든다."""

    utterances = label_data.get(
        "utterances",
        []
    )

    utterances = sorted(
        utterances,
        key=lambda utterance: (
            utterance.get("startAt", 0)
        )
    )

    texts = []

    for utterance in utterances:
        text = str(
            utterance.get("text", "")
        ).strip()

        if text:
            texts.append(text)

    return " ".join(texts)


def load_input_data(label_dir):
    """입력 폴더의 JSON 파일을 읽는다."""

    json_paths = sorted(
        glob.glob(
            os.path.join(
                label_dir,
                "**",
                "*.json"
            ),
            recursive=True
        )
    )

    if not json_paths:
        raise FileNotFoundError(
            "JSON 파일을 찾을 수 없습니다: "
            f"{label_dir}"
        )

    label_files = []
    dialogue_texts = []

    for json_path in json_paths:
        with open(
            json_path,
            "r",
            encoding="utf-8"
        ) as file:
            label_data = json.load(file)

        label_files.append(
            os.path.basename(json_path)
        )

        dialogue_texts.append(
            build_dialogue_text(label_data)
        )

    return label_files, dialogue_texts


def find_directory(
    root_dir,
    candidate_names,
    required_files
):
    """후보 폴더 중 필수 파일이 존재하는 폴더를 찾는다."""

    for candidate_name in candidate_names:
        candidate_path = os.path.join(
            root_dir,
            candidate_name
        )

        if not os.path.isdir(candidate_path):
            continue

        if all(
            os.path.exists(
                os.path.join(
                    candidate_path,
                    required_file
                )
            )
            for required_file in required_files
        ):
            return candidate_path

    raise FileNotFoundError(
        "필요한 모델 폴더를 찾을 수 없습니다.\n"
        f"기준 폴더: {root_dir}\n"
        f"후보: {candidate_names}"
    )


def find_model_directory(
    root_dir,
    candidate_names
):
    """Transformers 모델 가중치가 있는 폴더를 찾는다."""

    for candidate_name in candidate_names:
        candidate_path = os.path.join(
            root_dir,
            candidate_name
        )

        config_path = os.path.join(
            candidate_path,
            "config.json"
        )

        safetensors_path = os.path.join(
            candidate_path,
            "model.safetensors"
        )

        pytorch_path = os.path.join(
            candidate_path,
            "pytorch_model.bin"
        )

        if (
            os.path.exists(config_path)
            and (
                os.path.exists(safetensors_path)
                or os.path.exists(pytorch_path)
            )
        ):
            return candidate_path

    raise FileNotFoundError(
        "Transformers 모델 가중치를 "
        "찾을 수 없습니다.\n"
        f"기준 폴더: {root_dir}\n"
        f"후보: {candidate_names}"
    )


def resolve_artifact_paths(ckpt_root):
    """최종 제출 폴더 안의 모델과 설정 파일을 찾는다."""

    if not os.path.isdir(ckpt_root):
        raise FileNotFoundError(
            f"체크포인트 폴더가 없습니다: "
            f"{ckpt_root}"
        )

    small_dir = find_model_directory(
        ckpt_root,
        [
            "klue_small",
            "klue_roberta_small_fixed05_yeongeun_best"
        ]
    )

    rdrop_dir = find_model_directory(
        ckpt_root,
        [
            "klue_rdrop",
            "klue_roberta_small_rdrop_yeongeun_best"
        ]
    )

    hybrid_dir = find_model_directory(
        ckpt_root,
        [
            "klue_hybrid",
            "klue_roberta_small_bce_softf1_v4_best",
            "klue_roberta_small_bce_softf1_v4_yeongeun_best"
        ]
    )

    svc_dir = find_directory(
        ckpt_root,
        [
            "linearsvc",
            "tfidf_linearsvc_fixed05_yeongeun"
        ],
        [
            "tfidf_vectorizer.joblib",
            "linearsvc_model.joblib"
        ]
    )

    ensemble_dir = find_directory(
        ckpt_root,
        [
            "ensemble",
            "ensemble_fixed05_yeongeun"
        ],
        [
            "ensemble_info.json",
            "hard_selection_models.json"
        ]
    )

    return {
        "klue_small": small_dir,
        "klue_rdrop": rdrop_dir,
        "klue_hybrid": hybrid_dir,
        "linearsvc": svc_dir,
        "ensemble": ensemble_dir
    }


def predict_transformer(
    model_dir,
    texts,
    device,
    batch_size
):
    """로컬 Transformers 모델로 확률을 생성한다."""

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        use_fast=True
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            model_dir,
            local_files_only=True
        )
    )

    model.to(device)
    model.eval()

    probability_batches = []

    for start_index in range(
        0,
        len(texts),
        batch_size
    ):
        batch_texts = texts[
            start_index:
            start_index + batch_size
        ]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(**encoded)

            probabilities = torch.sigmoid(
                outputs.logits
            )

        probability_batches.append(
            probabilities
            .detach()
            .cpu()
            .numpy()
        )

    all_probabilities = np.concatenate(
        probability_batches,
        axis=0
    )

    del model
    del tokenizer

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return all_probabilities


def predict_linearsvc(
    model_dir,
    texts
):
    """LinearSVC decision score를 sigmoid 값으로 변환한다."""

    vectorizer_path = os.path.join(
        model_dir,
        "tfidf_vectorizer.joblib"
    )

    model_path = os.path.join(
        model_dir,
        "linearsvc_model.joblib"
    )

    vectorizer = joblib.load(
        vectorizer_path
    )

    model = joblib.load(
        model_path
    )

    features = vectorizer.transform(
        texts
    )

    decision_scores = model.decision_function(
        features
    )

    probabilities = expit(
        np.asarray(decision_scores)
    )

    return probabilities


def load_ensemble_information(
    ensemble_dir
):
    """내부 dev에서 확정한 앙상블 정보를 불러온다."""

    ensemble_info_path = os.path.join(
        ensemble_dir,
        "ensemble_info.json"
    )

    hard_selection_path = os.path.join(
        ensemble_dir,
        "hard_selection_models.json"
    )

    with open(
        ensemble_info_path,
        "r",
        encoding="utf-8"
    ) as file:
        ensemble_info = json.load(file)

    with open(
        hard_selection_path,
        "r",
        encoding="utf-8"
    ) as file:
        hard_selection_info = json.load(file)

    weights = ensemble_info["weights"]

    hard_selection = hard_selection_info[
        "selected_model_by_label"
    ]

    saved_threshold = float(
        ensemble_info.get(
            "decision_threshold",
            0.5
        )
    )

    if saved_threshold != 0.5:
        raise ValueError(
            "저장된 Decision Threshold가 "
            "0.5가 아닙니다."
        )

    return weights, hard_selection


def build_hard_selection_probabilities(
    model_probabilities,
    hard_selection
):
    """증상별로 내부 dev에서 선택된 모델 확률을 사용한다."""

    sample_count = next(
        iter(model_probabilities.values())
    ).shape[0]

    hard_probabilities = np.zeros(
        (
            sample_count,
            len(LABEL_NAMES)
        ),
        dtype=np.float32
    )

    for label_index, label_name in enumerate(
        LABEL_NAMES
    ):
        selected_model = hard_selection[
            label_name
        ]

        if selected_model not in model_probabilities:
            raise KeyError(
                f"{label_name}에 선택된 모델을 "
                f"찾을 수 없습니다: "
                f"{selected_model}"
            )

        hard_probabilities[:, label_index] = (
            model_probabilities[
                selected_model
            ][:, label_index]
        )

    return hard_probabilities


def combine_probabilities(
    model_probabilities,
    weights
):
    """저장된 그리디 앙상블 가중치를 적용한다."""

    first_probability = next(
        iter(model_probabilities.values())
    )

    final_probabilities = np.zeros_like(
        first_probability,
        dtype=np.float32
    )

    for model_name, weight in weights.items():
        if model_name not in model_probabilities:
            raise KeyError(
                "앙상블에 필요한 모델 확률이 "
                f"없습니다: {model_name}"
            )

        final_probabilities += (
            float(weight)
            * model_probabilities[
                model_name
            ]
        )

    return final_probabilities


def multihot_to_string(vector):
    """0/1 예측을 증상 문자열로 변환한다."""

    symptoms = [
        LABEL_NAMES[index]
        for index, value in enumerate(vector)
        if value == 1
    ]

    return "|".join(symptoms)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Mission 3 규정 준수 "
            "다중 라벨 증상 예측"
        )
    )

    parser.add_argument(
        "--audio_dir",
        required=False,
        default=None
    )

    parser.add_argument(
        "--label_dir",
        required=True
    )

    parser.add_argument(
        "--ckpt_path",
        required=True,
        help="최종 모델 폴더의 최상위 경로"
    )

    parser.add_argument(
        "--output",
        required=True
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("사용 장치:", device)
    print(
        "Decision Threshold:",
        DECISION_THRESHOLD
    )

    artifact_paths = resolve_artifact_paths(
        args.ckpt_path
    )

    print("\n=== 모델 경로 ===")

    for name, path in artifact_paths.items():
        print(name, ":", path)

    label_files, dialogue_texts = (
        load_input_data(
            args.label_dir
        )
    )

    print(
        "\n입력 JSON:",
        len(label_files),
        "건"
    )

    probabilities = {}

    print("\nKLUE-small 예측 중...")
    probabilities["klue_small"] = (
        predict_transformer(
            artifact_paths["klue_small"],
            dialogue_texts,
            device,
            args.batch_size
        )
    )

    print("\nR-Drop 예측 중...")
    probabilities["klue_rdrop"] = (
        predict_transformer(
            artifact_paths["klue_rdrop"],
            dialogue_texts,
            device,
            args.batch_size
        )
    )

    print("\nHybrid Loss 예측 중...")
    probabilities["klue_hybrid"] = (
        predict_transformer(
            artifact_paths["klue_hybrid"],
            dialogue_texts,
            device,
            args.batch_size
        )
    )

    print("\nLinearSVC 예측 중...")
    probabilities["linearsvc"] = (
        predict_linearsvc(
            artifact_paths["linearsvc"],
            dialogue_texts
        )
    )

    weights, hard_selection = (
        load_ensemble_information(
            artifact_paths["ensemble"]
        )
    )

    probabilities["hard_selection"] = (
        build_hard_selection_probabilities(
            probabilities,
            hard_selection
        )
    )

    final_probabilities = (
        combine_probabilities(
            probabilities,
            weights
        )
    )

    # 대회 규정: 모든 클래스 0.5 고정
    predictions = (
        final_probabilities
        >= DECISION_THRESHOLD
    ).astype(np.int8)

    symptom_strings = [
        multihot_to_string(vector)
        for vector in predictions
    ]

    output_df = pd.DataFrame({
        "label_file": label_files,
        "symptom_str": symptom_strings
    })

    output_directory = os.path.dirname(
        os.path.abspath(args.output)
    )

    os.makedirs(
        output_directory,
        exist_ok=True
    )

    output_df.to_csv(
        args.output,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== 예측 완료 ===")
    print("앙상블 가중치:", weights)
    print("출력 경로:", args.output)
    print("출력 건수:", len(output_df))


if __name__ == "__main__":
    main()