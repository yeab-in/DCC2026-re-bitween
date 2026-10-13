"""미션 1: 로컬 체크포인트에서 Wav2Vec2 성별 분류 모델 불러오기."""

from pathlib import Path
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForSequenceClassification


def load_model(checkpoint_path, device):
    """인터넷 다운로드 없이 제출된 설정과 가중치만 사용합니다."""
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    # 제출자가 생성한 신뢰할 수 있는 체크포인트만 사용합니다.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    required = {"model_config", "model_state_dict", "preprocessing"}
    missing = required - set(checkpoint)

    if missing:
        raise ValueError(f"체크포인트에 필요한 항목이 없습니다: {missing}")

    preprocessing = checkpoint["preprocessing"]

    if preprocessing["label_to_id"] != {"F": 0, "M": 1}:
        raise ValueError("성별 클래스 순서가 예상과 다릅니다.")

    config = Wav2Vec2Config.from_dict(checkpoint["model_config"])
    model = Wav2Vec2ForSequenceClassification(config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)
    model.eval()

    return model, preprocessing
