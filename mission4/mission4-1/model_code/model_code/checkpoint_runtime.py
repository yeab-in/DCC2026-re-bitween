"""통합 체크포인트 하나에서 로컬 모델을 복원하고 증상별 확률을 결합합니다."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np
import torch

CLASSES = [
    "고열", "구토", "두통", "복통", "어지러움",
    "열상", "오심", "전신쇠약", "호흡곤란",
]

class Ensemble:
    def __init__(self, checkpoint_path, device="cuda:0"):
        path = Path(checkpoint_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"통합 가중치 파일 없음: {path}")

        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU가 필요합니다.")

        # 두 개의 14B 모델과 나머지 모델을 동시에 유지하는 구성
        memory = torch.cuda.get_device_properties(self.device).total_memory
        if memory < 38 * 1024**3:
            raise RuntimeError(
                "현재 제출 구성의 실제 로딩 테스트에는 "
                "GPU 메모리 38 GiB 이상이 필요합니다. "
                "A100 40GB/80GB 등에서 실행해 주세요."
            )

        # 네트워크에서 모델을 받지 않고 제출 가중치만 사용
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        print("통합 체크포인트 확인 중…", flush=True)
        package = torch.load(
            str(path), map_location="cpu",
            weights_only=True, mmap=True,
        )
        if package.get("format") != "rebitween-file-checkpoint-v1":
            raise ValueError("지원하지 않는 통합 체크포인트 형식입니다.")

        config = package["config"]
        if config["classes"] != CLASSES:
            raise ValueError("증상 순서가 다릅니다.")
        if config["threshold"] != 0.5:
            raise ValueError("판정 임계값은 0.5여야 합니다.")

        self.classes = CLASSES
        self.weights = np.asarray(config["class_weights"], dtype=np.float64)
        if (
            self.weights.shape != (9, 5)
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
            or not np.allclose(self.weights.sum(1), 1)
        ):
            raise ValueError("증상별 비중이 올바르지 않습니다.")

        if len(config["members"]) != 5:
            raise ValueError("모델은 5개여야 합니다.")

        files = package["files"]
        sizes = package["file_sizes"]
        if set(files) != set(sizes):
            raise ValueError("파일 목록이 일치하지 않습니다.")

        # 한 체크포인트 안의 파일을 실행용 로컬 캐시에 자동 복원
        # 심사자가 별도 압축 해제 셀을 실행할 필요가 없음
        stat = path.stat()
        identity = hashlib.sha256(
            f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode()
        ).hexdigest()[:24]
        root = (
            Path(tempfile.gettempdir())
            / "rebitween_checkpoint_cache" / identity
        )
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "complete.json"

        def safe_path(name):
            relative = PurePosixPath(name)
            if (
                not name
                or relative.is_absolute()
                or ".." in relative.parts
                or "\\" in name
                or ":" in name
            ):
                raise ValueError("잘못된 체크포인트 내부 경로")
            return root.joinpath(*relative.parts)

        for name, tensor in files.items():
            safe_path(name)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.uint8
                or tensor.ndim != 1
                or tensor.numel() != sizes[name]
            ):
                raise ValueError(f"파일 데이터 오류: {name}")

        cached = False
        if marker.is_file():
            try:
                cached = (
                    json.loads(marker.read_text(encoding="utf-8")) == sizes
                    and all(
                        safe_path(name).is_file()
                        and safe_path(name).stat().st_size == size
                        for name, size in sizes.items()
                    )
                )
            except (OSError, ValueError):
                cached = False

        if not cached:
            required = sum(sizes.values())
            if shutil.disk_usage(root).free < required + 1024**3:
                raise RuntimeError(
                    "통합 가중치 자동 복원용 임시 디스크가 부족합니다."
                )

            for number, (name, tensor) in enumerate(files.items(), 1):
                target = safe_path(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".partial")

                print(
                    f"가중치 자동 복원 {number}/{len(files)}: {name}",
                    flush=True,
                )
                # 전체 파일을 별도의 RAM 배열로 복사하지 않고 나눠 기록
                with temporary.open("wb") as output:
                    for start in range(0, tensor.numel(), 8 * 1024**2):
                        block = tensor[start:start + 8 * 1024**2].numpy()
                        output.write(memoryview(block))

                if temporary.stat().st_size != sizes[name]:
                    raise RuntimeError(f"가중치 복원 실패: {name}")
                temporary.replace(target)

            marker.write_text(
                json.dumps(sizes, sort_keys=True),
                encoding="utf-8",
            )
        else:
            print("기존 로컬 가중치 캐시 재사용", flush=True)

        members_config = config["members"]
        self.cache_root = root
        del tensor, files, package

        from .members import KINDS

        self.members = []
        for item in members_config:
            if item["kind"] not in KINDS:
                raise ValueError("알 수 없는 모델 종류")
            weights_path = safe_path(item["weights"])
            base_path = safe_path(item["pretrained"])
            if not weights_path.is_file() or not base_path.is_dir():
                raise FileNotFoundError(item["name"])

            print("모델 로딩:", item["name"], flush=True)
            member = KINDS[item["kind"]](
                str(weights_path), str(base_path), self.device
            )
            self.members.append(member)

        print("다섯 모델 로딩 완료", flush=True)

    def reset(self):
        for member in self.members:
            member.reset()

    @torch.inference_mode()
    def step_probs(self, utt):
        probabilities = []
        for member in self.members:
            value = np.asarray(member.step(utt), dtype=np.float64)
            if (
                value.shape != (9,)
                or not np.isfinite(value).all()
                or ((value < 0) | (value > 1)).any()
            ):
                raise ValueError("모델 출력 확률 오류")
            probabilities.append(value)

        return np.einsum(
            "cm,mc->c",
            self.weights,
            np.stack(probabilities),
        )
