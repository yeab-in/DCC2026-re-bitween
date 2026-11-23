"""Mission 4 텍스트 학습 데이터 구성: 텍스트 팀 JSONL -> 제외 통화 제거본.

처리 순서
1. 텍스트 팀 train.jsonl -> train.jsonl (학습), dev.jsonl -> dev.jsonl (early stopping·튜닝).
   두 파일 모두 Training 폴더에서 통화 단위로 나눈 것이다.
2. validation.jsonl은 최종 테스트 전용으로 그대로 옮긴다 (2026-11-04 사용자 결정: 학습·튜닝에 쓰지 않는다).
3. train_full.jsonl(train+dev)은 Training 전체 특징 추출용으로 유지한다.
4. excluded_calls.csv에 있는 통화(label_file 기준)를 모든 파일에서 제거한다.
원본(텍스트 팀 data 폴더)은 수정하지 않는다.

사용 예
    python tools/build_text_data.py --src //imsnas/homes/개인공간/강정란/Mission4/data \
        --exclude share/mission4_audio_preprocess/excluded_calls.csv --out prepared/text
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def load_excluded(path: Path) -> set:
    with open(path, encoding="utf-8") as f:
        return {row["label_file"] for row in csv.DictReader(f)}


def filter_jsonl(srcs: list, dst: Path, excluded: set) -> dict:
    """srcs를 순서대로 읽어 excluded 통화를 뺀 뒤 dst에 쓴다. 통계를 반환한다."""
    kept, dropped = 0, []
    h = hashlib.sha256()
    with open(dst, "w", encoding="utf-8", newline="\n") as out:
        for src in srcs:
            with open(src, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if rec["label_file"] in excluded:
                        dropped.append(rec["label_file"])
                        continue
                    out.write(line if line.endswith("\n") else line + "\n")
                    h.update(line.encode("utf-8"))
                    kept += 1
    return {"calls": kept, "dropped": dropped, "sha256": h.hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    excluded = load_excluded(args.exclude)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "excluded_list": sorted(excluded),
        "train": filter_jsonl([args.src / "train.jsonl"], args.out / "train.jsonl", excluded),
        "dev": filter_jsonl([args.src / "dev.jsonl"], args.out / "dev.jsonl", excluded),
        "train_full": filter_jsonl([args.src / "train.jsonl", args.src / "dev.jsonl"], args.out / "train_full.jsonl", excluded),
        "validation": filter_jsonl([args.src / "validation.jsonl"], args.out / "validation.jsonl", excluded),
    }
    with open(args.out / "build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
