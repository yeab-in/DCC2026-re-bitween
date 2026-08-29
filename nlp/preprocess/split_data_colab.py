"""
Mission 3 - Train/Validation Split
====================================
조건 (PDF 5페이지):
  - Training set으로는 서울 데이터만 사용
  - Validation 폴더 내 데이터는 학습에 사용 금지

전제: AI-hub 데이터는 이미 'Training' 폴더와 'Validation' 폴더로
      나뉘어 제공됩니다. 우리가 할 일은:
        1) Training 폴더 안에서 '서울' 주소인 것만 남기기
        2) Validation 폴더는 절대 학습에 섞지 않고 그대로 검증용으로만 사용

사용 예:
  python split_data.py \
      --train_label_dir ./data/Training/label \
      --val_label_dir ./data/Validation/label \
      --output_dir ./data/processed
"""

import argparse
import os
import pandas as pd

from preprocess import process_directory


def main():
    parser = argparse.ArgumentParser(description="Mission3 train/val split")
    parser.add_argument("--train_label_dir", required=True,
                         help="AI-hub Training 폴더 내 json 라벨 경로")
    parser.add_argument("--val_label_dir", required=True,
                         help="AI-hub Validation 폴더 내 json 라벨 경로")
    parser.add_argument("--output_dir", default="./processed",
                         help="결과 csv를 저장할 폴더")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1) Training 폴더 처리 후 서울 데이터만 필터링
    print("Training 폴더 처리 중...")
    train_records = process_directory(args.train_label_dir)
    train_df = pd.DataFrame(train_records)
    n_before = len(train_df)
    train_df = train_df[train_df["is_seoul"]].reset_index(drop=True)
    print(f"  전체 {n_before}건 중 서울 데이터 {len(train_df)}건만 training에 사용")

    # 2) Validation 폴더는 필터링 없이 그대로 (학습에는 사용하지 않음, 평가 전용)
    print("Validation 폴더 처리 중...")
    val_records = process_directory(args.val_label_dir)
    val_df = pd.DataFrame(val_records)
    print(f"  Validation {len(val_df)}건 (학습에 사용 안 함, 평가 전용)")

    # symptom 리스트를 문자열로 변환해서 저장 (나중에 eval.py에서 다시 파싱)
    for df in (train_df, val_df):
        df["symptom_str"] = df["symptom"].apply(lambda lst: "|".join(lst))

    train_path = os.path.join(args.output_dir, "train.csv")
    val_path = os.path.join(args.output_dir, "val.csv")
    train_df[["label_file", "text", "symptom_str"]].to_csv(
        train_path, index=False, encoding="utf-8-sig")
    val_df[["label_file", "text", "symptom_str"]].to_csv(
        val_path, index=False, encoding="utf-8-sig")

    print(f"\n완료:")
    print(f"  train.csv : {train_path} ({len(train_df)}건)")
    print(f"  val.csv   : {val_path} ({len(val_df)}건)")
    print("\n※ 팀원들은 train.csv로 학습하고, val.csv로 evaluate.py를 돌려서 macro F1을 비교하면 됩니다.")


if __name__ == "__main__":
    main()
