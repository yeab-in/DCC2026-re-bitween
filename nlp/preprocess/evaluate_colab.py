"""
================================================================================
Mission 3 - 공통 평가 스크립트 (Colab 셀 실행용, macro F1)
================================================================================

■ 이 코드가 하는 일 (한 줄 요약)
   정답(val.csv)과 예측 결과(pred.csv)를 비교해서, 9개 symptom 클래스별
   F1-score를 계산한 뒤 그 평균(macro F1)을 구한다.

■ 왜 필요한가
   팀원 3명이 각자 다른 모델(KoBERT / TF-IDF+RF / 임베딩+RF)로 실험하는데,
   "누구 모델이 더 좋은가"를 비교하려면 반드시 "같은 잣대"로 채점해야 한다.
   이 스크립트가 바로 그 공통 잣대이며, 3명 모두 이걸 그대로 써야 한다.

■ 계산 방식 (PDF 10페이지 예시와 100% 동일한 로직)
   1단계: 통화별 정답 symptom vs 예측 symptom 비교
   2단계: 클래스(예: '두통')별로 "이 통화에 이 증상이 있었나(1) 없었나(0)"로 이진화
   3단계: 클래스별로 TP(맞춘 것)/FP(잘못 예측한 것)/FN(놓친 것) 집계
          → Precision = TP/(TP+FP), Recall = TP/(TP+FN)
          → F1 = 2*Precision*Recall/(Precision+Recall)
   4단계: 9개 클래스의 F1을 단순 평균 = macro F1 (이게 최종 점수)

■ 팀원이 준비해야 할 것 (pred.csv 형식)
   컬럼: label_file, symptom_str
   - label_file: val.csv와 동일한 파일명 (매칭 기준이 되므로 정확히 같아야 함)
   - symptom_str: 본인 모델이 예측한 증상들을 '|'로 구분한 문자열
     예: "두통|복통"  (증상이 없다고 예측했으면 빈 문자열 "")

■ 사용 방법 (Colab 셀에서)
   1) 이 코드 셀 실행 → compute_macro_f1() 함수가 정의됨
   2) 본인의 pred.csv 파일 경로를 pred_path 변수에 지정
   3) 아래 실행 부분(맨 아래) 실행 → 클래스별 F1 + 최종 macro F1 출력
================================================================================
"""

import pandas as pd

# Mission 3에서 다루는 9개 symptom 클래스 (train.csv/val.csv와 동일한 기준)
TARGET_SYMPTOMS = [
    "고열", "구토", "두통", "복통", "어지러움",
    "열상", "오심", "전신쇠약", "호흡곤란",
]


def parse_symptom_str(s) -> set:
    """
    '두통|복통' 같은 파이프 구분 문자열을 파이썬 set으로 변환한다.
    set을 쓰는 이유: 아래에서 "이 클래스가 포함되어 있는가"를 확인할 때
    리스트보다 훨씬 빠르기 때문 (in 연산).

    결측치(NaN)나 빈 문자열("")은 "증상 없음"이므로 빈 set을 반환한다.
    """
    if pd.isna(s) or s == "":
        return set()
    return set(s.split("|"))


def compute_macro_f1(gt_df: pd.DataFrame, pred_df: pd.DataFrame,
                      key_col: str = "label_file",
                      symptom_col: str = "symptom_str") -> dict:
    """
    정답(gt_df)과 예측(pred_df)을 비교해서 클래스별 F1과 macro F1을 계산한다.

    Parameters
    ----------
    gt_df : pd.DataFrame
        정답 데이터. label_file, symptom_str 컬럼을 포함해야 함 (예: val.csv)
    pred_df : pd.DataFrame
        예측 데이터. gt_df와 동일한 컬럼 구조를 가져야 함
    key_col : str
        두 데이터를 매칭시킬 기준 컬럼명 (기본값: "label_file")
    symptom_col : str
        증상 문자열이 담긴 컬럼명 (기본값: "symptom_str")

    Returns
    -------
    dict
        {
            "per_class_f1": {클래스명: {precision, recall, f1, tp, fp, fn}, ...},
            "macro_f1": 최종 평균 점수(float)
        }
    """
    # ── 1단계: 정답과 예측을 label_file 기준으로 매칭(merge) ──
    # how="inner": 양쪽에 다 있는 label_file만 남김
    # suffixes: 같은 컬럼명(symptom_str)이 겹치므로 _gt / _pred로 구분해서 붙임
    merged = gt_df[[key_col, symptom_col]].merge(
        pred_df[[key_col, symptom_col]],
        on=key_col, suffixes=("_gt", "_pred"), how="inner"
    )

    # 매칭이 덜 됐다면(예측 파일에 빠진 항목이 있다면) 경고 출력
    if len(merged) != len(gt_df):
        print(f"[경고] 정답 {len(gt_df)}건 중 {len(merged)}건만 예측과 매칭됨. "
              f"label_file 값이 서로 똑같은 형식인지 확인하세요 "
              f"(예: 대소문자, 확장자 .json 포함 여부 등)")

    # 파이프 구분 문자열을 set으로 변환 (위 parse_symptom_str 함수 사용)
    merged["gt_set"] = merged[f"{symptom_col}_gt"].apply(parse_symptom_str)
    merged["pred_set"] = merged[f"{symptom_col}_pred"].apply(parse_symptom_str)

    # ── 2~3단계: 클래스별로 TP/FP/FN을 세고 F1 계산 ──
    per_class_f1 = {}
    for cls in TARGET_SYMPTOMS:
        tp = fp = fn = 0
        for _, row in merged.iterrows():
            in_gt = cls in row["gt_set"]      # 정답에 이 증상이 있었나?
            in_pred = cls in row["pred_set"]  # 모델이 이 증상을 예측했나?

            if in_gt and in_pred:
                tp += 1        # 실제로 있고, 맞게 예측함 → True Positive
            elif (not in_gt) and in_pred:
                fp += 1        # 실제로 없는데, 있다고 예측함 → False Positive
            elif in_gt and (not in_pred):
                fn += 1        # 실제로 있는데, 놓침 → False Negative
            # in_gt=False, in_pred=False인 경우는 True Negative인데
            # F1 계산에는 쓰이지 않으므로 세지 않는다.

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        per_class_f1[cls] = {
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
        }

    # ── 4단계: 9개 클래스 F1의 단순 평균 = macro F1 ──
    macro_f1 = sum(v["f1"] for v in per_class_f1.values()) / len(TARGET_SYMPTOMS)

    return {"per_class_f1": per_class_f1, "macro_f1": macro_f1}


def print_result(result: dict):
    """compute_macro_f1()의 결과를 보기 좋게 출력한다."""
    print("=== 클래스별 F1 ===")
    for cls, v in result["per_class_f1"].items():
        print(f"  {cls:8s} | P={v['precision']:.3f} R={v['recall']:.3f} "
              f"F1={v['f1']:.3f} (TP={v['tp']}, FP={v['fp']}, FN={v['fn']})")
    print(f"\n>>> Macro F1 = {result['macro_f1']:.4f}")


# ============================================================================
# 아래는 실제 사용 예시. 팀원 각자 pred_path만 본인 파일 경로로 바꿔서 실행하면 됨.
# ============================================================================

if __name__ == "__main__":
    gt_path = "/content/mission3_data/processed/val.csv"
    pred_path = "/content/mission3_data/processed/my_pred.csv"

    gt_df = pd.read_csv(gt_path)
    pred_df = pd.read_csv(pred_path)

    result = compute_macro_f1(gt_df, pred_df)
    print_result(result)
