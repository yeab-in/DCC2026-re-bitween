"""
================================================================================
Mission 3 - 데이터 전처리 코드 (preprocess.py)
================================================================================

■ 이 파일이 하는 일 (한 줄 요약)
   json 라벨링 파일 1개(통화 1건) → (통화 전체 대화 텍스트, 증상 리스트) 로 변환.

■ 왜 필요한가
   Mission 3의 입력은 "신고자+119대원의 대화 텍스트"이고 출력은 "환자 증상"이다.
   그런데 AI-hub 원본 json은 발화가 여러 개(utterances)로 쪼개져 있고,
   증상(symptom)도 우리가 다루는 9개 클래스 밖의 값이 섞여 있을 수 있다.
   이 파일은 원본 json을 "모델이 바로 학습/예측에 쓸 수 있는 깔끔한 형태"로
   가공하는 공통 전처리 로직이며, split_data.py / evaluate.py / inference.py
   가 전부 이 파일의 함수를 가져다 쓴다. (팀 전체가 공유하는 핵심 파일)

■ 실제 데이터 구조 (2026-08-29, train_labels 샘플 1건 직접 열어서 확인 완료)
{
  "_id": "651e5258be98814e96ca2e96",          # 통화(작업) 고유 id
  "audioPath": "20230925/Seoul/...wav",        # 원본 오디오 경로 (Mission3는 사용 안 함)
  "recordId": "df9085d6bd64e3fffd82",
  "status": 12,
  "startAt": 0,
  "endAt": 37920,
  "utterances": [                              # ⚠ PDF 예시는 'attendances'였지만
                                                #   실제 데이터는 'utterances' 였음!
    {
      "id": "wavesurfer_ukuq8h7a438",
      "startAt": 1564,                         # 이 발화가 시작되는 시각(ms)
      "endAt": 2982,                           # 이 발화가 끝나는 시각(ms)
      "text": "네 119입니다",                    # ★ Mission3 입력으로 쓸 수 있는 유일한 필드
      "speaker": 0                             # 0: 수보자(119대원), 1: 신고자
    },
    {"...": "다음 발화들이 이어짐 (순서대로 정렬되어 있다고 100% 보장은 안 되므로
              startAt 기준으로 우리가 다시 정렬한다)"}
  ],
  "mediaType": "Mobile",
  "gender": "M",
  "address": "서울특별시 강남구 역삼동",           # ★ 이 필드로 서울 데이터 여부 판단
  "disasterLarge": "구급",
  "disasterMedium": "질병(중증 외)",
  "urgencyLevel": "하",
  "sentiment": "중립",
  "symptom": ["복통"],                          # ★ Mission3의 정답(label). 9개 클래스 중 일부
  "triage": "잠재응급증상"
}

■ 만약 다른 대분류(구조/화재/기타) 데이터를 쓰게 되어 필드명이 달라진다면
   아래 "KEY_*" 상수 부분만 실제 필드명으로 고치면 나머지 코드는 그대로 작동한다.
   (지금은 '구급' 폴더 기준으로 검증 완료된 상태)
================================================================================
"""

import json
import glob
import os
from typing import Dict, List, Optional

# ──────────────────────────────────────────────────────────────────────────
# 실제 json의 key 이름을 여기 상수로 한 번에 모아둔다.
# → 나중에 필드명이 다른 데이터(예: 다른 대분류 폴더)를 쓰게 되어도
#   함수 내부 코드를 건드릴 필요 없이 이 부분만 고치면 된다.
# ──────────────────────────────────────────────────────────────────────────
KEY_ATTENDANCES = "utterances"   # 발화 리스트가 들어있는 최상위 key (검증 완료)
KEY_TEXT = "text"                # 발화 하나의 실제 텍스트
KEY_SPEAKER = "speaker"          # 화자 구분: 0=수보자(119대원), 1=신고자
KEY_START = "startAt"            # 발화 시작 시각(ms) - 발화 정렬 기준으로 사용
KEY_END = "endAt"                # 발화 종료 시각(ms) - 지금 로직에서는 직접 안 쓰지만 참고용
KEY_SYMPTOM = "symptom"          # 통화 최상위에 있는 환자 증상 리스트 (정답 라벨)
KEY_ADDRESS = "address"          # 통화 최상위에 있는 신고 주소 (서울 여부 판단용)

# ──────────────────────────────────────────────────────────────────────────
# Mission 3에서 다루는 9개 symptom 클래스 (PDF 9페이지에 명시된 값 그대로)
# 이 9개 외의 값(예: '찰과상', '기타통증' 등)은 filter_symptoms()에서 자동 제거된다.
# set으로 만든 이유: "in" 연산(포함 여부 확인)이 리스트보다 훨씬 빠르기 때문.
# ──────────────────────────────────────────────────────────────────────────
TARGET_SYMPTOMS = {
    "고열", "구토", "두통", "복통", "어지러움",
    "열상", "오심", "전신쇠약", "호흡곤란",
}


def load_label_json(json_path: str) -> Dict:
    """
    json 라벨 파일 1개를 읽어서 파이썬 dict로 반환하는 아주 단순한 함수.

    Parameters
    ----------
    json_path : str
        읽을 json 파일의 전체 경로 (예: "/content/mission3_data/train_labels/xxx.json")

    Returns
    -------
    Dict
        json 파일 내용을 그대로 담은 딕셔너리 (위 예시 구조와 동일)
    """
    # encoding="utf-8"을 반드시 명시해야 한글이 깨지지 않는다.
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_dialogue_text(label: Dict) -> str:
    """
    한 통화(label 하나)의 발화들(utterances)을 시간 순서대로 이어붙여서
    "하나의 대화 텍스트"로 만든다.

    ── 왜 정렬을 다시 하는가? ──
    원본 json의 utterances 리스트가 시간순으로 이미 정렬되어 있을 가능성이 높지만,
    100% 보장되지 않으므로 startAt 값을 기준으로 우리가 직접 한 번 더 정렬한다.
    (Mission2 조건에도 "발화의 순서 사용불가"라는 문구가 있는데, 이는 발화 '순서 정보
    자체'를 라벨처럼 쓰지 말라는 뜻이지, 대화를 시간순으로 배열하는 것과는 다른 이야기.
    Mission3는 대화 텍스트 자체가 입력이므로 시간순 배열이 맞다.)

    ── Mission3 조건 준수 사항 ──
    "전사 텍스트 외 라벨링데이터 사용 불가"라는 조건 때문에, 여기서는 오직
    text 필드만 뽑아서 이어붙이고 speaker(화자), gender(성별) 같은 다른 라벨은
    절대 이 함수의 반환값(모델 입력)에 섞이지 않도록 한다.

    Parameters
    ----------
    label : Dict
        load_label_json()으로 읽은 통화 1건의 전체 딕셔너리

    Returns
    -------
    str
        "네 119입니다 예, 수고 많으십니다... (중략)" 형태로 이어붙인 대화 전체 텍스트.
        발화가 하나도 없으면 빈 문자열("")을 반환한다.
    """
    # 1) utterances 리스트를 꺼낸다. 혹시 key가 아예 없는 이상 데이터라면
    #    KeyError 대신 빈 리스트를 반환하도록 .get()을 사용 (안전장치)
    utterances = label.get(KEY_ATTENDANCES, [])

    # 2) startAt(발화 시작 시각) 기준으로 오름차순 정렬
    #    → lambda u: u.get(KEY_START, 0) 는 "정렬 기준을 startAt 값으로 하겠다"는 뜻.
    #    혹시 개별 발화에 startAt이 없는 이상 케이스가 있어도 0으로 처리해 에러 방지.
    utterances_sorted = sorted(utterances, key=lambda u: u.get(KEY_START, 0))

    # 3) 정렬된 발화들에서 text만 뽑아 리스트로 만듦.
    #    .strip()으로 앞뒤 공백/개행 제거 (원본 데이터에 불필요한 공백이 섞여있을 수 있음)
    texts = [u.get(KEY_TEXT, "").strip() for u in utterances_sorted]

    # 4) 텍스트가 빈 문자열인 발화(예: 잡음만 있어서 전사가 안 된 구간)는 제거
    texts = [t for t in texts if t]

    # 5) 공백 한 칸으로 이어붙여서 하나의 문자열로 반환
    #    예: ["네 119입니다", "예, 수고 많으십니다"] → "네 119입니다 예, 수고 많으십니다"
    return " ".join(texts)


def filter_symptoms(raw_symptoms: Optional[List[str]]) -> List[str]:
    """
    symptom 리스트에서 지정된 9개 클래스 외의 값을 제거한다.

    ── PDF 9페이지 조건 그대로 구현 ──
    "데이터의 symptom list에 위 9개 이외의 symptom이 포함되어 있는 경우,
     해당 symptom은 평가 대상에서 제외하며, 전처리 과정에서 symptom list에서 제거
     (단, 샘플 전체를 제거하는 것이 아니라, target symptom 9개에 해당하지 않는
     label만 제외)"

    즉 예를 들어 raw_symptoms = ['두통', '찰과상'] 이 들어오면
    '찰과상'은 9개 클래스에 없으므로 제거되고 ['두통']만 남는다.
    raw_symptoms 전체가 9개 클래스 밖의 값들뿐이라면 결과는 빈 리스트([])가 되는데,
    이는 "증상 없음"으로 정상 처리되는 것이지 에러가 아니다.

    Parameters
    ----------
    raw_symptoms : Optional[List[str]]
        원본 json의 symptom 필드 값. None이거나 빈 리스트일 수도 있음.

    Returns
    -------
    List[str]
        9개 타겟 클래스 중 실제로 존재하는 것만 남긴 리스트.
    """
    # symptom 필드 자체가 없거나(None) 빈 리스트([])인 경우를 먼저 처리
    if not raw_symptoms:
        return []

    # 9개 클래스(TARGET_SYMPTOMS)에 포함된 것만 골라서 새 리스트로 반환
    # (list comprehension: "raw_symptoms를 순회하면서 s가 TARGET_SYMPTOMS 안에 있으면 남긴다")
    return [s for s in raw_symptoms if s in TARGET_SYMPTOMS]


def is_seoul(label: Dict) -> bool:
    """
    address 필드를 보고 이 통화가 '서울' 지역 데이터인지 판단한다.
    (조건: "Training set으로는 서울 데이터만 사용" → split_data.py에서 이 함수로 필터링)

    Parameters
    ----------
    label : Dict
        통화 1건의 전체 딕셔너리

    Returns
    -------
    bool
        address가 "서울"로 시작하면 True, 아니면 False.
        예: "서울특별시 강남구 역삼동" → True
            "인천광역시 부평구 부개동" → False
    """
    # address 필드가 없는 극히 드문 이상 케이스 대비, 기본값을 빈 문자열로 지정
    address = label.get(KEY_ADDRESS, "") or ""
    return address.startswith("서울")


def process_one_file(json_path: str) -> Dict:
    """
    json 라벨 파일 1개를 받아서, 위 3개 함수(load/build_dialogue_text/
    filter_symptoms/is_seoul)를 순서대로 적용한 뒤 최종 결과를 딕셔너리로 반환한다.
    이 함수 하나가 "원본 json → 학습에 바로 쓸 수 있는 레코드" 변환의 전체 흐름이다.

    Parameters
    ----------
    json_path : str
        처리할 json 파일의 전체 경로

    Returns
    -------
    Dict
        {
            "label_file": "651e5258be98814e96ca2e96.json",  # 파일명만 (경로 제외)
            "text": "네 119입니다 예, 수고 많으십니다...",      # 통화 전체 대화
            "symptom": ["복통"],                              # 9개 클래스로 필터링된 정답
            "is_seoul": True                                  # 서울 데이터 여부
        }
        이 4개 필드가 이후 split_data.py(csv 저장), evaluate.py(정답 비교),
        inference.py(예측 대상 입력)에서 그대로 사용된다.
    """
    label = load_label_json(json_path)
    return {
        # os.path.basename: 전체 경로에서 파일명만 뽑아냄
        # (예: "/content/.../651e....json" → "651e....json")
        # inference.py 최종 출력 csv의 [label file name] 컬럼과 매칭시키기 위해 필요
        "label_file": os.path.basename(json_path),
        "text": build_dialogue_text(label),
        "symptom": filter_symptoms(label.get(KEY_SYMPTOM)),
        "is_seoul": is_seoul(label),
    }


def process_directory(label_dir: str) -> List[Dict]:
    """
    폴더 하나 안의 모든 json 파일에 process_one_file()을 적용해서
    결과 딕셔너리들의 리스트로 반환한다. (수만 건 단위 처리 시 사용)

    Parameters
    ----------
    label_dir : str
        json 파일들이 들어있는 폴더 경로
        (예: "/content/mission3_data/train_labels")

    Returns
    -------
    List[Dict]
        각 원소가 process_one_file()의 반환값인 리스트.
        예: [{"label_file": "a.json", "text": "...", "symptom": [...], "is_seoul": True}, ...]
    """
    # glob: 와일드카드(*)로 폴더 안의 모든 .json 파일 경로를 찾아준다.
    # sorted()로 정렬하는 이유: 매번 같은 순서로 처리되게 해서 결과 재현성을 높이기 위함
    json_paths = sorted(glob.glob(os.path.join(label_dir, "*.json")))
    return [process_one_file(p) for p in json_paths]


# ============================================================================
# 아래는 이 파일을 "python preprocess.py --label_dir ... --output ..." 처럼
# 터미널(또는 Colab의 !python 명령어)에서 단독으로 실행했을 때만 동작하는 코드다.
# 다른 파일(split_data.py 등)에서 "from preprocess import ..."로 함수만 가져다
# 쓸 때는 이 아래 부분은 실행되지 않는다. (파이썬의 표준적인 관례)
# ============================================================================
if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Mission3 데이터 전처리 (단독 실행용)")
    parser.add_argument("--label_dir", required=True, help="json 라벨 파일들이 있는 폴더")
    parser.add_argument("--output", default="processed.csv", help="저장할 csv 경로")
    args = parser.parse_args()

    # 폴더 전체를 처리해서 리스트로 받고
    records = process_directory(args.label_dir)
    # pandas DataFrame(표 형태)으로 변환 → csv 저장이 쉬워짐
    df = pd.DataFrame(records)

    # symptom은 파이썬 리스트(['두통','복통']) 형태라 csv에 그대로 저장하면 깨지므로,
    # 파이프(|)로 구분된 문자열("두통|복통")로 바꿔서 저장한다.
    # → evaluate.py, split_data.py에서도 이 "파이프 구분 문자열" 규칙을 동일하게 사용한다.
    df["symptom_str"] = df["symptom"].apply(lambda lst: "|".join(lst))

    # utf-8-sig: 엑셀에서 열었을 때 한글이 깨지지 않도록 BOM을 포함해서 저장
    df.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(f"{len(df)}건 처리 완료 → {args.output}")
    print(f"서울 데이터: {df['is_seoul'].sum()}건")
