"""
DCC 2026 미션3 - 증상 분류 추론 스크립트 (하이브리드 앙상블)
9개 클래스 멀티라벨 분류, threshold=0.5 고정
"""
import argparse
import json
import torch
import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SYMPTOM_COLUMNS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
THRESHOLD = 0.5
MAX_LEN = 512

def load_model(model_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=len(SYMPTOM_COLUMNS), problem_type="multi_label_classification"
    ).to(device)
    model.eval()
    return model, tokenizer

def predict_probs(texts, model, tokenizer, device, batch_size=16):
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_root", type=str, required=True)
    parser.add_argument("--ensemble_config", type=str, default="ensemble_config.json")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.input_csv)
    texts = df["text"].tolist()

    with open(args.ensemble_config, "r", encoding="utf-8") as f:
        config = json.load(f)

    all_model_names = sorted(set(m for cls in config.values() for m in cls["weights"]))
    model_probs = {}
    for name in all_model_names:
        model_dir = f"{args.models_root}/{name}"
        model, tokenizer = load_model(model_dir, device)
        model_probs[name] = predict_probs(texts, model, tokenizer, device, args.batch_size)
        del model
        torch.cuda.empty_cache()
        print(f"{name} 추론 완료")

    n = len(texts)
    final_probs = np.zeros((n, len(SYMPTOM_COLUMNS)))
    for i, col in enumerate(SYMPTOM_COLUMNS):
        weights = config[col]["weights"]
        blended = np.zeros(n)
        for name, w in weights.items():
            blended += w * model_probs[name][:, i]
        final_probs[:, i] = blended

    labels = []
    for row in final_probs:
        labels.append([col for col, p in zip(SYMPTOM_COLUMNS, row) if p >= THRESHOLD])

    df["predicted_symptom"] = ["|".join(l) for l in labels]
    for i, col in enumerate(SYMPTOM_COLUMNS):
        df[f"prob_{col}"] = final_probs[:, i]
    df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"예측 완료: {args.output_csv}")

if __name__ == "__main__":
    main()
