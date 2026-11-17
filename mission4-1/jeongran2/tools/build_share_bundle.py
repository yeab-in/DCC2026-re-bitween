"""외부 공유용 묶음(jeongran2): 최종 앙상블 가중치 + 이어서 개발에 필요한 파일. 1GB 넘는 파일은 파일별 zip(deflate)으로 압축한다.
출력: out_dir/ 아래 weights/, pretrained/, probs/ 와 MANIFEST.tsv(경로, 바이트, sha256, 원본 경로).

사용: python tools/build_share_bundle.py --out_dir D:/Mission4_share/jeongran2
"""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D, E = Path("D:/Mission4_ckpt"), Path("E:/Mission4_ckpt")
GB = 1 << 30

FILES = []  # (원본, 묶음 안 경로)
for n in ["final_qwen25_14b_a1_ema_ev4", "final_qwen3_14b_a1_ema_ev4", "final_klue_tapt_labelattn_ema_awp_kd05_rdrop1",
          "final_kcelectra_labelattn_ema_awp_pw_kd05"]:
    FILES += [(D / n / "best.pt", f"weights/{n}/best.pt"), (D / n / "test_probs_best.csv", f"probs/{n}/test_probs_best.csv")]
hub = ROOT / "ckpt/audio_probe_hubert_tapt2_r2_ema"
FILES.append((hub / "best.pt", "weights/audio_probe_hubert_tapt2_r2_ema/best.pt"))
# train만 학습한 원래 모델 + HuBERT의 dev/test 확률 (dev에서 앙상블·결합 실험용)
for src in [E / "qwen25_14b_a1_ema_ev4", E / "qwen3_14b_a1_ema_ev4", D / "klue_tapt_labelattn_ema_awp_kd05_rdrop1",
            E / "kcelectra_labelattn_ema_awp_pw_kd05", hub]:
    for f in ["val_probs_best.csv", "test_probs_best.csv"]:
        FILES.append((src / f, f"probs/{src.name}/{f}"))
FILES.append((D / "kd_teacher_klue_full/train_probs_best.csv", "probs/kd_teacher_klue_full/train_probs_best.csv"))
# 직접 추가 사전학습한 인코더 (공개 모델 Qwen2.5/Qwen3/KcELECTRA는 Hugging Face에서 받는다)
for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]:
    FILES.append((ROOT / "ckpt/pretrained/klue-roberta-large-tapt" / f, f"pretrained/klue-roberta-large-tapt/{f}"))
for f in ["config.json", "preprocessor_config.json", "kmeans.npy", "model.safetensors"]:
    FILES.append((E / "hubert-large-korean-tapt2" / f, f"pretrained/hubert-large-korean-tapt2/{f}"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, required=True)
    out = ap.parse_args().out_dir
    rows = []
    for src, rel in FILES:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.stat().st_size > GB:
            dst = dst.with_name(dst.name + ".zip")
            with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
                z.write(src, arcname=src.name)
        else:
            shutil.copy2(src, dst)
        rows.append((dst.relative_to(out).as_posix(), dst.stat().st_size, sha256(dst), str(src)))
        print(f"{rows[-1][0]}  {rows[-1][1] / 1e6:.0f}MB", flush=True)
    with open(out / "MANIFEST.tsv", "w", encoding="utf-8") as f:
        f.write("path\tbytes\tsha256\tsource\n")
        f.writelines("\t".join(map(str, r)) + "\n" for r in rows)
    print(f"완료: {len(rows)}개, {sum(r[1] for r in rows) / 1e9:.2f}GB")


if __name__ == "__main__":
    main()
