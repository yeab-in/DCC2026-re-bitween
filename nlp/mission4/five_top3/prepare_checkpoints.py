"""Build the checkpoint layout from retained training artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_parts(source, digest, output):
    for manifest in sorted(source.glob("*/verified.json")):
        metadata = json.loads(manifest.read_text())
        if metadata["sha256"] == digest:
            temporary = output.with_suffix(".tmp")
            try:
                with temporary.open("wb") as target:
                    for part in metadata["parts"]:
                        with (manifest.parent / part["name"]).open("rb") as stream:
                            shutil.copyfileobj(stream, target)
                if sha256(temporary) != digest:
                    raise ValueError(f"Checkpoint hash mismatch for {output}")
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            return
    raise FileNotFoundError(f"No verified checkpoint parts for {output.name} ({digest})")


def prepare(artifacts, output):
    expected = json.loads(Path(__file__).with_name("members.json").read_text())
    roberta = artifacts / "colab_pro_resume/final_roberta_output/submission"
    if sha256(roberta / "model.pt") != expected["roberta"]["checkpoint_sha256"]:
        raise ValueError("RoBERTa checkpoint hash mismatch")
    shutil.copytree(roberta / "tokenizer", output / "roberta/tokenizer", dirs_exist_ok=True)
    shutil.copy2(roberta / "model.pt", output / "roberta/model.pt")
    independent = artifacts / "independent_five_fixed05/colab"
    for key in ("kc", "ko", "kykim", "md"):
        original = independent / "final_output/members" / key
        member = output / "members" / key
        shutil.copytree(original / "tokenizer", member / "tokenizer", dirs_exist_ok=True)
        shutil.copy2(original / "config.json", member / "config.json")
        restore_parts(independent / "verified_backups", expected[key]["checkpoint_sha256"],
                      member / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.artifacts, args.output)
