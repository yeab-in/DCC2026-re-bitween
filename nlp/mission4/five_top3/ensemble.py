"""Stream the five frozen text models over the official utterance interface."""
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from correction import SymptomCorrection
from mission4_data import build_prefix_text, format_utt, normalize_text

sys.path.insert(0, str(Path(__file__).resolve().parent / "roberta"))
from data_utils import PrefixCollator, format_turn
from model_code import load_model


class StreamingFive:
    def __init__(self, checkpoint, device):
        root = Path(checkpoint).parent.parent
        self.device = torch.device(device)
        self.roberta, tokenizer, metadata = load_model(checkpoint, self.device)
        settings = metadata["settings"]
        self.collate = PrefixCollator(tokenizer, settings["max_length"], settings["stride"])
        self.pooling = settings["pooling"]
        self.classes = metadata["classes"]
        self.correction = SymptomCorrection(self.classes)
        self.members = []
        for key in ("kc", "ko", "kykim", "md"):
            folder = root / "members" / key
            config = AutoConfig.from_pretrained(folder, local_files_only=True)
            model = AutoModelForSequenceClassification.from_config(config).float()
            model.load_state_dict(torch.load(folder / "best.pt", weights_only=True,
                                             map_location="cpu", mmap=True), strict=True)
            tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer", use_fast=key != "md",
                                                      local_files_only=True)
            tokenizer.truncation_side = "left"
            tokenizer.padding_side = "right"
            self.members.append((model.to(self.device).eval(), tokenizer))
        self.reset()

    def reset(self):
        self.turns = []
        self.roberta_turns = []
        self.correction.reset()

    @torch.inference_mode()
    def step(self, utterance):
        self.turns.append(format_utt(utterance.speaker, utterance.text))
        self.roberta_turns.append(format_turn(utterance.text, utterance.speaker))
        batch = self.collate([dict(text="\n".join(self.roberta_turns),
                                   label=np.zeros(9), weight=1.0, row=0)])
        inputs = {key: value.to(self.device) for key, value in batch["inputs"].items()}
        chunks = self.roberta.chunk_logits(inputs)
        roberta_logits = chunks.amax(0) if self.pooling == "max" else chunks.mean(0)
        probs = roberta_logits.sigmoid().cpu().numpy().astype(np.float64)
        logits = [np.log(probs) - np.log1p(-probs)]
        text = build_prefix_text(self.turns)
        for model, tokenizer in self.members:
            encoded = tokenizer(text, max_length=512, truncation=True, return_tensors="pt",
                                return_token_type_ids=False, padding="longest", pad_to_multiple_of=8)
            autocast = (torch.autocast("cuda", dtype=torch.float16)
                        if self.device.type == "cuda" else nullcontext())
            with autocast:
                output = model(**{key: value.to(self.device) for key, value in encoded.items()})
            logits.append(output.logits[0].float().cpu().numpy().astype(np.float64))
        scores = self.correction.step(np.mean(logits, axis=0), normalize_text(utterance.text),
                                      utterance.speaker)
        return [label for label, score in zip(self.classes, scores) if score >= 0]
