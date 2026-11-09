"""Apply the frozen dev-fitted correction using only observed turns."""
import json
import re
from pathlib import Path

import numpy as np

PATTERNS = {
    "전신쇠약": re.compile(r"기운.{0,8}없|힘.{0,8}없|기력이|무기력|온몸.{0,8}힘|축.{0,3}처"),
    "어지러움": re.compile(r"어지럽|어지러|현기증|빙빙|핑.{0,4}돌"),
    "복통": re.compile(r"복통|배.{0,12}아[파프픈]|배.{0,12}아프|배.{0,12}통증|명치.{0,10}아|배가.{0,8}쥐어"),
}
NEGATION = re.compile(r"없|아니|안 아|괜찮")


class SymptomCorrection:
    def __init__(self, classes):
        parameters = json.loads(Path(__file__).with_name("coefficients.json").read_text())
        self.targets = [
            (classes.index(label), pattern, np.array(parameters[label]["coef"]),
             parameters[label]["intercept"])
            for label, pattern in PATTERNS.items()
        ]
        self.reset()

    def reset(self):
        self.seen = np.zeros((len(self.targets), 3))
        self.step_index = 0

    def step(self, logits, text, speaker):
        corrected = logits.copy()
        for k, (column, pattern, coef, intercept) in enumerate(self.targets):
            matches = list(pattern.finditer(text))
            if matches:
                negative = any(NEGATION.search(text[m.end():m.end() + 14]) for m in matches)
                kind = 2 if negative else int("?" in text or speaker == 0)
                self.seen[k, kind] = 1
            cues = self.seen[k]
            features = np.concatenate((logits, cues, [np.log1p(self.step_index)], logits[column] * cues))
            corrected[column] = np.dot(features, coef) + intercept
        self.step_index += 1
        return corrected
