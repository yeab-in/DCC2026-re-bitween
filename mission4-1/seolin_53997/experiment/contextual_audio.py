import json
from pathlib import Path
import numpy as np
from policy import blend
from context_vocab import CUES
tags=['infection fever_measure','bile vomit_intent intake','head_impact head_pain neurologic','stomach intake diarrhea','standing faint balance','bleeding wound cutting','vomit_intent intake bile','frailty standing faint','breath asthma chest']
def apply(anchor, audio_delta, teacher_logits, packed_cues, roles, offsets):
    """Apply the frozen WavLM adjustment with only current and preceding turns."""
    cfg = json.loads(Path(__file__).with_name('contextual_decision.json').read_text())
    rows = np.arange(len(anchor))
    start = np.repeat(offsets[:-1], np.diff(offsets))
    bits = np.unpackbits(packed_cues, axis=1)
    names = list(CUES)
    support = []
    for label in tags:
        columns = [names.index(cue) for cue in label.split()]
        observed = bits[:, columns].any(1) & (roles == 1)
        last = np.maximum.accumulate(np.where(observed, rows, -100))
        support.append(np.where(last >= start, np.exp(-(rows-last)/8), 0))
    gate = np.stack(support, axis=1)
    raw = audio_delta*np.exp(-abs(teacher_logits)/3)
    views = [raw*gate, raw*(1-gate), raw*gate*(audio_delta>0), raw*gate*(audio_delta<0)]
    return blend(anchor, views, cfg['selection']['config'])
