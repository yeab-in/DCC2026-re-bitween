"""Shared causal text processing for training and the official streaming adapter."""
from __future__ import annotations

import re
import unicodedata

CLASSES = ['고열', '구토', '두통', '복통', '어지러움', '열상', '오심', '전신쇠약', '호흡곤란']
PREPROCESS_VERSION = 'nfc_whitespace_v1'


def clean_text(text: str) -> str:
    """Keep negation, numbers, punctuation, fillers and anonymization markers."""
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(text))).strip()
