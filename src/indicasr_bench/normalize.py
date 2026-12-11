"""Light-weight text normalization for Indic ASR scoring.

Goal: remove differences that no listener would call an error (punctuation,
Unicode composition, zero-width joiners, danda, digit scripts) before computing
WER/CER, so lexical metrics are not inflated by formatting noise.
"""
from __future__ import annotations

import re
import unicodedata

# Native digit blocks for the scripts we score -> ASCII digits.
_DIGIT_BLOCKS = {
    "devanagari": 0x0966,
    "bengali": 0x09E6,
    "gurmukhi": 0x0A66,
    "gujarati": 0x0AE6,
    "odia": 0x0B66,
    "tamil": 0x0BE6,
    "telugu": 0x0C66,
    "kannada": 0x0CE6,
    "malayalam": 0x0D66,
}
_DIGIT_MAP = {
    base + i: str(i) for base in _DIGIT_BLOCKS.values() for i in range(10)
}

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"), None)
_PUNCT = re.compile(r"[।॥.,!?;:\"'“”‘’()\[\]{}<>«»…\-–—/\\|*_#~`]+")
_SPACES = re.compile(r"\s+")


def normalize(text: str, lowercase: bool = True) -> str:
    """Normalize a transcript for lexical scoring.

    - Unicode NFC (so composed and decomposed matras compare equal)
    - drop zero-width (non-)joiners
    - map native digits to ASCII
    - strip punctuation including danda (।) and double danda (॥)
    - collapse whitespace, lowercase Latin text (code-mixed English)
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = text.translate(_ZERO_WIDTH).translate(_DIGIT_MAP)
    text = _PUNCT.sub(" ", text)
    if lowercase:
        text = text.lower()
    return _SPACES.sub(" ", text).strip()
