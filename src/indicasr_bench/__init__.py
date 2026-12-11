"""IndicASR-Bench: lexical + meaning-preservation evaluation for Indic ASR."""
from .metrics import cer, corpus_cer, corpus_wer, edit_counts, wer
from .normalize import normalize

__all__ = ["cer", "wer", "corpus_cer", "corpus_wer", "edit_counts", "normalize"]
__version__ = "0.1.0"
