"""Run Hugging Face ASR models on public Indic speech data.

Default data: Google FLEURS (CC-BY-4.0) test splits for Telugu, Hindi, Tamil.
Writes one JSONL row per utterance: id, language, model, snr_db, reference, hypothesis.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from .noise import add_noise_at_snr

FLEURS_CONFIGS = {"telugu": "te_in", "hindi": "hi_in", "tamil": "ta_in"}
WHISPER_LANG = {"telugu": "telugu", "hindi": "hindi", "tamil": "tamil"}


def load_fleurs(language: str, split: str = "test", limit: Optional[int] = None):
    from datasets import load_dataset

    ds = load_dataset("google/fleurs", FLEURS_CONFIGS[language], split=split, trust_remote_code=True)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def transcribe(
    model_id: str,
    languages: Iterable[str],
    out_path: Path,
    limit: Optional[int] = 100,
    snr_levels: Iterable[Optional[float]] = (None,),
    device: Optional[str] = None,
    batch_size: int = 8,
) -> Path:
    import torch
    from transformers import pipeline

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    asr = pipeline("automatic-speech-recognition", model=model_id, device=device)
    is_whisper = "whisper" in model_id.lower()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for lang in languages:
            ds = load_fleurs(lang, limit=limit)
            for snr in snr_levels:
                inputs = []
                for ex in ds:
                    audio = ex["audio"]["array"]
                    if snr is not None:
                        audio = add_noise_at_snr(audio, snr, seed=int(ex["id"]))
                    inputs.append({"raw": audio, "sampling_rate": ex["audio"]["sampling_rate"]})
                kwargs = {"generate_kwargs": {"language": WHISPER_LANG[lang], "task": "transcribe"}} if is_whisper else {}
                outputs = asr(inputs, batch_size=batch_size, **kwargs)
                for ex, out in zip(ds, outputs):
                    row = {
                        "id": f"{lang}-{ex['id']}",
                        "language": lang,
                        "model": model_id,
                        "snr_db": snr,
                        "reference": ex["transcription"],
                        "hypothesis": out["text"],
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path
