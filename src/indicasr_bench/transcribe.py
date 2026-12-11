"""Run Hugging Face ASR models on public Indic speech data.

Default data: Google FLEURS (CC-BY-4.0) test splits for Telugu, Hindi, Tamil.
Writes one JSONL row per utterance: id, language, model, snr_db, reference, hypothesis.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from .noise import add_noise_at_snr

FLEURS_CONFIGS = {"telugu": "te_in", "hindi": "hi_in", "tamil": "ta_in"}
WHISPER_LANG = {"telugu": "telugu", "hindi": "hindi", "tamil": "tamil"}


def load_fleurs(language: str, split: str = "test", limit: Optional[int] = None) -> List[dict]:
    """Load FLEURS from the Parquet files in the dataset repo (no loading script needed).

    Returns dicts with id, transcription and audio {array, sampling_rate}, resampled to 16 kHz.
    """
    import io

    import librosa
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    cfg = FLEURS_CONFIGS[language]
    path = hf_hub_download("google/fleurs", f"parquet-data/{cfg}/{split}-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(path)
    n = table.num_rows if not limit else min(limit, table.num_rows)
    rows = table.slice(0, n).to_pylist()
    out = []
    for r in rows:
        audio = r["audio"]
        array, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        if array.ndim > 1:
            array = array.mean(axis=1)
        if sr != 16000:
            array, sr = librosa.resample(array, orig_sr=sr, target_sr=16000), 16000
        out.append({"id": r["id"], "transcription": r["transcription"], "audio": {"array": array, "sampling_rate": sr}})
    return out


def transcribe(
    model_id: str,
    languages: Iterable[str],
    out_path: Path,
    limit: Optional[int] = 100,
    snr_levels: Iterable[Optional[float]] = (None,),
    device: Optional[str] = None,
    batch_size: int = 8,
) -> Path:
    """Transcribe FLEURS with a Hugging Face model id, or `faster-whisper:<size>`
    (CTranslate2 backend, e.g. `faster-whisper:small`)."""
    asr_fn = _faster_whisper_fn(model_id, device) if model_id.startswith("faster-whisper:") else _hf_fn(model_id, device, batch_size)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for lang in languages:
            ds = load_fleurs(lang, limit=limit)
            for snr in snr_levels:
                audios = []
                for ex in ds:
                    audio = ex["audio"]["array"]
                    if snr is not None:
                        audio = add_noise_at_snr(audio, snr, seed=int(ex["id"]))
                    audios.append(audio)
                outputs = asr_fn(audios, lang)
                print(f"[{model_id}] {lang} snr={snr}: {len(outputs)} utterances", flush=True)
                for ex, out in zip(ds, outputs):
                    row = {
                        "id": f"{lang}-{ex['id']}",
                        "language": lang,
                        "model": model_id,
                        "snr_db": snr,
                        "reference": ex["transcription"],
                        "hypothesis": out,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    return out_path


def _hf_fn(model_id: str, device: Optional[str], batch_size: int):
    import torch
    from transformers import pipeline

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    asr = pipeline("automatic-speech-recognition", model=model_id, device=device)
    is_whisper = "whisper" in model_id.lower()

    def run(audios, lang):
        inputs = [{"raw": a, "sampling_rate": 16000} for a in audios]
        kwargs = {"generate_kwargs": {"language": WHISPER_LANG[lang], "task": "transcribe"}} if is_whisper else {}
        return [o["text"] for o in asr(inputs, batch_size=batch_size, **kwargs)]

    return run


def _faster_whisper_fn(model_id: str, device: Optional[str]):
    from faster_whisper import WhisperModel

    size = model_id.split(":", 1)[1]
    use_cuda = device != "cpu"
    model = WhisperModel(size, device="cuda" if use_cuda else "cpu", compute_type="float16" if use_cuda else "int8")
    codes = {"telugu": "te", "hindi": "hi", "tamil": "ta"}

    def run(audios, lang):
        texts = []
        for a in audios:
            segments, _ = model.transcribe(a, language=codes[lang], task="transcribe", beam_size=5)
            texts.append(" ".join(s.text.strip() for s in segments))
        return texts

    return run
