# IndicASR-Bench

[![tests](https://github.com/kittu0702/IndicASR-Bench/actions/workflows/tests.yml/badge.svg)](https://github.com/kittu0702/IndicASR-Bench/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Does the transcript keep the meaning, not just the words?**
An evaluation toolkit for speech recognition in Indian languages (Telugu, Hindi, Tamil) that reports
lexical metrics (WER, CER) side by side with LLM-judged **intent** and **entity** preservation,
and tests how both hold up under noise.

> Status: **work in progress.** First lexical baseline (WER/CER) is below. LLM-judged intent/entity
> scores for the same transcripts are next.

## First results: Whisper on FLEURS (lexical metrics)

50 FLEURS test utterances per language, `faster-whisper` (CTranslate2, fp16, beam 5) with the language
forced, clean audio and white noise mixed at 10 dB SNR. Corpus-level WER/CER after normalization.

| Model | Language | WER clean | WER 10 dB | CER clean | CER 10 dB |
|---|---|---|---|---|---|
| whisper-small | Hindi | 0.555 | 0.674 | 0.285 | 0.391 |
| whisper-medium | Hindi | **0.384** | 0.487 | **0.166** | 0.254 |
| whisper-small | Tamil | 0.762 | 1.028 | 0.330 | 0.543 |
| whisper-medium | Tamil | **0.598** | 0.748 | **0.236** | 0.397 |
| whisper-small | Telugu | 1.090 | 1.103 | 0.939 | 0.964 |
| whisper-medium | Telugu | 1.071 | 1.048 | 0.853 | 0.834 |

What stands out so far:

- **Telugu is effectively unsupported by multilingual Whisper.** WER is above 1.0 for both sizes, and going
  from small to medium barely helps, while Hindi and Tamil improve clearly with model size.
- **Noise hurts Hindi and Tamil, but not Telugu,** because Telugu output is already mostly wrong on clean audio.
- **Script failures, not just word errors.** On clean Telugu audio, 14-16 of 50 outputs were mostly in another script
  (8 of them Devanagari, per model) and 5-6 were empty. WER scores Telugu written in Devanagari the same as
  nonsense, even when parts of the meaning survive. This is exactly the gap the intent/entity judge is meant to measure.

Full table: [`results/report.md`](results/report.md). Reproduce:

```bash
indicasr-bench transcribe --model faster-whisper:small  --limit 50 --snr clean 10
indicasr-bench transcribe --model faster-whisper:medium --limit 50 --snr clean 10
indicasr-bench score runs/transcripts.jsonl && indicasr-bench report runs/scored.jsonl
```

Caveats: 50 utterances per language is a small sample; numbers will move with the full test split.

## Why

WER treats every edit the same. In Indic ASR that is misleading in both directions:

| Reference | Hypothesis | WER | What actually happened |
|---|---|---|---|
| मैं कल दिल्ली जाऊंगा | मैं कल दिल्ली जाउंगा | 0.25 | spelling variant, meaning intact |
| मुझे तीन टिकट चाहिए | मुझे तीन की जगह चाहिए | 0.50 | the request itself changed |

A voice product cares about the second kind of error far more than the first. This project measures both,
and surfaces the cases where the two disagree.

## Credit

The intent/entity evaluation idea comes from **Sarvam AI's open-source
[`llm_intent_entity`](https://github.com/sarvamai/llm_intent_entity)** and Google Research's work on
[meaning preservation in ASR](https://research.google/blog/assessing-asr-performance-with-meaning-preservation/).
IndicASR-Bench is an independent implementation (no code copied) that extends the idea into an end-to-end benchmark:

| | `llm_intent_entity` | IndicASR-Bench |
|---|---|---|
| Intent / entity LLM judge | ✅ (Vertex AI / Gemini) | ✅ any OpenAI-compatible endpoint (OpenAI, Gemini, local vLLM/Ollama) |
| WER / CER | — | ✅ from scratch, with substitution / deletion / insertion breakdown |
| Indic normalization | ✅ | ✅ NFC, zero-width joiners, danda, native digits, code-mixed Latin |
| Runs ASR models itself | — | ✅ any Hugging Face ASR model on FLEURS (te / hi / ta) |
| Noise robustness | — | ✅ white or recorded noise at a target SNR |
| Lexical vs semantic disagreement report | — | ✅ "high WER, meaning kept" and "low WER, meaning broken" examples |
| Offline unit tests | — | ✅ |

## Quick start

```bash
pip install -e ".[asr,judge]"

# 1. Transcribe 100 FLEURS test utterances per language, clean and at 10 dB / 5 dB SNR
indicasr-bench transcribe --model openai/whisper-small --languages telugu hindi tamil --limit 100 --snr clean 10 5

# 2. Score: WER/CER always; --judge adds intent/entity scores via an LLM
export JUDGE_MODEL=gpt-4o-mini JUDGE_API_KEY=...        # or JUDGE_BASE_URL for Gemini / local servers
indicasr-bench score runs/transcripts.jsonl --judge

# 3. Report
indicasr-bench report runs/scored.jsonl --out results/report.md
```

Transcripts are JSONL rows with `id, language, model, snr_db, reference, hypothesis`, so outputs from any
ASR system (including APIs) can be scored without step 1.

## Layout

```
src/indicasr_bench/
  metrics.py     WER / CER with edit breakdown (pure Python)
  normalize.py   Indic-aware text normalization
  judge.py       LLM judge: intent (0/1), entity preservation (0..1), disk cache, retries
  noise.py       mix noise at a target SNR
  transcribe.py  Hugging Face ASR on FLEURS
  report.py      aggregation, markdown tables, disagreement examples
  cli.py         transcribe / score / report
tests/           offline unit tests: python -m unittest tests/test_core.py
```

## Roadmap

- [x] Lexical metrics, normalization, LLM judge, noise mixing, reporting, tests
- [x] Baseline runs: Whisper small / medium on FLEURS te / hi / ta, clean and 10 dB (50 utterances each)
- [ ] Add Whisper large-v3 and an Indic-specialised ASR model; full test split
- [ ] Intent/entity judge scores for the same transcripts
- [ ] Code-mixed test set (Telugu-English, Hindi-English)
- [ ] Judge reliability: agreement with human labels on a sample
- [ ] Error analysis write-up

## Data

FLEURS (Google, CC-BY-4.0) is downloaded from the Hugging Face Hub at run time; no audio is stored in this repo.

## License

MIT for the code in this repository. See [LICENSE](LICENSE).
