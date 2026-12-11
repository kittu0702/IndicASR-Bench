# IndicASR-Bench

[![tests](https://github.com/kittu0702/IndicASR-Bench/actions/workflows/tests.yml/badge.svg)](https://github.com/kittu0702/IndicASR-Bench/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Does the transcript keep the meaning, not just the words?**
An evaluation toolkit for speech recognition in Indian languages (Telugu, Hindi, Tamil) that reports
lexical metrics (WER, CER) side by side with LLM-judged **intent** and **entity** preservation,
and tests how both hold up under noise.

> Status: **work in progress.** The scoring pipeline and tests are in place; benchmark runs on FLEURS
> are next. No results are published yet, and none are claimed here until they are reproducible from this repo.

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
- [ ] Baseline runs: Whisper (small / large-v3) and an Indic ASR model on FLEURS te / hi / ta, clean and noisy
- [ ] Code-mixed test set (Telugu-English, Hindi-English)
- [ ] Judge reliability: agreement with human labels on a sample
- [ ] Error analysis write-up

## Data

FLEURS (Google, CC-BY-4.0) is downloaded from the Hugging Face Hub at run time; no audio is stored in this repo.

## License

MIT for the code in this repository. See [LICENSE](LICENSE).
