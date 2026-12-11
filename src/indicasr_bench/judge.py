"""LLM judge for meaning preservation: intent (0/1) and entity (0..1) scores.

Lexical metrics treat every edit equally. A judge LLM instead asks two questions
for each (reference, hypothesis) pair:

1. Is the intent of the utterance preserved?            -> intent_score in {0, 1}
2. What fraction of key entities survive transcription? -> entity_score in [0, 1]

The idea follows Sarvam AI's open-source `llm_intent_entity` evaluation and
Google Research's work on meaning preservation in ASR. This module is an
independent implementation: any OpenAI-compatible chat endpoint can be used
(OpenAI, Gemini's OpenAI-compatible API, a local vLLM / Ollama server, ...).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

PROMPT = """You evaluate speech-recognition output for an Indian-language voice product.
Compare the HYPOTHESIS (ASR output) with the REFERENCE (human transcript).
Ignore spelling variants, matra/nukta differences, punctuation, and script
choice for the same word (e.g. an English word written in Telugu script).

Return JSON only, with these keys:
- "intent_score": 1 if a native speaker would take the same action / meaning
  from the hypothesis as from the reference, else 0. Changes of subject,
  negation, number, tense that alter meaning, or statement<->question are 0.
- "intent_explanation": one sentence.
- "reference_entities": list of key entities in the reference (names, places,
  organisations, numbers, dates, times, amounts, product names).
- "preserved_entities": the subset that appears correctly in the hypothesis.
- "entity_score": len(preserved)/len(reference_entities); 1.0 if there are none.

Language: {language}
REFERENCE: {reference}
HYPOTHESIS: {hypothesis}
"""


@dataclass
class Judgement:
    intent_score: int
    entity_score: float
    intent_explanation: str
    reference_entities: List[str]
    preserved_entities: List[str]


ChatFn = Callable[[str], str]


def parse_judgement(raw: str) -> Judgement:
    """Extract the JSON object from a model reply and validate it."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in judge reply: {raw[:200]!r}")
    data = json.loads(match.group(0))
    ref = [str(e) for e in data.get("reference_entities", [])]
    kept = [str(e) for e in data.get("preserved_entities", [])]
    intent = int(data["intent_score"])
    if intent not in (0, 1):
        raise ValueError(f"intent_score must be 0 or 1, got {intent}")
    entity = float(data.get("entity_score", 1.0 if not ref else len(kept) / len(ref)))
    entity = min(max(entity, 0.0), 1.0)
    return Judgement(intent, entity, str(data.get("intent_explanation", "")), ref, kept)


def openai_compatible_chat(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ChatFn:
    """Return a chat function backed by any OpenAI-compatible endpoint.

    Configured via arguments or the env vars JUDGE_MODEL, JUDGE_BASE_URL,
    JUDGE_API_KEY.
    """
    from openai import OpenAI  # imported lazily so scoring works offline

    client = OpenAI(
        base_url=base_url or os.getenv("JUDGE_BASE_URL"),
        api_key=api_key or os.getenv("JUDGE_API_KEY"),
    )
    model_name = model or os.getenv("JUDGE_MODEL", "gpt-4o-mini")

    def chat(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""

    return chat


class Judge:
    """Caches judgements on disk so reruns and model comparisons are cheap."""

    def __init__(self, chat: ChatFn, cache_path: Optional[Path] = None, retries: int = 2):
        self.chat = chat
        self.retries = retries
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["judgement"]

    @staticmethod
    def _key(reference: str, hypothesis: str, language: str) -> str:
        return hashlib.sha256(f"{language}\x1f{reference}\x1f{hypothesis}".encode()).hexdigest()

    def judge(self, reference: str, hypothesis: str, language: str = "unknown") -> Judgement:
        key = self._key(reference, hypothesis, language)
        if key in self._cache:
            return Judgement(**self._cache[key])
        if reference.strip() == hypothesis.strip():
            result = Judgement(1, 1.0, "Exact match.", [], [])
        else:
            prompt = PROMPT.format(language=language, reference=reference, hypothesis=hypothesis)
            last_err: Optional[Exception] = None
            for _ in range(self.retries + 1):
                try:
                    result = parse_judgement(self.chat(prompt))
                    break
                except (ValueError, KeyError, json.JSONDecodeError) as err:
                    last_err = err
            else:
                raise RuntimeError(f"Judge failed after retries: {last_err}")
        self._cache[key] = asdict(result)
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "judgement": asdict(result)}, ensure_ascii=False) + "\n")
        return result
