"""Score transcripts and build comparison reports."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .judge import Judge
from .metrics import cer, corpus_cer, corpus_wer, wer
from .normalize import normalize


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def score_rows(rows: List[dict], judge: Optional[Judge] = None) -> List[dict]:
    """Add normalized text, per-utterance WER/CER and (optionally) judge scores."""
    scored = []
    for row in rows:
        ref, hyp = normalize(row["reference"]), normalize(row["hypothesis"])
        out = dict(row, norm_reference=ref, norm_hypothesis=hyp, wer=wer(ref, hyp), cer=cer(ref, hyp))
        if judge is not None:
            j = judge.judge(ref, hyp, row.get("language", "unknown"))
            out.update(
                intent_score=j.intent_score,
                entity_score=j.entity_score,
                intent_explanation=j.intent_explanation,
                reference_entities=j.reference_entities,
                preserved_entities=j.preserved_entities,
            )
        scored.append(out)
    return scored


def aggregate(scored: List[dict]) -> List[dict]:
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in scored:
        groups[(r.get("model", "-"), r.get("language", "-"), r.get("snr_db"))].append(r)
    table = []
    for (model, lang, snr), rs in sorted(groups.items(), key=lambda kv: tuple(str(k) for k in kv[0])):
        refs = [r["norm_reference"] for r in rs]
        hyps = [r["norm_hypothesis"] for r in rs]
        row = {
            "model": model,
            "language": lang,
            "snr_db": "clean" if snr is None else snr,
            "n": len(rs),
            "wer": corpus_wer(refs, hyps).rate,
            "cer": corpus_cer(refs, hyps).rate,
        }
        judged = [r for r in rs if "intent_score" in r]
        if judged:
            row["intent_acc"] = sum(r["intent_score"] for r in judged) / len(judged)
            row["entity_score"] = sum(r["entity_score"] for r in judged) / len(judged)
            # Utterances WER calls bad but meaning survives, and the reverse.
            row["high_wer_intent_ok"] = sum(1 for r in judged if r["wer"] >= 0.3 and r["intent_score"] == 1)
            row["low_wer_intent_broken"] = sum(1 for r in judged if r["wer"] < 0.3 and r["intent_score"] == 0)
        table.append(row)
    return table


def to_markdown(table: List[dict]) -> str:
    if not table:
        return "_No results._\n"
    cols = list(dict.fromkeys(k for row in table for k in row))
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(row.get(c, "")) for c in cols) + " |" for row in table]
    return "\n".join(lines) + "\n"


def disagreement_examples(scored: List[dict], k: int = 5) -> str:
    """Markdown list of cases where lexical and semantic metrics disagree."""
    judged = [r for r in scored if "intent_score" in r]
    a = sorted((r for r in judged if r["intent_score"] == 1), key=lambda r: -r["wer"])[:k]
    b = sorted((r for r in judged if r["intent_score"] == 0), key=lambda r: r["wer"])[:k]
    out = ["### High WER, meaning preserved", ""]
    out += [f"- WER {r['wer']:.2f} | REF: {r['norm_reference']} | HYP: {r['norm_hypothesis']}" for r in a]
    out += ["", "### Low WER, meaning broken", ""]
    out += [f"- WER {r['wer']:.2f} | REF: {r['norm_reference']} | HYP: {r['norm_hypothesis']} | {r.get('intent_explanation','')}" for r in b]
    return "\n".join(out) + "\n"
